#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_group_m = 8;

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// Unswizzles [m0|s2, m3|s0, m1|s3, m2|s1] sign-magnitude words to two's-complement int8x4; nz prevents -0 byte carry.
__device__ __forceinline__ uint32_t i8_sm_word_to_i8x4(uint32_t word) {
    const uint32_t mags = __byte_perm(word, 0u, 0x1320u) & 0x7F7F7F7Fu;
    const uint32_t nz = (mags + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t signs = __byte_perm(word, 0u, 0x2031u) & nz;
    const uint32_t sbit = signs >> 7;
    const uint32_t mask = signs | (signs - sbit);
    return (mags ^ mask) + sbit;
}

// XOR with ((row >> 1) & 3) maps 8 consecutive 64B rows across all 32 SMEM banks without conflicts.
__device__ __forceinline__ uint32_t swizzle_u4_byte_off(int row, int chunk16) {
    const int swiz = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row * 4 + swiz) * 16);
}

template <int k_n_tiles>
__device__ __forceinline__ void ld_b_tile_raw(uint32_t read_base, uint32_t ks_xor,
                                              const uint32_t (&b_ld_off)[k_n_tiles / 2],
                                              uint32_t (&rb)[k_n_tiles][2]) {
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        uint32_t b4[4];
        ldmatrix_x4(b4, read_base + (b_ld_off[np] ^ ks_xor));
        rb[2 * np + 0][0] = b4[0];
        rb[2 * np + 0][1] = b4[1];
        rb[2 * np + 1][0] = b4[2];
        rb[2 * np + 1][1] = b4[3];
    }
}

template <int k_n_tiles, bool k_sign_mag>
__device__ __forceinline__ void unpack_b_tile_in_place(uint32_t (&rb)[k_n_tiles][2]) {
    if constexpr (k_sign_mag) {
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            rb[nt][0] = i8_sm_word_to_i8x4(rb[nt][0]);
            rb[nt][1] = i8_sm_word_to_i8x4(rb[nt][1]);
        }
    } else {
        (void)rb;
    }
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          bool k_sign_mag>
__global__ void __launch_bounds__(k_wm * k_wn * 32, k_min_ctas)
w8a8_gemm_bf16_kernel(const uint8_t* __restrict__ x_i8, int ldx,
                      const uint8_t* __restrict__ w_i8, int ldw,
                      const float* __restrict__ x_scales, const float* __restrict__ w_scales,
                      uint16_t* __restrict__ y_bf16, int ldy, int m, int n, int k) {
    static_assert(k_bk == 64);
    static_assert(k_stages >= 2);
    static_assert((k_bm % (k_wm * 16)) == 0);
    static_assert((k_bn % (k_wn * 16)) == 0);

    constexpr int k_warps = k_wm * k_wn;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_warp_m = k_bm / k_wm;
    constexpr int k_warp_n = k_bn / k_wn;
    constexpr int k_m_tiles = k_warp_m / 16;
    constexpr int k_n_tiles = k_warp_n / 8;
    constexpr int k_a_stage_bytes = k_bm * k_bk;
    constexpr int k_b_stage_bytes = k_bn * k_bk;
    constexpr int k_stage_bytes = k_a_stage_bytes + k_b_stage_bytes;
    constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    constexpr int k_epi_stride = k_bn + 8;
    static_assert(k_bm * k_epi_stride * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
    static_assert(((k_bm * 4) % k_threads) == 0);
    static_assert(((k_bn * 4) % k_threads) == 0);
    static_assert(k_m_tiles >= 2);

    // Dynamic SMEM avoids exceeding the 48 KiB static per-CTA limit (+1 KiB reserved on sm_90+).
    extern __shared__ uint4 smem_raw[];
    auto* smem_buf = reinterpret_cast<uint8_t*>(smem_raw);

    const int grid_m = (m + k_bm - 1) / k_bm;
    const int grid_n = (n + k_bn - 1) / k_bn;
    const int blocks_in_group = k_group_m * grid_n;
    const int group_id = static_cast<int>(blockIdx.x) / blocks_in_group;
    const int first_m = group_id * k_group_m;
    const int group_size_m = min(grid_m - first_m, k_group_m);
    const int rem = static_cast<int>(blockIdx.x) - group_id * blocks_in_group;
    const int bm = first_m + (rem % group_size_m);
    const int bn = rem / group_size_m;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / k_wn) * k_warp_m;
    const int warp_n = (warp_id % k_wn) * k_warp_n;

    const uint32_t smem_base = smem_addr(smem_buf);

    constexpr int k_a_iters = (k_bm * 4) / k_threads;
    constexpr int k_b_iters = (k_bn * 4) / k_threads;
    constexpr int k_rows_per_iter = k_threads / 4;

    const int cp_chunk = tid & 3;
    const int cp_row0 = tid >> 2;

    const uint8_t* a_row_ptr[k_a_iters];
    bool a_row_ok[k_a_iters];
    uint32_t a_dst_off[k_a_iters];
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int lr = cp_row0 + i * k_rows_per_iter;
        const int gr = bm * k_bm + lr;
        a_row_ok[i] = (gr < m);
        a_row_ptr[i] = x_i8 + (a_row_ok[i] ? (static_cast<std::size_t>(gr) * ldx) : 0u);
        a_dst_off[i] = swizzle_u4_byte_off(lr, cp_chunk);
    }

    const uint8_t* b_row_ptr[k_b_iters];
    bool b_row_ok[k_b_iters];
    uint32_t b_dst_off[k_b_iters];
#pragma unroll
    for (int i = 0; i < k_b_iters; ++i) {
        const int lr = cp_row0 + i * k_rows_per_iter;
        const int gr = bn * k_bn + lr;
        b_row_ok[i] = (gr < n);
        b_row_ptr[i] = w_i8 + (b_row_ok[i] ? (static_cast<std::size_t>(gr) * ldw) : 0u);
        b_dst_off[i] = static_cast<uint32_t>(k_a_stage_bytes) + swizzle_u4_byte_off(lr, cp_chunk);
    }

    auto issue_stage = [&](int stage_idx, int kt) {
        const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * k_stage_bytes);
        const int k_col = kt * k_bk + cp_chunk * 16;
        const bool k_ok = (k_col < k);
        const int k_off = k_ok ? k_col : 0;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int bytes = (a_row_ok[i] && k_ok) ? 16 : 0;
            cp_async16(stage_base + a_dst_off[i], a_row_ptr[i] + k_off, bytes);
        }
#pragma unroll
        for (int i = 0; i < k_b_iters; ++i) {
            const int bytes = (b_row_ok[i] && k_ok) ? 16 : 0;
            cp_async16(stage_base + b_dst_off[i], b_row_ptr[i] + k_off, bytes);
        }
    };

    const int num_kt = (k + k_bk - 1) >> 6;
#pragma unroll
    for (int s = 0; s < k_stages - 1; ++s) {
        if (s < num_kt) issue_stage(s, s);
        cp_async_commit();
    }

    int32_t acc[k_m_tiles][k_n_tiles][4];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            acc[mt][nt][0] = 0;
            acc[mt][nt][1] = 0;
            acc[mt][nt][2] = 0;
            acc[mt][nt][3] = 0;
        }
    }

    // Flipping k_sub from 0 to 1 toggles chunk16 bit 1, which XORs the swizzled byte offset by 32.
    const int a_lane_row = lane & 15;
    const int a_lane_hi = lane >> 4;
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_hi = (lane >> 3) & 1;

    uint32_t a_ld_off[k_m_tiles];
    uint32_t b_ld_off[k_n_tiles / 2];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        a_ld_off[mt] = swizzle_u4_byte_off(warp_m + mt * 16 + a_lane_row, a_lane_hi);
    }
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        b_ld_off[np] = static_cast<uint32_t>(k_a_stage_bytes) +
                       swizzle_u4_byte_off(warp_n + np * 16 + b_lane_row, b_lane_hi);
    }

    int smem_read = 0;
    int smem_write = k_stages - 1;

    for (int kt = 0; kt < num_kt; ++kt) {
        cp_async_wait<k_stages - 2>();
        __syncthreads();

        const int next_kt = kt + (k_stages - 1);
        if (next_kt < num_kt) issue_stage(smem_write, next_kt);
        cp_async_commit();

        const uint32_t read_base = smem_base + static_cast<uint32_t>(smem_read * k_stage_bytes);

        uint32_t ra[2][4];
        uint32_t rb[2][k_n_tiles][2];
        ld_b_tile_raw<k_n_tiles>(read_base, 0u, b_ld_off, rb[0]);
        ldmatrix_x4(ra[0], read_base + a_ld_off[0]);
        ldmatrix_x4(ra[1], read_base + a_ld_off[1]);
        unpack_b_tile_in_place<k_n_tiles, k_sign_mag>(rb[0]);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur_xor = static_cast<uint32_t>(ks * 32);
            const uint32_t nxt_xor = 32u;
#pragma unroll
            for (int mt = 0; mt < k_m_tiles; ++mt) {
                const int cur_slot = mt & 1;
                if (ks == 0 && mt == k_m_tiles - 2) {
                    ld_b_tile_raw<k_n_tiles>(read_base, nxt_xor, b_ld_off, rb[1]);
                } else if (ks == 0 && mt == k_m_tiles - 1) {
                    unpack_b_tile_in_place<k_n_tiles, k_sign_mag>(rb[1]);
                }
                if ((mt & 1) == 0) {
#pragma unroll
                    for (int nt = 0; nt < k_n_tiles; ++nt) {
                        mma_m16n8k32_s8(acc[mt][nt], ra[cur_slot], rb[ks][nt]);
                    }
                } else {
#pragma unroll
                    for (int nt = k_n_tiles - 1; nt >= 0; --nt) {
                        mma_m16n8k32_s8(acc[mt][nt], ra[cur_slot], rb[ks][nt]);
                    }
                }
                if (mt + 2 < k_m_tiles) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[mt + 2] ^ cur_xor));
                } else if (ks == 0 && mt == k_m_tiles - 2) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[0] ^ nxt_xor));
                } else if (ks == 0 && mt == k_m_tiles - 1) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[1] ^ nxt_xor));
                }
            }
        }

        smem_read = (smem_read + 1 == k_stages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == k_stages) ? 0 : (smem_write + 1);
    }

    cp_async_wait_all();
    __syncthreads();

    auto* smem_y = reinterpret_cast<uint16_t*>(smem_buf);
    const int gid = lane >> 2;
    const int gth = lane & 3;

    float sw_lo[k_n_tiles];
    float sw_hi[k_n_tiles];
#pragma unroll
    for (int nt = 0; nt < k_n_tiles; ++nt) {
        const int c0 = bn * k_bn + warp_n + nt * 8 + gth * 2;
        sw_lo[nt] = (c0 < n) ? __ldg(w_scales + c0) : 0.0f;
        sw_hi[nt] = (c0 + 1 < n) ? __ldg(w_scales + c0 + 1) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        const int lr0 = warp_m + mt * 16 + gid;
        const int lr1 = lr0 + 8;
        const int gr0 = bm * k_bm + lr0;
        const int gr1 = bm * k_bm + lr1;
        const float sx0 = (gr0 < m) ? __ldg(x_scales + gr0) : 0.0f;
        const float sx1 = (gr1 < m) ? __ldg(x_scales + gr1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            const int lc0 = warp_n + nt * 8 + gth * 2;
            const uint32_t p0 =
                pack_bf16x2(static_cast<float>(acc[mt][nt][0]) * (sx0 * sw_lo[nt]),
                            static_cast<float>(acc[mt][nt][1]) * (sx0 * sw_hi[nt]));
            const uint32_t p1 =
                pack_bf16x2(static_cast<float>(acc[mt][nt][2]) * (sx1 * sw_lo[nt]),
                            static_cast<float>(acc[mt][nt][3]) * (sx1 * sw_hi[nt]));
            *reinterpret_cast<uint32_t*>(smem_y + lr0 * k_epi_stride + lc0) = p0;
            *reinterpret_cast<uint32_t*>(smem_y + lr1 * k_epi_stride + lc0) = p1;
        }
    }
    __syncthreads();

    const int row_base = bm * k_bm;
    const int col_base = bn * k_bn;
    const int valid_m = min(k_bm, m - row_base);
    const int valid_n = min(k_bn, n - col_base);
    if (valid_n == k_bn && (ldy & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(y_bf16) & 15u) == 0u) {
        constexpr int k_vec_per_row = k_bn / 8;
        const int total_vecs = valid_m * k_vec_per_row;
        for (int idx = tid; idx < total_vecs; idx += k_threads) {
            const int r = idx / k_vec_per_row;
            const int c8 = idx - r * k_vec_per_row;
            const uint4 v = *reinterpret_cast<const uint4*>(smem_y + r * k_epi_stride + c8 * 8);
            *reinterpret_cast<uint4*>(y_bf16 + static_cast<std::size_t>(row_base + r) * ldy +
                                      col_base + c8 * 8) = v;
        }
    } else {
        const int total_elems = valid_m * valid_n;
        for (int idx = tid; idx < total_elems; idx += k_threads) {
            const int r = idx / valid_n;
            const int c = idx - r * valid_n;
            y_bf16[static_cast<std::size_t>(row_base + r) * ldy + col_base + c] =
                smem_y[r * k_epi_stride + c];
        }
    }
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          bool k_sign_mag>
void launch_w8a8_cfg(int ctas, const uint8_t* x, const uint8_t* w, uint16_t* y,
                     const W8A8Gemm& args, Stream stream) {
    constexpr int k_smem_bytes = k_stages * (k_bm + k_bn) * k_bk;
    constexpr int k_threads = k_wm * k_wn * 32;
    auto fn = w8a8_gemm_bf16_kernel<k_bm, k_bn, k_bk, k_wm, k_wn, k_stages, k_min_ctas, k_sign_mag>;
    if constexpr (k_smem_bytes > 32768) {
        static cuda::DeviceCache<cudaError_t> smem_attr;
        const int smem = k_smem_bytes;
        CUDA_CHECK(smem_attr.get([fn, smem] {
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
            const cudaError_t err = cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&mode);
            return err;
        }));
    }
    fn<<<static_cast<unsigned>(ctas), k_threads, k_smem_bytes, stream>>>(
        x, args.ldx, w, args.ldw, args.x_scales, args.w_scales, y, args.ldy, args.m, args.n,
        args.k);
}

template <bool k_sign_mag>
void launch_w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream) {
    const auto* x = static_cast<const uint8_t*>(args.x_i8);
    const auto* w = static_cast<const uint8_t*>(args.w_i8);
    auto* y = static_cast<uint16_t*>(args.y_bf16);

    const int sms = facts.sms > 0 ? facts.sms : 80;
    const int ctas_128x128 = ((args.m + 127) / 128) * ((args.n + 127) / 128);
    const int ctas_128x64 = ((args.m + 127) / 128) * ((args.n + 63) / 64);

    if (args.m >= 128 && args.n >= 128 && ctas_128x128 >= sms) {
        launch_w8a8_cfg<128, 128, 64, 2, 4, 3, 2, k_sign_mag>(ctas_128x128, x, w, y, args, stream);
    } else if (args.m >= 128 && ctas_128x64 >= sms) {
        launch_w8a8_cfg<128, 64, 64, 4, 2, 4, 2, k_sign_mag>(ctas_128x64, x, w, y, args, stream);
    } else {
        const int ctas_64x64 = ((args.m + 63) / 64) * ((args.n + 63) / 64);
        launch_w8a8_cfg<64, 64, 64, 2, 2, 4, 3, k_sign_mag>(ctas_64x64, x, w, y, args, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool supports_w8a8_gemm(int m, int n, int k, int ldx, int ldw, int ldy,
                        const gpu::Facts& facts) noexcept {
    return facts.cc_major >= 8 && m > 0 && n > 0 && k >= 32 && (k % 32) == 0 && ldx >= k &&
           (ldx % 16) == 0 && ldw >= k && (ldw % 16) == 0 && ldy >= n;
}

void w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream) {
    if (args.m == 0 || args.n == 0) return;
    SEPPIA_CHECK(supports_w8a8_gemm(args.m, args.n, args.k, args.ldx, args.ldw, args.ldy, facts),
                 "dense::w8a8_gemm: invalid shape or arch");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.w_i8 != nullptr && args.x_scales != nullptr &&
                     args.w_scales != nullptr && args.y_bf16 != nullptr,
                 "dense::w8a8_gemm: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(args.w_i8) & 15u) == 0u,
                 "dense::w8a8_gemm: x_i8 and w_i8 must be 16-byte aligned");
    if (args.w_sign_mag) {
        launch_w8a8_gemm<true>(args, facts, stream);
    } else {
        launch_w8a8_gemm<false>(args, facts, stream);
    }
}

}  // namespace seppia::kernels::dense
