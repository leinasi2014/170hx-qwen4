#include "kernels/common/topk.cuh"
#include "kernels/dense/reduce.cuh"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "kernels/dense/weight_tile.cuh"
#include <array>
#include <atomic>
#include <mutex>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_mma_u_bf16 = 3;
constexpr int k_mma_u_q = 3;
constexpr int k_mma_u_q_proj = 4;
constexpr int k_proj_splitk = 3;
constexpr int k_conv_splitk = 8;
constexpr int k_head_splitk = 3;

void validate_dense(const weights::Dense& w, int expected_k, bool allow_row_map) {
    SEPPIA_CHECK(w.data != nullptr && w.rows > 0 && w.cols > 0, "dense: empty weight matrix");
    SEPPIA_CHECK(expected_k <= 0 || w.cols == expected_k, "dense: unexpected weight cols");
    SEPPIA_CHECK(allow_row_map || w.row_map == nullptr, "dense: row_map not supported for this op");
    switch (w.format) {
        case weights::DenseFormat::bf16:
            SEPPIA_CHECK(w.scales == nullptr && (w.cols % 8 == 0), "dense bf16: bad layout");
            break;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
            SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense fp8/int8: bad layout");
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0),
                         "dense int4: requires group_elems == 128 and cols % 128 == 0");
            break;
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense 32-block quant: cols % 32 != 0");
            break;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense 256-block quant: cols % 256 != 0");
            break;
    }
}

// On sm_90+ PDL, memory-clobber loads keep dependent activation reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_x_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void pdl_fence_and_launch(uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
}

template <int M>
struct ProjEpi {
    static constexpr int k_inputs = 3;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* xin;
    const int* segments;
    int nseg;
    int rows;
    float* out;

    __device__ __forceinline__ int input_of(int row) const {
        for (int s = 0; s < nseg; ++s) {
            const int b = __ldg(segments + 3 * s);
            const int e = __ldg(segments + 3 * s + 1);
            if (row >= b && row < e) return __ldg(segments + 3 * s + 2);
        }
        return -1;
    }

    __device__ __forceinline__ const __nv_bfloat16* x_of(int i) const {
        return xin + static_cast<std::size_t>(i) * M * k_h;
    }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * rows + row] = round_bf16(v);
    }
};

template <int M>
struct HeadEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    int vocab;
    float* out;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        __stcs(out + static_cast<std::size_t>(m) * vocab + row,
               tanhf(round_bf16(v) / 30.0f) * 30.0f);
    }
};

template <int M>
struct GemvEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = true;
    const __nv_bfloat16* x;
    int rows;
    float* out_f32;
    uint16_t* out_bf16;
    DenseEpilogue epi{};

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        const std::size_t off = static_cast<std::size_t>(m) * rows + row;
        if (out_bf16 != nullptr) {
            if (epi.kind == DenseEpilogueKind::add_residual) {
                out_bf16[off] = f32_to_bf16_bits(bf16_bits_to_f32(out_bf16[off]) + v);
            } else {
                out_bf16[off] = f32_to_bf16_bits(v);
            }
        } else {
            out_f32[off] = round_bf16(v);
        }
    }
};

template <int M, bool Tree>
struct ConvEpiBase {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = false;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    const float* conv_w;
    float* state;
    float* out;
    float* hist;
    const uint8_t* tree_mask;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void load_ext(int c, const float (&acc)[M],
                                             float (&ext)[M + 3]) const {
#pragma unroll
        for (int j = 0; j < 3; ++j) ext[j] = state[j * k_h + c];
#pragma unroll
        for (int m = 0; m < M; ++m) ext[3 + m] = round_bf16(acc[m]);
    }

    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
    __device__ __forceinline__ float pick_ext(int idx, const float (&ext)[M + 3]) const {
        float v = ext[0];
#pragma unroll
        for (int k = 1; k < M + 3; ++k) v = (k == idx) ? ext[k] : v;
        return v;
    }

    __device__ __forceinline__ void emit_token(int c, int m, float4 cw,
                                               const float (&ext)[M + 3]) const {
        float v0 = ext[3 + m];
        float v1, v2, v3;
        if constexpr (Tree) {
            uint32_t anc = static_cast<uint32_t>(__ldg(tree_mask + m)) & ((1u << m) - 1u);
            int i1 = 2, i2 = 1, i3 = 0;
            if (anc != 0u) {
                const int p1 = 31 - __clz(anc);
                i1 = 3 + p1;
                anc ^= (1u << p1);
                if (anc != 0u) {
                    const int p2 = 31 - __clz(anc);
                    i2 = 3 + p2;
                    anc ^= (1u << p2);
                    i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            v1 = pick_ext(i1, ext);
            v2 = pick_ext(i2, ext);
            v3 = pick_ext(i3, ext);
        } else {
            v3 = ext[m];
            v2 = ext[m + 1];
            v1 = ext[m + 2];
        }
        const float s = cw.x * v3 + cw.y * v2 + cw.z * v1 + cw.w * v0;
        out[static_cast<std::size_t>(m) * k_h + c] = (s + v0) * (1.0f / sqrtf(5.0f));
        if (hist) hist[static_cast<std::size_t>(m) * k_h + c] = v0;
    }

    __device__ __forceinline__ void store(int c, const float (&acc)[M], int gl,
                                          uint32_t mask) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (gl == m) emit_token(c, m, cw, ext);
        }
        if constexpr (!Tree) {
            __syncwarp(mask);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (gl == j) state[j * k_h + c] = ext[M + j];
            }
        } else {
            (void)mask;
        }
    }

    __device__ __forceinline__ void store_row(int c, const float (&acc)[M]) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) emit_token(c, m, cw, ext);
        if constexpr (!Tree) {
#pragma unroll
            for (int j = 0; j < 3; ++j) state[j * k_h + c] = ext[M + j];
        }
    }
};

template <int M> using ConvEpi = ConvEpiBase<M, false>;
template <int M> using ConvTreeEpi = ConvEpiBase<M, true>;

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float native_row_scale(const float* scales, std::size_t wrow) {
    if constexpr (Fmt == weights::DenseFormat::bf16) return 1.0f;
    else if constexpr (Fmt == weights::DenseFormat::fp8) return __ldg(scales + wrow);
    else return __ldg(scales + wrow) * k_int8_sm_unit;
}

template <weights::DenseFormat Fmt, bool HasB>
__device__ __forceinline__ void mma_step(float (&c)[4], const uint4& av, const uint4& bv,
                                         const uint4& x0, const uint4& x1) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        (void)x1;
        const uint32_t af0[4] = {av.x, HasB ? bv.x : 0u, av.y, HasB ? bv.y : 0u};
        const uint32_t af1[4] = {av.z, HasB ? bv.z : 0u, av.w, HasB ? bv.w : 0u};
        mma_m16n8k16_bf16(c, af0, x0.x, x0.y);
        mma_m16n8k16_bf16(c, af1, x0.z, x0.w);
    } else {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        auto lo = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_lo_to_bf16x2(w)
                                                     : e4m3_lo_to_bf16x2(w);
        };
        auto hi = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_hi_to_bf16x2(w)
                                                     : e4m3_hi_to_bf16x2(w);
        };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {lo(aw[s]), HasB ? lo(bw[s]) : 0u,
                                    hi(aw[s]), HasB ? hi(bw[s]) : 0u};
            mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
        }
    }
}

template <weights::DenseFormat Fmt, int NJ, int U, l2::Evict Evict, bool Pred, bool Use256B>
__device__ __forceinline__ void mma_k_loop(float (&c)[4], const uint8_t* wa, const uint8_t* wb,
                                           const __nv_bfloat16* xp, bool la, bool lb, bool lx,
                                           uint64_t wpol, uint32_t zero_opaque, bool& waited) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;

#pragma unroll 1
    for (int jb = 0; jb < NJ; jb += U) {
        uint4 a_vec[U], b_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            auto ld_w = [&](const void* p) {
                if constexpr (Use256B) return l2::ld_stream_256b<Evict>(p, wpol);
                else return l2::ld_stream<Evict>(p, wpol);
            };
            if constexpr (Pred) {
                a_vec[u] = la ? ld_w(wa + off) : make_uint4(0u, 0u, 0u, 0u);
                b_vec[u] = lb ? ld_w(wb + off) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_vec[u] = ld_w(wa + off);
                b_vec[u] = ld_w(wb + off);
            }
        }
        if (!waited) {
            pdl_fence_and_launch(zero_opaque);
            waited = true;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
            const uint4 x0 = lx ? load_x_u4(xp + xoff) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = (Fmt != weights::DenseFormat::bf16 && lx)
                                 ? load_x_u4(xp + xoff + 8)
                                 : make_uint4(0u, 0u, 0u, 0u);
            mma_step<Fmt, true>(c, a_vec[u], b_vec[u], x0, x1);
        }
    }
}

template <weights::DenseFormat Fmt, int Epc>
__device__ __forceinline__ void unpack_vec_weights(uint4 wv, float (&wf)[Epc]) {
    if constexpr (Fmt == weights::DenseFormat::fp8) {
        unpack_e4m3x16(wv, wf);
    } else if constexpr (Fmt == weights::DenseFormat::int8) {
        unpack_i8_sm_x16(wv, wf);
    } else {
        unpack_bf16x8(wv, wf);
    }
}

template <int Epc>
__device__ __forceinline__ float dot_vec_weights(const float (&wf)[Epc], const __nv_bfloat16* xm,
                                                 float acc) {
    if constexpr (Epc == 16) {
        float xf_lo[8], xf_hi[8];
        unpack_bf16x8(load_x_u4(xm), xf_lo);
        unpack_bf16x8(load_x_u4(xm + 8), xf_hi);
        float a0 = acc;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0 = fmaf(wf[j], xf_lo[j], a0);
            a1 = fmaf(wf[8 + j], xf_hi[j], a1);
        }
        acc = a0 + a1;
    } else {
        float xf[8];
        unpack_bf16x8(load_x_u4(xm), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
    }
    return acc;
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int k_ch, int k_batch, l2::Evict Evict>
__device__ __forceinline__ void vec_k_accum(const uint8_t* wr, const __nv_bfloat16* x, int col_base,
                                            uint64_t wpol, uint32_t zero_opaque, float (&acc)[M]) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    auto step = [&](int base) {
        uint4 wv[k_batch];
#pragma unroll
        for (int b = 0; b < k_batch; ++b) {
            wv[b] = l2::ld_stream_256b<Evict>(
                wr + static_cast<std::size_t>(base + b) * Lanes * 16, wpol);
        }
        if (base == 0) pdl_fence_and_launch(zero_opaque);
#pragma unroll
        for (int b = 0; b < k_batch; ++b) {
            const int col = col_base + (base + b) * Lanes * k_epc;
            float wf[k_epc];
            unpack_vec_weights<Fmt, k_epc>(wv[b], wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = dot_vec_weights<k_epc>(wf, x + static_cast<std::size_t>(m) * K + col,
                                                acc[m]);
            }
        }
    };
    if constexpr (k_batch == k_ch) {
        step(0);
    } else {
#pragma unroll 1
        for (int base = 0; base < k_ch; base += k_batch) step(base);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int Block, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(Block) gemv_vec_kernel(const uint8_t* __restrict__ w,
                                                         const float* __restrict__ scales, int rows,
                                                         uint32_t zero_opaque, Epi epi,
                                                         const int32_t* __restrict__ row_map) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_epc * Lanes);
    static_assert(K % (k_epc * Lanes) == 0);
    constexpr int k_batch = (M == 1) ? k_ch : ((M <= 4 && k_ch % 3 == 0) ? 3 : 1);
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * (Fmt != weights::DenseFormat::bf16 ? 1 : 2);

    const int gid = threadIdx.x / Lanes;
    const int gl = threadIdx.x % Lanes;
    const int row = static_cast<int>(blockIdx.x) * (Block / Lanes) + gid;
    if (row >= rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const __nv_bfloat16* x = epi.x_of(in);

    const std::size_t wrow = Gather ? static_cast<std::size_t>(__ldg(row_map + row))
                                    : static_cast<std::size_t>(row);
    const uint8_t* wr = w + wrow * k_row_bytes + static_cast<std::size_t>(gl) * 16;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    vec_k_accum<Fmt, K, M, Lanes, k_ch, k_batch, Evict>(wr, x, gl * k_epc, wpol, zero_opaque, acc);

    const float scale = native_row_scale<Fmt>(scales, wrow);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<Lanes>(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (gl == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, gl, lane_group_mask<Lanes>());
    }
}

template <weights::DenseFormat Fmt, int K, int M, int NJ, int U, class Epi, l2::Evict Evict>
__device__ __forceinline__ bool mma_run_rows(
    float (&c)[4], const uint8_t* w, int rows, int r0, int ia, int ib, int wra, int wrb,
    std::size_t c0, std::size_t c0_bytes, int g, bool lx, uint64_t wpol, uint32_t zero_opaque,
    const Epi& epi) {
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    bool waited = false;
    const int in0 = (Epi::k_inputs == 1) ? 0 : __shfl_sync(0xFFFFFFFFu, ia, 0);
    const bool uniform_valid =
        (Epi::k_inputs == 1) ? (r0 + 16 <= rows)
                             : ((in0 >= 0) && __all_sync(0xFFFFFFFFu, ia == in0 && ib == in0));
    if (uniform_valid) {
        const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
        const __nv_bfloat16* xp = epi.x_of(in0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
        mma_k_loop<Fmt, NJ, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                   zero_opaque, waited);
    } else {
        auto run_pred = [&](int cur) {
            const bool la = (ia == cur);
            const bool lb = (ib == cur);
            const uint8_t* wa = w + static_cast<std::size_t>(la ? wra : 0) * k_row_bytes + c0_bytes;
            const uint8_t* wb = w + static_cast<std::size_t>(lb ? wrb : 0) * k_row_bytes + c0_bytes;
            const __nv_bfloat16* xp = epi.x_of(cur) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
            mma_k_loop<Fmt, NJ, U, Evict, true, true>(c, wa, wb, xp, la, lb, lx, wpol,
                                                      zero_opaque, waited);
        };
        if constexpr (Epi::k_inputs == 1) {
            run_pred(0);
        } else {
#pragma unroll 1
            for (int i = 0; i < Epi::k_inputs; ++i) {
                if (__any_sync(0xFFFFFFFFu, ia == i || ib == i)) run_pred(i);
            }
        }
    }
    return uniform_valid;
}

template <weights::DenseFormat Fmt, int K, int M, int WarpsPerCta, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * WarpsPerCta)
gemv_mma_nosync_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                       uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_scatter);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = (static_cast<int>(blockIdx.x) * WarpsPerCta + warp) * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? __ldg(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? __ldg(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0, c0_bytes, g, lx, wpol, zero_opaque, epi);

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (ia >= 0) {
        const float sa = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra));
        if (m0 < M) epi.store1(ra, m0, c[0] * sa);
        if (m1 < M) epi.store1(ra, m1, c[1] * sa);
    }
    if (ib >= 0) {
        const float sb = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb));
        if (m0 < M) epi.store1(rb, m0, c[2] * sb);
        if (m1 < M) epi.store1(rb, m1, c[3] * sb);
    }
}

__device__ __forceinline__ float apply_topk_penalty(float x, int local_row, int32_t global_id,
                                                    int pm, const uint32_t* __restrict__ pen_state,
                                                    const int32_t* __restrict__ s_draft, float rep,
                                                    float inv_rep, float freq, float pres) {
    constexpr uint32_t k_prompt_bit = 0x80000000u;
    constexpr uint32_t k_count_mask = 0x7FFFFFFFu;
    const uint32_t st = __ldg(pen_state + local_row);
    const bool in_prompt = (st & k_prompt_bit) != 0u;
    uint32_t gen_cnt = st & k_count_mask;
    for (int j = 0; j < pm; ++j) {
        if (s_draft[j] == global_id && gen_cnt < k_count_mask) ++gen_cnt;
    }
    if (!in_prompt && gen_cnt == 0u) return x;
    if (rep != 1.0f) x = (x > 0.0f) ? (x * inv_rep) : (x * rep);
    if (gen_cnt > 0u) x -= pres + freq * static_cast<float>(gen_cnt);
    return x;
}

template <weights::DenseFormat Fmt, int K, int U, bool WithPenalty, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
gemv_topk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                 const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ row_map,
                 int valid_rows, int m, int top_k, int32_t row_offset,
                 const uint32_t* __restrict__ pen_state, const int32_t* __restrict__ pen_draft,
                 const float* __restrict__ pen_params_dev, float pen_rep, float pen_inv_rep,
                 float pen_freq, float pen_pres, uint32_t zero_opaque,
                 float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16 * k_warps;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    __shared__ float sm_vals[k_max_decode_m][k_gemv_topk_max_k];
    __shared__ int32_t sm_ids[k_max_decode_m][k_gemv_topk_max_k];
    __shared__ float sm_cvals[k_max_decode_m][k_tile_rows];
    __shared__ int32_t sm_cids[k_max_decode_m][k_tile_rows];
    __shared__ int sm_cnt[k_max_decode_m];
    __shared__ float sm_kth_val[k_max_decode_m];
    __shared__ int32_t sm_kth_id[k_max_decode_m];
    __shared__ int32_t s_draft[k_max_decode_m];
    __shared__ float s_pen[4];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m) {
        sm_cnt[tid] = 0;
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    if constexpr (WithPenalty) {
        if (tid < k_max_decode_m) {
            s_draft[tid] = (pen_draft != nullptr && tid < m - 1) ? pen_draft[tid] : -1;
        }
        if (tid == 0) {
            if (pen_params_dev != nullptr) {
                s_pen[0] = pen_params_dev[0];
                s_pen[1] = pen_params_dev[1];
                s_pen[2] = pen_params_dev[2];
                s_pen[3] = pen_params_dev[3];
            } else {
                s_pen[0] = pen_rep;
                s_pen[1] = pen_inv_rep;
                s_pen[2] = pen_freq;
                s_pen[3] = pen_pres;
            }
        }
    } else {
        (void)pen_state;
        (void)pen_draft;
        (void)pen_params_dev;
        (void)pen_rep;
        (void)pen_inv_rep;
        (void)pen_freq;
        (void)pen_pres;
        (void)s_draft;
        (void)s_pen;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const bool lx = (g < m);
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();
    bool waited = false;

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int tile_r0 = static_cast<int>(blockIdx.x) * k_tile_rows; tile_r0 < valid_rows;
         tile_r0 += stride) {
        const int r0 = tile_r0 + warp * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool valid_a = ra < valid_rows;
        const bool valid_b = rb < valid_rows;
        const int32_t ga = row_offset + ra;
        const int32_t gb = row_offset + rb;

        float v0 = -INFINITY;
        float v1 = -INFINITY;
        float v2 = -INFINITY;
        float v3 = -INFINITY;
        if (r0 < valid_rows) {
            const int wra = (row_map && valid_a) ? __ldg(row_map + ra) : ra;
            const int wrb = (row_map && valid_b) ? __ldg(row_map + rb) : rb;
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r0 + 16 <= valid_rows) {
                const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
                const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
                mma_k_loop<Fmt, k_nj, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                             zero_opaque, waited);
            } else {
                const uint8_t* wa =
                    w + static_cast<std::size_t>(valid_a ? wra : 0) * k_row_bytes + c0_bytes;
                const uint8_t* wb =
                    w + static_cast<std::size_t>(valid_b ? wrb : 0) * k_row_bytes + c0_bytes;
                mma_k_loop<Fmt, k_nj, U, Evict, true, true>(c, wa, wb, xp, valid_a, valid_b, lx,
                                                            wpol, zero_opaque, waited);
            }
            if (valid_a) {
                const float sa = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra));
                v0 = round_bf16(c[0] * sa);
                v1 = round_bf16(c[1] * sa);
                if constexpr (WithPenalty) {
                    if (m0 < m) {
                        v0 = apply_topk_penalty(v0, ra, ga, m0, pen_state, s_draft, s_pen[0],
                                                s_pen[1], s_pen[2], s_pen[3]);
                    }
                    if (m1 < m) {
                        v1 = apply_topk_penalty(v1, ra, ga, m1, pen_state, s_draft, s_pen[0],
                                                s_pen[1], s_pen[2], s_pen[3]);
                    }
                }
            }
            if (valid_b) {
                const float sb = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb));
                v2 = round_bf16(c[2] * sb);
                v3 = round_bf16(c[3] * sb);
                if constexpr (WithPenalty) {
                    if (m0 < m) {
                        v2 = apply_topk_penalty(v2, rb, gb, m0, pen_state, s_draft, s_pen[0],
                                                s_pen[1], s_pen[2], s_pen[3]);
                    }
                    if (m1 < m) {
                        v3 = apply_topk_penalty(v3, rb, gb, m1, pen_state, s_draft, s_pen[0],
                                                s_pen[1], s_pen[2], s_pen[3]);
                    }
                }
            }
        }

        const bool has_m0 = m0 < m;
        const bool has_m1 = m1 < m;
        const float kth_v0 = has_m0 ? sm_kth_val[m0] : INFINITY;
        const int32_t kth_i0 = has_m0 ? sm_kth_id[m0] : -1;
        const float kth_v1 = has_m1 ? sm_kth_val[m1] : INFINITY;
        const int32_t kth_i1 = has_m1 ? sm_kth_id[m1] : -1;

        const bool p0 = has_m0 && valid_a && common::topk_better(v0, ga, kth_v0, kth_i0);
        const bool p2 = has_m0 && valid_b && common::topk_better(v2, gb, kth_v0, kth_i0);
        const bool p1 = has_m1 && valid_a && common::topk_better(v1, ga, kth_v1, kth_i1);
        const bool p3 = has_m1 && valid_b && common::topk_better(v3, gb, kth_v1, kth_i1);

        if (__syncthreads_or(p0 || p1 || p2 || p3)) {
            if (p0) {
                const int s = atomicAdd(&sm_cnt[m0], 1);
                sm_cvals[m0][s] = v0;
                sm_cids[m0][s] = ga;
            }
            if (p2) {
                const int s = atomicAdd(&sm_cnt[m0], 1);
                sm_cvals[m0][s] = v2;
                sm_cids[m0][s] = gb;
            }
            if (p1) {
                const int s = atomicAdd(&sm_cnt[m1], 1);
                sm_cvals[m1][s] = v1;
                sm_cids[m1][s] = ga;
            }
            if (p3) {
                const int s = atomicAdd(&sm_cnt[m1], 1);
                sm_cvals[m1][s] = v3;
                sm_cids[m1][s] = gb;
            }
            __syncthreads();
            if (tid < m) {
                const int n = sm_cnt[tid];
                for (int i = 0; i < n; ++i) {
                    common::insert_topk_smem(sm_vals[tid], sm_ids[tid], top_k, sm_cvals[tid][i],
                                             sm_cids[tid][i]);
                }
                sm_kth_val[tid] = sm_vals[tid][top_k - 1];
                sm_kth_id[tid] = sm_ids[tid][top_k - 1];
                sm_cnt[tid] = 0;
            }
            __syncthreads();
        }
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

template <weights::DenseFormat Fmt, int K, int M, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 4) ? 4 : 2)
gemv_vec_splitk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                       uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (WarpsPerRow * 32 * k_epc);
    static_assert(K % (WarpsPerRow * 32 * k_epc) == 0);
    constexpr int k_batch =
        (k_ch <= 2) ? k_ch : ((M <= 2 && (k_ch % 4) == 0) ? 4 : (((k_ch % 2) == 0) ? 2 : 1));
    static_assert(k_ch % k_batch == 0);
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp - lr * WarpsPerRow;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < rows;
    const uint64_t wpol = l2::policy<Evict>();
    const __nv_bfloat16* xbase = epi.x_of(0);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const std::size_t c_base = static_cast<std::size_t>(sk * k_ch * 32 + lane) * 16u;
        const uint8_t* wr = w + static_cast<std::size_t>(row) * k_row_bytes + c_base;
        vec_k_accum<Fmt, K, M, 32, k_ch, k_batch, Evict>(
            wr, xbase, (sk * k_ch * 32 + lane) * k_epc, wpol, zero_opaque, acc);
    }

    __shared__ float sm[k_rows_per_cta][WarpsPerRow][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm[lr][sk][m] = part;
    }
    __syncthreads();

    if (tid < k_rows_per_cta) {
        const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + tid;
        if (out_row < rows) {
            const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(out_row));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpsPerRow; ++k) s += sm[tid][k][m];
                epi.store1(out_row, m, s * scale);
            }
        }
    }
}

__device__ __forceinline__ uint32_t splitk_arrive_acq_rel(uint32_t* cnt) {
    uint32_t ticket;
    // Acquire-release atomic orders prior __stcg split_partial writes before last-CTA __ldcg reads.
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(cnt)
                 : "memory");
    return ticket;
}

template <weights::DenseFormat Fmt, int K, int M, int WarpSplitK, int GridSplitK, int U, class Epi,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * WarpSplitK, (WarpSplitK <= 4) ? 4 : 2)
gemv_mma_grid_splitk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                            int rows, float* __restrict__ split_partial,
                            uint32_t* __restrict__ split_done, uint32_t zero_opaque, Epi epi) {
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter && Epi::k_allow_splitk);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_total_sk = WarpSplitK * GridSplitK;
    constexpr int k_ks = K / k_total_sk;
    static_assert(K % k_total_sk == 0);
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    // Stride 17 avoids 2-way bank conflicts during MMA store and epilogue coalesced read.
    __shared__ float cs[WarpSplitK][8][17];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int gsk = static_cast<int>(blockIdx.y);
    const int r0 = bx * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = (ra < rows) ? 0 : -1;
    const int ib = (rb < rows) ? 0 : -1;
    const std::size_t c0 =
        static_cast<std::size_t>((gsk * WarpSplitK + warp) * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, ra, rb, c0, c0_bytes, g,
                                                 lx, wpol, zero_opaque, epi);

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    for (int idx = tid; idx < 16 * M; idx += 32 * WarpSplitK) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < WarpSplitK; ++k) s += cs[k][pm][pr];
        __stcg(split_partial +
                   (static_cast<std::size_t>(bx) * GridSplitK + static_cast<std::size_t>(gsk)) *
                       16 * M +
                   static_cast<std::size_t>(pm) * 16 + pr,
               s);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last =
            (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(GridSplitK - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    for (int idx = tid; idx < 16 * M; idx += 32 * WarpSplitK) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        const int row = r0 + pr;
        if (row < rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * GridSplitK * 16 * M +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < GridSplitK; ++k) {
                total += __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * 16 * M);
            }
            epi.store1(row, pm, total * native_row_scale<Fmt>(scales, static_cast<std::size_t>(row)));
        }
    }
    __syncthreads();
    if (tid == 0) __stcg(split_done + bx, 0u);
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    // Stride 17 avoids 2-way bank conflicts during MMA store and epilogue coalesced read.
    __shared__ float cs[SplitK][8][17];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? __ldg(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? __ldg(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    const bool uniform_valid =
        mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0,
                                                     c0_bytes, g, lx, wpol, zero_opaque, epi);

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    auto total = [&](int r, int m) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
        return s;
    };
    auto wrow_epi = [&](int r) {
        return Gather ? static_cast<std::size_t>(__ldg(row_map + r)) : static_cast<std::size_t>(r);
    };
    if constexpr (Epi::k_scatter) {
        for (int k = threadIdx.x; k < 16 * M; k += 32 * SplitK) {
            const int m = k >> 4;
            const int r = k & 15;
            const int row = r0 + r;
            if (row < rows && (uniform_valid || epi.input_of(row) >= 0)) {
                epi.store1(row, m, total(r, m) * native_row_scale<Fmt>(scales, wrow_epi(row)));
            }
        }
    } else if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const int row = r0 + r;
        if (row < rows) {
            const float scale = native_row_scale<Fmt>(scales, wrow_epi(row));
            float y[M];
#pragma unroll
            for (int m = 0; m < M; ++m) y[m] = total(r, m) * scale;
            epi.store_row(row, y);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int M, int NTile, int SplitK, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(NTile * SplitK * 32)
gemv_wo_vec_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                   uint32_t zero_opaque, Epi epi) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (SplitK * 32 * k_epc);
    static_assert(K % (SplitK * 32 * k_epc) == 0);
    constexpr int k_batch = (M == 1 && k_ch <= 6) ? k_ch : ((k_ch % 3 == 0) ? 3 : 2);
    static_assert(k_ch % k_batch == 0);
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / SplitK;
    const int sk = warp % SplitK;
    const int row = static_cast<int>(blockIdx.x) * NTile + lr;
    const uint64_t wpol = l2::policy<Evict>();
    const __nv_bfloat16* xbase = epi.x_of(0);

    const std::size_t c_base = static_cast<std::size_t>(sk * k_ch * 32 + lane) * 16;
    const uint8_t* wr = w + static_cast<std::size_t>(row) * k_row_bytes + c_base;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    vec_k_accum<Fmt, K, M, 32, k_ch, k_batch, Evict>(wr, xbase, (sk * k_ch * 32 + lane) * k_epc, wpol, zero_opaque, acc);

    if constexpr (SplitK == 1) {
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
        float y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) y[m] = warp_reduce_sum(acc[m]) * scale;
        if (lane == 0) epi.store_row(row, y);
    } else {
        __shared__ float sm[NTile][SplitK][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm[lr][sk][m] = part;
        }
        __syncthreads();
        if (threadIdx.x < NTile) {
            const int r = threadIdx.x;
            const int out_row = static_cast<int>(blockIdx.x) * NTile + r;
            const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(out_row));
            float y[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < SplitK; ++k) s += sm[r][k][m];
                y[m] = s * scale;
            }
            epi.store_row(out_row, y);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int M, int NTile, int SplitK, int U, class Epi,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_wo_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                   uint32_t zero_opaque, Epi epi) {
    static_assert(NTile >= 1 && NTile <= 8);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;
    // Odd stride NTile+1 (7 for NTile=6, 9 for NTile=8) avoids SMEM bank conflicts.
    __shared__ float cs[SplitK][8][NTile + 1];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * NTile;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const bool has_a = (NTile == 8) || (g < NTile);
    const uint8_t* wa = w + static_cast<std::size_t>(r0 + (has_a ? g : 0)) * k_row_bytes + c0_bytes;
    const bool lx = (g < M);
    const __nv_bfloat16* xp = epi.x_of(0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int jb = 0; jb < k_nj; jb += U) {
        uint4 a_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            a_vec[u] = has_a ? l2::ld_stream_256b<Evict>(wa + off, wpol)
                             : make_uint4(0u, 0u, 0u, 0u);
        }
        if (jb == 0) pdl_fence_and_launch(zero_opaque);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
            const uint4 x0 = lx ? load_x_u4(xp + xoff) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = (Fmt != weights::DenseFormat::bf16 && lx)
                                 ? load_x_u4(xp + xoff + 8)
                                 : make_uint4(0u, 0u, 0u, 0u);
            mma_step<Fmt, false>(c, a_vec[u], make_uint4(0u, 0u, 0u, 0u), x0, x1);
        }
    }

    if (has_a) {
        cs[warp][2 * t][g] = c[0];
        cs[warp][2 * t + 1][g] = c[1];
    }
    __syncthreads();

    if (threadIdx.x < NTile) {
        const int r = threadIdx.x;
        const int row = r0 + r;
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
        float y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
            y[m] = s * scale;
        }
        epi.store_row(row, y);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather>
__global__ void __launch_bounds__(256) gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                        Epi epi) {
    using Tile = WeightTile<Fmt>;
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= w.rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const int phys_row = Gather ? __ldg(w.row_map + row) : row;
    const __nv_bfloat16* x_base = epi.x_of(in);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        if constexpr (M == 1) {
            const uint4 xv = load_x_u4(x_base + col);
            const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
            acc[0] += Tile::dot8(st, sub_k, xb);
        } else {
            float wf[8];
            Tile::decode8_f32(st, sub_k, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * cols + col);
                const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                acc[m] += detail::dot_f32x8_bf16x2(wf, xb);
            }
        }
    }

    const float scale = Tile::load_row_scale(w, phys_row);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, lane, 0xFFFFFFFFu);
    }
}

template <weights::DenseFormat Fmt, int MaxTiles, bool HasB>
__device__ __forceinline__ void mma_step_batched(float (&c)[MaxTiles][4], int m_total, int g,
                                                 const uint4& av, const uint4& bv,
                                                 const __nv_bfloat16* xp_base, std::size_t k_stride,
                                                 std::size_t xoff) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        const uint32_t af0[4] = {av.x, HasB ? bv.x : 0u, av.y, HasB ? bv.y : 0u};
        const uint32_t af1[4] = {av.z, HasB ? bv.z : 0u, av.w, HasB ? bv.w : 0u};
#pragma unroll
        for (int mt = 0; mt < MaxTiles; ++mt) {
            const int m_base = mt * 8;
            if (m_base < m_total) {
                const int xm = m_base + g;
                const uint4 x0 =
                    (xm < m_total)
                        ? load_x_u4(xp_base + static_cast<std::size_t>(xm) * k_stride + xoff)
                        : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(c[mt], af0, x0.x, x0.y);
                mma_m16n8k16_bf16(c[mt], af1, x0.z, x0.w);
            }
        }
    } else {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        auto lo = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_lo_to_bf16x2(w)
                                                     : e4m3_lo_to_bf16x2(w);
        };
        auto hi = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_hi_to_bf16x2(w)
                                                     : e4m3_hi_to_bf16x2(w);
        };
#pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int s0 = 2 * sp;
            const int s1 = s0 + 1;
            const uint32_t af0[4] = {lo(aw[s0]), HasB ? lo(bw[s0]) : 0u, hi(aw[s0]),
                                     HasB ? hi(bw[s0]) : 0u};
            const uint32_t af1[4] = {lo(aw[s1]), HasB ? lo(bw[s1]) : 0u, hi(aw[s1]),
                                     HasB ? hi(bw[s1]) : 0u};
#pragma unroll
            for (int mt = 0; mt < MaxTiles; ++mt) {
                const int m_base = mt * 8;
                if (m_base < m_total) {
                    const int xm = m_base + g;
                    const uint4 xv =
                        (xm < m_total)
                            ? load_x_u4(xp_base + static_cast<std::size_t>(xm) * k_stride + xoff +
                                        static_cast<std::size_t>(sp) * 8u)
                            : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k16_bf16(c[mt], af0, xv.x, xv.y);
                    mma_m16n8k16_bf16(c[mt], af1, xv.z, xv.w);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, int K, int NJ, int U, int MaxTiles, l2::Evict Evict, bool Pred>
__device__ __forceinline__ void mma_k_loop_batched(float (&c)[MaxTiles][4], int m_total, int g,
                                                   const uint8_t* wa, const uint8_t* wb,
                                                   const __nv_bfloat16* xp_base, bool la, bool lb,
                                                   uint64_t wpol, uint32_t zero_opaque,
                                                   bool& waited) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;

#pragma unroll 1
    for (int jb = 0; jb < NJ; jb += U) {
        uint4 a_vec[U], b_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            if constexpr (Pred) {
                a_vec[u] = la ? l2::ld_stream_256b<Evict>(wa + off, wpol)
                              : make_uint4(0u, 0u, 0u, 0u);
                b_vec[u] = lb ? l2::ld_stream_256b<Evict>(wb + off, wpol)
                              : make_uint4(0u, 0u, 0u, 0u);
            } else {
                (void)la;
                (void)lb;
                a_vec[u] = l2::ld_stream_256b<Evict>(wa + off, wpol);
                b_vec[u] = l2::ld_stream_256b<Evict>(wb + off, wpol);
            }
        }
        if (!waited) {
            pdl_fence_and_launch(zero_opaque);
            waited = true;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
            mma_step_batched<Fmt, MaxTiles, true>(c, m_total, g, a_vec[u], b_vec[u], xp_base,
                                                  static_cast<std::size_t>(K), xoff);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int MaxTiles, int NJ, int U, class Epi, l2::Evict Evict>
__device__ __forceinline__ void mma_run_rows_batched(float (&c)[MaxTiles][4], int m_total,
                                                     const uint8_t* w, int rows, int r0, int ia,
                                                     int ib, int wra, int wrb, std::size_t c0,
                                                     std::size_t c0_bytes, int g, uint64_t wpol,
                                                     uint32_t zero_opaque, const Epi& epi) {
    static_assert(Epi::k_inputs == 1);
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    bool waited = false;
    const __nv_bfloat16* xp_base = epi.x_of(0) + c0;
    if (r0 + 16 <= rows) {
        const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
        mma_k_loop_batched<Fmt, K, NJ, U, MaxTiles, Evict, false>(
            c, m_total, g, wa, wb, xp_base, true, true, wpol, zero_opaque, waited);
    } else {
        const bool la = (ia == 0);
        const bool lb = (ib == 0);
        const uint8_t* wa = w + static_cast<std::size_t>(la ? wra : 0) * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + static_cast<std::size_t>(lb ? wrb : 0) * k_row_bytes + c0_bytes;
        mma_k_loop_batched<Fmt, K, NJ, U, MaxTiles, Evict, true>(
            c, m_total, g, wa, wb, xp_base, la, lb, wpol, zero_opaque, waited);
    }
}

template <weights::DenseFormat Fmt, int K, int MaxTiles, int SplitK, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 2 : 1)
gemv_mma_batched_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                        int m_total, uint32_t zero_opaque, Epi epi,
                        const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float cs[SplitK][8][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? 0 : -1;
    const int ib = rb < rows ? 0 : -1;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const int wra = (Gather && ia >= 0) ? __ldg(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? __ldg(row_map + rb) : rb;

    float c[MaxTiles][4];
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        c[mt][0] = 0.0f;
        c[mt][1] = 0.0f;
        c[mt][2] = 0.0f;
        c[mt][3] = 0.0f;
    }

    const uint64_t wpol = l2::policy<Evict>();
    mma_run_rows_batched<Fmt, K, MaxTiles, k_nj, U, Epi, Evict>(
        c, m_total, w, rows, r0, ia, ib, wra, wrb, c0, c0_bytes, g, wpol, zero_opaque, epi);

#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        const int m_base = mt * 8;
        if (m_base < m_total) {
            cs[warp][2 * t][g] = c[mt][0];
            cs[warp][2 * t + 1][g] = c[mt][1];
            cs[warp][2 * t][g + 8] = c[mt][2];
            cs[warp][2 * t + 1][g + 8] = c[mt][3];
            __syncthreads();
            const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
            for (int k = tid; k < 16 * tm; k += 32 * SplitK) {
                const int m = k >> 4;
                const int r = k & 15;
                const int row = r0 + r;
                if (row < rows) {
                    float s = 0.0f;
#pragma unroll
                    for (int sk = 0; sk < SplitK; ++sk) s += cs[sk][m][r];
                    const std::size_t wrow = Gather ? static_cast<std::size_t>(__ldg(row_map + row))
                                                    : static_cast<std::size_t>(row);
                    epi.store1(row, m_base + m, s * native_row_scale<Fmt>(scales, wrow));
                }
            }
            if (m_base + 8 < m_total) __syncthreads();
        }
    }
}

template <weights::DenseFormat Fmt, int K, int MaxTiles, int WarpSplitK, int GridSplitK, int U,
          class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(32 * WarpSplitK, (WarpSplitK <= 4) ? 2 : 1)
gemv_mma_grid_splitk_batched_kernel(const uint8_t* __restrict__ w,
                                    const float* __restrict__ scales, int rows, int m_total,
                                    float* __restrict__ split_partial,
                                    uint32_t* __restrict__ split_done, uint32_t zero_opaque,
                                    Epi epi) {
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter && Epi::k_allow_splitk);
    constexpr int k_max_m = MaxTiles * 8;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_total_sk = WarpSplitK * GridSplitK;
    constexpr int k_ks = K / k_total_sk;
    static_assert(K % k_total_sk == 0);
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float cs[WarpSplitK][8][17];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int gsk = static_cast<int>(blockIdx.y);
    const int r0 = bx * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = (ra < rows) ? 0 : -1;
    const int ib = (rb < rows) ? 0 : -1;
    const std::size_t c0 = static_cast<std::size_t>((gsk * WarpSplitK + warp) * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    float c[MaxTiles][4];
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        c[mt][0] = 0.0f;
        c[mt][1] = 0.0f;
        c[mt][2] = 0.0f;
        c[mt][3] = 0.0f;
    }

    const uint64_t wpol = l2::policy<Evict>();
    mma_run_rows_batched<Fmt, K, MaxTiles, k_nj, U, Epi, Evict>(
        c, m_total, w, rows, r0, ia, ib, ra, rb, c0, c0_bytes, g, wpol, zero_opaque, epi);

    const std::size_t slot_base =
        (static_cast<std::size_t>(bx) * GridSplitK + static_cast<std::size_t>(gsk)) *
        (16 * k_max_m);
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        const int m_base = mt * 8;
        if (m_base < m_total) {
            cs[warp][2 * t][g] = c[mt][0];
            cs[warp][2 * t + 1][g] = c[mt][1];
            cs[warp][2 * t][g + 8] = c[mt][2];
            cs[warp][2 * t + 1][g + 8] = c[mt][3];
            __syncthreads();
            const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
            for (int idx = tid; idx < 16 * tm; idx += 32 * WarpSplitK) {
                const int pm = idx >> 4;
                const int pr = idx & 15;
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpSplitK; ++k) s += cs[k][pm][pr];
                __stcg(split_partial + slot_base + static_cast<std::size_t>(m_base + pm) * 16 + pr,
                       s);
            }
            if (m_base + 8 < m_total) __syncthreads();
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last =
            (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(GridSplitK - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    for (int idx = tid; idx < 16 * m_total; idx += 32 * WarpSplitK) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        const int row = r0 + pr;
        if (row < rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * GridSplitK * 16 * k_max_m +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < GridSplitK; ++k) {
                total +=
                    __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * 16 * k_max_m);
            }
            epi.store1(row, pm,
                       total * native_row_scale<Fmt>(scales, static_cast<std::size_t>(row)));
        }
    }
    __syncthreads();
    if (tid == 0) __stcg(split_done + bx, 0u);
}

template <weights::DenseFormat Fmt, class Epi, bool Gather>
__global__ void __launch_bounds__(256, 2)
gemv_tile_batched_kernel(weights::Dense w, int m_total, uint32_t zero_opaque, Epi epi) {
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    using Tile = WeightTile<Fmt>;
    __shared__ float sm_acc[8][k_max_batched_decode_m];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= w.rows) return;
    const int phys_row = Gather ? __ldg(w.row_map + row) : row;
    const __nv_bfloat16* x_base = epi.x_of(0);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    for (int m = lane; m < m_total; m += 32) sm_acc[warp][m] = 0.0f;
    __syncwarp();

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        float wf[8];
        Tile::decode8_f32(st, sub_k, wf);
#pragma unroll 1
        for (int m_base = 0; m_base < m_total; m_base += 8) {
            const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
            float p[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tm) {
                    const uint4 xv =
                        load_x_u4(x_base + static_cast<std::size_t>(m_base + k) * cols + col);
                    const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                    p[k] = detail::dot_f32x8_bf16x2(wf, xb);
                } else {
                    p[k] = 0.0f;
                }
            }
            const float part = reduce_scatter<32, 8>(p);
            if (lane < tm) sm_acc[warp][m_base + lane] += part;
        }
    }

    __syncwarp();
    const float scale = Tile::load_row_scale(w, phys_row);
    for (int m = lane; m < m_total; m += 32) {
        epi.store1(row, m, sm_acc[warp][m] * scale);
    }
}

bool prefer_int8_m1_tc(const gpu::Facts& facts, const gpu::Paths& paths, bool allow_tc_hint) {
    if (paths.dense_m1 == gpu::DenseM1Path::tensor_core) return true;
    if (!allow_tc_hint || facts.cc() < 90 || facts.sms <= 0 || facts.sm_clock_khz <= 0 ||
        facts.mem_bw_gbps == 0) {
        return false;
    }
    const double issue_per_s = 4.0 * static_cast<double>(facts.sms) * facts.sm_clock_khz * 1e3;
    const double bytes_per_s = static_cast<double>(facts.mem_bw_gbps) * 1e9;
    return issue_per_s < bytes_per_s;
}

bool is_wave_balanced(int rows, int n_tile, const gpu::Facts& facts) {
    if (rows <= 0 || facts.sms <= 0 || (rows % n_tile) != 0) return false;
    const int ctas_tile = rows / n_tile;
    const int ctas_16 = (rows + 15) / 16;
    return (ctas_tile % facts.sms) == 0 && (ctas_16 % facts.sms) != 0;
}

constexpr int k_q8_max_inputs = 3;
constexpr int k_q8_max_m = k_max_batched_decode_m;
constexpr int k_q8_max_blocks = 512;
constexpr int k_q8_splitk = 8;
constexpr int k_q8_splitk_max_tiles = 32;
constexpr int k_q8_splitk2_max_tiles = 128;
constexpr std::size_t k_q8_stream_slots = 16;
constexpr std::size_t k_q8_pinned_stream_slots = 8;
constexpr std::uintptr_t k_q8_empty_stream_key = ~static_cast<std::uintptr_t>(0);

constexpr std::size_t align_q8_256(std::size_t n) noexcept {
    return (n + 255u) & ~static_cast<std::size_t>(255u);
}

struct Q8ScratchDev {
    int32_t* qs = nullptr;
    float2* ds = nullptr;
    float* split_partial = nullptr;
    uint32_t* split_done = nullptr;
};

struct Q8StreamScratchSlot {
    cuda::DeviceBuffer buf{};
    std::atomic<std::uintptr_t> key{k_q8_empty_stream_key};
    std::atomic<std::byte*> ptr{nullptr};
};

bool dp4a_eligible(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return false;
    if (!supports_dp4a_format(w.format) || ((w.cols & 255) != 0)) return false;
    if ((w.cols >> 5) > k_q8_max_blocks) return false;
    if (w.format == weights::DenseFormat::q8_0) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
        if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
        return true;
    }
    return (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u;
}

Q8ScratchDev q8_scratch_for_stream(Stream stream) {
    constexpr std::size_t k_qs_bytes = align_q8_256(
        static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m * k_q8_max_blocks * 8 *
        sizeof(int32_t));
    constexpr std::size_t k_ds_bytes = align_q8_256(
        static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m * k_q8_max_blocks * sizeof(float2));
    constexpr std::size_t k_max_tile_splits =
        (static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_q8_splitk) >
                (static_cast<std::size_t>(k_q8_splitk2_max_tiles) * 2)
            ? (static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_q8_splitk)
            : (static_cast<std::size_t>(k_q8_splitk2_max_tiles) * 2);
    constexpr std::size_t k_partial_bytes =
        align_q8_256(k_max_tile_splits * 16 * k_q8_max_m * sizeof(float));
    constexpr std::size_t k_done_bytes =
        align_q8_256(static_cast<std::size_t>(k_q8_splitk2_max_tiles) * sizeof(uint32_t));
    constexpr int k_q8_max_devices = 16;
    static std::mutex mu;
    static Q8StreamScratchSlot table[k_q8_max_devices][k_q8_stream_slots];
    static std::size_t recycle_rr[k_q8_max_devices]{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < k_q8_max_devices, "dense: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    const auto stream_key =
        reinterpret_cast<std::uintptr_t>(static_cast<cudaStream_t>(stream));
    auto make_view = [](std::byte* base) noexcept {
        return Q8ScratchDev{
            reinterpret_cast<int32_t*>(base),
            reinterpret_cast<float2*>(base + k_qs_bytes),
            reinterpret_cast<float*>(base + k_qs_bytes + k_ds_bytes),
            reinterpret_cast<uint32_t*>(base + k_qs_bytes + k_ds_bytes + k_partial_bytes)};
    };

    auto& slots = table[d];
    for (std::size_t s = 0; s < k_q8_stream_slots; ++s) {
        if (slots[s].key.load(std::memory_order_acquire) == stream_key) {
            std::byte* base = slots[s].ptr.load(std::memory_order_acquire);
            if (base != nullptr) return make_view(base);
        }
    }

    std::lock_guard<std::mutex> lock(mu);
    for (std::size_t s = 0; s < k_q8_stream_slots; ++s) {
        if (slots[s].key.load(std::memory_order_relaxed) == stream_key) {
            std::byte* base = slots[s].ptr.load(std::memory_order_relaxed);
            if (base != nullptr) return make_view(base);
        }
    }

    std::size_t target = k_q8_stream_slots;
    for (std::size_t s = 0; s < k_q8_stream_slots; ++s) {
        if (slots[s].key.load(std::memory_order_relaxed) == k_q8_empty_stream_key) {
            target = s;
            break;
        }
    }
    if (target == k_q8_stream_slots) {
        constexpr std::size_t k_recycle_span = k_q8_stream_slots - k_q8_pinned_stream_slots;
        target = k_q8_pinned_stream_slots + (recycle_rr[d]++ % k_recycle_span);
        slots[target].key.store(k_q8_empty_stream_key, std::memory_order_release);
        std::byte* base = slots[target].ptr.load(std::memory_order_relaxed);
        slots[target].key.store(stream_key, std::memory_order_release);
        return make_view(base);
    }

    std::byte* base = slots[target].ptr.load(std::memory_order_relaxed);
    if (base == nullptr) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        struct RestoreCaptureMode {
            cudaStreamCaptureMode mode;
            bool active;
            ~RestoreCaptureMode() noexcept {
                if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
            }
        } restore{prev_mode, swapped};
        slots[target].buf =
            cuda::DeviceBuffer(k_qs_bytes + k_ds_bytes + k_partial_bytes + k_done_bytes);
        base = static_cast<std::byte*>(slots[target].buf.data());
        cuda::OwnedStream init_stream = cuda::OwnedStream::create();
        CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                   k_done_bytes, init_stream.get()));
        cuda::Event init_done = cuda::Event::create();
        init_done.record(init_stream.get());
        init_done.sync();
        slots[target].ptr.store(base, std::memory_order_release);
    }
    slots[target].key.store(stream_key, std::memory_order_release);
    return make_view(base);
}

template <int M, bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_kernel(int cols, int nblocks, int32_t* __restrict__ q8_qs,
                       float2* __restrict__ q8_ds, Epi epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int in = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* x_base = epi.x_of(in);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    const std::size_t out_idx = static_cast<std::size_t>(in) * total + idx;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + out_idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[out_idx] = make_float2(d, s);
}

template <int M, bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_kernel(const __nv_bfloat16* __restrict__ x, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_batched_kernel(const __nv_bfloat16* __restrict__ x, int m_total, int m_padded,
                                    int cols, int nblocks, int32_t* __restrict__ q8_qs,
                                    float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_padded * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    if (m >= m_total) {
        if (lane < 8) q8_qs[static_cast<std::size_t>(idx) * 8 + lane] = 0;
        if (lane == 0) q8_ds[idx] = make_float2(0.0f, 0.0f);
        return;
    }
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__device__ __forceinline__ void dp4a_row_accum(const weights::Dense& w, int phys_row, int sk,
                                               int nchunks, const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               uint64_t wpol, int lane, float (&acc)[M]) {
    if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const bool use_512 = (w.scales != nullptr) && ((nchunks & 1) == 0) &&
                             ((nchunks >> 1) >= WarpsPerRow) &&
                             ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
        if (use_512) {
            const int nchunks512 = nchunks >> 1;
            for (int cb = sk; cb < nchunks512; cb += WarpsPerRow) {
                dot512_q8_0_split<M, Evict>(w, phys_row, cb, nchunks512, q8_qs, q8_ds, nblocks,
                                            wpol, lane, acc);
            }
            return;
        }
    }
    for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
        dot256_dp4a<Fmt, M, Evict>(w, phys_row, cb, nchunks, q8_qs, q8_ds, nblocks, wpol, lane,
                                   acc);
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 3 ? 4 : 3))
gemv_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs_base,
                 const float2* __restrict__ q8_ds_base, uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(WarpsPerRow == 1 || (Epi::k_inputs == 1 && Epi::k_scatter));
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp % WarpsPerRow;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    bool valid = row < w.rows;
    const int in = valid ? epi.input_of(row) : -1;
    if (in < 0) valid = false;
    const int phys_row = (valid && w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int cols = w.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const std::size_t in_off = static_cast<std::size_t>(in) * M * nblocks;
        const int32_t* q8_qs = q8_qs_base + in_off * 8;
        const float2* q8_ds = q8_ds_base + in_off;
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, phys_row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    if constexpr (WarpsPerRow == 1) {
        if (!valid) return;
        float v[M];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]);
        if constexpr (Epi::k_scatter) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
            }
        } else {
            epi.store(row, v, lane, 0xFFFFFFFFu);
        }
    } else {
        __shared__ float sm_red[k_rows_per_cta][WarpsPerRow][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[lr][sk][m] = part;
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
            const int r = static_cast<int>(threadIdx.x);
            const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
            if (out_row < w.rows) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < WarpsPerRow; ++k) s += sm_red[r][k][m];
                    epi.store1(out_row, m, s);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 2 ? 4 : (M <= 4 ? 3 : 2)))
gemv_swiglu_dp4a_kernel(weights::Dense w_gate, weights::Dense w_up,
                        const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                        uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
    constexpr int k_rows_per_cta = 4 / WarpsPerRow;
    constexpr int k_wpr2 = 2 * WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / k_wpr2;
    const int sub = warp - lr * k_wpr2;
    const int is_up = (sub >= WarpsPerRow) ? 1 : 0;
    const int sk = is_up ? (sub - WarpsPerRow) : sub;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < w_gate.rows;
    const int cols = w_gate.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        weights::Dense w = w_gate;
        if (is_up) {
            w.data = w_up.data;
            w.scales = w_up.scales;
        }
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    __shared__ float sm_red[k_rows_per_cta][2][WarpsPerRow][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[lr][is_up][sk][m] = part;
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
        const int r = static_cast<int>(threadIdx.x);
        const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
        if (out_row < w_gate.rows) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float g = 0.0f;
                float u = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpsPerRow; ++k) {
                    g += sm_red[r][0][k][m];
                    u += sm_red[r][1][k][m];
                }
                const float y = (g / (1.0f + expf(-g))) * u;
                out_bf16[static_cast<std::size_t>(m) * w_gate.rows + out_row] =
                    f32_to_bf16_bits(y);
            }
        }
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q5q6_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(Fmt == weights::DenseFormat::q5_k || Fmt == weights::DenseFormat::q6_k);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;

    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            union {
                float2 q5[k_tile_rows][9];
                float q6[k_tile_rows][17];
            } ds;
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::q5_k) {
            uint32_t hdr_r[4];
            uint32_t vl_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                const auto* ptr_u32 =
                    reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
                hdr_r[k] = (lane < 12) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
                vl_r[k] = detail::ld_u32_stream<Evict>(ptr_u32 + 12 + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q5k_to_smem(hdr_r[k], vl_r[k], lane, sm.q.w[r_local], sm.q.ds.q5[r_local]);
            }
        } else {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                load_q6k_raw_warp<Evict>(w_bytes, gb, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane, sm.q.w[r_local],
                                   sm.q.ds.q6[r_local]);
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            if constexpr (Fmt == weights::DenseFormat::q5_k) {
                const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                          sm.q.w[rg][sb * 8 + 4 + t],
                                          sm.q.w[rg + 8][sb * 8 + 4 + t]};
                const uint32_t b0 =
                    (rg < M)
                        ? static_cast<uint32_t>(__ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                        : 0u;
                const uint32_t b1 =
                    (rg < M) ? static_cast<uint32_t>(
                                   __ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                             : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op, b0, b1);
                const float2 dm_a = sm.q.ds.q5[rg][sb];
                const float2 dm_b = sm.q.ds.q5[rg + 8][sb];
                const float2 xd0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                const float2 xd1 = (2 * t + 1 < M)
                                       ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                       : make_float2(0.0f, 0.0f);
                acc[0] = fmaf(dm_a.x * xd0.x, static_cast<float>(d_int[0]),
                              fmaf(-dm_a.y, xd0.y, acc[0]));
                acc[1] = fmaf(dm_a.x * xd1.x, static_cast<float>(d_int[1]),
                              fmaf(-dm_a.y, xd1.y, acc[1]));
                acc[2] = fmaf(dm_b.x * xd0.x, static_cast<float>(d_int[2]),
                              fmaf(-dm_b.y, xd0.y, acc[2]));
                acc[3] = fmaf(dm_b.x * xd1.x, static_cast<float>(d_int[3]),
                              fmaf(-dm_b.y, xd1.y, acc[3]));
            } else {
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + p * 4 + t],
                                              sm.q.w[rg + 8][sb * 8 + p * 4 + t], 0u, 0u};
                    const uint32_t bx =
                        (rg < M) ? static_cast<uint32_t>(__ldg(
                                       q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                                 : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds.q6[rg][2 * sb + p];
                    const float ds_b = sm.q.ds.q6[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

// w stride 132 (4 mod 32) and d stride 24 (12 banks mod 32) keep 16B cp.async alignment and 0 SMEM bank conflicts.
struct alignas(16) MmaQ8TileStage {
    uint32_t w[16][132];
    uint16_t d[16][24];
};

static_assert(sizeof(MmaQ8TileStage) == 9216);
static_assert(alignof(MmaQ8TileStage) == 16);
static_assert((offsetof(MmaQ8TileStage, d) & 15u) == 0u);

template <int M>
union MmaQ8TileSmem {
    MmaQ8TileStage q[2];
    float red[4][M][17];
};

static_assert(sizeof(MmaQ8TileSmem<8>) == 18432);

template <int M>
union MmaQ8K2CtaSmem {
    MmaQ8TileStage q[2][2];
    float red[2][4][M][17];
};

static_assert(sizeof(MmaQ8K2CtaSmem<8>) == 36864);

template <int M>
union SwigluQ8TileSmem {
    MmaQ8TileStage q[2];
    float red[4][M][17];
    float red2[2][4][M][17];
};

template <int KCols>
struct alignas(16) MmaQ8SmallKStage {
    static_assert(KCols == 128 || KCols == 256 || KCols == 512);
    static constexpr int k_nblocks = KCols / 32;
    static constexpr int k_w_stride = k_nblocks * 8 + 4;
    static constexpr int k_d_stride = 24;
    uint32_t w[16][k_w_stride];
    uint16_t d[16][k_d_stride];
};

static_assert((offsetof(MmaQ8SmallKStage<128>, d) & 15u) == 0u);
static_assert((offsetof(MmaQ8SmallKStage<256>, d) & 15u) == 0u);
static_assert((offsetof(MmaQ8SmallKStage<512>, d) & 15u) == 0u);

template <int KCols, int M>
union MmaQ8SmallKInlineSmem {
    struct {
        MmaQ8SmallKStage<KCols> q;
        // Stride (k_nblocks*8 + 4) is 4 mod 32 and 16B aligned, avoiding 8-way SMEM bank conflicts across rg=0..M-1.
        alignas(16) int32_t x_qs[M][MmaQ8SmallKStage<KCols>::k_w_stride];
        float x_d[M][MmaQ8SmallKStage<KCols>::k_nblocks + 1];
    } s;
    float red[4][M][17];
};

static_assert(sizeof(MmaQ8SmallKInlineSmem<512, 8>) == 13984);

template <int KCols, l2::Evict Evict>
__device__ __forceinline__ void mma_q8_cp_small_k(MmaQ8SmallKStage<KCols>& st, const weights::Dense& w,
                                                  int r0, int warp, int lane, uint64_t wpol) {
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    if constexpr (KCols == 512) {
        const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r_local = warp * 4 + k;
            const int row = r0 + r_local;
            const std::size_t pr = static_cast<std::size_t>((row < w.rows) ? row : 0);
            l2::cp_async16<Evict>(st.w[r_local] + lane * 4,
                                  qs_u4 + pr * 32u + static_cast<std::size_t>(lane), wpol);
            if (lane < 2) {
                l2::cp_async16<Evict>(&st.d[r_local][lane * 8],
                                      ds_u4 + pr * 2u + static_cast<std::size_t>(lane), wpol);
            }
        }
    } else if constexpr (KCols == 256) {
        const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);
        const int half = lane >> 4;
        const int rl = lane & 15;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int r_local = warp * 4 + k * 2 + half;
            const int row = r0 + r_local;
            const std::size_t pr = static_cast<std::size_t>((row < w.rows) ? row : 0);
            l2::cp_async16<Evict>(st.w[r_local] + rl * 4,
                                  qs_u4 + pr * 16u + static_cast<std::size_t>(rl), wpol);
        }
        if (lane < 4) {
            const int r_local = warp * 4 + lane;
            const int row = r0 + r_local;
            const std::size_t pr = static_cast<std::size_t>((row < w.rows) ? row : 0);
            l2::cp_async16<Evict>(&st.d[r_local][0], ds_u4 + pr, wpol);
        }
    } else {
        const int qrow = lane >> 3;
        const int rl = lane & 7;
        const int r_local = warp * 4 + qrow;
        const int row = r0 + r_local;
        const std::size_t pr = static_cast<std::size_t>((row < w.rows) ? row : 0);
        l2::cp_async16<Evict>(st.w[r_local] + rl * 4,
                              qs_u4 + pr * 8u + static_cast<std::size_t>(rl), wpol);
        if (lane < 4) {
            const int rd = warp * 4 + lane;
            const int row_d = r0 + rd;
            const std::size_t pr_d = static_cast<std::size_t>((row_d < w.rows) ? row_d : 0);
            const auto* ds_u2 = reinterpret_cast<const uint2*>(w.scales);
            *reinterpret_cast<uint2*>(&st.d[rd][0]) = __ldg(ds_u2 + pr_d);
        }
    }
}

__device__ __forceinline__ void quantize_bf16x8_lane4(uint4 xv, int32_t* dst_qs, float* dst_d,
                                                      int q_lane, bool write) {
    float xf[8];
    unpack_bf16x8(xv, xf);
    float amax = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xf[4]), fabsf(xf[5])), fmaxf(fabsf(xf[6]), fabsf(xf[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t q0 = max(-127, min(127, __float2int_rn(xf[j] * inv_d)));
        const int32_t q1 = max(-127, min(127, __float2int_rn(xf[j + 4] * inv_d)));
        w0 |= (static_cast<uint32_t>(q0) & 0xFFu) << (8 * j);
        w1 |= (static_cast<uint32_t>(q1) & 0xFFu) << (8 * j);
    }
    if (write) {
        *reinterpret_cast<int2*>(dst_qs + q_lane * 2) =
            make_int2(static_cast<int32_t>(w0), static_cast<int32_t>(w1));
        if (q_lane == 0) *dst_d = d;
    }
}

template <int KCols, int MStride>
__device__ __forceinline__ void quantize_x_small_k_smem(
    const __nv_bfloat16* __restrict__ x_base, int tm,
    int32_t (&sx_qs)[MStride][MmaQ8SmallKStage<KCols>::k_w_stride],
    float (&sx_d)[MStride][MmaQ8SmallKStage<KCols>::k_nblocks + 1], int warp, int lane) {
    if constexpr (KCols == 512) {
        const int q_id = lane >> 2;
        const int q_lane = lane & 3;
        // Unroll 1 keeps xf[8] scoped to a single half-row iteration so peak regs stay under 64.
#pragma unroll 1
        for (int wb = warp; wb < tm * 2; wb += 4) {
            const int m = wb >> 1;
            const int half = wb & 1;
            const int b = (half << 3) + q_id;
            const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * 512u +
                                       static_cast<std::size_t>(half) * 256u +
                                       static_cast<std::size_t>(lane) * 8u);
            quantize_bf16x8_lane4(xv, sx_qs[m] + b * 8, &sx_d[m][b], q_lane, true);
        }
    } else if constexpr (KCols == 256) {
        const int q_id = lane >> 2;
        const int q_lane = lane & 3;
#pragma unroll 1
        for (int m = warp; m < tm; m += 4) {
            const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * 256u +
                                       static_cast<std::size_t>(lane) * 8u);
            quantize_bf16x8_lane4(xv, sx_qs[m] + q_id * 8, &sx_d[m][q_id], q_lane, true);
        }
    } else {
        const int q_tok = lane >> 4;
        const int q_id = (lane >> 2) & 3;
        const int q_lane = lane & 3;
        const int lane16 = lane & 15;
#pragma unroll 1
        for (int m_pair = warp * 2; m_pair < tm; m_pair += 8) {
            const int m = m_pair + q_tok;
            const bool active = m < tm;
            const uint4 xv = active ? load_x_u4(x_base + static_cast<std::size_t>(m) * 128u +
                                                static_cast<std::size_t>(lane16) * 8u)
                                    : make_uint4(0u, 0u, 0u, 0u);
            const int m_safe = active ? m : 0;
            quantize_bf16x8_lane4(xv, sx_qs[m_safe] + q_id * 8, &sx_d[m_safe][q_id], q_lane,
                                  active);
        }
    }
}

template <int KCols, int MStride>
__device__ __forceinline__ void mma_q8_accum_stage_small_k(
    const MmaQ8SmallKStage<KCols>& st, int tm,
    const int32_t (&sx_qs)[MStride][MmaQ8SmallKStage<KCols>::k_w_stride],
    const float (&sx_d)[MStride][MmaQ8SmallKStage<KCols>::k_nblocks + 1], int warp, int rg, int t,
    float (&acc)[4]) {
    constexpr int k_ws = MmaQ8SmallKStage<KCols>::k_nblocks / 4;
#pragma unroll
    for (int ws = 0; ws < k_ws; ++ws) {
        const int sb = warp * k_ws + ws;
        const uint32_t a_op[4] = {st.w[rg][sb * 8 + t], st.w[rg + 8][sb * 8 + t],
                                  st.w[rg][sb * 8 + 4 + t], st.w[rg + 8][sb * 8 + 4 + t]};
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (rg < tm) {
            b0 = static_cast<uint32_t>(sx_qs[rg][sb * 8 + t]);
            b1 = static_cast<uint32_t>(sx_qs[rg][sb * 8 + 4 + t]);
        }
        const float xd0 = (2 * t < tm) ? sx_d[2 * t][sb] : 0.0f;
        const float xd1 = (2 * t + 1 < tm) ? sx_d[2 * t + 1][sb] : 0.0f;
        int32_t d_int[4] = {0, 0, 0, 0};
        mma_m16n8k32_s8(d_int, a_op, b0, b1);
        const float d_a = quant_f16_to_f32(st.d[rg][sb]);
        const float d_b = quant_f16_to_f32(st.d[rg + 8][sb]);
        acc[0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[0]);
        acc[1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[1]);
        acc[2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[2]);
        acc[3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[3]);
    }
}

template <l2::Evict Evict>
__device__ __forceinline__ void mma_q8_cp_stage(MmaQ8TileStage& st, const uint4* __restrict__ qs_u4,
                                                const uint4* __restrict__ ds_u4,
                                                const int (&phys_rows)[4], int c, int nchunks512,
                                                int warp, int lane, uint64_t wpol) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r_local = warp * 4 + k;
        const std::size_t gb =
            static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks512) +
            static_cast<std::size_t>(c);
        l2::cp_async16<Evict>(st.w[r_local] + lane * 4,
                              qs_u4 + gb * 32u + static_cast<std::size_t>(lane), wpol);
        if (lane < 2) {
            l2::cp_async16<Evict>(&st.d[r_local][lane * 8],
                                  ds_u4 + gb * 2u + static_cast<std::size_t>(lane), wpol);
        }
    }
}

template <int M>
__device__ __forceinline__ void mma_q8_accum_stage(const MmaQ8TileStage& st, int blk_base,
                                                   int nblocks, const int32_t* __restrict__ q8_qs,
                                                   const float2* __restrict__ q8_ds, int warp,
                                                   int rg, int t, float (&acc)[4]) {
#pragma unroll
    for (int ws = 0; ws < 4; ++ws) {
        const int sb = warp * 4 + ws;
        const uint32_t a_op[4] = {st.w[rg][sb * 8 + t], st.w[rg + 8][sb * 8 + t],
                                  st.w[rg][sb * 8 + 4 + t], st.w[rg + 8][sb * 8 + 4 + t]};
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        float xd0 = 0.0f;
        float xd1 = 0.0f;
        if (rg < M) {
            const int qoff = (rg * nblocks + blk_base + sb) * 8 + t;
            b0 = static_cast<uint32_t>(__ldg(q8_qs + qoff));
            b1 = static_cast<uint32_t>(__ldg(q8_qs + qoff + 4));
        }
        if (2 * t < M) xd0 = __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x;
        if (2 * t + 1 < M) xd1 = __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x;
        int32_t d_int[4] = {0, 0, 0, 0};
        mma_m16n8k32_s8(d_int, a_op, b0, b1);
        const float d_a = quant_f16_to_f32(st.d[rg][sb]);
        const float d_b = quant_f16_to_f32(st.d[rg + 8][sb]);
        acc[0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[0]);
        acc[1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[1]);
        acc[2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[2]);
        acc[3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[3]);
    }
}

template <int M, int SplitK, l2::Evict Evict>
__device__ __forceinline__ void mma_q8_split_reduce(
    const weights::Dense& w, const int (&phys_rows)[4], int sk, int nblocks, int nchunks512,
    const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds, uint64_t wpol,
    int warp, int lane, MmaQ8TileStage (&q_stage)[2], float (&red)[4][M][17]) {
    const int rg = lane >> 2;
    const int t = lane & 3;
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 2-stage cp.async pipeline keeps up to two 512-K chunks in flight across q_stage[0..1].
    if (sk < nchunks512) {
        mma_q8_cp_stage<Evict>(q_stage[0], qs_u4, ds_u4, phys_rows, sk, nchunks512, warp, lane,
                               wpol);
        cp_async_commit();
        if (sk + SplitK < nchunks512) {
            mma_q8_cp_stage<Evict>(q_stage[1], qs_u4, ds_u4, phys_rows, sk + SplitK, nchunks512,
                                   warp, lane, wpol);
            cp_async_commit();
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int c = sk; c < nchunks512; c += SplitK) {
        if (c + SplitK < nchunks512) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        mma_q8_accum_stage<M>(q_stage[stage], c << 4, nblocks, q8_qs, q8_ds, warp, rg, t, acc);
        const int prefetch_c = c + 2 * SplitK;
        if (prefetch_c < nchunks512) {
            __syncthreads();
            mma_q8_cp_stage<Evict>(q_stage[stage], qs_u4, ds_u4, phys_rows, prefetch_c, nchunks512,
                                   warp, lane, wpol);
            cp_async_commit();
        }
        stage ^= 1;
    }
    __syncthreads();

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        red[warp][m0][rg] = acc[0];
        red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        red[warp][m1][rg] = acc[1];
        red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();
}

template <int M, int SplitK, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q8_split_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                         uint32_t* __restrict__ split_done, uint32_t zero_opaque, Epi epi) {
    static_assert(SplitK == 1 || SplitK == 2 || SplitK == k_q8_splitk);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    if constexpr (SplitK == 1) {
        pdl_fence_and_launch(zero_opaque);
    } else {
        pdl_wait_fenced(zero_opaque);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = (SplitK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    mma_q8_split_reduce<M, SplitK, Evict>(w, phys_rows, sk, nblocks, nchunks512, q8_qs, q8_ds,
                                          wpol, warp, lane, sm.q, sm.red);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if constexpr (SplitK == 1) {
        if (pm < M && (r0 + pr) < w.rows) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    } else {
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            __stcg(split_partial +
                       (static_cast<std::size_t>(bx) * SplitK + static_cast<std::size_t>(sk)) *
                           16 * M +
                       static_cast<std::size_t>(pm) * 16 + pr,
                   sum);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            sm_is_last =
                (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(SplitK - 1));
        }
        __syncthreads();
        if (!sm_is_last) return;
        if (pm < M && (r0 + pr) < w.rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * SplitK * 16 * M +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) {
                total += __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * 16 * M);
            }
            epi.store1(r0 + pr, pm, total);
        }
        __syncthreads();
        if (tid == 0) __stcg(split_done + bx, 0u);
    }
}

template <int M, bool TopK1, bool WithPenalty, l2::Evict Evict>
__global__ void __launch_bounds__(128, (TopK1 && !WithPenalty) ? 6 : 4)
gemv_mma_q8_split_topk_kernel(weights::Dense w, int valid_rows, int top_k, int32_t row_offset,
                              const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                              const uint32_t* __restrict__ pen_state,
                              const int32_t* __restrict__ pen_draft,
                              const float* __restrict__ pen_params_dev, float pen_rep,
                              float pen_inv_rep, float pen_freq, float pen_pres,
                              uint32_t zero_opaque, float* __restrict__ stage_vals,
                              int32_t* __restrict__ stage_ids) {
    static_assert(M >= 1 && M <= k_max_decode_m);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ int32_t s_draft[M];
    __shared__ float s_pen[4];
    __shared__ float sm_vals[TopK1 ? 1 : M][TopK1 ? 1 : k_gemv_topk_max_k];
    __shared__ int32_t sm_ids[TopK1 ? 1 : M][TopK1 ? 1 : k_gemv_topk_max_k];
    __shared__ float sm_cvals[TopK1 ? 1 : M][TopK1 ? 1 : 16];
    __shared__ int32_t sm_cids[TopK1 ? 1 : M][TopK1 ? 1 : 16];

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int hw_shift = tid & 16;

    if constexpr (WithPenalty) {
        if (tid < M) {
            s_draft[tid] = (pen_draft != nullptr && tid < M - 1) ? pen_draft[tid] : -1;
        }
        if (tid == 0) {
            if (pen_params_dev != nullptr) {
                s_pen[0] = pen_params_dev[0];
                s_pen[1] = pen_params_dev[1];
                s_pen[2] = pen_params_dev[2];
                s_pen[3] = pen_params_dev[3];
            } else {
                s_pen[0] = pen_rep;
                s_pen[1] = pen_inv_rep;
                s_pen[2] = pen_freq;
                s_pen[3] = pen_pres;
            }
        }
    } else {
        (void)pen_state;
        (void)pen_draft;
        (void)pen_params_dev;
        (void)pen_rep;
        (void)pen_inv_rep;
        (void)pen_freq;
        (void)pen_pres;
        (void)s_draft;
        (void)s_pen;
    }

    float reg_best_v = -INFINITY;
    int32_t reg_best_id = 0x7FFFFFFF;
    if constexpr (!TopK1) {
        (void)reg_best_v;
        (void)reg_best_id;
        for (int i = tid; i < M * top_k; i += 128) {
            const int tm = i / top_k;
            const int tk = i % top_k;
            sm_vals[tm][tk] = -INFINITY;
            sm_ids[tm][tk] = 0x7FFFFFFF;
        }
    } else {
        (void)top_k;
        (void)sm_vals;
        (void)sm_ids;
        (void)sm_cvals;
        (void)sm_cids;
        (void)hw_shift;
    }
    if constexpr (WithPenalty || !TopK1) __syncthreads();

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();
    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;

#pragma unroll 1
    for (int r0 = static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_rows; r0 += stride) {
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] =
                (row < valid_rows) ? ((w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
        }

        mma_q8_split_reduce<M, 1, Evict>(w, phys_rows, 0, nblocks, nchunks512, q8_qs, q8_ds, wpol,
                                         warp, lane, sm.q, sm.red);

        const int local_row = r0 + pr;
        const bool valid_row = (pm < M) && (local_row < valid_rows);
        float val = -INFINITY;
        int32_t gid = 0x7FFFFFFF;
        if (valid_row) {
            val = round_bf16(sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                             sm.red[3][pm][pr]);
            gid = row_offset + local_row;
            if constexpr (WithPenalty) {
                val = apply_topk_penalty(val, local_row, gid, pm, pen_state, s_draft, s_pen[0],
                                         s_pen[1], s_pen[2], s_pen[3]);
            }
        }

        if constexpr (TopK1) {
            float bv = val;
            int32_t bi = gid;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (common::topk_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (pr == 0 && pm < M && common::topk_better(bv, bi, reg_best_v, reg_best_id)) {
                reg_best_v = bv;
                reg_best_id = bi;
            }
        } else {
            const float kth_v = (pm < M) ? sm_vals[pm][top_k - 1] : INFINITY;
            const int32_t kth_i = (pm < M) ? sm_ids[pm][top_k - 1] : -1;
            const bool pass = valid_row && common::topk_better(val, gid, kth_v, kth_i);
            if (pass) {
                sm_cvals[pm][pr] = val;
                sm_cids[pm][pr] = gid;
            }
            const uint32_t hw_mask = (__ballot_sync(0xFFFFFFFFu, pass) >> hw_shift) & 0xFFFFu;
            __syncwarp(0xFFFFFFFFu);
            if (pr == 0 && pm < M && hw_mask != 0u) {
                uint32_t msk = hw_mask;
                while (msk != 0u) {
                    const int bit = __ffs(static_cast<int>(msk)) - 1;
                    msk &= (msk - 1u);
                    common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k, sm_cvals[pm][bit],
                                             sm_cids[pm][bit]);
                }
            }
            __syncwarp(0xFFFFFFFFu);
        }
        // Barrier prevents next tile's cp.async into sm.q from overwriting sm.red in flight.
        __syncthreads();
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    if constexpr (TopK1) {
        if (pr == 0 && pm < M) {
            const std::size_t out_idx =
                static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
                static_cast<std::size_t>(blk);
            stage_vals[out_idx] = reg_best_v;
            stage_ids[out_idx] = reg_best_id;
        }
    } else {
        for (int i = tid; i < M * top_k; i += 128) {
            const int tm = i / top_k;
            const int tk = i % top_k;
            const std::size_t out_idx =
                (static_cast<std::size_t>(tm) * static_cast<std::size_t>(n_blocks) +
                 static_cast<std::size_t>(blk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(tk);
            stage_vals[out_idx] = sm_vals[tm][tk];
            stage_ids[out_idx] = sm_ids[tm][tk];
        }
    }
}

template <int M, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_mma_q8_split_k2_cta_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(M >= 4 && M <= k_max_decode_m);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter && Epi::k_allow_splitk);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8K2CtaSmem<M> sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int half = tid >> 7;
    const int local_warp = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const int iters = nchunks512 >> 1;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + local_warp * 4 + k;
        phys_rows[k] = (row < w.rows) ? row : 0;
    }

    // 2-stage cp.async per K-half keeps 4x512-K chunks in flight; even nchunks512 >= 4 makes CTA barriers uniform.
    mma_q8_cp_stage<Evict>(sm.q[half][0], qs_u4, ds_u4, phys_rows, half, nchunks512, local_warp,
                           lane, wpol);
    cp_async_commit();
    mma_q8_cp_stage<Evict>(sm.q[half][1], qs_u4, ds_u4, phys_rows, half + 2, nchunks512, local_warp,
                           lane, wpol);
    cp_async_commit();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int stage = 0;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        const int c = half + 2 * it;
        if (it + 1 < iters) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        mma_q8_accum_stage<M>(sm.q[half][stage], c << 4, nblocks, q8_qs, q8_ds, local_warp, rg, t,
                              acc);
        if (it + 2 < iters) {
            __syncthreads();
            mma_q8_cp_stage<Evict>(sm.q[half][stage], qs_u4, ds_u4, phys_rows, c + 4, nchunks512,
                                   local_warp, lane, wpol);
            cp_async_commit();
        }
        stage ^= 1;
    }
    __syncthreads();

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[half][local_warp][m0][rg] = acc[0];
        sm.red[half][local_warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[half][local_warp][m1][rg] = acc[1];
        sm.red[half][local_warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float h0 = sm.red[0][0][pm][pr] + sm.red[0][1][pm][pr] + sm.red[0][2][pm][pr] +
                         sm.red[0][3][pm][pr];
        const float h1 = sm.red[1][0][pm][pr] + sm.red[1][1][pm][pr] + sm.red[1][2][pm][pr] +
                         sm.red[1][3][pm][pr];
        epi.store1(r0 + pr, pm, h0 + h1);
    }
}

template <int KCols, int M, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_q8_split_small_k_vec_kernel(weights::Dense w, uint32_t zero_opaque, Epi epi) {
    static_assert(KCols == 128 || KCols == 256 || KCols == 512);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_nblocks = KCols / 32;
    constexpr int k_lanes_per_row = KCols / 16;
    constexpr int k_rows_per_warp = 32 / k_lanes_per_row;
    constexpr int k_rows_per_cta = 8 * k_rows_per_warp;

    __shared__ alignas(16) int32_t sx_qs[M][k_nblocks * 8];
    __shared__ float sx_d[M][k_nblocks];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_r = lane / k_lanes_per_row;
    const int rl = lane & (k_lanes_per_row - 1);
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + warp * k_rows_per_warp + local_r;
    const bool valid = row < w.rows;
    const uint64_t wpol = l2::policy<Evict>();

    uint4 qw = make_uint4(0u, 0u, 0u, 0u);
    uint32_t d_pair = 0u;
    if (valid) {
        const auto* qs_u4 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w.data) +
            static_cast<std::size_t>(row) * static_cast<std::size_t>(KCols));
        const auto* ds_u32 = reinterpret_cast<const uint32_t*>(
            static_cast<const uint16_t*>(w.scales) +
            static_cast<std::size_t>(row) * static_cast<std::size_t>(k_nblocks));
        qw = l2::ld_stream_256b<Evict>(qs_u4 + rl, wpol);
        d_pair = (rl < (k_nblocks / 2)) ? detail::ld_u32_stream<Evict>(ds_u32 + rl, wpol) : 0u;
    }

    pdl_fence_and_launch(zero_opaque);

    const __nv_bfloat16* x_base = epi.x_of(0);
#pragma unroll
    for (int blk = warp; blk < M * k_nblocks; blk += 8) {
        const int m = blk / k_nblocks;
        const int b = blk - m * k_nblocks;
        float xd = 0.0f;
        quantize_x32_warp<false>(
            x_base + static_cast<std::size_t>(m) * static_cast<std::size_t>(KCols) + b * 32,
            sx_qs[m] + b * 8, xd, nullptr, lane);
        if (lane == 0) sx_d[m][b] = xd;
    }
    __syncthreads();

    const int sb = rl >> 1;
    const int half = rl & 1;
    const int src_lane = local_r * k_lanes_per_row + (sb >> 1);
    const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_pair, src_lane);
    const float d = quant_f16_to_f32(
        static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const uint4 xq = *reinterpret_cast<const uint4*>(sx_qs[m] + sb * 8 + half * 4);
        int32_t dp = __dp4a(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0);
        dp = __dp4a(static_cast<int32_t>(qw.y), static_cast<int32_t>(xq.y), dp);
        dp = __dp4a(static_cast<int32_t>(qw.z), static_cast<int32_t>(xq.z), dp);
        dp = __dp4a(static_cast<int32_t>(qw.w), static_cast<int32_t>(xq.w), dp);
        float sum = d * sx_d[m][sb] * static_cast<float>(dp);
#pragma unroll
        for (int off = k_lanes_per_row >> 1; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        if (valid && rl == 0) epi.store1(row, m, sum);
    }
}

template <int KCols, int M, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q8_split_small_k_inline_kernel(weights::Dense w, uint32_t zero_opaque, Epi epi) {
    static_assert(KCols == 128 || KCols == 256 || KCols == 512);
    static_assert(M >= 3 && M <= k_max_decode_m);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8SmallKInlineSmem<KCols, M> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const uint64_t wpol = l2::policy<Evict>();
    mma_q8_cp_small_k<KCols, Evict>(sm.s.q, w, r0, warp, lane, wpol);
    cp_async_commit();

    pdl_fence_and_launch(zero_opaque);

    quantize_x_small_k_smem<KCols, M>(epi.x_of(0), M, sm.s.x_qs, sm.s.x_d, warp, lane);
    cp_async_wait<0>();
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_q8_accum_stage_small_k<KCols, M>(sm.s.q, M, sm.s.x_qs, sm.s.x_d, warp, rg, t, acc);
    __syncthreads();

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

template <bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_batched_kernel(int m_total, int m_padded, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, Epi epi) {
    static_assert(Epi::k_inputs == 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_padded * nblocks;
    if (idx >= total) return;
    const __nv_bfloat16* x_base = epi.x_of(0);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    if (m >= m_total) {
        if (lane < 8) q8_qs[static_cast<std::size_t>(idx) * 8 + lane] = 0;
        if (lane == 0) q8_ds[idx] = make_float2(0.0f, 0.0f);
        return;
    }
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <weights::DenseFormat Fmt, int WarpsPerRow, l2::Evict Evict>
__device__ __forceinline__ void dp4a_row_accum_batched(const weights::Dense& w, int phys_row,
                                                       int m_total, int sk, int nchunks,
                                                       const int32_t* __restrict__ q8_qs,
                                                       const float2* __restrict__ q8_ds,
                                                       int nblocks, int lane, float* row_acc) {
    const uint64_t wpol_keep = l2::policy<l2::Evict::none>();
    const uint64_t wpol_last = l2::policy<Evict>();
    if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const bool use_512 = (w.scales != nullptr) && ((nchunks & 1) == 0) &&
                             ((nchunks >> 1) >= WarpsPerRow) &&
                             ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
        if (use_512) {
            const int nchunks512 = nchunks >> 1;
            for (int cb = sk; cb < nchunks512; cb += WarpsPerRow) {
#pragma unroll 1
                for (int m_base = 0; m_base < m_total; m_base += 8) {
                    float acc8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    const int32_t* qs_t = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8;
                    const float2* ds_t = q8_ds + static_cast<std::size_t>(m_base) * nblocks;
                    if (m_base + 8 >= m_total) {
                        dot512_q8_0_split<8, Evict>(w, phys_row, cb, nchunks512, qs_t, ds_t,
                                                    nblocks, wpol_last, lane, acc8);
                    } else {
                        dot512_q8_0_split<8, l2::Evict::none>(w, phys_row, cb, nchunks512, qs_t,
                                                              ds_t, nblocks, wpol_keep, lane, acc8);
                    }
                    const float part = reduce_scatter<32, 8>(acc8);
                    const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
                    if (lane < tm) row_acc[m_base + lane] += part;
                }
            }
            return;
        }
    }
    for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
#pragma unroll 1
        for (int m_base = 0; m_base < m_total; m_base += 8) {
            float acc8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int32_t* qs_t = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8;
            const float2* ds_t = q8_ds + static_cast<std::size_t>(m_base) * nblocks;
            if (m_base + 8 >= m_total) {
                dot256_dp4a<Fmt, 8, Evict>(w, phys_row, cb, nchunks, qs_t, ds_t, nblocks, wpol_last,
                                           lane, acc8);
            } else {
                dot256_dp4a<Fmt, 8, l2::Evict::none>(w, phys_row, cb, nchunks, qs_t, ds_t, nblocks,
                                                     wpol_keep, lane, acc8);
            }
            const float part = reduce_scatter<32, 8>(acc8);
            const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
            if (lane < tm) row_acc[m_base + lane] += part;
        }
    }
}

template <weights::DenseFormat Fmt, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_dp4a_batched_kernel(weights::Dense w, int m_total, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;
    __shared__ float sm_acc[k_rows_per_cta][WarpsPerRow][k_max_batched_decode_m];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp % WarpsPerRow;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < w.rows;
    const int phys_row = (valid && w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;

    pdl_fence_and_launch(zero_opaque);

    for (int m = lane; m < m_total; m += 32) sm_acc[lr][sk][m] = 0.0f;
    __syncwarp();

    if (valid) {
        dp4a_row_accum_batched<Fmt, WarpsPerRow, Evict>(w, phys_row, m_total, sk, nchunks, q8_qs,
                                                        q8_ds, nblocks, lane, sm_acc[lr][sk]);
    }

    if constexpr (WarpsPerRow == 1) {
        __syncwarp();
        if (!valid) return;
        for (int m = lane; m < m_total; m += 32) {
            epi.store1(row, m, sm_acc[lr][0][m]);
        }
    } else {
        __syncthreads();
        if (!valid) return;
        for (int m = sk * 32 + lane; m < m_total; m += WarpsPerRow * 32) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < WarpsPerRow; ++k) s += sm_acc[lr][k][m];
            epi.store1(row, m, s);
        }
    }
}

template <weights::DenseFormat Fmt, int WarpsPerRow, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_swiglu_dp4a_batched_kernel(weights::Dense w_gate, weights::Dense w_up, int m_total,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds, uint16_t* __restrict__ out_bf16,
                                uint32_t zero_opaque) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
    constexpr int k_rows_per_cta = 4 / WarpsPerRow;
    constexpr int k_wpr2 = 2 * WarpsPerRow;
    __shared__ float sm_acc[k_rows_per_cta][2][WarpsPerRow][k_max_batched_decode_m];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / k_wpr2;
    const int sub = warp - lr * k_wpr2;
    const int is_up = (sub >= WarpsPerRow) ? 1 : 0;
    const int sk = is_up ? (sub - WarpsPerRow) : sub;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < w_gate.rows;
    const int nblocks = w_gate.cols >> 5;
    const int nchunks = w_gate.cols >> 8;

    pdl_fence_and_launch(zero_opaque);

    for (int m = lane; m < m_total; m += 32) sm_acc[lr][is_up][sk][m] = 0.0f;
    __syncwarp();

    if (valid) {
        weights::Dense w = w_gate;
        if (is_up) {
            w.data = w_up.data;
            w.scales = w_up.scales;
        }
        dp4a_row_accum_batched<Fmt, WarpsPerRow, Evict>(w, row, m_total, sk, nchunks, q8_qs, q8_ds,
                                                        nblocks, lane, sm_acc[lr][is_up][sk]);
    }

    __syncthreads();
    if (!valid) return;
    for (int m = sub * 32 + lane; m < m_total; m += k_wpr2 * 32) {
        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int k = 0; k < WarpsPerRow; ++k) {
            g += sm_acc[lr][0][k][m];
            u += sm_acc[lr][1][k][m];
        }
        const float y = (g / (1.0f + expf(-g))) * u;
        out_bf16[static_cast<std::size_t>(m) * w_gate.rows + row] = f32_to_bf16_bits(y);
    }
}

template <weights::DenseFormat Fmt, int MaxTiles, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, (MaxTiles <= 4 ? 6 : 3))
gemv_mma_q5q6_batched_kernel(weights::Dense w, int m_total, const int32_t* __restrict__ q8_qs,
                             const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(Fmt == weights::DenseFormat::q5_k || Fmt == weights::DenseFormat::q6_k);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;
    constexpr int k_max_m = MaxTiles * 8;

    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            union {
                float2 q5[k_tile_rows][9];
                float q6[k_tile_rows][17];
            } ds;
        } q;
        float red[k_warps][k_max_m][17];
    };
    __shared__ TileSmem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    float acc[MaxTiles][4];
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::q5_k) {
            uint32_t hdr_r[4];
            uint32_t vl_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                const auto* ptr_u32 =
                    reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
                hdr_r[k] = (lane < 12) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
                vl_r[k] = detail::ld_u32_stream<Evict>(ptr_u32 + 12 + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q5k_to_smem(hdr_r[k], vl_r[k], lane, sm.q.w[r_local], sm.q.ds.q5[r_local]);
            }
        } else {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                load_q6k_raw_warp<Evict>(w_bytes, gb, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane, sm.q.w[r_local],
                                   sm.q.ds.q6[r_local]);
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            if constexpr (Fmt == weights::DenseFormat::q5_k) {
                const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                          sm.q.w[rg][sb * 8 + 4 + t],
                                          sm.q.w[rg + 8][sb * 8 + 4 + t]};
                const float2 dm_a = sm.q.ds.q5[rg][sb];
                const float2 dm_b = sm.q.ds.q5[rg + 8][sb];
#pragma unroll
                for (int mt = 0; mt < MaxTiles; ++mt) {
                    const int m_base = mt * 8;
                    if (m_base < m_total) {
                        const int xm = m_base + rg;
                        const int qoff = (xm * nblocks + blk_base + sb) * 8 + t;
                        const uint32_t b0 =
                            (xm < m_total) ? static_cast<uint32_t>(__ldg(q8_qs + qoff)) : 0u;
                        const uint32_t b1 =
                            (xm < m_total) ? static_cast<uint32_t>(__ldg(q8_qs + qoff + 4)) : 0u;
                        int32_t d_int[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d_int, a_op, b0, b1);
                        const int m0 = m_base + 2 * t;
                        const int m1 = m0 + 1;
                        const float2 xd0 = (m0 < m_total)
                                               ? __ldg(q8_ds + m0 * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                        const float2 xd1 = (m1 < m_total)
                                               ? __ldg(q8_ds + m1 * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                        acc[mt][0] = fmaf(dm_a.x * xd0.x, static_cast<float>(d_int[0]),
                                          fmaf(-dm_a.y, xd0.y, acc[mt][0]));
                        acc[mt][1] = fmaf(dm_a.x * xd1.x, static_cast<float>(d_int[1]),
                                          fmaf(-dm_a.y, xd1.y, acc[mt][1]));
                        acc[mt][2] = fmaf(dm_b.x * xd0.x, static_cast<float>(d_int[2]),
                                          fmaf(-dm_b.y, xd0.y, acc[mt][2]));
                        acc[mt][3] = fmaf(dm_b.x * xd1.x, static_cast<float>(d_int[3]),
                                          fmaf(-dm_b.y, xd1.y, acc[mt][3]));
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + p * 4 + t],
                                              sm.q.w[rg + 8][sb * 8 + p * 4 + t], 0u, 0u};
                    const float ds_a = sm.q.ds.q6[rg][2 * sb + p];
                    const float ds_b = sm.q.ds.q6[rg + 8][2 * sb + p];
#pragma unroll
                    for (int mt = 0; mt < MaxTiles; ++mt) {
                        const int m_base = mt * 8;
                        if (m_base < m_total) {
                            const int xm = m_base + rg;
                            const uint32_t bx =
                                (xm < m_total) ? static_cast<uint32_t>(__ldg(
                                                     q8_qs + (xm * nblocks + blk_base + sb) * 8 +
                                                     p * 4 + t))
                                               : 0u;
                            int32_t d_int[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                            const int m0 = m_base + 2 * t;
                            const int m1 = m0 + 1;
                            const float xd0 =
                                (m0 < m_total) ? __ldg(q8_ds + m0 * nblocks + blk_base + sb).x
                                               : 0.0f;
                            const float xd1 =
                                (m1 < m_total) ? __ldg(q8_ds + m1 * nblocks + blk_base + sb).x
                                               : 0.0f;
                            acc[mt][0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[mt][0]);
                            acc[mt][1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[mt][1]);
                            acc[mt][2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[mt][2]);
                            acc[mt][3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[mt][3]);
                        }
                    }
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        const int m_base = mt * 8;
        const int m0 = m_base + 2 * t;
        const int m1 = m0 + 1;
        if (m0 < m_total) {
            sm.red[warp][m0][rg] = acc[mt][0];
            sm.red[warp][m0][rg + 8] = acc[mt][2];
        }
        if (m1 < m_total) {
            sm.red[warp][m1][rg] = acc[mt][1];
            sm.red[warp][m1][rg + 8] = acc[mt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * m_total; idx += 128) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        if ((r0 + pr) < w.rows) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    }
}

template <int MaxTiles>
union MmaQ8BatchedTileSmem {
    MmaQ8TileStage q[2];
    float red[4][MaxTiles * 8][17];
};

static_assert(sizeof(MmaQ8BatchedTileSmem<8>) == 18432);

template <int MaxTiles>
__device__ __forceinline__ void mma_q8_accum_stage_batched(const MmaQ8TileStage& st, int m_total,
                                                           int blk_base, int nblocks,
                                                           const int32_t* __restrict__ q8_qs,
                                                           const float2* __restrict__ q8_ds,
                                                           int warp, int rg, int t,
                                                           float (&acc)[MaxTiles][4]) {
#pragma unroll
    for (int ws = 0; ws < 4; ++ws) {
        const int sb = warp * 4 + ws;
        const uint32_t a_op[4] = {st.w[rg][sb * 8 + t], st.w[rg + 8][sb * 8 + t],
                                  st.w[rg][sb * 8 + 4 + t], st.w[rg + 8][sb * 8 + 4 + t]};
        const float d_a = quant_f16_to_f32(st.d[rg][sb]);
        const float d_b = quant_f16_to_f32(st.d[rg + 8][sb]);
#pragma unroll
        for (int mt = 0; mt < MaxTiles; ++mt) {
            const int m_base = mt * 8;
            if (m_base < m_total) {
                const int xm = m_base + rg;
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (xm < m_total) {
                    const int qoff = (xm * nblocks + blk_base + sb) * 8 + t;
                    b0 = static_cast<uint32_t>(__ldg(q8_qs + qoff));
                    b1 = static_cast<uint32_t>(__ldg(q8_qs + qoff + 4));
                }
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op, b0, b1);
                const int m0 = m_base + 2 * t;
                const int m1 = m0 + 1;
                const float xd0 =
                    (m0 < m_total) ? __ldg(q8_ds + m0 * nblocks + blk_base + sb).x : 0.0f;
                const float xd1 =
                    (m1 < m_total) ? __ldg(q8_ds + m1 * nblocks + blk_base + sb).x : 0.0f;
                acc[mt][0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[mt][0]);
                acc[mt][1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[mt][1]);
                acc[mt][2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[mt][2]);
                acc[mt][3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[mt][3]);
            }
        }
    }
}

template <int MaxTiles, int SplitK, l2::Evict Evict>
__device__ __forceinline__ void mma_q8_split_reduce_batched(
    const weights::Dense& w, int m_total, const int (&phys_rows)[4], int sk, int nblocks,
    int nchunks512, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    uint64_t wpol, int warp, int lane, MmaQ8TileStage (&q_stage)[2],
    float (&red)[4][MaxTiles * 8][17]) {
    const int rg = lane >> 2;
    const int t = lane & 3;
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);
    float acc[MaxTiles][4];
#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    if (sk < nchunks512) {
        mma_q8_cp_stage<Evict>(q_stage[0], qs_u4, ds_u4, phys_rows, sk, nchunks512, warp, lane,
                               wpol);
        cp_async_commit();
        if (sk + SplitK < nchunks512) {
            mma_q8_cp_stage<Evict>(q_stage[1], qs_u4, ds_u4, phys_rows, sk + SplitK, nchunks512,
                                   warp, lane, wpol);
            cp_async_commit();
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int c = sk; c < nchunks512; c += SplitK) {
        if (c + SplitK < nchunks512) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        mma_q8_accum_stage_batched<MaxTiles>(q_stage[stage], m_total, c << 4, nblocks, q8_qs, q8_ds,
                                             warp, rg, t, acc);
        const int prefetch_c = c + 2 * SplitK;
        if (prefetch_c < nchunks512) {
            __syncthreads();
            mma_q8_cp_stage<Evict>(q_stage[stage], qs_u4, ds_u4, phys_rows, prefetch_c, nchunks512,
                                   warp, lane, wpol);
            cp_async_commit();
        }
        stage ^= 1;
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < MaxTiles; ++mt) {
        const int m_base = mt * 8;
        const int m0 = m_base + 2 * t;
        const int m1 = m0 + 1;
        if (m0 < m_total) {
            red[warp][m0][rg] = acc[mt][0];
            red[warp][m0][rg + 8] = acc[mt][2];
        }
        if (m1 < m_total) {
            red[warp][m1][rg] = acc[mt][1];
            red[warp][m1][rg + 8] = acc[mt][3];
        }
    }
    __syncthreads();
}

template <int MaxTiles, int SplitK, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, (MaxTiles <= 4 ? 6 : 4))
gemv_mma_q8_split_batched_kernel(weights::Dense w, int m_total, const int32_t* __restrict__ q8_qs,
                                 const float2* __restrict__ q8_ds,
                                 float* __restrict__ split_partial,
                                 uint32_t* __restrict__ split_done, uint32_t zero_opaque,
                                 Epi epi) {
    static_assert(SplitK == 1 || SplitK == 2 || SplitK == 4 || SplitK == k_q8_splitk);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;
    constexpr int k_max_m = MaxTiles * 8;

    __shared__ MmaQ8BatchedTileSmem<MaxTiles> sm;
    __shared__ bool sm_is_last;

    if constexpr (SplitK == 1) {
        (void)split_partial;
        (void)split_done;
        (void)sm_is_last;
        pdl_fence_and_launch(zero_opaque);
    } else {
        pdl_wait_fenced(zero_opaque);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = (SplitK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    mma_q8_split_reduce_batched<MaxTiles, SplitK, Evict>(w, m_total, phys_rows, sk, nblocks,
                                                         nchunks512, q8_qs, q8_ds, wpol, warp, lane,
                                                         sm.q, sm.red);

    if constexpr (SplitK == 1) {
        for (int idx = tid; idx < 16 * m_total; idx += 128) {
            const int pm = idx >> 4;
            const int pr = idx & 15;
            if ((r0 + pr) < w.rows) {
                const float sum =
                    sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
                epi.store1(r0 + pr, pm, sum);
            }
        }
    } else {
        const std::size_t slot_base =
            (static_cast<std::size_t>(bx) * SplitK + static_cast<std::size_t>(sk)) *
            (16 * k_max_m);
        for (int idx = tid; idx < 16 * m_total; idx += 128) {
            const int pm = idx >> 4;
            const int pr = idx & 15;
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            __stcg(split_partial + slot_base + static_cast<std::size_t>(pm) * 16 + pr, sum);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            sm_is_last =
                (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(SplitK - 1));
        }
        __syncthreads();
        if (!sm_is_last) return;
        for (int idx = tid; idx < 16 * m_total; idx += 128) {
            const int pm = idx >> 4;
            const int pr = idx & 15;
            if ((r0 + pr) < w.rows) {
                float total = 0.0f;
                const std::size_t base_off = static_cast<std::size_t>(bx) * SplitK * 16 * k_max_m +
                                             static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
                for (int k = 0; k < SplitK; ++k) {
                    total += __ldcg(split_partial + base_off +
                                    static_cast<std::size_t>(k) * 16 * k_max_m);
                }
                epi.store1(r0 + pr, pm, total);
            }
        }
        __syncthreads();
        if (tid == 0) __stcg(split_done + bx, 0u);
    }
}

template <int MaxTiles, l2::Evict Evict>
__global__ void __launch_bounds__(128, (MaxTiles <= 4 ? 4 : 3))
gemv_swiglu_mma_q8_split_batched_kernel(weights::Dense w_gate, weights::Dense w_up, int m_total,
                                        const int32_t* __restrict__ q8_qs,
                                        const float2* __restrict__ q8_ds,
                                        float* __restrict__ split_partial,
                                        uint32_t* __restrict__ split_done,
                                        uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    constexpr int k_tile_rows = 16;
    constexpr int k_sk = 4;
    constexpr int k_max_m = MaxTiles * 8;

    __shared__ MmaQ8BatchedTileSmem<MaxTiles> sm;
    __shared__ bool sm_is_last;

    pdl_wait_fenced(zero_opaque);

    if (static_cast<int>(blockIdx.x) * k_tile_rows >= w_gate.rows) return;

    auto run_half = [&](const weights::Dense& w, int slot) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int bx = static_cast<int>(blockIdx.x);
        const int sk = static_cast<int>(blockIdx.y);
        const int r0 = bx * k_tile_rows;
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] = (row < w.rows) ? row : 0;
        }
        mma_q8_split_reduce_batched<MaxTiles, k_sk, Evict>(
            w, m_total, phys_rows, sk, w.cols >> 5, w.cols >> 9, q8_qs, q8_ds,
            l2::policy<Evict>(), warp, lane, sm.q, sm.red);
        const std::size_t slot_base =
            (static_cast<std::size_t>(bx) * (2 * k_sk) + static_cast<std::size_t>(slot * k_sk + sk)) *
            (16 * k_max_m);
        for (int idx = tid; idx < 16 * m_total; idx += 128) {
            const int pm = idx >> 4;
            const int pr = idx & 15;
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            __stcg(split_partial + slot_base + static_cast<std::size_t>(pm) * 16 + pr, sum);
        }
        __syncthreads();
    };

    run_half(w_gate, 0);
    run_half(w_up, 1);

    const int tid = static_cast<int>(threadIdx.x);
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * k_tile_rows;

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last =
            (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(k_sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    for (int idx = tid; idx < 16 * m_total; idx += 128) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        if ((r0 + pr) < w_gate.rows) {
            float g_sum = 0.0f;
            float u_sum = 0.0f;
            const std::size_t g_base = static_cast<std::size_t>(bx) * (2 * k_sk) * 16 * k_max_m +
                                       static_cast<std::size_t>(pm) * 16 + pr;
            const std::size_t u_base = g_base + static_cast<std::size_t>(k_sk) * 16 * k_max_m;
#pragma unroll
            for (int k = 0; k < k_sk; ++k) {
                g_sum +=
                    __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * 16 * k_max_m);
                u_sum +=
                    __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * 16 * k_max_m);
            }
            const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
            out_bf16[static_cast<std::size_t>(pm) * w_gate.rows + (r0 + pr)] = f32_to_bf16_bits(y);
        }
    }
    __syncthreads();
    if (tid == 0) __stcg(split_done + bx, 0u);
}

template <int KCols>
struct alignas(16) MmaQ8SmallKInlineBatchedSmem {
    MmaQ8SmallKStage<KCols> q;
    union {
        struct {
            alignas(16) int32_t x_qs[8][MmaQ8SmallKStage<KCols>::k_w_stride];
            float x_d[8][MmaQ8SmallKStage<KCols>::k_nblocks + 1];
        } x;
        float red[4][8][17];
    } u;
};

template <int KCols, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
gemv_mma_q8_split_small_k_inline_batched_kernel(weights::Dense w, int m_total, uint32_t zero_opaque,
                                                Epi epi) {
    static_assert(KCols == 128 || KCols == 256 || KCols == 512);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8SmallKInlineBatchedSmem<KCols> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const uint64_t wpol = l2::policy<Evict>();
    mma_q8_cp_small_k<KCols, Evict>(sm.q, w, r0, warp, lane, wpol);
    cp_async_commit();

    pdl_fence_and_launch(zero_opaque);
    cp_async_wait<0>();
    __syncthreads();

    const __nv_bfloat16* x_all = epi.x_of(0);
    const int pm = tid >> 4;
    const int pr = tid & 15;
#pragma unroll 1
    for (int m_base = 0; m_base < m_total; m_base += 8) {
        const int tm = (m_total - m_base < 8) ? (m_total - m_base) : 8;
        quantize_x_small_k_smem<KCols, 8>(
            x_all + static_cast<std::size_t>(m_base) * static_cast<std::size_t>(KCols), tm,
            sm.u.x.x_qs, sm.u.x.x_d, warp, lane);
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_q8_accum_stage_small_k<KCols, 8>(sm.q, tm, sm.u.x.x_qs, sm.u.x.x_d, warp, rg, t, acc);
        __syncthreads();

        const int m0 = 2 * t;
        const int m1 = m0 + 1;
        if (m0 < tm) {
            sm.u.red[warp][m0][rg] = acc[0];
            sm.u.red[warp][m0][rg + 8] = acc[2];
        }
        if (m1 < tm) {
            sm.u.red[warp][m1][rg] = acc[1];
            sm.u.red[warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();

        if (pm < tm && (r0 + pr) < w.rows) {
            const float sum = sm.u.red[0][pm][pr] + sm.u.red[1][pm][pr] + sm.u.red[2][pm][pr] +
                              sm.u.red[3][pm][pr];
            epi.store1(r0 + pr, m_base + pm, sum);
        }
        if (m_base + 8 < m_total) __syncthreads();
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q5q6_fmt(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                         cudaStream_t stream, Epi epi) {
    (void)sms;
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    launch_dense(gemv_mma_q5q6_kernel<Fmt, M, Epi, Gather, Evict>, grid, 128, 0, 1, false, use_pdl,
                 stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, int SplitK, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q8_split_stage(dim3 grid, bool use_pdl, cudaStream_t stream,
                               const weights::Dense& w, const int32_t* q8_qs, const float2* q8_ds,
                               float* split_partial, uint32_t* split_done, Epi epi) {
    auto* fn = gemv_mma_q8_split_kernel<M, SplitK, Epi, Gather, Evict>;
    static cuda::DeviceCache<bool> carveout;
    (void)carveout.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    launch_dense(fn, grid, 128, 0, 1, false, use_pdl, stream, w, q8_qs, q8_ds, split_partial,
                 split_done, 0u, epi);
}

template <int M, class Epi, l2::Evict Evict>
void launch_mma_q8_split_k2_cta(dim3 grid, bool use_pdl, cudaStream_t stream,
                                const weights::Dense& w, const int32_t* q8_qs, const float2* q8_ds,
                                Epi epi) {
    auto* fn = gemv_mma_q8_split_k2_cta_kernel<M, Epi, Evict>;
    static cuda::DeviceCache<bool> carveout;
    (void)carveout.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    launch_dense(fn, grid, 256, 0, 1, false, use_pdl, stream, w, q8_qs, q8_ds, 0u, epi);
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
bool try_launch_mma_q8_split(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                             cudaStream_t stream, Epi epi) {
    const int nchunks = w.cols >> 8;
    if (w.scales == nullptr || (nchunks & 1) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w.scales) & 15u) != 0u) {
        return false;
    }
    const int nchunks512 = nchunks >> 1;
    const int n_tiles = (w.rows + 15) / 16;
    if constexpr (Epi::k_allow_splitk && !Gather) {
        if (n_tiles <= k_q8_splitk_max_tiles && nchunks512 >= k_q8_splitk) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(k_q8_splitk));
            launch_mma_q8_split_stage<M, k_q8_splitk, Epi, Gather, Evict>(
                grid, false, stream, w, q8.qs, q8.ds, q8.split_partial, q8.split_done, epi);
            return true;
        }
        if (n_tiles >= 64 && n_tiles <= k_q8_splitk2_max_tiles && nchunks512 >= 4 && sms > 0 &&
            n_tiles < 2 * sms && (n_tiles % sms) != 0) {
            if (n_tiles >= 128 && (nchunks512 & 1) == 0) {
                launch_mma_q8_split_k2_cta<M, Epi, Evict>(dim3(static_cast<unsigned>(n_tiles)),
                                                          use_pdl, stream, w, q8.qs, q8.ds, epi);
                return true;
            }
            const dim3 grid(static_cast<unsigned>(n_tiles), 2u);
            launch_mma_q8_split_stage<M, 2, Epi, Gather, Evict>(
                grid, false, stream, w, q8.qs, q8.ds, q8.split_partial, q8.split_done, epi);
            return true;
        }
    }
    if (n_tiles >= 64) {
        const dim3 grid(static_cast<unsigned>(n_tiles));
        launch_mma_q8_split_stage<M, 1, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8.qs, q8.ds,
                                                            nullptr, nullptr, epi);
        return true;
    }
    return false;
}

template <int M, int WarpsPerRow, class Epi, l2::Evict Evict>
void launch_dp4a_gemv_wpr(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                          cudaStream_t stream, Epi epi) {
    constexpr int k_rpc = 8 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_dp4a_kernel<k_fmt, M, WarpsPerRow, Epi, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
    });
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_evict(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                            cudaStream_t stream, Epi epi) {
    if constexpr (M >= 4 && Epi::k_inputs == 1 && Epi::k_scatter) {
        if (w.format == weights::DenseFormat::q5_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q5_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q6_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q6_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q8_0 &&
            try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, sms, use_pdl, stream, epi)) {
            return;
        }
    }
    if constexpr (Epi::k_allow_splitk && !Gather) {
        const int nchunks = w.cols >> 8;
        const int target = (sms > 0 ? sms : 82) * 4;
        if (w.rows <= target && nchunks >= 8) {
            launch_dp4a_gemv_wpr<M, 8, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 2 * target && nchunks >= 4) {
            launch_dp4a_gemv_wpr<M, 4, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 4 * target && nchunks >= 2) {
            launch_dp4a_gemv_wpr<M, 2, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
    }
    launch_dp4a_gemv_wpr<M, 1, Epi, Evict>(w, q8, use_pdl, stream, epi);
}

template <int M, class Epi, bool Gather>
void launch_dp4a_gemv(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                      bool use_l2, cudaStream_t stream, Epi epi) {
#if SEPPIA_L2_HINTS
    if constexpr (Epi::k_allow_splitk) {
        if (use_l2) {
            launch_dp4a_gemv_evict<M, Epi, Gather, l2::Evict::first>(w, q8, sms, use_pdl, stream,
                                                                     epi);
            return;
        }
    } else {
        (void)use_l2;
    }
    launch_dp4a_gemv_evict<M, Epi, Gather, l2::Evict::none>(w, q8, sms, use_pdl, stream, epi);
#else
    (void)use_l2;
    launch_dp4a_gemv_evict<M, Epi, Gather, l2::Evict::none>(w, q8, sms, use_pdl, stream, epi);
#endif
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
gemv_swiglu_mma_q8_split_kernel(weights::Dense w_gate, weights::Dense w_up,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds,
                                float* __restrict__ split_partial,
                                uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                uint32_t zero_opaque) {
    constexpr int k_tile_rows = 16;
    constexpr int k_sk = 4;

    __shared__ SwigluQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    pdl_wait_fenced(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w_gate.rows) return;

    const int nblocks = w_gate.cols >> 5;
    const int nchunks512 = w_gate.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] = (row < w_gate.rows) ? row : 0;
    }

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (nchunks512 == k_sk) {
        const int rg = lane >> 2;
        const int t = lane & 3;
        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        const auto* g_qs = reinterpret_cast<const uint4*>(w_gate.data);
        const auto* g_ds = reinterpret_cast<const uint4*>(w_gate.scales);
        const auto* u_qs = reinterpret_cast<const uint4*>(w_up.data);
        const auto* u_ds = reinterpret_cast<const uint4*>(w_up.scales);
        mma_q8_cp_stage<Evict>(sm.q[0], g_qs, g_ds, phys_rows, sk, nchunks512, warp, lane, wpol);
        cp_async_commit();
        mma_q8_cp_stage<Evict>(sm.q[1], u_qs, u_ds, phys_rows, sk, nchunks512, warp, lane, wpol);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_q8_accum_stage<M>(sm.q[0], sk << 4, nblocks, q8_qs, q8_ds, warp, rg, t, g_acc);
        cp_async_wait<0>();
        __syncthreads();

        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_q8_accum_stage<M>(sm.q[1], sk << 4, nblocks, q8_qs, q8_ds, warp, rg, t, u_acc);
        __syncthreads();

        if (m0 < M) {
            sm.red2[0][warp][m0][rg] = g_acc[0];
            sm.red2[0][warp][m0][rg + 8] = g_acc[2];
            sm.red2[1][warp][m0][rg] = u_acc[0];
            sm.red2[1][warp][m0][rg + 8] = u_acc[2];
        }
        if (m1 < M) {
            sm.red2[0][warp][m1][rg] = g_acc[1];
            sm.red2[0][warp][m1][rg + 8] = g_acc[3];
            sm.red2[1][warp][m1][rg] = u_acc[1];
            sm.red2[1][warp][m1][rg + 8] = u_acc[3];
        }
        __syncthreads();

        if (pm < M) {
            const float g_sum = sm.red2[0][0][pm][pr] + sm.red2[0][1][pm][pr] +
                                sm.red2[0][2][pm][pr] + sm.red2[0][3][pm][pr];
            const float u_sum = sm.red2[1][0][pm][pr] + sm.red2[1][1][pm][pr] +
                                sm.red2[1][2][pm][pr] + sm.red2[1][3][pm][pr];
            const std::size_t g_off =
                (static_cast<std::size_t>(bx) * (2 * k_sk) + static_cast<std::size_t>(sk)) *
                    16 * M +
                static_cast<std::size_t>(pm) * 16 + pr;
            __stcg(split_partial + g_off, g_sum);
            __stcg(split_partial + g_off + static_cast<std::size_t>(k_sk) * 16 * M, u_sum);
        }
    } else {
        auto run_half = [&](const weights::Dense& w, int slot) {
            mma_q8_split_reduce<M, k_sk, Evict>(w, phys_rows, sk, nblocks, nchunks512, q8_qs, q8_ds,
                                                wpol, warp, lane, sm.q, sm.red);
            if (pm < M) {
                const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                                  sm.red[3][pm][pr];
                __stcg(split_partial +
                           (static_cast<std::size_t>(bx) * (2 * k_sk) +
                            static_cast<std::size_t>(slot * k_sk + sk)) *
                               16 * M +
                           static_cast<std::size_t>(pm) * 16 + pr,
                       sum);
            }
            __syncthreads();
        };
        run_half(w_gate, 0);
        run_half(w_up, 1);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last =
            (splitk_arrive_acq_rel(split_done + bx) == static_cast<uint32_t>(k_sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (pm < M && (r0 + pr) < w_gate.rows) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx) * (2 * k_sk) * 16 * M +
                                   static_cast<std::size_t>(pm) * 16 + pr;
        const std::size_t u_base = g_base + static_cast<std::size_t>(k_sk) * 16 * M;
#pragma unroll
        for (int k = 0; k < k_sk; ++k) {
            g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * 16 * M);
            u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * 16 * M);
        }
        const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
        out_bf16[static_cast<std::size_t>(pm) * w_gate.rows + (r0 + pr)] = f32_to_bf16_bits(y);
    }
    __syncthreads();
    if (tid == 0) __stcg(split_done + bx, 0u);
}

template <int M, int WarpsPerRow, l2::Evict Evict>
void launch_swiglu_dp4a_wpr(const weights::Dense& w_gate, const weights::Dense& w_up,
                            const Q8ScratchDev& q8, uint16_t* out_u16, bool use_pdl,
                            cudaStream_t stream) {
    constexpr int k_rpc = 4 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w_gate.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w_gate.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_swiglu_dp4a_kernel<k_fmt, M, WarpsPerRow, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w_gate, w_up, q8.qs, q8.ds, out_u16, 0u);
    });
}

template <int M, l2::Evict Evict>
void launch_swiglu_dp4a_evict(const weights::Dense& w_gate, const weights::Dense& w_up,
                              const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                              bool use_pdl, cudaStream_t stream) {
    if constexpr (M >= 4) {
        const int n_tiles = (w_gate.rows + 15) / 16;
        if (w_gate.format == weights::DenseFormat::q8_0 && w_gate.scales != nullptr &&
            w_up.scales != nullptr && (nchunks & 1) == 0 && (nchunks >> 1) >= 4 &&
            n_tiles <= k_q8_splitk_max_tiles &&
            (reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(w_gate.scales) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(w_up.scales) & 15u) == 0u) {
            auto* fn = gemv_swiglu_mma_q8_split_kernel<M, Evict>;
            static cuda::DeviceCache<bool> carveout_swiglu;
            (void)carveout_swiglu.get([fn] {
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared));
                return true;
            });
            const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
            launch_dense(fn, grid, 128, 0, 1, false, false, stream, w_gate, w_up, q8.qs, q8.ds,
                         q8.split_partial, q8.split_done, out_u16, 0u);
            return;
        }
    }
    if (w_gate.rows <= target && nchunks >= 4) {
        launch_swiglu_dp4a_wpr<M, 4, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else if (w_gate.rows <= 2 * target && nchunks >= 2) {
        launch_swiglu_dp4a_wpr<M, 2, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else {
        launch_swiglu_dp4a_wpr<M, 1, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    }
}

template <int M>
void launch_swiglu_dp4a(const weights::Dense& w_gate, const weights::Dense& w_up,
                        const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                        bool use_pdl, bool use_l2, cudaStream_t stream) {
#if SEPPIA_L2_HINTS
    if (use_l2) {
        launch_swiglu_dp4a_evict<M, l2::Evict::first>(w_gate, w_up, q8, out_u16, target, nchunks,
                                                      use_pdl, stream);
    } else {
        launch_swiglu_dp4a_evict<M, l2::Evict::none>(w_gate, w_up, q8, out_u16, target, nchunks,
                                                     use_pdl, stream);
    }
#else
    (void)use_l2;
    launch_swiglu_dp4a_evict<M, l2::Evict::none>(w_gate, w_up, q8, out_u16, target, nchunks,
                                                 use_pdl, stream);
#endif
}

template <int KCols, int M, class Epi, l2::Evict Evict>
void launch_q8_split_small_k_inline_cols(const weights::Dense& w, bool use_pdl, cudaStream_t stream,
                                         Epi epi) {
    if constexpr (M <= 2) {
        constexpr int k_rows_per_cta = 8 * (32 / (KCols / 16));
        const dim3 grid(static_cast<unsigned>((w.rows + k_rows_per_cta - 1) / k_rows_per_cta));
        launch_dense(gemv_q8_split_small_k_vec_kernel<KCols, M, Epi, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w, 0u, epi);
    } else {
        auto* fn = gemv_mma_q8_split_small_k_inline_kernel<KCols, M, Epi, Evict>;
        static cuda::DeviceCache<bool> carveout;
        (void)carveout.get([fn] {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
            return true;
        });
        const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
        launch_dense(fn, grid, 128, 0, 1, false, use_pdl, stream, w, 0u, epi);
    }
}

template <int M, class Epi, l2::Evict Evict>
void launch_q8_split_small_k_inline(const weights::Dense& w, bool use_pdl, cudaStream_t stream,
                                    Epi epi) {
    switch (w.cols) {
        case 512:
            launch_q8_split_small_k_inline_cols<512, M, Epi, Evict>(w, use_pdl, stream, epi);
            break;
        case 256:
            launch_q8_split_small_k_inline_cols<256, M, Epi, Evict>(w, use_pdl, stream, epi);
            break;
        case 128:
            launch_q8_split_small_k_inline_cols<128, M, Epi, Evict>(w, use_pdl, stream, epi);
            break;
        default:
            SEPPIA_CHECK(false, "dense: unsupported inline small-k cols");
    }
}

template <int M, class Epi, bool Gather>
void launch_tile_format(const weights::Dense& w, int sms, bool use_pdl, bool use_l2,
                        cudaStream_t stream, Epi epi) {
    if constexpr (Epi::k_inputs == 1 && Epi::k_scatter && !Gather) {
        if (supports_inline_small_k_q8_split(w, M)) {
#if SEPPIA_L2_HINTS
            if constexpr (Epi::k_allow_splitk) {
                if (use_l2) {
                    launch_q8_split_small_k_inline<M, Epi, l2::Evict::first>(w, use_pdl, stream,
                                                                             epi);
                    return;
                }
            }
#endif
            launch_q8_split_small_k_inline<M, Epi, l2::Evict::none>(w, use_pdl, stream, epi);
            return;
        }
    }
    if (dp4a_eligible(w)) {
        const int nblocks = w.cols >> 5;
        const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
        const dim3 qgrid(static_cast<unsigned>((M * nblocks + 3) / 4),
                         static_cast<unsigned>(Epi::k_inputs));
        const bool needs_sum = q8_1_needs_sum(w.format);
        if (needs_sum) {
            quantize_x_q8_1_kernel<M, true, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        } else {
            quantize_x_q8_1_kernel<M, false, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_dp4a_gemv<M, Epi, Gather>(w, q8, sms, use_pdl, use_l2, stream, epi);
        return;
    }

    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    dispatch_quant_format(w.format, "dense: unsupported tile format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_tile_kernel<k_fmt, M, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, 0u, epi);
    });
}

template <weights::DenseFormat Fmt, int K, int MM, int Block, int SplitK, int Uq,
          template <int> class Epi, bool Gather, bool AllowInt8TcHint, l2::Evict Evict>
void launch_gemv_typed(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                       bool use_pdl, Stream stream, Epi<MM> epi) {
    using E = Epi<MM>;
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const int32_t* rm = w.row_map;
    const int rows = w.rows;
    (void)facts;
    (void)paths;

    constexpr bool k_is_wo = !Gather && !E::k_scatter && (K == 3072);
    if constexpr (k_is_wo) {
        if constexpr (MM == 1) {
            if (is_wave_balanced(rows, 9, facts)) {
                launch_dense(gemv_wo_vec_kernel<Fmt, K, 1, 9, 1, E, Evict>,
                             dim3(static_cast<unsigned>(rows / 9)), 9 * 32, 0, 1, false, use_pdl,
                             stream, wp, sc, 0u, epi);
                return;
            }
            if (is_wave_balanced(rows, 6, facts)) {
                launch_dense(gemv_wo_vec_kernel<Fmt, K, 1, 6, 1, E, Evict>,
                             dim3(static_cast<unsigned>(rows / 6)), 6 * 32, 0, 1, false, use_pdl,
                             stream, wp, sc, 0u, epi);
                return;
            }
            if ((rows % 4) == 0) {
                launch_dense(gemv_wo_vec_kernel<Fmt, K, 1, 4, 1, E, Evict>,
                             dim3(static_cast<unsigned>(rows / 4)), 4 * 32, 0, 1, false, use_pdl,
                             stream, wp, sc, 0u, epi);
                return;
            }
        } else if constexpr (MM >= 2) {
            constexpr int k_u = (Fmt == weights::DenseFormat::bf16) ? 3 : 4;
            if (is_wave_balanced(rows, 6, facts)) {
                launch_dense(gemv_wo_mma_kernel<Fmt, K, MM, 6, 4, k_u, E, Evict>,
                             dim3(static_cast<unsigned>(rows / 6)), 4 * 32, 0, 1, false, use_pdl,
                             stream, wp, sc, 0u, epi);
                return;
            }
            if ((rows % 8) == 0) {
                launch_dense(gemv_wo_mma_kernel<Fmt, K, MM, 8, 2, k_u, E, Evict>,
                             dim3(static_cast<unsigned>(rows / 8)), 2 * 32, 0, 1, false, use_pdl,
                             stream, wp, sc, 0u, epi);
                return;
            }
        }
    }

    constexpr bool k_vec_small_m =
        (Fmt != weights::DenseFormat::bf16) && E::k_scatter && (K == 2304) && (Block == 256) &&
        ((MM == 2) || (E::k_inputs == 1 && MM >= 2 && MM <= 4));
    if constexpr (k_vec_small_m) {
        const bool compact_l2 =
            (facts.l2_bytes > 0) ? (facts.l2_bytes < (32ULL << 20)) : (facts.cc() < 89);
        const bool large_single = (E::k_inputs == 1) && (facts.sms > 0) &&
                                  (rows >= facts.sms * 16) && (!compact_l2 || MM <= 3);
        if (!prefer_int8_m1_tc(facts, paths, AllowInt8TcHint) && (MM == 2 || large_single)) {
            if constexpr (E::k_inputs > 1) {
                if (facts.cc() < 89) {
                    launch_dense(gemv_vec_kernel<Fmt, K, MM, 16, 128, E, Gather, Evict>,
                                 dim3(static_cast<unsigned>((rows * 16 + 127) / 128)), 128, 0, 1,
                                 false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                    return;
                }
            }
            launch_dense(gemv_vec_kernel<Fmt, K, MM, 16, 256, E, Gather, Evict>,
                         dim3(static_cast<unsigned>((rows * 16 + 255) / 256)), 256, 0, 1, false,
                         use_pdl, stream, wp, sc, rows, 0u, epi, rm);
            return;
        }
    }

    constexpr bool k_nosync_mma = E::k_scatter && (E::k_inputs == 1) && (K == 2304) && (MM >= 2);
    if constexpr (k_nosync_mma) {
        constexpr int k_w = 4;
        constexpr int k_u = (Fmt == weights::DenseFormat::bf16) ? 3 : 4;
        const dim3 blocks(static_cast<unsigned>((rows + 16 * k_w - 1) / (16 * k_w)));
        launch_dense(gemv_mma_nosync_kernel<Fmt, K, MM, k_w, k_u, E, Gather, Evict>, blocks,
                     32 * k_w, 0, 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
    } else {
        if constexpr (E::k_allow_splitk && !Gather && (MM >= 3) &&
                      ((MM >= 4) || (Fmt != weights::DenseFormat::bf16)) &&
                      (K == 2048 || K == 4096 || K == 8192 || K == 10240)) {
            const int n_tiles = (rows + 15) / 16;
            const int max_tiles = (K == 2048) ? 16 : k_q8_splitk_max_tiles;
            if (n_tiles <= max_tiles) {
                constexpr int k_gsk = 8;
                constexpr int k_wsk = (K == 8192) ? 8 : ((K == 4096 || K == 2048) ? 4 : 2);
                constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
                constexpr int k_ks = K / (k_gsk * k_wsk);
                constexpr int k_u = (k_ks % (k_span * 4) == 0) ? 4
                                    : (k_ks % (k_span * 2) == 0) ? 2
                                                                 : 1;
                const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
                const dim3 grid(static_cast<unsigned>(n_tiles), 8u);
                launch_dense(gemv_mma_grid_splitk_kernel<Fmt, K, MM, k_wsk, k_gsk, k_u, E, Evict>,
                             grid, 32 * k_wsk, 0, 1, false, false, stream, wp, sc, rows,
                             q8.split_partial, q8.split_done, 0u, epi);
                return;
            }
        }

        if constexpr (E::k_allow_splitk && !Gather && (MM <= 3) &&
                      (K == 2048 || K == 4096 || K == 6144 || K == 8192 || K == 10240)) {
            const int n_tiles = (rows + 15) / 16;
            const int sm_floor = (K == 2048) ? 33 : ((facts.sms > 0) ? facts.sms : 74);
            if (n_tiles < sm_floor) {
                constexpr int k_rpc = (K == 4096 || K == 8192) ? 1 : 2;
                constexpr int k_wpr = (K == 4096 || K == 8192) ? 8 : 4;
                const dim3 grid(static_cast<unsigned>((rows + k_rpc - 1) / k_rpc));
                launch_dense(gemv_vec_splitk_kernel<Fmt, K, MM, k_wpr, E, Evict>, grid, 256, 0, 1,
                             false, use_pdl, stream, wp, sc, rows, 0u, epi);
                return;
            }
        }

        if constexpr (MM == 1 && Block > 0) {
            bool use_tc = false;
            if constexpr (Fmt == weights::DenseFormat::int8) {
                use_tc = prefer_int8_m1_tc(facts, paths, AllowInt8TcHint);
            } else {
                use_tc = (paths.dense_m1 == gpu::DenseM1Path::tensor_core);
            }
            if (!use_tc) {
                constexpr int k_t = (Fmt == weights::DenseFormat::bf16) ? 32 : 16;
                if constexpr (Fmt != weights::DenseFormat::bf16 && Block == 256 &&
                              E::k_inputs > 1) {
                    if (facts.cc() < 89) {
                        launch_dense(gemv_vec_kernel<Fmt, K, MM, k_t, 128, E, Gather, Evict>,
                                     dim3(static_cast<unsigned>((rows * k_t + 127) / 128)), 128, 0,
                                     1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                        return;
                    }
                }
                launch_dense(gemv_vec_kernel<Fmt, K, MM, k_t, Block, E, Gather, Evict>,
                             dim3(static_cast<unsigned>((rows * k_t + Block - 1) / Block)), Block,
                             0, 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
                return;
            }
        }

        constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
        constexpr int k_u_pref = (Fmt == weights::DenseFormat::bf16) ? k_mma_u_bf16 : Uq;
        constexpr int k_ks = K / SplitK;
        constexpr int k_u = (k_ks % (k_span * k_u_pref) == 0) ? k_u_pref
                            : (k_ks % (k_span * 4) == 0)      ? 4
                            : (k_ks % (k_span * 2) == 0)      ? 2
                                                              : 1;
        const dim3 blocks(static_cast<unsigned>((rows + 15) / 16));
        launch_dense(gemv_mma_kernel<Fmt, K, MM, SplitK, k_u, E, Gather, Evict>, blocks,
                     32 * SplitK, 0, 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
    }
}

template <weights::DenseFormat Fmt, int K, int MM, int Block, int SplitK, int Uq,
          template <int> class Epi, bool Gather, bool AllowInt8TcHint>
void dispatch_gemv_evict(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                         bool use_pdl, bool use_l2, Stream stream, Epi<MM> epi) {
    if (use_l2) {
        launch_gemv_typed<Fmt, K, MM, Block, SplitK, Uq, Epi, Gather, AllowInt8TcHint,
                          l2::Evict::first>(w, facts, paths, use_pdl, stream, epi);
    } else {
        launch_gemv_typed<Fmt, K, MM, Block, SplitK, Uq, Epi, Gather, AllowInt8TcHint,
                          l2::Evict::none>(w, facts, paths, use_pdl, stream, epi);
    }
}

template <int K, int MM, int Block, int SplitK, int Uq, template <int> class Epi, bool Gather,
          bool AllowInt8TcHint>
void dispatch_gemv_m(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                     bool use_pdl, bool use_l2, Stream stream, Epi<MM> epi) {
    if (w.format == weights::DenseFormat::fp8) {
        dispatch_gemv_evict<weights::DenseFormat::fp8, K, MM, Block, SplitK, Uq, Epi, Gather,
                            AllowInt8TcHint>(w, facts, paths, use_pdl, use_l2, stream, epi);
    } else if (w.format == weights::DenseFormat::int8) {
        dispatch_gemv_evict<weights::DenseFormat::int8, K, MM, Block, SplitK, Uq, Epi, Gather,
                            AllowInt8TcHint>(w, facts, paths, use_pdl, use_l2, stream, epi);
    } else if (w.format == weights::DenseFormat::bf16) {
        dispatch_gemv_evict<weights::DenseFormat::bf16, K, MM, Block, SplitK, Uq, Epi, Gather,
                            AllowInt8TcHint>(w, facts, paths, use_pdl, use_l2, stream, epi);
    } else {
        launch_tile_format<MM, Epi<MM>, Gather>(w, facts.sms, use_pdl, use_l2, stream, epi);
    }
}

template <weights::DenseFormat Fmt, int MaxTiles, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q5q6_fmt_batched(const weights::Dense& w, int m_total, const Q8ScratchDev& q8,
                                 bool use_pdl, cudaStream_t stream, Epi epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    launch_dense(gemv_mma_q5q6_batched_kernel<Fmt, MaxTiles, Epi, Gather, Evict>, grid, 128, 0, 1,
                 false, use_pdl, stream, w, m_total, q8.qs, q8.ds, 0u, epi);
}

template <int MaxTiles, int SplitK, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q8_split_stage_batched(dim3 grid, bool use_pdl, cudaStream_t stream,
                                       const weights::Dense& w, int m_total, const int32_t* q8_qs,
                                       const float2* q8_ds, float* split_partial,
                                       uint32_t* split_done, Epi epi) {
    auto* fn = gemv_mma_q8_split_batched_kernel<MaxTiles, SplitK, Epi, Gather, Evict>;
    static cuda::DeviceCache<bool> carveout;
    (void)carveout.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    launch_dense(fn, grid, 128, 0, 1, false, use_pdl, stream, w, m_total, q8_qs, q8_ds,
                 split_partial, split_done, 0u, epi);
}

template <int MaxTiles, class Epi, bool Gather, l2::Evict Evict>
bool try_launch_mma_q8_split_batched(const weights::Dense& w, int m_total, const Q8ScratchDev& q8,
                                     bool use_pdl, cudaStream_t stream, Epi epi) {
    const int nchunks = w.cols >> 8;
    if (w.scales == nullptr || (nchunks & 1) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w.scales) & 15u) != 0u) {
        return false;
    }
    const int nchunks512 = nchunks >> 1;
    const int n_tiles = (w.rows + 15) / 16;
    if constexpr (Epi::k_allow_splitk && !Gather) {
        if (n_tiles <= k_q8_splitk_max_tiles && nchunks512 >= k_q8_splitk) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(k_q8_splitk));
            launch_mma_q8_split_stage_batched<MaxTiles, k_q8_splitk, Epi, Gather, Evict>(
                grid, false, stream, w, m_total, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                epi);
            return true;
        }
        if (n_tiles <= 64 && nchunks512 >= 4) {
            const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
            launch_mma_q8_split_stage_batched<MaxTiles, 4, Epi, Gather, Evict>(
                grid, false, stream, w, m_total, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                epi);
            return true;
        }
        if (n_tiles <= k_q8_splitk2_max_tiles && nchunks512 >= 2) {
            const dim3 grid(static_cast<unsigned>(n_tiles), 2u);
            launch_mma_q8_split_stage_batched<MaxTiles, 2, Epi, Gather, Evict>(
                grid, false, stream, w, m_total, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                epi);
            return true;
        }
    }
    const dim3 grid(static_cast<unsigned>(n_tiles));
    launch_mma_q8_split_stage_batched<MaxTiles, 1, Epi, Gather, Evict>(
        grid, use_pdl, stream, w, m_total, q8.qs, q8.ds, nullptr, nullptr, epi);
    return true;
}

template <int WarpsPerRow, class Epi, l2::Evict Evict>
void launch_dp4a_gemv_wpr_batched(const weights::Dense& w, int m_total, const Q8ScratchDev& q8,
                                  bool use_pdl, cudaStream_t stream, Epi epi) {
    constexpr int k_rpc = 8 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_dp4a_batched_kernel<k_fmt, WarpsPerRow, Epi, Evict>, grid, 256, 0, 1,
                     false, use_pdl, stream, w, m_total, q8.qs, q8.ds, 0u, epi);
    });
}

template <int MaxTiles, class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_tiles_evict(const weights::Dense& w, int m_total, const Q8ScratchDev& q8,
                                  int sms, bool use_pdl, cudaStream_t stream, Epi epi) {
    if (w.format == weights::DenseFormat::q5_k) {
        launch_mma_q5q6_fmt_batched<weights::DenseFormat::q5_k, MaxTiles, Epi, Gather, Evict>(
            w, m_total, q8, use_pdl, stream, epi);
        return;
    }
    if (w.format == weights::DenseFormat::q6_k) {
        launch_mma_q5q6_fmt_batched<weights::DenseFormat::q6_k, MaxTiles, Epi, Gather, Evict>(
            w, m_total, q8, use_pdl, stream, epi);
        return;
    }
    if (w.format == weights::DenseFormat::q8_0 &&
        try_launch_mma_q8_split_batched<MaxTiles, Epi, Gather, Evict>(w, m_total, q8, use_pdl,
                                                                      stream, epi)) {
        return;
    }
    if constexpr (Epi::k_allow_splitk && !Gather) {
        const int nchunks = w.cols >> 8;
        const int target = (sms > 0 ? sms : 82) * 4;
        if (w.rows <= target && nchunks >= 8) {
            launch_dp4a_gemv_wpr_batched<8, Epi, Evict>(w, m_total, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 2 * target && nchunks >= 4) {
            launch_dp4a_gemv_wpr_batched<4, Epi, Evict>(w, m_total, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 4 * target && nchunks >= 2) {
            launch_dp4a_gemv_wpr_batched<2, Epi, Evict>(w, m_total, q8, use_pdl, stream, epi);
            return;
        }
    } else {
        (void)sms;
    }
    launch_dp4a_gemv_wpr_batched<1, Epi, Evict>(w, m_total, q8, use_pdl, stream, epi);
}

template <class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_evict_batched(const weights::Dense& w, int m_total, const Q8ScratchDev& q8,
                                    int sms, bool use_pdl, cudaStream_t stream, Epi epi) {
    if (m_total <= 16) {
        launch_dp4a_gemv_tiles_evict<2, Epi, Gather, Evict>(w, m_total, q8, sms, use_pdl, stream,
                                                            epi);
    } else if (m_total <= 32) {
        launch_dp4a_gemv_tiles_evict<4, Epi, Gather, Evict>(w, m_total, q8, sms, use_pdl, stream,
                                                            epi);
    } else {
        launch_dp4a_gemv_tiles_evict<8, Epi, Gather, Evict>(w, m_total, q8, sms, use_pdl, stream,
                                                            epi);
    }
}

template <class Epi, bool Gather>
void launch_dp4a_gemv_batched(const weights::Dense& w, int m_total, const Q8ScratchDev& q8, int sms,
                              bool use_pdl, bool use_l2, cudaStream_t stream, Epi epi) {
#if SEPPIA_L2_HINTS
    if (use_l2) {
        launch_dp4a_gemv_evict_batched<Epi, Gather, l2::Evict::first>(w, m_total, q8, sms, use_pdl,
                                                                      stream, epi);
        return;
    }
    launch_dp4a_gemv_evict_batched<Epi, Gather, l2::Evict::none>(w, m_total, q8, sms, use_pdl,
                                                                 stream, epi);
#else
    (void)use_l2;
    launch_dp4a_gemv_evict_batched<Epi, Gather, l2::Evict::none>(w, m_total, q8, sms, use_pdl,
                                                                 stream, epi);
#endif
}

template <int WarpsPerRow, l2::Evict Evict>
void launch_swiglu_dp4a_wpr_batched(const weights::Dense& w_gate, const weights::Dense& w_up,
                                    int m_total, const Q8ScratchDev& q8, uint16_t* out_u16,
                                    bool use_pdl, cudaStream_t stream) {
    constexpr int k_rpc = 4 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w_gate.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w_gate.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_swiglu_dp4a_batched_kernel<k_fmt, WarpsPerRow, Evict>, grid, 256, 0, 1,
                     false, use_pdl, stream, w_gate, w_up, m_total, q8.qs, q8.ds, out_u16, 0u);
    });
}

template <int MaxTiles, l2::Evict Evict>
void launch_swiglu_mma_q8_split_batched(dim3 grid, const weights::Dense& w_gate,
                                        const weights::Dense& w_up, int m_total,
                                        const Q8ScratchDev& q8, uint16_t* out_u16,
                                        cudaStream_t stream) {
    auto* fn = gemv_swiglu_mma_q8_split_batched_kernel<MaxTiles, Evict>;
    static cuda::DeviceCache<bool> carveout_swiglu;
    (void)carveout_swiglu.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    launch_dense(fn, grid, 128, 0, 1, false, false, stream, w_gate, w_up, m_total, q8.qs, q8.ds,
                 q8.split_partial, q8.split_done, out_u16, 0u);
}

template <l2::Evict Evict>
void launch_swiglu_dp4a_evict_batched(const weights::Dense& w_gate, const weights::Dense& w_up,
                                      int m_total, const Q8ScratchDev& q8, uint16_t* out_u16,
                                      int target, int nchunks, bool use_pdl, cudaStream_t stream) {
    const int n_tiles = (w_gate.rows + 15) / 16;
    if (w_gate.format == weights::DenseFormat::q8_0 && w_gate.scales != nullptr &&
        w_up.scales != nullptr && (nchunks & 1) == 0 && (nchunks >> 1) >= 4 &&
        n_tiles <= k_q8_splitk_max_tiles &&
        (reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(w_gate.scales) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(w_up.scales) & 15u) == 0u) {
        const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
        if (m_total <= 16) {
            launch_swiglu_mma_q8_split_batched<2, Evict>(grid, w_gate, w_up, m_total, q8, out_u16,
                                                         stream);
        } else if (m_total <= 32) {
            launch_swiglu_mma_q8_split_batched<4, Evict>(grid, w_gate, w_up, m_total, q8, out_u16,
                                                         stream);
        } else {
            launch_swiglu_mma_q8_split_batched<8, Evict>(grid, w_gate, w_up, m_total, q8, out_u16,
                                                         stream);
        }
        return;
    }
    if (w_gate.rows <= target && nchunks >= 4) {
        launch_swiglu_dp4a_wpr_batched<4, Evict>(w_gate, w_up, m_total, q8, out_u16, use_pdl,
                                                 stream);
    } else if (w_gate.rows <= 2 * target && nchunks >= 2) {
        launch_swiglu_dp4a_wpr_batched<2, Evict>(w_gate, w_up, m_total, q8, out_u16, use_pdl,
                                                 stream);
    } else {
        launch_swiglu_dp4a_wpr_batched<1, Evict>(w_gate, w_up, m_total, q8, out_u16, use_pdl,
                                                 stream);
    }
}

void launch_swiglu_dp4a_batched(const weights::Dense& w_gate, const weights::Dense& w_up,
                                int m_total, const Q8ScratchDev& q8, uint16_t* out_u16, int target,
                                int nchunks, bool use_pdl, bool use_l2, cudaStream_t stream) {
#if SEPPIA_L2_HINTS
    if (use_l2) {
        launch_swiglu_dp4a_evict_batched<l2::Evict::first>(w_gate, w_up, m_total, q8, out_u16,
                                                           target, nchunks, use_pdl, stream);
    } else {
        launch_swiglu_dp4a_evict_batched<l2::Evict::none>(w_gate, w_up, m_total, q8, out_u16,
                                                          target, nchunks, use_pdl, stream);
    }
#else
    (void)use_l2;
    launch_swiglu_dp4a_evict_batched<l2::Evict::none>(w_gate, w_up, m_total, q8, out_u16, target,
                                                      nchunks, use_pdl, stream);
#endif
}

template <int KCols, class Epi, l2::Evict Evict>
void launch_q8_split_small_k_inline_batched_cols(const weights::Dense& w, int m_total, bool use_pdl,
                                                 cudaStream_t stream, Epi epi) {
    auto* fn = gemv_mma_q8_split_small_k_inline_batched_kernel<KCols, Epi, Evict>;
    static cuda::DeviceCache<bool> carveout;
    (void)carveout.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    launch_dense(fn, grid, 128, 0, 1, false, use_pdl, stream, w, m_total, 0u, epi);
}

template <class Epi, l2::Evict Evict>
void launch_q8_split_small_k_inline_batched(const weights::Dense& w, int m_total, bool use_pdl,
                                            cudaStream_t stream, Epi epi) {
    switch (w.cols) {
        case 512:
            launch_q8_split_small_k_inline_batched_cols<512, Epi, Evict>(w, m_total, use_pdl,
                                                                         stream, epi);
            break;
        case 256:
            launch_q8_split_small_k_inline_batched_cols<256, Epi, Evict>(w, m_total, use_pdl,
                                                                         stream, epi);
            break;
        case 128:
            launch_q8_split_small_k_inline_batched_cols<128, Epi, Evict>(w, m_total, use_pdl,
                                                                         stream, epi);
            break;
        default:
            SEPPIA_CHECK(false, "dense: unsupported inline small-k cols");
    }
}

template <class Epi, bool Gather>
void launch_tile_format_batched(const weights::Dense& w, int m_total, int sms, bool use_pdl,
                                bool use_l2, cudaStream_t stream, Epi epi) {
    if constexpr (!Gather) {
        if (supports_inline_small_k_q8_split(w, m_total)) {
#if SEPPIA_L2_HINTS
            if (use_l2) {
                launch_q8_split_small_k_inline_batched<Epi, l2::Evict::first>(w, m_total, use_pdl,
                                                                              stream, epi);
                return;
            }
#endif
            launch_q8_split_small_k_inline_batched<Epi, l2::Evict::none>(w, m_total, use_pdl,
                                                                         stream, epi);
            return;
        }
    }
    if (dp4a_eligible(w)) {
        const int nblocks = w.cols >> 5;
        const int m_padded = ((m_total + 7) / 8) * 8;
        const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
        const dim3 qgrid(static_cast<unsigned>((m_padded * nblocks + 3) / 4));
        if (q8_1_needs_sum(w.format)) {
            quantize_x_q8_1_batched_kernel<true, Epi>
                <<<qgrid, 128, 0, stream>>>(m_total, m_padded, w.cols, nblocks, q8.qs, q8.ds, epi);
        } else {
            quantize_x_q8_1_batched_kernel<false, Epi>
                <<<qgrid, 128, 0, stream>>>(m_total, m_padded, w.cols, nblocks, q8.qs, q8.ds, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_dp4a_gemv_batched<Epi, Gather>(w, m_total, q8, sms, use_pdl, use_l2, stream, epi);
        return;
    }

    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    dispatch_quant_format(w.format, "dense: unsupported tile format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_tile_batched_kernel<k_fmt, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, m_total, 0u, epi);
    });
}

template <weights::DenseFormat Fmt, int K, int MaxTiles, int SplitK, int Uq, class Epi, bool Gather,
          l2::Evict Evict>
void launch_gemv_typed_tiles(const weights::Dense& w, int m_total, bool use_pdl, Stream stream,
                             Epi epi) {
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const int32_t* rm = w.row_map;
    const int rows = w.rows;

    if constexpr (Epi::k_allow_splitk && !Gather &&
                  (K == 2048 || K == 4096 || K == 8192 || K == 10240)) {
        const int n_tiles = (rows + 15) / 16;
        const int max_tiles = (K == 2048) ? 16 : k_q8_splitk_max_tiles;
        if (n_tiles <= max_tiles) {
            constexpr int k_gsk = 8;
            constexpr int k_wsk = (K == 8192) ? 8 : ((K == 4096 || K == 2048) ? 4 : 2);
            constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
            constexpr int k_ks = K / (k_gsk * k_wsk);
            constexpr int k_u = (MaxTiles >= 8)               ? 1
                                : (k_ks % (k_span * 2) == 0) ? 2
                                                             : 1;
            const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
            const dim3 grid(static_cast<unsigned>(n_tiles), 8u);
            launch_dense(
                gemv_mma_grid_splitk_batched_kernel<Fmt, K, MaxTiles, k_wsk, k_gsk, k_u, Epi,
                                                    Evict>,
                grid, 32 * k_wsk, 0, 1, false, false, stream, wp, sc, rows, m_total,
                q8.split_partial, q8.split_done, 0u, epi);
            return;
        }
    }

    constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_cap = (MaxTiles >= 8) ? 1 : 2;
    constexpr int k_u_pref =
        ((Fmt == weights::DenseFormat::bf16 ? k_mma_u_bf16 : Uq) < k_u_cap)
            ? (Fmt == weights::DenseFormat::bf16 ? k_mma_u_bf16 : Uq)
            : k_u_cap;
    constexpr int k_ks = K / SplitK;
    constexpr int k_u = (k_ks % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (k_ks % (k_span * 2) == 0 && k_u_cap >= 2) ? 2
                                                                     : 1;
    const dim3 blocks(static_cast<unsigned>((rows + 15) / 16));
    launch_dense(gemv_mma_batched_kernel<Fmt, K, MaxTiles, SplitK, k_u, Epi, Gather, Evict>,
                 blocks, 32 * SplitK, 0, 1, false, use_pdl, stream, wp, sc, rows, m_total, 0u, epi,
                 rm);
}

template <weights::DenseFormat Fmt, int K, int SplitK, int Uq, class Epi, bool Gather,
          l2::Evict Evict>
void launch_gemv_typed_batched(const weights::Dense& w, int m_total, bool use_pdl, Stream stream,
                               Epi epi) {
    if (m_total <= 16) {
        launch_gemv_typed_tiles<Fmt, K, 2, SplitK, Uq, Epi, Gather, Evict>(w, m_total, use_pdl,
                                                                           stream, epi);
    } else if (m_total <= 32) {
        launch_gemv_typed_tiles<Fmt, K, 4, SplitK, Uq, Epi, Gather, Evict>(w, m_total, use_pdl,
                                                                           stream, epi);
    } else {
        launch_gemv_typed_tiles<Fmt, K, 8, SplitK, Uq, Epi, Gather, Evict>(w, m_total, use_pdl,
                                                                           stream, epi);
    }
}

template <weights::DenseFormat Fmt, int K, int SplitK, int Uq, class Epi, bool Gather>
void dispatch_gemv_evict_batched(const weights::Dense& w, int m_total, bool use_pdl, bool use_l2,
                                 Stream stream, Epi epi) {
    if (use_l2) {
        launch_gemv_typed_batched<Fmt, K, SplitK, Uq, Epi, Gather, l2::Evict::first>(
            w, m_total, use_pdl, stream, epi);
    } else {
        launch_gemv_typed_batched<Fmt, K, SplitK, Uq, Epi, Gather, l2::Evict::none>(
            w, m_total, use_pdl, stream, epi);
    }
}

template <int K, int SplitK, int Uq, class Epi, bool Gather>
void dispatch_gemv_batched(const weights::Dense& w, int m_total, const gpu::Facts& facts,
                           bool use_pdl, bool use_l2, Stream stream, Epi epi) {
    SEPPIA_CHECK(m_total > k_max_decode_m && m_total <= k_max_batched_decode_m,
                 "dense: m must be in 1..64");
    if (w.format == weights::DenseFormat::fp8) {
        (void)facts;
        dispatch_gemv_evict_batched<weights::DenseFormat::fp8, K, SplitK, Uq, Epi, Gather>(
            w, m_total, use_pdl, use_l2, stream, epi);
    } else if (w.format == weights::DenseFormat::int8) {
        (void)facts;
        dispatch_gemv_evict_batched<weights::DenseFormat::int8, K, SplitK, Uq, Epi, Gather>(
            w, m_total, use_pdl, use_l2, stream, epi);
    } else if (w.format == weights::DenseFormat::bf16) {
        (void)facts;
        dispatch_gemv_evict_batched<weights::DenseFormat::bf16, K, SplitK, Uq, Epi, Gather>(
            w, m_total, use_pdl, use_l2, stream, epi);
    } else {
        launch_tile_format_batched<Epi, Gather>(w, m_total, facts.sms, use_pdl, use_l2, stream,
                                                epi);
    }
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool Gather,
          bool AllowInt8TcHint, class Make>
void dispatch_gemv_impl(const weights::Dense& w, int m, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream, Make make) {
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if constexpr (Epi<1>::k_inputs == 1 && Epi<1>::k_scatter) {
        if (m > k_max_decode_m) {
            dispatch_gemv_batched<K, SplitK, Uq, Epi<1>, Gather>(
                w, m, facts, use_pdl, use_l2, stream, make(std::integral_constant<int, 1>{}));
            return;
        }
    }
    dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        dispatch_gemv_m<K, MM, Block, SplitK, Uq, Epi, Gather, AllowInt8TcHint>(
            w, facts, paths, use_pdl, use_l2, stream, make(mc));
    });
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool AllowInt8TcHint,
          class Make>
void dispatch_gemv(const weights::Dense& w, int m, const gpu::Facts& facts,
                   const gpu::Paths& paths, Stream stream, Make make) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, decltype(gather_tag)::value, AllowInt8TcHint>(
            w, m, facts, paths, stream, make);
    });
}

template <weights::DenseFormat Fmt, int K, l2::Evict Evict>
void launch_gemv_topk(const uint8_t* w, const float* scales, const __nv_bfloat16* x,
                      const int32_t* row_map, int valid_rows, int m, int top_k, int32_t row_offset,
                      const GemvTopkPenalty* pen, int n_blocks, bool use_pdl, Stream stream,
                      float* stage_vals, int32_t* stage_ids) {
    constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_pref = (Fmt == weights::DenseFormat::bf16) ? k_mma_u_bf16 : k_mma_u_q_proj;
    constexpr int k_u = (K % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (K % (k_span * 4) == 0)      ? 4
                        : (K % (k_span * 2) == 0)      ? 2
                                                       : 1;
    const bool with_pen = (pen != nullptr && pen->state != nullptr);
    const uint32_t* pen_state = with_pen ? pen->state : nullptr;
    const int32_t* pen_draft = with_pen ? pen->draft_tokens : nullptr;
    const float* pen_params = with_pen ? pen->params_dev : nullptr;
    const float pen_rep = with_pen ? pen->repetition : 1.0f;
    const float pen_inv_rep = (pen_rep != 1.0f) ? (1.0f / pen_rep) : 1.0f;
    const float pen_freq = with_pen ? pen->frequency : 0.0f;
    const float pen_pres = with_pen ? pen->presence : 0.0f;
    if (with_pen) {
        launch_dense(gemv_topk_kernel<Fmt, K, k_u, true, Evict>,
                     dim3(static_cast<unsigned>(n_blocks)), 128, 0, 1, false, use_pdl, stream, w,
                     scales, x, row_map, valid_rows, m, top_k, row_offset, pen_state, pen_draft,
                     pen_params, pen_rep, pen_inv_rep, pen_freq, pen_pres, 0u, stage_vals,
                     stage_ids);
    } else {
        launch_dense(gemv_topk_kernel<Fmt, K, k_u, false, Evict>,
                     dim3(static_cast<unsigned>(n_blocks)), 128, 0, 1, false, use_pdl, stream, w,
                     scales, x, row_map, valid_rows, m, top_k, row_offset, pen_state, pen_draft,
                     pen_params, pen_rep, pen_inv_rep, pen_freq, pen_pres, 0u, stage_vals,
                     stage_ids);
    }
}

template <int K, l2::Evict Evict>
void dispatch_gemv_topk_fmt(const weights::Dense& w, const __nv_bfloat16* x, int valid_rows, int m,
                            int top_k, int32_t row_offset, const GemvTopkPenalty* pen, int n_blocks,
                            bool use_pdl, Stream stream, float* stage_vals, int32_t* stage_ids) {
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    switch (w.format) {
        case weights::DenseFormat::bf16:
            launch_gemv_topk<weights::DenseFormat::bf16, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, row_offset, pen, n_blocks, use_pdl,
                stream, stage_vals, stage_ids);
            break;
        case weights::DenseFormat::fp8:
            launch_gemv_topk<weights::DenseFormat::fp8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, row_offset, pen, n_blocks, use_pdl,
                stream, stage_vals, stage_ids);
            break;
        case weights::DenseFormat::int8:
            launch_gemv_topk<weights::DenseFormat::int8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, row_offset, pen, n_blocks, use_pdl,
                stream, stage_vals, stage_ids);
            break;
        default:
            SEPPIA_CHECK(false, "dense::gemv_topk: unsupported weight format");
    }
}

template <int M, bool TopK1, bool WithPenalty, l2::Evict Evict>
void launch_gemv_topk_q8_split_impl(const weights::Dense& w, int valid_rows, int top_k,
                                    int32_t row_offset, const Q8ScratchDev& q8,
                                    const uint32_t* pen_state, const int32_t* pen_draft,
                                    const float* pen_params, float pen_rep, float pen_inv_rep,
                                    float pen_freq, float pen_pres, int n_blocks, bool use_pdl,
                                    Stream stream, float* stage_vals, int32_t* stage_ids) {
    launch_dense(gemv_mma_q8_split_topk_kernel<M, TopK1, WithPenalty, Evict>,
                 dim3(static_cast<unsigned>(n_blocks)), 128, 0, 1, false, use_pdl, stream, w,
                 valid_rows, top_k, row_offset, q8.qs, q8.ds, pen_state, pen_draft, pen_params,
                 pen_rep, pen_inv_rep, pen_freq, pen_pres, 0u, stage_vals, stage_ids);
}

template <int M, l2::Evict Evict>
void launch_gemv_topk_q8_split_m(const weights::Dense& w, int valid_rows, int top_k,
                                 int32_t row_offset, const Q8ScratchDev& q8,
                                 const GemvTopkPenalty* pen, int n_blocks, bool use_pdl,
                                 Stream stream, float* stage_vals, int32_t* stage_ids) {
    const bool with_pen = (pen != nullptr && pen->state != nullptr);
    const uint32_t* pen_state = with_pen ? pen->state : nullptr;
    const int32_t* pen_draft = with_pen ? pen->draft_tokens : nullptr;
    const float* pen_params = with_pen ? pen->params_dev : nullptr;
    const float pen_rep = with_pen ? pen->repetition : 1.0f;
    const float pen_inv_rep = (pen_rep != 1.0f) ? (1.0f / pen_rep) : 1.0f;
    const float pen_freq = with_pen ? pen->frequency : 0.0f;
    const float pen_pres = with_pen ? pen->presence : 0.0f;
    if (top_k == 1) {
        if (with_pen) {
            launch_gemv_topk_q8_split_impl<M, true, true, Evict>(
                w, valid_rows, top_k, row_offset, q8, pen_state, pen_draft, pen_params, pen_rep,
                pen_inv_rep, pen_freq, pen_pres, n_blocks, use_pdl, stream, stage_vals, stage_ids);
        } else {
            launch_gemv_topk_q8_split_impl<M, true, false, Evict>(
                w, valid_rows, top_k, row_offset, q8, pen_state, pen_draft, pen_params, pen_rep,
                pen_inv_rep, pen_freq, pen_pres, n_blocks, use_pdl, stream, stage_vals, stage_ids);
        }
    } else if (with_pen) {
        launch_gemv_topk_q8_split_impl<M, false, true, Evict>(
            w, valid_rows, top_k, row_offset, q8, pen_state, pen_draft, pen_params, pen_rep,
            pen_inv_rep, pen_freq, pen_pres, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    } else {
        launch_gemv_topk_q8_split_impl<M, false, false, Evict>(
            w, valid_rows, top_k, row_offset, q8, pen_state, pen_draft, pen_params, pen_rep,
            pen_inv_rep, pen_freq, pen_pres, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    }
}

template <l2::Evict Evict>
void dispatch_gemv_topk_q8_split(const weights::Dense& w, int valid_rows, int m, int top_k,
                                 int32_t row_offset, const Q8ScratchDev& q8,
                                 const GemvTopkPenalty* pen, int n_blocks, bool use_pdl,
                                 Stream stream, float* stage_vals, int32_t* stage_ids) {
    dispatch_m(m, "dense::gemv_topk: m must be in 1..8", [&](auto mc) {
        launch_gemv_topk_q8_split_m<std::decay_t<decltype(mc)>::value, Evict>(
            w, valid_rows, top_k, row_offset, q8, pen, n_blocks, use_pdl, stream, stage_vals,
            stage_ids);
    });
}

}

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(xin_bf16 && segments && out && nseg > 0, "dense::proj: invalid argument");
    validate_dense(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        return ProjEpi<MM>{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_proj_splitk, k_mma_u_q_proj, ProjEpi, true>(w, m, facts, paths,
                                                                          stream, make);
}

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv: w.rows must be 2304");
    validate_dense(w, 3072, false);
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int MM = decltype(mc)::value;
            return ConvEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                               conv_hist};
        });
}

void proj_conv_tree(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                    float* conv_state, float* out, float* conv_hist, const uint8_t* tree_mask,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    if (tree_mask == nullptr || m == 1) {
        proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv_tree: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv_tree: w.rows must be 2304");
    validate_dense(w, 3072, false);
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvTreeEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int MM = decltype(mc)::value;
            return ConvTreeEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state,
                                   out, conv_hist, tree_mask};
        });
}

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && out, "dense::head: null argument");
    validate_dense(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        return HeadEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_head_splitk, k_mma_u_q_proj, HeadEpi, false>(w, m, facts, paths,
                                                                           stream, make);
}

bool supports_gemv(const weights::Dense& w, int rows) noexcept {
    if (rows <= 0 || rows > k_max_batched_decode_m) return false;
    const bool native = w.format == weights::DenseFormat::bf16 ||
                        w.format == weights::DenseFormat::fp8 ||
                        w.format == weights::DenseFormat::int8;
    if (!native) return true;
    return w.cols == 128 || w.cols == 256 || w.cols == 512 || w.cols == 1024 ||
           w.cols == 2048 || w.cols == 2304 || w.cols == 3072 || w.cols == 4096 ||
           w.cols == 6144 || w.cols == 6912 || w.cols == 8192 || w.cols == 9216 ||
           w.cols == 10240;
}

namespace {

template <int M>
void launch_gemv_tile(const weights::Dense& w, const void* x_bf16, float* out_f32,
                      uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2, cudaStream_t stream,
                      DenseEpilogue epi) {
    GemvEpi<M> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16, epi};
    if (w.row_map != nullptr) {
        launch_tile_format<M, GemvEpi<M>, true>(w, sms, use_pdl, use_l2, stream, ge);
    } else {
        launch_tile_format<M, GemvEpi<M>, false>(w, sms, use_pdl, use_l2, stream, ge);
    }
}

void launch_gemv_tile_batched(const weights::Dense& w, int m_total, const void* x_bf16,
                              float* out_f32, uint16_t* out_bf16, int sms, bool use_pdl,
                              bool use_l2, cudaStream_t stream, DenseEpilogue epi) {
    SEPPIA_CHECK(m_total > k_max_decode_m && m_total <= k_max_batched_decode_m,
                 "dense::gemv: m must be in 1..64");
    GemvEpi<1> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16, epi};
    if (w.row_map != nullptr) {
        launch_tile_format_batched<GemvEpi<1>, true>(w, m_total, sms, use_pdl, use_l2, stream, ge);
    } else {
        launch_tile_format_batched<GemvEpi<1>, false>(w, m_total, sms, use_pdl, use_l2, stream, ge);
    }
}

template <int M>
void launch_dp4a_gemv_prepared(const weights::Dense& w, const Q8ScratchDev& q8, const void* x_bf16,
                               uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2,
                               cudaStream_t stream) {
    GemvEpi<M> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, nullptr, out_bf16,
                  DenseEpilogue{}};
    if (w.row_map != nullptr) {
        launch_dp4a_gemv<M, GemvEpi<M>, true>(w, q8, sms, use_pdl, use_l2, stream, ge);
    } else {
        launch_dp4a_gemv<M, GemvEpi<M>, false>(w, q8, sms, use_pdl, use_l2, stream, ge);
    }
}

void launch_dp4a_gemv_prepared_batched(const weights::Dense& w, int m_total,
                                       const Q8ScratchDev& q8, const void* x_bf16,
                                       uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2,
                                       cudaStream_t stream) {
    GemvEpi<1> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, nullptr, out_bf16,
                  DenseEpilogue{}};
    if (w.row_map != nullptr) {
        launch_dp4a_gemv_batched<GemvEpi<1>, true>(w, m_total, q8, sms, use_pdl, use_l2, stream,
                                                   ge);
    } else {
        launch_dp4a_gemv_batched<GemvEpi<1>, false>(w, m_total, q8, sms, use_pdl, use_l2, stream,
                                                    ge);
    }
}

void run_gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out_f32,
              uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
              DenseEpilogue epi = {}) {
    SEPPIA_CHECK(x_bf16 && (out_f32 || out_bf16), "dense::gemv: null argument");
    SEPPIA_CHECK(epi.kind == DenseEpilogueKind::none || out_bf16 != nullptr,
                 "dense::gemv: epilogue requires bf16 output");
    validate_dense(w, k, true);
    auto make = [&](auto mc) {
        constexpr int MM = std::decay_t<decltype(mc)>::value;
        return GemvEpi<MM>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16,
                           epi};
    };
    if (k == 128) {
        dispatch_gemv<128, 0, 2, 1, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 256) {
        dispatch_gemv<256, 256, 2, 2, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 512) {
        dispatch_gemv<512, 256, 2, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 1024) {
        dispatch_gemv<1024, 256, 4, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2048) {
        dispatch_gemv<2048, 256, 4, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2304) {
        dispatch_gemv<2304, 256, k_proj_splitk, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths,
                                                                                stream, make);
    } else if (k == 3072) {
        dispatch_gemv<3072, 32, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 4096) {
        dispatch_gemv<4096, 0, 16, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 6144) {
        dispatch_gemv<6144, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 6912) {
        dispatch_gemv<6912, 0, 12, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 8192) {
        dispatch_gemv<8192, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 9216) {
        dispatch_gemv<9216, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 10240) {
        dispatch_gemv<10240, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else {
        SEPPIA_CHECK(w.format != weights::DenseFormat::bf16 &&
                         w.format != weights::DenseFormat::fp8 &&
                         w.format != weights::DenseFormat::int8,
                     "dense::gemv: unsupported native k");
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        if (m > k_max_decode_m) {
            launch_gemv_tile_batched(w, m, x_bf16, out_f32, out_bf16, facts.sms, use_pdl, use_l2,
                                     stream, epi);
            return;
        }
        dispatch_m(m, "dense::gemv: m must be in 1..8", [&](auto mc) {
            launch_gemv_tile<std::decay_t<decltype(mc)>::value>(w, x_bf16, out_f32, out_bf16,
                                                                facts.sms, use_pdl, use_l2, stream,
                                                                epi);
        });
    }
}

}

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, out, nullptr, facts, paths, stream);
}

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
               DenseEpilogue epi) {
    run_gemv(x_bf16, m, k, w, nullptr, static_cast<uint16_t*>(out_bf16), facts, paths, stream, epi);
}

void ensure_q8_scratch(Stream stream) {
    (void)q8_scratch_for_stream(stream);
}

Q8Scratch q8_1_scratch() {
    const Q8ScratchDev q8 = q8_scratch_for_stream(nullptr);
    return Q8Scratch{q8.qs, reinterpret_cast<float*>(q8.ds)};
}

Q8Scratch q8_1_scratch(Stream stream) {
    const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
    return Q8Scratch{q8.qs, reinterpret_cast<float*>(q8.ds)};
}

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_q8_max_m && dp4a_eligible(w);
}

bool supports_inline_small_k_q8_split(const weights::Dense& w, int m) noexcept {
    if (m < 1 || m > k_q8_max_m || w.format != weights::DenseFormat::q8_0 || w.data == nullptr ||
        w.scales == nullptr || w.rows <= 0 || w.row_map != nullptr) {
        return false;
    }
    if (w.cols != 512 && w.cols != 256 && w.cols != 128) return false;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) return false;
    const std::uintptr_t scale_align = (m <= 2) ? 3u : ((w.cols == 128) ? 7u : 15u);
    return (reinterpret_cast<std::uintptr_t>(w.scales) & scale_align) == 0u;
}

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr, "dense::prepare_q8_1: null input");
    SEPPIA_CHECK(m >= 1 && m <= k_q8_max_m, "dense::prepare_q8_1: m must be in 1..64");
    SEPPIA_CHECK(cols > 0 && (cols & 255) == 0 && (cols >> 5) <= k_q8_max_blocks,
                 "dense::prepare_q8_1: invalid cols");
    const int nblocks = cols >> 5;
    const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (m > k_max_decode_m) {
        const int m_padded = ((m + 7) / 8) * 8;
        const dim3 qgrid(static_cast<unsigned>((m_padded * nblocks + 3) / 4));
        if (needs_sum) {
            quantize_x_q8_1_flat_batched_kernel<true>
                <<<qgrid, 128, 0, stream>>>(xp, m, m_padded, cols, nblocks, q8.qs, q8.ds);
        } else {
            quantize_x_q8_1_flat_batched_kernel<false>
                <<<qgrid, 128, 0, stream>>>(xp, m, m_padded, cols, nblocks, q8.qs, q8.ds);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    dispatch_m(m, "dense::prepare_q8_1: m must be in 1..8", [&](auto mc) {
        constexpr int MM = std::decay_t<decltype(mc)>::value;
        if (needs_sum) {
            quantize_x_q8_1_flat_kernel<MM, true>
                <<<qgrid, 128, 0, stream>>>(xp, cols, nblocks, q8.qs, q8.ds);
        } else {
            quantize_x_q8_1_flat_kernel<MM, false>
                <<<qgrid, 128, 0, stream>>>(xp, cols, nblocks, q8.qs, q8.ds);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream) {
    if (!can_prepare_q8_1(w, m) || w.cols != cols) {
        gemv_bf16(x_bf16, m, cols, w, out_bf16, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_bf16_prepared: null output");
    validate_dense(w, cols, true);
    const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (m > k_max_decode_m) {
        launch_dp4a_gemv_prepared_batched(w, m, q8, x_bf16, static_cast<uint16_t*>(out_bf16),
                                          facts.sms, use_pdl, use_l2, stream);
        return;
    }
    dispatch_m(m, "dense::gemv_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_dp4a_gemv_prepared<std::decay_t<decltype(mc)>::value>(
            w, q8, x_bf16, static_cast<uint16_t*>(out_bf16), facts.sms, use_pdl, use_l2, stream);
    });
}

bool supports_gemv_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                          int m) noexcept {
    return m >= 1 && m <= k_q8_max_m && dp4a_eligible(w_gate) && dp4a_eligible(w_up) &&
           w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           w_gate.row_map == nullptr && w_up.row_map == nullptr;
}

void gemv_swiglu_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w_gate,
                               const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream) {
    (void)x_bf16;
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_swiglu_bf16_prepared: null output");
    SEPPIA_CHECK(supports_gemv_swiglu(w_gate, w_up, m) && w_gate.cols == cols,
                 "dense::gemv_swiglu_bf16_prepared: unsupported weights");
    validate_dense(w_gate, cols, false);
    validate_dense(w_up, cols, false);
    const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(out_bf16);
    const int nchunks = cols >> 8;
    const int target = (facts.sms > 0 ? facts.sms : 82) * 4;
    if (m > k_max_decode_m) {
        launch_swiglu_dp4a_batched(w_gate, w_up, m, q8, out_u16, target, nchunks, use_pdl, use_l2,
                                   stream);
        return;
    }
    dispatch_m(m, "dense::gemv_swiglu_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_swiglu_dp4a<std::decay_t<decltype(mc)>::value>(w_gate, w_up, q8, out_u16, target,
                                                              nchunks, use_pdl, use_l2, stream);
    });
}

bool supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept {
    if (m <= 0 || m > k_max_decode_m) return false;
    if (top_k <= 0 || top_k > k_gemv_topk_max_k) return false;
    if (w.format == weights::DenseFormat::q8_0) {
        return w.data != nullptr && w.scales != nullptr && (w.cols > 0) &&
               ((w.cols % 512) == 0) && ((w.cols >> 5) <= k_q8_max_blocks) &&
               ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) &&
               ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u);
    }
    const bool native = w.format == weights::DenseFormat::bf16 ||
                        w.format == weights::DenseFormat::fp8 ||
                        w.format == weights::DenseFormat::int8;
    return native && (w.cols == k_head_hidden || w.cols == 2048);
}

void gemv_topk(const void* x_bf16, int m, int k, const weights::Dense& w, int valid_rows, int top_k,
               float* stage_vals, int32_t* stage_ids, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream, int32_t row_offset,
               const GemvTopkPenalty* penalty) {
    SEPPIA_CHECK(x_bf16 && stage_vals && stage_ids, "dense::gemv_topk: null argument");
    SEPPIA_CHECK(supports_gemv_topk(w, m, top_k) && k == w.cols,
                 "dense::gemv_topk: unsupported shape or format");
    SEPPIA_CHECK(valid_rows >= 1 && valid_rows <= w.rows,
                 "dense::gemv_topk: invalid valid_rows");
    validate_dense(w, k, true);
    const int n_blocks = gemv_topk_blocks(valid_rows);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (w.format == weights::DenseFormat::q8_0) {
        prepare_q8_1(x_bf16, m, k, false, stream);
        const Q8ScratchDev q8 = q8_scratch_for_stream(stream);
        if (use_l2) {
            dispatch_gemv_topk_q8_split<l2::Evict::first>(w, valid_rows, m, top_k, row_offset, q8,
                                                          penalty, n_blocks, use_pdl, stream,
                                                          stage_vals, stage_ids);
        } else {
            dispatch_gemv_topk_q8_split<l2::Evict::none>(w, valid_rows, m, top_k, row_offset, q8,
                                                         penalty, n_blocks, use_pdl, stream,
                                                         stage_vals, stage_ids);
        }
        return;
    }
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (k == 2048) {
        if (use_l2) {
            dispatch_gemv_topk_fmt<2048, l2::Evict::first>(w, xp, valid_rows, m, top_k, row_offset,
                                                           penalty, n_blocks, use_pdl, stream,
                                                           stage_vals, stage_ids);
        } else {
            dispatch_gemv_topk_fmt<2048, l2::Evict::none>(w, xp, valid_rows, m, top_k, row_offset,
                                                          penalty, n_blocks, use_pdl, stream,
                                                          stage_vals, stage_ids);
        }
    } else if (use_l2) {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::first>(
            w, xp, valid_rows, m, top_k, row_offset, penalty, n_blocks, use_pdl, stream, stage_vals,
            stage_ids);
    } else {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::none>(
            w, xp, valid_rows, m, top_k, row_offset, penalty, n_blocks, use_pdl, stream, stage_vals,
            stage_ids);
    }
}

}
