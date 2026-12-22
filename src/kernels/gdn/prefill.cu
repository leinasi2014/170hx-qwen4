#include "kernels/common/mma.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/math.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_chunk16 = 16;
constexpr int k_v_tile = 32;
constexpr int k_threads = 128;
constexpr int k_prep_threads = 256;
constexpr int k_kp = k_head_dim + 8;
constexpr int k_pp = k_chunk + 8;
constexpr int k_k_exp = 14;
constexpr int k_q_exp = 17;
constexpr int k_k16_exp = 6;
constexpr int k_q16_exp = 9;

struct alignas(16) ChunkQk16 {
    uint16_t k[k_chunk16 * k_head_dim];
    uint16_t q[k_chunk16 * k_head_dim];
};
static_assert(sizeof(ChunkQk16) == 8192u);

struct alignas(16) ChunkCtrl16 {
    uint4 t_frag[2][32];
    uint4 p_frag[2][32];
    float beta[k_chunk16];
    float exp_cg[k_chunk16];
    float exp_dec[k_chunk16];
    float chunk_decay;
    float pad[3];
};
static_assert(sizeof(ChunkCtrl16) == 2256u);
static_assert((sizeof(ChunkCtrl16) & 15u) == 0u);

struct alignas(16) PrepSmem16 {
    uint16_t k_f16[k_chunk16 * k_head_dim];
    uint16_t q_f16[k_chunk16 * k_head_dim];
    float raw_kk[k_chunk16][k_chunk16 + 1];
    float raw_qk[k_chunk16][k_chunk16 + 1];
    float t_mat[4][k_chunk16][k_chunk16 + 1];
    float ss[2][k_chunk16][4];
};
static_assert(sizeof(PrepSmem16) <= 16 * 1024);

template <int k_dv>
struct alignas(128) ScanRingSmem {
    static constexpr int k_stages = 4;
    ChunkQk16 qk[k_stages];
    ChunkCtrl16 ctrl[k_stages];
    __nv_bfloat16 v[k_stages][k_chunk16][k_dv];
    uint64_t full[k_stages];
    uint64_t empty[k_stages];
};
// Keeps 2 CTAs/SM resident within 98 KiB (<= 164 KiB GA100 SMEM).
static_assert(sizeof(ScanRingSmem<16>) * 2 <= 98 * 1024);
static_assert(sizeof(ScanRingSmem<32>) * 2 <= 98 * 1024);

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_addr(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count) : "memory");
#else
    (void)bar;
    (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_cp_async(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_addr(bar);
    asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];" :: "r"(addr) : "memory");
#else
    (void)bar;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_cp_async_noinc(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_addr(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(addr) : "memory");
#else
    (void)bar;
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_addr(bar);
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(addr) : "memory");
#else
    (void)bar;
#endif
}

// sm_80 uses mbarrier.test_wait.parity; sm_90+ uses try_wait.parity.acquire.
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t addr = smem_addr(bar);
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "L_mb_wait_%=:\n"
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra L_mb_wait_%=;\n"
                 "}\n"
                 :: "r"(addr), "r"(parity)
                 : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_addr(bar);
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "L_mb_wait_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
                 "@!p bra L_mb_wait_%=;\n"
                 "}\n"
                 :: "r"(addr), "r"(parity)
                 : "memory");
#else
    (void)bar;
    (void)parity;
#endif
}

struct alignas(16) PrefillSmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    float v[k_chunk][k_v_tile + 1];
    union {
        struct {
            float a_mat[k_chunk][k_chunk + 1];
            float p_mat[k_chunk][k_chunk + 1];
        } gram;
        struct {
            uint16_t hi[k_v_tile][k_pp];
            uint16_t lo[k_v_tile][k_pp];
        } dd;
    } g;
    float cg[k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float inv_st;
    float inv_sp;
    float inv_sdd[2];
    union {
        struct {
            uint16_t hi[k_chunk][k_kp];
            uint16_t lo[k_chunk][k_kp];
        } q;
        struct {
            float x_red[k_v_tile][k_chunk];
            float qs_red[k_v_tile][k_chunk];
            uint16_t t_hi[k_chunk][k_pp];
            uint16_t t_lo[k_chunk][k_pp];
            uint16_t p_hi[k_chunk][k_pp];
            uint16_t p_lo[k_chunk][k_pp];
        } p2;
    } u;
};

static_assert(sizeof(PrefillSmem) <= 48 * 1024);

__device__ __forceinline__ uint32_t f32_to_tf32_bits(float x) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0,
                                                 uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int fp16_scale_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}

__device__ __forceinline__ float pow2_f32(int e) {
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// 3-pass split FP16 (lo*hi + hi*lo + hi*hi) gives 22-bit mantissa precision on FP16 Tensor Cores.
__device__ __forceinline__ void mma3_f16(float (&c)[4], const uint32_t (&ah)[4],
                                         const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                         uint32_t bl0, uint32_t bl1) {
    mma_m16n8k16_f16(c, al, bh0, bh1);
    mma_m16n8k16_f16(c, ah, bl0, bl1);
    mma_m16n8k16_f16(c, ah, bh0, bh1);
}

__device__ __forceinline__ void pack_reg16x8_tf32_b(const float (&y)[4], int gid, int tig,
                                                    uint32_t& b0_k0, uint32_t& b1_k0,
                                                    uint32_t& b0_k1, uint32_t& b1_k1) {
    const int s0 = (tig << 2) | (gid >> 1);
    const int s1 = ((tig + 4) << 2) | (gid >> 1);
    const bool odd = (gid & 1) != 0;
    const float y0e = __shfl_sync(0xFFFFFFFFu, y[0], s0);
    const float y0o = __shfl_sync(0xFFFFFFFFu, y[1], s0);
    const float y1e = __shfl_sync(0xFFFFFFFFu, y[0], s1);
    const float y1o = __shfl_sync(0xFFFFFFFFu, y[1], s1);
    const float y2e = __shfl_sync(0xFFFFFFFFu, y[2], s0);
    const float y2o = __shfl_sync(0xFFFFFFFFu, y[3], s0);
    const float y3e = __shfl_sync(0xFFFFFFFFu, y[2], s1);
    const float y3o = __shfl_sync(0xFFFFFFFFu, y[3], s1);
    b0_k0 = f32_to_tf32_bits(odd ? y0o : y0e);
    b1_k0 = f32_to_tf32_bits(odd ? y1o : y1e);
    b0_k1 = f32_to_tf32_bits(odd ? y2o : y2e);
    b1_k1 = f32_to_tf32_bits(odd ? y3o : y3e);
}

template <bool k_tiled_heads, bool k_fused_conv, bool k_fused_gates>
__global__ void __launch_bounds__(k_prep_threads, 2)
gdn_prepare_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                   int q_stride, int k_stride, const float* __restrict__ conv_w,
                   const float* __restrict__ conv_state_in, const float* __restrict__ g,
                   const float* __restrict__ beta, const __nv_bfloat16* __restrict__ a_ptr,
                   const __nv_bfloat16* __restrict__ b_ptr, int ba_stride,
                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                   bool a_is_neg_exp, ChunkCtrl16* __restrict__ ctrl_buf,
                   ChunkQk16* __restrict__ qk_buf, int k_heads, int v_heads, int v_per_k,
                   int tokens, int num_chunks, float eps) {
    const int hk = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int chunk_start = c * k_chunk16;
    const int rem = tokens - chunk_start;
    const int valid = rem < k_chunk16 ? rem : k_chunk16;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int is_k = tid >> 7;
    const int d = tid & 127;
    const int half_wid = (tid >> 5) & 3;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;

    __shared__ PrepSmem16 smem;

    float vals[k_chunk16];
    if constexpr (k_fused_conv) {
        (void)k;
        (void)k_stride;
        const int ch = (is_k ? key_dim : 0) + hk * k_head_dim + d;
        const float4 w = detail::load_conv_w4(conv_w, ch);
        float hist[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src_t = chunk_start - 3 + j;
            if (src_t < 0) {
                hist[j] = conv_state_in
                              ? conv_state_in[static_cast<std::size_t>(src_t + 3) * qkv_dim + ch]
                              : 0.0f;
            } else {
                hist[j] = __bfloat162float(q[static_cast<std::size_t>(src_t) * q_stride + ch]);
            }
        }
#pragma unroll
        for (int r = 0; r < k_chunk16; ++r) {
            float v = 0.0f;
            if (r < valid) {
                const float xt =
                    __bfloat162float(q[static_cast<std::size_t>(chunk_start + r) * q_stride + ch]);
                const float acc =
                    fmaf(w.w, xt, fmaf(w.z, hist[2], fmaf(w.y, hist[1], w.x * hist[0])));
                v = detail::silu_f32(acc);
                hist[0] = hist[1];
                hist[1] = hist[2];
                hist[2] = xt;
            }
            vals[r] = v;
            const float wss = warp_reduce_sum(v * v);
            if (lane == 0) smem.ss[is_k][r][half_wid] = wss;
        }
    } else {
        (void)conv_w;
        (void)conv_state_in;
        (void)qkv_dim;
        const __nv_bfloat16* const src = is_k ? k : q;
        const int stride = is_k ? k_stride : q_stride;
        const std::size_t head_col = static_cast<std::size_t>(hk) * k_head_dim + d;
#pragma unroll
        for (int r = 0; r < k_chunk16; ++r) {
            const float v = (r < valid)
                                ? __bfloat162float(
                                      src[static_cast<std::size_t>(chunk_start + r) * stride +
                                          head_col])
                                : 0.0f;
            vals[r] = v;
            const float wss = warp_reduce_sum(v * v);
            if (lane == 0) smem.ss[is_k][r][half_wid] = wss;
        }
    }
    __syncthreads();

    const float extra = is_k ? pow2_f32(k_k16_exp)
                             : (rsqrtf(static_cast<float>(k_head_dim)) * pow2_f32(k_q16_exp));
    uint16_t* const smem_dst = is_k ? smem.k_f16 : smem.q_f16;
    const int c8 = d >> 3;
    const int sub = d & 7;
#pragma unroll
    for (int r = 0; r < k_chunk16; ++r) {
        const float ss = smem.ss[is_k][r][0] + smem.ss[is_k][r][1] + smem.ss[is_k][r][2] +
                         smem.ss[is_k][r][3];
        const float inv = (r < valid) ? (rsqrtf(ss + eps) * extra) : 0.0f;
        smem_dst[swizzle_chunk<16>(r, c8) + sub] = __half_as_ushort(__float2half_rn(vals[r] * inv));
    }
    __syncthreads();

    ChunkQk16& qk_out = qk_buf[static_cast<std::size_t>(hk) * num_chunks + c];
    reinterpret_cast<uint4*>(qk_out.k)[tid] = reinterpret_cast<const uint4*>(smem.k_f16)[tid];
    reinterpret_cast<uint4*>(qk_out.q)[tid] = reinterpret_cast<const uint4*>(smem.q_f16)[tid];

    if (wid < 2) {
        const int a_row_ld = lane & 15;
        const int a_c2 = lane >> 4;
        const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
        const int b_c_ld = (lane >> 3) & 1;
        const uint16_t* const a_src = (wid == 0) ? smem.k_f16 : smem.q_f16;
        const float descale =
            (wid == 0) ? pow2_f32(-2 * k_k16_exp) : pow2_f32(-(k_q16_exp + k_k16_exp));
        float c0[4] = {};
        float c1[4] = {};
#pragma unroll
        for (int kk = 0; kk < k_head_dim / 16; ++kk) {
            uint32_t a[4], b[4];
            ldmatrix_x4(a, a_src + swizzle_chunk<16>(a_row_ld, 2 * kk + a_c2));
            ldmatrix_x4(b, smem.k_f16 + swizzle_chunk<16>(b_row_ld, 2 * kk + b_c_ld));
            mma_m16n8k16_f16(c0, a, b[0], b[1]);
            mma_m16n8k16_f16(c1, a, b[2], b[3]);
        }
        const float* cs[2] = {c0, c1};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int t = gid + 8 * (q_i >> 1);
                const int i = 8 * nt + 2 * tig + (q_i & 1);
                if (wid == 0) {
                    if (i < t) smem.raw_kk[t][i] = cs[nt][q_i] * descale;
                } else if (i <= t) {
                    smem.raw_qk[t][i] = cs[nt][q_i] * descale;
                }
            }
        }
    }
    __syncthreads();

    const int hp = wid >> 1;
    const int is_p = wid & 1;
    for (int pk = 0; pk < v_per_k; pk += 4) {
        if (pk + hp >= v_per_k) break;
        const int h = k_tiled_heads ? ((pk + hp) * k_heads + hk) : (hk * v_per_k + pk + hp);
        float g_val = 0.0f;
        float b_val = 0.0f;
        if constexpr (k_fused_gates) {
            (void)g;
            (void)beta;
            const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
            const float dt_b = dt_bias[h];
            if (lane < valid) {
                const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * ba_stride + h;
                g_val = neg_a * detail::softplus_f32(__bfloat162float(a_ptr[gh]) + dt_b);
                b_val = detail::sigmoid_f32(__bfloat162float(b_ptr[gh]));
            }
        } else {
            (void)a_ptr;
            (void)b_ptr;
            (void)ba_stride;
            (void)a_log;
            (void)dt_bias;
            (void)a_is_neg_exp;
            if (lane < valid) {
                const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * v_heads + h;
                g_val = g[gh];
                b_val = beta[gh];
            }
        }
        float cg = g_val;
#pragma unroll
        for (int off = 1; off < k_chunk16; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
            if (lane >= off && lane < k_chunk16) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
        ChunkCtrl16& dst = ctrl_buf[static_cast<std::size_t>(h) * num_chunks + c];

        if (is_p == 0) {
            if (lane < k_chunk16) {
                dst.beta[lane] = b_val;
                dst.exp_cg[lane] = expf(cg);
                dst.exp_dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
            }
            if (lane == 0) dst.chunk_decay = expf(g_end);

            float tv[k_chunk16];
            tv[0] = (lane == 0) ? 1.0f : 0.0f;
#pragma unroll
            for (int t = 1; t < k_chunk16; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
                const float b_t = __shfl_sync(0xFFFFFFFFu, b_val, t);
                const float a_lane =
                    (lane < t) ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < t; ++j) {
                    acc = fmaf(-__shfl_sync(0xFFFFFFFFu, a_lane, j), tv[j], acc);
                }
                tv[t] = (lane < t) ? acc : ((lane == t) ? 1.0f : 0.0f);
            }
            if (lane < k_chunk16) {
#pragma unroll
                for (int t = 0; t < k_chunk16; ++t) smem.t_mat[hp][t][lane] = tv[t];
            }
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = kk * 8 + tig;
                dst.t_frag[kk][lane] = make_uint4(
                    f32_to_tf32_bits(smem.t_mat[hp][gid][k0]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid + 8][k0]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid][k0 + 4]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid + 8][k0 + 4]));
            }
        } else {
            const float cg_r0 = __shfl_sync(0xFFFFFFFFu, cg, gid);
            const float cg_r1 = __shfl_sync(0xFFFFFFFFu, cg, gid + 8);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int c0 = kk * 8 + tig;
                const int c1 = c0 + 4;
                const float cg_c0 = __shfl_sync(0xFFFFFFFFu, cg, c0);
                const float cg_c1 = __shfl_sync(0xFFFFFFFFu, cg, c1);
                const float p00 = (c0 <= gid) ? (expf(cg_r0 - cg_c0) * smem.raw_qk[gid][c0]) : 0.0f;
                const float p10 =
                    (c0 <= gid + 8) ? (expf(cg_r1 - cg_c0) * smem.raw_qk[gid + 8][c0]) : 0.0f;
                const float p01 = (c1 <= gid) ? (expf(cg_r0 - cg_c1) * smem.raw_qk[gid][c1]) : 0.0f;
                const float p11 =
                    (c1 <= gid + 8) ? (expf(cg_r1 - cg_c1) * smem.raw_qk[gid + 8][c1]) : 0.0f;
                dst.p_frag[kk][lane] =
                    make_uint4(f32_to_tf32_bits(p00), f32_to_tf32_bits(p10), f32_to_tf32_bits(p01),
                               f32_to_tf32_bits(p11));
            }
        }
    }
}

template <int k_dv, class OutT, bool k_tiled_heads, bool k_fused_conv>
__global__ void __launch_bounds__((k_dv / 8 + 1) * 32, 2)
gdn_chunk_kernel(const ChunkQk16* __restrict__ qk_buf, const __nv_bfloat16* __restrict__ v,
                 int v_stride, const float* __restrict__ conv_w,
                 const float* __restrict__ conv_state_in, const ChunkCtrl16* __restrict__ ctrl_buf,
                 const float* state_in, float* state_out, OutT* __restrict__ out, int k_heads,
                 int v_heads, int v_per_k, int tokens, int num_chunks) {
    constexpr int k_cons_warps = k_dv / 8;
    constexpr int k_stages = ScanRingSmem<k_dv>::k_stages;
    constexpr int k_v_vecs = k_chunk16 * (k_dv / 8);

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_dv;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(128) unsigned char raw_smem[];
    auto& smem = *reinterpret_cast<ScanRingSmem<k_dv>*>(raw_smem);

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < k_stages; ++s) {
            mbarrier_init(&smem.full[s], 32u);
            mbarrier_init(&smem.empty[s], static_cast<uint32_t>(k_cons_warps * 32));
        }
    }
    __syncthreads();

    if (wid == k_cons_warps) {
        const bool v_aligned16 =
            ((reinterpret_cast<std::uintptr_t>(v) & 15u) == 0u) && ((v_stride & 7) == 0);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const std::size_t qk_head_base = static_cast<std::size_t>(hk) * num_chunks;
        const std::size_t ctrl_head_base = static_cast<std::size_t>(h) * num_chunks;
        const std::size_t v_head_off = static_cast<std::size_t>(h) * k_head_dim + j0;

#pragma unroll 1
        for (int c = 0; c < num_chunks; ++c) {
            const int st = c & 3;
            if (c >= k_stages) {
                const uint32_t empty_phase = (static_cast<uint32_t>(c >> 2) - 1u) & 1u;
                mbarrier_wait_parity(&smem.empty[st], empty_phase);
            }
            constexpr int k_qk_u4 = static_cast<int>(sizeof(ChunkQk16) / sizeof(uint4));
            constexpr int k_ctrl_u4 = static_cast<int>(sizeof(ChunkCtrl16) / sizeof(uint4));
            static_assert(k_qk_u4 % 32 == 0);
            const auto* qk_src = reinterpret_cast<const uint4*>(&qk_buf[qk_head_base + c]);
            auto* qk_dst = reinterpret_cast<uint4*>(&smem.qk[st]);
#pragma unroll
            for (int i = 0; i < k_qk_u4 / 32; ++i) {
                detail::cp_async_ca16(qk_dst + i * 32 + lane, qk_src + i * 32 + lane);
            }

            const auto* ctrl_src = reinterpret_cast<const uint4*>(&ctrl_buf[ctrl_head_base + c]);
            auto* ctrl_dst = reinterpret_cast<uint4*>(&smem.ctrl[st]);
            constexpr int k_ctrl_full = k_ctrl_u4 / 32;
            constexpr int k_ctrl_rem = k_ctrl_u4 % 32;
#pragma unroll
            for (int i = 0; i < k_ctrl_full; ++i) {
                detail::cp_async_ca16(ctrl_dst + i * 32 + lane, ctrl_src + i * 32 + lane);
            }
            if constexpr (k_ctrl_rem > 0) {
                if (lane < k_ctrl_rem) {
                    detail::cp_async_ca16(ctrl_dst + k_ctrl_full * 32 + lane,
                                          ctrl_src + k_ctrl_full * 32 + lane);
                }
            }

            const int cs = c * k_chunk16;
            const int rem_c = tokens - cs;
            const int val_c = rem_c < k_chunk16 ? rem_c : k_chunk16;
#pragma unroll
            for (int idx = lane; idx < k_v_vecs; idx += 32) {
                const int vr = idx / k_cons_warps;
                const int vc8 = (idx % k_cons_warps) * 8;
                if (v_aligned16) {
                    const int vr_safe = vr < val_c ? vr : 0;
                    cp_async16(&smem.v[st][vr][vc8],
                               v + static_cast<std::size_t>(cs + vr_safe) * v_stride + v_head_off +
                                   vc8,
                               vr < val_c ? 16 : 0);
                } else if (vr < val_c) {
                    const __nv_bfloat16* vrow =
                        v + static_cast<std::size_t>(cs + vr) * v_stride + v_head_off + vc8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) smem.v[st][vr][vc8 + i] = vrow[i];
                } else {
                    *reinterpret_cast<uint4*>(&smem.v[st][vr][vc8]) = zero4;
                }
            }

            // When v uses regular SMEM stores, cp.async.mbarrier.arrive (+1/-1) + __syncwarp +
            // mbarrier.arrive (-1) ensures both async copies and scalar v writes complete.
            if (v_aligned16) {
                mbarrier_arrive_cp_async_noinc(&smem.full[st]);
            } else {
                mbarrier_arrive_cp_async(&smem.full[st]);
                __syncwarp();
                mbarrier_arrive(&smem.full[st]);
            }
        }
        return;
    }

    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int v0 = wid * 8;
    const int vc = 2 * tig;
    const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (state_in) {
            const int kb = 16 * mt + gid;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + vc) * k_head_dim + kb;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + vc + 1) * k_head_dim + kb;
            s[mt][0] = state_in[r0];
            s[mt][1] = state_in[r1];
            s[mt][2] = state_in[r0 + 8];
            s[mt][3] = state_in[r1 + 8];
        } else {
            s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.0f;
        }
    }

    float4 vw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vw1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float prev0 = 0.0f;
    float prev1 = 0.0f;
    if constexpr (k_fused_conv) {
        const int key_dim = k_heads * k_head_dim;
        const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
        const int ch0 = 2 * key_dim + h * k_head_dim + j0 + v0 + vc;
        const int ch1 = ch0 + 1;
        vw0 = detail::load_conv_w4(conv_w, ch0);
        vw1 = detail::load_conv_w4(conv_w, ch1);
        if (conv_state_in != nullptr && gid >= 5) {
            const std::size_t s_row = static_cast<std::size_t>(gid - 5) * qkv_dim;
            prev0 = conv_state_in[s_row + ch0];
            prev1 = conv_state_in[s_row + ch1];
        }
    } else {
        (void)conv_w;
        (void)conv_state_in;
        (void)vw0;
        (void)vw1;
        (void)prev0;
        (void)prev1;
    }

    const int a_row_ld = lane & 15;
    const int a_c2 = lane >> 4;
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_c_ld = (lane >> 3) & 1;

#pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int st = c & 3;
        const uint32_t full_phase = (static_cast<uint32_t>(c) >> 2) & 1u;
        const int chunk_start = c * k_chunk16;
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk16 ? rem : k_chunk16;

        mbarrier_wait_parity(&smem.full[st], full_phase);

        float v_conv[4];
        if constexpr (k_fused_conv) {
            const float p_m3_0 = __shfl_sync(0xFFFFFFFFu, prev0, 5 * 4 + tig);
            const float p_m2_0 = __shfl_sync(0xFFFFFFFFu, prev0, 6 * 4 + tig);
            const float p_m1_0 = __shfl_sync(0xFFFFFFFFu, prev0, 7 * 4 + tig);
            const float p_m3_1 = __shfl_sync(0xFFFFFFFFu, prev1, 5 * 4 + tig);
            const float p_m2_1 = __shfl_sync(0xFFFFFFFFu, prev1, 6 * 4 + tig);
            const float p_m1_1 = __shfl_sync(0xFFFFFFFFu, prev1, 7 * 4 + tig);
            const int col0 = v0 + vc;
            const int col1 = col0 + 1;

            auto ld_v0 = [&](int r) -> float {
                if (r >= 0) return __bfloat162float(smem.v[st][r][col0]);
                return (r == -3) ? p_m3_0 : ((r == -2) ? p_m2_0 : p_m1_0);
            };
            auto ld_v1 = [&](int r) -> float {
                if (r >= 0) return __bfloat162float(smem.v[st][r][col1]);
                return (r == -3) ? p_m3_1 : ((r == -2) ? p_m2_1 : p_m1_1);
            };

            const float x_lo0 = __bfloat162float(smem.v[st][gid][col0]);
            const float x_lo1 = __bfloat162float(smem.v[st][gid][col1]);
            const float x_hi0 = __bfloat162float(smem.v[st][gid + 8][col0]);
            const float x_hi1 = __bfloat162float(smem.v[st][gid + 8][col1]);

            const float a0 = fmaf(
                vw0.w, x_lo0,
                fmaf(vw0.z, ld_v0(gid - 1), fmaf(vw0.y, ld_v0(gid - 2), vw0.x * ld_v0(gid - 3))));
            const float a1 = fmaf(
                vw1.w, x_lo1,
                fmaf(vw1.z, ld_v1(gid - 1), fmaf(vw1.y, ld_v1(gid - 2), vw1.x * ld_v1(gid - 3))));
            const float a2 = fmaf(
                vw0.w, x_hi0,
                fmaf(vw0.z, __bfloat162float(smem.v[st][gid + 7][col0]),
                     fmaf(vw0.y, __bfloat162float(smem.v[st][gid + 6][col0]),
                          vw0.x * __bfloat162float(smem.v[st][gid + 5][col0]))));
            const float a3 = fmaf(
                vw1.w, x_hi1,
                fmaf(vw1.z, __bfloat162float(smem.v[st][gid + 7][col1]),
                     fmaf(vw1.y, __bfloat162float(smem.v[st][gid + 6][col1]),
                          vw1.x * __bfloat162float(smem.v[st][gid + 5][col1]))));
            v_conv[0] = (gid < valid) ? detail::silu_f32(a0) : 0.0f;
            v_conv[1] = (gid < valid) ? detail::silu_f32(a1) : 0.0f;
            v_conv[2] = (gid + 8 < valid) ? detail::silu_f32(a2) : 0.0f;
            v_conv[3] = (gid + 8 < valid) ? detail::silu_f32(a3) : 0.0f;
            prev0 = x_hi0;
            prev1 = x_hi1;
        } else {
            v_conv[0] = __bfloat162float(smem.v[st][gid][v0 + vc]);
            v_conv[1] = __bfloat162float(smem.v[st][gid][v0 + vc + 1]);
            v_conv[2] = __bfloat162float(smem.v[st][gid + 8][v0 + vc]);
            v_conv[3] = __bfloat162float(smem.v[st][gid + 8][v0 + vc + 1]);
        }

        float ms = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            ms = fmaxf(ms, fmaxf(fmaxf(fabsf(s[kk][0]), fabsf(s[kk][1])),
                                 fmaxf(fabsf(s[kk][2]), fabsf(s[kk][3]))));
        }
        const int es = fp16_scale_exp(warp_reduce_max(ms));
        const float sc_s = pow2_f32(es);
        float xt[4] = {};
        float qs[4] = {};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t sh0, sl0, sh1, sl1;
            split_f16x2(s[kk][0] * sc_s, s[kk][1] * sc_s, sh0, sl0);
            split_f16x2(s[kk][2] * sc_s, s[kk][3] * sc_s, sh1, sl1);
            const uint32_t sbh0 = movmatrix_x1(sh0);
            const uint32_t sbh1 = movmatrix_x1(sh1);
            const uint32_t sbl0 = movmatrix_x1(sl0);
            const uint32_t sbl1 = movmatrix_x1(sl1);
            uint32_t ak[4], aq[4];
            const int off = swizzle_chunk<16>(a_row_ld, 2 * kk + a_c2);
            ldmatrix_x4(ak, &smem.qk[st].k[off]);
            ldmatrix_x4(aq, &smem.qk[st].q[off]);
            mma_m16n8k16_f16(xt, ak, sbl0, sbl1);
            mma_m16n8k16_f16(xt, ak, sbh0, sbh1);
            mma_m16n8k16_f16(qs, aq, sbl0, sbl1);
            mma_m16n8k16_f16(qs, aq, sbh0, sbh1);
        }
        const float desc_xt = pow2_f32(-(k_k16_exp + es));
        const float desc_qs = pow2_f32(-(k_q16_exp + es));
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            xt[q_i] *= desc_xt;
            qs[q_i] *= desc_qs;
        }

        const float b0 = smem.ctrl[st].beta[gid];
        const float b1 = smem.ctrl[st].beta[gid + 8];
        const float e0 = smem.ctrl[st].exp_cg[gid];
        const float e1 = smem.ctrl[st].exp_cg[gid + 8];
        const float yt[4] = {
            b0 * fmaf(-e0, xt[0], v_conv[0]),
            b0 * fmaf(-e0, xt[1], v_conv[1]),
            b1 * fmaf(-e1, xt[2], v_conv[2]),
            b1 * fmaf(-e1, xt[3], v_conv[3]),
        };

        uint32_t yb0, yb1, yb2, yb3;
        pack_reg16x8_tf32_b(yt, gid, tig, yb0, yb1, yb2, yb3);
        const uint4 ta0 = smem.ctrl[st].t_frag[0][lane];
        const uint4 ta1 = smem.ctrl[st].t_frag[1][lane];
        float dt[4] = {};
        mma_m16n8k8_tf32(dt, ta0.x, ta0.y, ta0.z, ta0.w, yb0, yb1);
        mma_m16n8k8_tf32(dt, ta1.x, ta1.y, ta1.z, ta1.w, yb2, yb3);

        uint32_t db0, db1, db2, db3;
        pack_reg16x8_tf32_b(dt, gid, tig, db0, db1, db2, db3);
        const uint4 pa0 = smem.ctrl[st].p_frag[0][lane];
        const uint4 pa1 = smem.ctrl[st].p_frag[1][lane];
        float intra[4] = {};
        mma_m16n8k8_tf32(intra, pa0.x, pa0.y, pa0.z, pa0.w, db0, db1);
        mma_m16n8k8_tf32(intra, pa1.x, pa1.y, pa1.z, pa1.w, db2, db3);

        if (gid < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + gid) * v_heads + h) * k_head_dim + j0 + v0 +
                vc;
            detail::store_out_pair<OutT>(out + base0, fmaf(e0, qs[0], intra[0]),
                                         fmaf(e0, qs[1], intra[1]));
        }
        if (gid + 8 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + gid + 8) * v_heads + h) * k_head_dim + j0 +
                v0 + vc;
            detail::store_out_pair<OutT>(out + base1, fmaf(e1, qs[2], intra[2]),
                                         fmaf(e1, qs[3], intra[3]));
        }

        const float dec0 = smem.ctrl[st].exp_dec[gid];
        const float dec1 = smem.ctrl[st].exp_dec[gid + 8];
        const float dd0 = dt[0] * dec0;
        const float dd1 = dt[1] * dec0;
        const float dd2 = dt[2] * dec1;
        const float dd3 = dt[3] * dec1;
        const int edd = fp16_scale_exp(
            warp_reduce_max(fmaxf(fmaxf(fabsf(dd0), fabsf(dd1)), fmaxf(fabsf(dd2), fabsf(dd3)))));
        const float sc_dd = pow2_f32(edd);
        const float desc_u = pow2_f32(-(k_k16_exp + edd));
        uint32_t ddh0, ddl0, ddh1, ddl1;
        split_f16x2(dd0 * sc_dd, dd1 * sc_dd, ddh0, ddl0);
        split_f16x2(dd2 * sc_dd, dd3 * sc_dd, ddh1, ddl1);
        const uint32_t ddbh0 = movmatrix_x1(ddh0);
        const uint32_t ddbh1 = movmatrix_x1(ddh1);
        const uint32_t ddbl0 = movmatrix_x1(ddl0);
        const uint32_t ddbl1 = movmatrix_x1(ddl1);
        const float ch_dec = smem.ctrl[st].chunk_decay;

#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            float u[4] = {};
            uint32_t ak[4];
            ldmatrix_x4_trans(ak, &smem.qk[st].k[swizzle_chunk<16>(b_row_ld, 2 * mt + b_c_ld)]);
            mma_m16n8k16_f16(u, ak, ddbl0, ddbl1);
            mma_m16n8k16_f16(u, ak, ddbh0, ddbh1);
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                s[mt][q_i] = fmaf(u[q_i], desc_u, s[mt][q_i] * ch_dec);
            }
        }

        mbarrier_arrive(&smem.empty[st]);
    }

    if (!state_out) return;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int kb = 16 * mt + gid;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + vc) * k_head_dim + kb;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + vc + 1) * k_head_dim + kb;
        state_out[r0] = s[mt][0];
        state_out[r1] = s[mt][1];
        state_out[r0 + 8] = s[mt][2];
        state_out[r1 + 8] = s[mt][3];
    }
}

__global__ void __launch_bounds__(256)
gdn_conv_hist_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride,
                     const float* __restrict__ conv_state_in, float* __restrict__ conv_state_out,
                     int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    float next_s[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src_t = tokens - 3 + j;
        if (src_t < 0) {
            next_s[j] = conv_state_in
                            ? conv_state_in[static_cast<std::size_t>(src_t + 3) * channels + c]
                            : 0.0f;
        } else {
            next_s[j] = __bfloat162float(qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]);
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        conv_state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x * scale, v.y * scale, h0, l0);
    split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __nv_bfloat16* __restrict__ src,
                                                      int stride, int hk, int chunk_start,
                                                      int valid, float eps, float extra_scale,
                                                      int hw, int hl) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = detail::load_bf16x4(row + hl * 4);
            const float4 v1 = detail::load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(detail::dot4(v0, v0) + detail::dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
            split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
        } else {
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ void prod_reg16x32_tril(const float (&a)[4][4], float s_a,
                                                   const uint16_t* bh_m, const uint16_t* bl_m,
                                                   int lane, float (&c)[4][4]) {
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_c4 = (lane >> 3) & 1;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        split_f16x2(a[2 * kk][0] * s_a, a[2 * kk][1] * s_a, ah[0], al[0]);
        split_f16x2(a[2 * kk][2] * s_a, a[2 * kk][3] * s_a, ah[1], al[1]);
        split_f16x2(a[2 * kk + 1][0] * s_a, a[2 * kk + 1][1] * s_a, ah[2], al[2]);
        split_f16x2(a[2 * kk + 1][2] * s_a, a[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = kk; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            const int off = (16 * np + b_row) * k_pp + 16 * kk + 8 * b_c4;
            ldmatrix_x4(bh, bh_m + off);
            ldmatrix_x4(bl, bl_m + off);
            mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

__device__ __forceinline__ void load_state_tile(const float* state_in, std::size_t state_head_off,
                                                int j0, int v0, int k0, int gid, int tig,
                                                float (&s)[8][4]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (state_in) {
            const int c_col = k0 + 8 * j + 2 * tig;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
            const float2 f0 = *reinterpret_cast<const float2*>(state_in + r0);
            const float2 f1 = *reinterpret_cast<const float2*>(state_in + r1);
            s[j][0] = f0.x;
            s[j][1] = f0.y;
            s[j][2] = f1.x;
            s[j][3] = f1.y;
        } else {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        }
    }
}

__device__ __forceinline__ void store_state_tile(float* state_out, std::size_t state_head_off,
                                                 int j0, int v0, int k0, int gid, int tig,
                                                 const float (&s)[8][4]) {
    if (!state_out) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_col = k0 + 8 * j + 2 * tig;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
        *reinterpret_cast<float2*>(state_out + r0) = make_float2(s[j][0], s[j][1]);
        *reinterpret_cast<float2*>(state_out + r1) = make_float2(s[j][2], s[j][3]);
    }
}

template <int Stride>
__device__ __forceinline__ float split_store_col32(const float (&v)[k_chunk],
                                                   const float (&m4)[4],
                                                   uint16_t (&hi_dst)[k_chunk][Stride],
                                                   uint16_t (&lo_dst)[k_chunk][Stride], int lane) {
    const int e =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
    const float sc = pow2_f32(e);
#pragma unroll
    for (int t = 0; t < k_chunk; ++t) {
        const float x = v[t] * sc;
        const __half hi = __float2half_rn(x);
        hi_dst[t][lane] = __half_as_ushort(hi);
        lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    return pow2_f32(-e);
}

__device__ __forceinline__ void mma_state_kq(
    const float (&s)[8][4], const uint16_t (&k_hi)[k_chunk][k_kp],
    const uint16_t (&k_lo)[k_chunk][k_kp], const uint16_t (&q_hi)[k_chunk][k_kp],
    const uint16_t (&q_lo)[k_chunk][k_kp], int k0, int b_row_ld, int b_col_ld,
    float (&xt)[4][4], float (&qs)[4][4]) {
    float ms[4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) ms[q_i] = fmaxf(ms[q_i], fabsf(s[j][q_i]));
    }
    const int es =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
    const float s_a = pow2_f32(es);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t ah[4], al[4];
        split_f16x2(s[2 * kk][0] * s_a, s[2 * kk][1] * s_a, ah[0], al[0]);
        split_f16x2(s[2 * kk][2] * s_a, s[2 * kk][3] * s_a, ah[1], al[1]);
        split_f16x2(s[2 * kk + 1][0] * s_a, s[2 * kk + 1][1] * s_a, ah[2], al[2]);
        split_f16x2(s[2 * kk + 1][2] * s_a, s[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4(bh, &k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            ldmatrix_x4(bh, &q_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &q_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            mma3_f16(qs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(qs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
    const float descale_x = pow2_f32(-(k_k_exp + es));
    const float descale_q = pow2_f32(-(k_q_exp + es));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            xt[nt][q_i] *= descale_x;
            qs[nt][q_i] *= descale_q;
        }
    }
}

template <class OutT>
__device__ __forceinline__ void emit_chunk_outputs(
    int valid, int chunk_start, int h, int v_heads, int j0, int v0, int gid, int tig, int lane,
    const float (&yt)[4][4], const float (&my)[4], const float (&qs)[4][4],
    const float (&exp_cg)[k_chunk], const float (&exp_dec)[k_chunk], const uint16_t* t_hi,
    const uint16_t* t_lo, const uint16_t* p_hi, const uint16_t* p_lo, float inv_st, float inv_sp,
    OutT* __restrict__ out, uint16_t* dd_hi, uint16_t* dd_lo, float& inv_sdd) {
    const int ey =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
    float dt[4][4] = {};
    prod_reg16x32_tril(yt, pow2_f32(ey), t_hi, t_lo, lane, dt);
    const float s_yt = pow2_f32(-ey) * inv_st;
    float md[4] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            dt[nt][q_i] *= s_yt;
            md[q_i] = fmaxf(md[q_i], fabsf(dt[nt][q_i]));
        }
    }

    const int ed =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(md[0], md[1]), fmaxf(md[2], md[3]))));
    float intra[4][4] = {};
    prod_reg16x32_tril(dt, pow2_f32(ed), p_hi, p_lo, lane, intra);
    const float s_dp = pow2_f32(-ed) * inv_sp;

    float dd[4][4];
    float mdd[4] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = 8 * nt + 2 * tig;
        const int t1 = t0 + 1;
        const float e0 = exp_cg[t0];
        const float e1 = exp_cg[t1];
        if (t0 < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base0, fmaf(intra[nt][0], s_dp, e0 * qs[nt][0]));
            detail::store_out<OutT>(out + base0 + 8, fmaf(intra[nt][2], s_dp, e0 * qs[nt][2]));
        }
        if (t1 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base1, fmaf(intra[nt][1], s_dp, e1 * qs[nt][1]));
            detail::store_out<OutT>(out + base1 + 8, fmaf(intra[nt][3], s_dp, e1 * qs[nt][3]));
        }
        const float d0 = exp_dec[t0];
        const float d1 = exp_dec[t1];
        dd[nt][0] = dt[nt][0] * d0;
        dd[nt][1] = dt[nt][1] * d1;
        dd[nt][2] = dt[nt][2] * d0;
        dd[nt][3] = dt[nt][3] * d1;
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) mdd[q_i] = fmaxf(mdd[q_i], fabsf(dd[nt][q_i]));
    }

    const int edd =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(mdd[0], mdd[1]), fmaxf(mdd[2], mdd[3]))));
    const float s_dd = pow2_f32(edd);
    if (lane == 0) inv_sdd = pow2_f32(-edd);
    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        uint32_t ph0, pl0, ph1, pl1;
        split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, ph0, pl0);
        split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, ph1, pl1);
        const int d0 = (v0 + gid) * k_pp + 8 * nt + 2 * tig;
        const int d1 = (v0 + gid + 8) * k_pp + 8 * nt + 2 * tig;
        *reinterpret_cast<uint32_t*>(dd_hi + d0) = ph0;
        *reinterpret_cast<uint32_t*>(dd_lo + d0) = pl0;
        *reinterpret_cast<uint32_t*>(dd_hi + d1) = ph1;
        *reinterpret_cast<uint32_t*>(dd_lo + d1) = pl1;
    }
}

__device__ __forceinline__ void update_state_tile(
    const uint16_t (&dd_hi)[k_v_tile][k_pp], const uint16_t (&dd_lo)[k_v_tile][k_pp],
    const uint16_t (&k_hi)[k_chunk][k_kp], const uint16_t (&k_lo)[k_chunk][k_kp], int v0, int k0,
    int a_row_ld, int a_col_ld, float inv_sdd, float chunk_decay, float (&s)[8][4]) {
    float upd[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        ldmatrix_x4(ah, &dd_hi[v0 + a_row_ld][16 * kk + a_col_ld]);
        ldmatrix_x4(al, &dd_lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4_trans(bh, &k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            ldmatrix_x4_trans(bl, &k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
    const float s_upd = inv_sdd * pow2_f32(-k_k_exp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            s[j][q_i] = fmaf(upd[j][q_i], s_upd, s[j][q_i] * chunk_decay);
        }
    }
}

template <class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const float* state_in, float* state_out, OutT* __restrict__ out,
                       int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
    load_state_tile(state_in, state_head_off, j0, v0, k0, gid, tig, s);

    __shared__ PrefillSmem smem;

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);

    for (int chunk_start = 0; chunk_start < tokens; chunk_start += k_chunk) {
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;

        if (tid < k_chunk) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + tid) * v_heads + h;
            const float g_val = tid < valid ? g[gh] : 0.0f;
            const float b_val = tid < valid ? beta[gh] : 0.0f;
            float cg = g_val;
#pragma unroll
            for (int off = 1; off < k_chunk; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
                if (lane >= off) cg += prev;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
            smem.cg[tid] = cg;
            smem.beta[tid] = b_val;
            smem.exp_cg[tid] = expf(cg);
            smem.exp_dec[tid] = tid < valid ? expf(g_end - cg) : 0.0f;
        }

        load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                              pow2_f32(k_k_exp), hw, hl);
        load_norm_split_chunk(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid, eps,
                              inv_sqrt_d * pow2_f32(k_q_exp), hw, hl);

#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * k_threads;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] =
                vr < valid
                    ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                                         static_cast<std::size_t>(h) * k_head_dim + j0 + vc])
                    : 0.0f;
        }
        __syncthreads();

        {
            const int pr = wid >> 1;
            const int mt = wid & 1;
            const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.u.q.hi : smem.k_hi;
            const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.u.q.lo : smem.k_lo;
            const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
            const int np_end = mt + 1;
            for (int np = 0; np < np_end; ++np) {
                float c0[4] = {};
                float c1[4] = {};
#pragma unroll
                for (int kk = 0; kk < k_head_dim / 16; ++kk) {
                    uint32_t ah[4], al[4], bh[4], bl[4];
                    ldmatrix_x4(ah, &ah_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(al, &al_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    mma3_f16(c0, ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma3_f16(c1, ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                const float* cs[2] = {c0, c1};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int q_i = 0; q_i < 4; ++q_i) {
                        const int t = 16 * mt + gid + 8 * (q_i >> 1);
                        const int i = 16 * np + 8 * nt + 2 * tig + (q_i & 1);
                        if (pr == 0) {
                            if (i < t) {
                                smem.g.gram.a_mat[t][i] =
                                    smem.beta[t] * expf(smem.cg[t] - smem.cg[i]) *
                                    (cs[nt][q_i] * descale);
                            }
                        } else if (i <= t) {
                            smem.g.gram.p_mat[t][i] =
                                expf(smem.cg[t] - smem.cg[i]) * (cs[nt][q_i] * descale);
                        }
                    }
                }
            }
        }

        float xt[4][4] = {};
        float qs[4][4] = {};
        mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, b_row_ld, b_col_ld,
                     xt, qs);
        __syncthreads();

        if (w_k == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                smem.u.p2.x_red[v0 + gid][t0] = xt[nt][0];
                smem.u.p2.x_red[v0 + gid][t0 + 1] = xt[nt][1];
                smem.u.p2.x_red[v0 + gid + 8][t0] = xt[nt][2];
                smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
                smem.u.p2.qs_red[v0 + gid][t0] = qs[nt][0];
                smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
                smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2];
                smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
            }
            if (wid == 1) {
                float tv[k_chunk];
                tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
                for (int t = 1; t < k_chunk; ++t) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        acc = fmaf(-smem.g.gram.a_mat[t][j], tv[j], acc);
                    }
                    tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
                }
                float mt4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
                }
                const float inv_st =
                    split_store_col32(tv, mt4, smem.u.p2.t_hi, smem.u.p2.t_lo, lane);
                if (lane == 0) smem.inv_st = inv_st;
            } else {
                float pv[k_chunk];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float val = lane <= t ? smem.g.gram.p_mat[t][lane] : 0.0f;
                    pv[t] = val;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
                }
                const float inv_sp =
                    split_store_col32(pv, mp4, smem.u.p2.p_hi, smem.u.p2.p_lo, lane);
                if (lane == 0) smem.inv_sp = inv_sp;
            }
        }
        __syncthreads();

        if (w_k == 0) {
            float yt[4][4];
            float my[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float b0 = smem.beta[t0];
                const float b1 = smem.beta[t1];
                const float e0 = smem.exp_cg[t0];
                const float e1 = smem.exp_cg[t1];
                const float x0 = xt[nt][0] + smem.u.p2.x_red[v0 + gid][t0];
                const float x1 = xt[nt][1] + smem.u.p2.x_red[v0 + gid][t1];
                const float x2 = xt[nt][2] + smem.u.p2.x_red[v0 + gid + 8][t0];
                const float x3 = xt[nt][3] + smem.u.p2.x_red[v0 + gid + 8][t1];
                qs[nt][0] += smem.u.p2.qs_red[v0 + gid][t0];
                qs[nt][1] += smem.u.p2.qs_red[v0 + gid][t1];
                qs[nt][2] += smem.u.p2.qs_red[v0 + gid + 8][t0];
                qs[nt][3] += smem.u.p2.qs_red[v0 + gid + 8][t1];
                yt[nt][0] = b0 * fmaf(-e0, x0, smem.v[t0][v0 + gid]);
                yt[nt][1] = b1 * fmaf(-e1, x1, smem.v[t1][v0 + gid]);
                yt[nt][2] = b0 * fmaf(-e0, x2, smem.v[t0][v0 + gid + 8]);
                yt[nt][3] = b1 * fmaf(-e1, x3, smem.v[t1][v0 + gid + 8]);
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) my[q_i] = fmaxf(my[q_i], fabsf(yt[nt][q_i]));
            }
            emit_chunk_outputs(valid, chunk_start, h, v_heads, j0, v0, gid, tig, lane, yt, my, qs,
                               smem.exp_cg, smem.exp_dec, &smem.u.p2.t_hi[0][0],
                               &smem.u.p2.t_lo[0][0], &smem.u.p2.p_hi[0][0], &smem.u.p2.p_lo[0][0],
                               smem.inv_st, smem.inv_sp, out, &smem.g.dd.hi[0][0],
                               &smem.g.dd.lo[0][0], smem.inv_sdd[w_v]);
        }
        __syncthreads();

        update_state_tile(smem.g.dd.hi, smem.g.dd.lo, smem.k_hi, smem.k_lo, v0, k0, a_row_ld,
                          a_col_ld, smem.inv_sdd[w_v], expf(smem.cg[valid - 1]), s);

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, gid, tig, s);
}

struct Wy16Views {
    ChunkCtrl16* ctrl_buf = nullptr;
    ChunkQk16* qk_buf = nullptr;
    int num_chunks = 0;
};

constexpr std::size_t wy16_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (shape.head_dim != k_head_dim || tokens <= 0 || shape.v_heads <= 0 || shape.k_heads <= 0) {
        return 0;
    }
    const std::size_t num_chunks = static_cast<std::size_t>((tokens + k_chunk16 - 1) / k_chunk16);
    const std::size_t ctrl_bytes = math::align_up(
        static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkCtrl16),
        std::size_t{256});
    const std::size_t qk_bytes = math::align_up(
        static_cast<std::size_t>(shape.k_heads) * num_chunks * sizeof(ChunkQk16),
        std::size_t{256});
    return ctrl_bytes + qk_bytes;
}

Wy16Views slice_wy16_workspace(const Shape& shape, int tokens, void* workspace) noexcept {
    const int num_chunks = (tokens + k_chunk16 - 1) / k_chunk16;
    const std::size_t ctrl_bytes = math::align_up(
        static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkCtrl16),
        std::size_t{256});
    auto* base = static_cast<uint8_t*>(workspace);
    return {reinterpret_cast<ChunkCtrl16*>(base),
            reinterpret_cast<ChunkQk16*>(base + ctrl_bytes), num_chunks};
}

constexpr int pick_gdn_dv(int v_heads, int sms) noexcept {
    if (sms <= 0) return 32;
    const int ctas_32 = v_heads * (k_head_dim / 32);
    const int ctas_16 = v_heads * (k_head_dim / 16);
    const int waves_32 = math::ceil_div(ctas_32, sms);
    const int waves_16 = math::ceil_div(ctas_16, sms * 2);
    if (ctas_32 < sms && waves_16 <= waves_32 && (ctas_32 * 5 < sms * 4)) return 16;
    return 32;
}

template <int k_dv, class OutT, bool k_tiled_heads, bool k_fused_conv>
void launch_gdn_chunk_dv(const Shape& shape, const Wy16Views& wv, const __nv_bfloat16* v,
                         int v_stride, const float* conv_w, const float* conv_state_in,
                         const float* state_in, float* state_out, OutT* out, int tokens,
                         cudaStream_t stream) {
    constexpr std::size_t k_smem = sizeof(ScanRingSmem<k_dv>);
    constexpr int k_chunk_threads = (k_dv / 8 + 1) * 32;
    auto* kernel = gdn_chunk_kernel<k_dv, OutT, k_tiled_heads, k_fused_conv>;
    static cuda::DeviceCache<bool> smem_configured;
    (void)smem_configured.get([kernel] {
        detail::configure_dynamic_smem(reinterpret_cast<const void*>(kernel), k_smem);
        return true;
    });
    const dim3 scan_grid(static_cast<unsigned>(shape.v_heads),
                         static_cast<unsigned>(k_head_dim / k_dv));
    kernel<<<scan_grid, k_chunk_threads, k_smem, stream>>>(
        wv.qk_buf, v, v_stride, conv_w, conv_state_in, wv.ctrl_buf, state_in, state_out, out,
        shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, wv.num_chunks);
    CUDA_CHECK(cudaGetLastError());
}

template <class OutT, bool k_tiled_heads>
void dispatch_prefill_kernel(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                             const float* g, const float* beta, const float* state_in,
                             float* state_out, OutT* out, int tokens, cudaStream_t stream,
                             void* workspace, std::size_t workspace_bytes) {
    const std::size_t need = prefill_workspace_bytes(shape, tokens);
    if (need > 0 && workspace != nullptr && workspace_bytes >= need &&
        ((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & (sizeof(OutT) * 2 - 1)) == 0u)) {
        const Wy16Views wv = slice_wy16_workspace(shape, tokens, workspace);
        const dim3 prep_grid(static_cast<unsigned>(shape.k_heads),
                             static_cast<unsigned>(wv.num_chunks));
        gdn_prepare_kernel<k_tiled_heads, false, false><<<prep_grid, k_prep_threads, 0, stream>>>(
            q, k, q_stride, k_stride, nullptr, nullptr, g, beta, nullptr, nullptr, 0, nullptr,
            nullptr, false, wv.ctrl_buf, wv.qk_buf, shape.k_heads, shape.v_heads, shape.v_per_k(),
            tokens, wv.num_chunks, shape.rms_eps);
        CUDA_CHECK(cudaGetLastError());

        launch_gdn_chunk_dv<32, OutT, k_tiled_heads, false>(
            shape, wv, v, v_stride, nullptr, nullptr, state_in, state_out, out, tokens, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    prefill_chunk32_kernel<OutT, k_tiled_heads><<<grid, k_threads, 0, stream>>>(
        q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
        shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

template <bool k_tiled_heads>
void launch_prefill_conv_tiled(const Shape& shape, const PrefillConvArgs& args,
                               const Wy16Views& wv, const __nv_bfloat16* v_ptr, int dv,
                               cudaStream_t stream) {
    const dim3 prep_grid(static_cast<unsigned>(shape.k_heads),
                         static_cast<unsigned>(wv.num_chunks));
    gdn_prepare_kernel<k_tiled_heads, true, true><<<prep_grid, k_prep_threads, 0, stream>>>(
        args.qkv, nullptr, args.qkv_stride, 0, args.conv_w, args.conv_state_in, nullptr, nullptr,
        args.a, args.b, args.ba_stride, args.a_log, args.dt_bias, args.a_is_neg_exp, wv.ctrl_buf,
        wv.qk_buf, shape.k_heads, shape.v_heads, shape.v_per_k(), args.tokens, wv.num_chunks,
        shape.rms_eps);
    CUDA_CHECK(cudaGetLastError());

    if (dv == 16) {
        launch_gdn_chunk_dv<16, __nv_bfloat16, k_tiled_heads, true>(
            shape, wv, v_ptr, args.qkv_stride, args.conv_w, args.conv_state_in, args.state_in,
            args.state_out, args.out, args.tokens, stream);
    } else {
        launch_gdn_chunk_dv<32, __nv_bfloat16, k_tiled_heads, true>(
            shape, wv, v_ptr, args.qkv_stride, args.conv_w, args.conv_state_in, args.state_in,
            args.state_out, args.out, args.tokens, stream);
    }
}

template <class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    OutT* out, int tokens, cudaStream_t stream, void* workspace,
                    std::size_t workspace_bytes) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    if (!g || !beta) {
        throw std::invalid_argument("gdn::prefill: null g or beta pointer");
    }
    if (shape.head_dim != k_head_dim) {
        recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out,
                       out, tokens, stream);
        return;
    }

    if (shape.head_map == HeadMap::tiled) {
        dispatch_prefill_kernel<OutT, true>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                            state_in, state_out, out, tokens, stream, workspace,
                                            workspace_bytes);
    } else {
        dispatch_prefill_kernel<OutT, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                             state_in, state_out, out, tokens, stream, workspace,
                                             workspace_bytes);
    }
}

}  // namespace

std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (tokens < k_chunk16) return 0;
    return wy16_workspace_bytes(shape, tokens);
}

std::size_t prefill_conv_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (shape.conv_k != 4) return 0;
    return wy16_workspace_bytes(shape, tokens);
}

void prefill_conv(const Shape& shape, const PrefillConvArgs& args, cudaStream_t stream) {
    if (shape.head_dim != k_head_dim || shape.conv_k != 4 || shape.k_heads <= 0 ||
        shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument("gdn::prefill_conv: invalid shape");
    }
    if (args.tokens < 0) {
        throw std::invalid_argument("gdn::prefill_conv: negative tokens");
    }
    if (args.tokens == 0) return;
    const int qkv_dim = shape.qkv_dim();
    if (!args.qkv || !args.conv_w || !args.a || !args.b || !args.a_log || !args.dt_bias ||
        !args.out || args.qkv_stride < qkv_dim || (args.qkv_stride & 3) != 0 ||
        args.ba_stride < shape.v_heads ||
        ((reinterpret_cast<std::uintptr_t>(args.conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(args.out) & 3u) != 0u)) {
        throw std::invalid_argument("gdn::prefill_conv: invalid arguments");
    }
    const std::size_t need = prefill_conv_workspace_bytes(shape, args.tokens);
    if (need == 0 || args.workspace == nullptr || args.workspace_bytes < need ||
        ((reinterpret_cast<std::uintptr_t>(args.workspace) & 15u) != 0u)) {
        throw std::invalid_argument("gdn::prefill_conv: insufficient or unaligned workspace");
    }

    const Wy16Views wv = slice_wy16_workspace(shape, args.tokens, args.workspace);
    const __nv_bfloat16* const v_ptr = args.qkv + 2 * shape.key_dim();
    const int dv = pick_gdn_dv(shape.v_heads, args.sms);

    if (shape.head_map == HeadMap::tiled) {
        launch_prefill_conv_tiled<true>(shape, args, wv, v_ptr, dv, stream);
    } else {
        launch_prefill_conv_tiled<false>(shape, args, wv, v_ptr, dv, stream);
    }

    if (args.conv_state_out != nullptr) {
        const unsigned hist_grid = static_cast<unsigned>(math::ceil_div(qkv_dim, 256));
        gdn_conv_hist_kernel<<<hist_grid, 256, 0, stream>>>(
            args.qkv, args.qkv_stride, args.conv_state_in, args.conv_state_out, args.tokens,
            qkv_dim);
        CUDA_CHECK(cudaGetLastError());
    }
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                          state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, workspace, workspace_bytes);
}

}  // namespace seppia::kernels::gdn
