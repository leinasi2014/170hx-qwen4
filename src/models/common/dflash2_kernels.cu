#include "models/common/dflash2.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::dflash2::kernels {
namespace {

struct DraftTokenPack {
    int32_t tokens[k_max_block_size];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

template <seppia::kernels::l2::Evict E>
__device__ __forceinline__ uint2 ld_stream_u2(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    if constexpr (seppia::kernels::l2::k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(ptr), "l"(pol));
    } else if constexpr (seppia::kernels::l2::k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ float dot_wf8_bf16x8(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], seppia::kernels::bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], seppia::kernels::bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], seppia::kernels::bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], seppia::kernels::bf16_hi_to_f32(xv.y), acc);
    acc = fmaf(wf[4], seppia::kernels::bf16_lo_to_f32(xv.z), acc);
    acc = fmaf(wf[5], seppia::kernels::bf16_hi_to_f32(xv.z), acc);
    acc = fmaf(wf[6], seppia::kernels::bf16_lo_to_f32(xv.w), acc);
    acc = fmaf(wf[7], seppia::kernels::bf16_hi_to_f32(xv.w), acc);
    return acc;
}

int current_device_sms();

// 0x4300|q encodes exact bf16 (128+q) for q in [0..15]; subtracting 136 (0x4308) yields exact (q-8).
__device__ __forceinline__ uint32_t i4_pair_to_bf16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x43004300u;
    const uint32_t bias_bits = 0x43084308u;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bias_bits);
    const __nv_bfloat162 r = __hsub2(v, b);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void apply_neox_rope_pair(float x0, float x1, int pair, int64_t pos,
                                                     float neg_2_log_theta_over_d,
                                                     __nv_bfloat16& out0, __nv_bfloat16& out1) {
    // Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    const float angle = static_cast<float>(pos) * inv_freq;
    const float turns = rintf(angle * k_inv_two_pi);
    const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(rem, &s, &c);
    out0 = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    out1 = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

__global__ void __launch_bounds__(32)
set_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                  const int32_t* __restrict__ anchor_dev, int32_t mask_token_id, int block_size,
                  int64_t commit_start_pos, bool write_commit_pos, int64_t prefix_len_scalar,
                  const int64_t* __restrict__ prefix_len_dev, int64_t rope_pos_offset,
                  float temperature, uint64_t seed, const uint64_t* __restrict__ seed_dev,
                  float tree_temp, float tree_depth_decay, int32_t tree_max_width,
                  int32_t tree_target_nodes, int32_t tree_evict_nodes, SuffixHint suffix_hint,
                  int32_t vocab_size) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        if (a < 0 || (vocab_size > 0 && a >= vocab_size)) a = mask_token_id;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        if (write_commit_pos) params->commit_start_pos = commit_start_pos;
        params->prefix_len = (prefix_len_dev != nullptr) ? *prefix_len_dev : prefix_len_scalar;
        params->rope_pos_offset = rope_pos_offset;
        params->temperature = temperature;
        params->seed = (seed_dev != nullptr) ? *seed_dev : seed;
        params->draft_count = block_size - 1;
        params->tree_temp = tree_temp;
        params->tree_depth_decay = tree_depth_decay;
        params->tree_max_width = tree_max_width;
        params->tree_target_nodes = tree_target_nodes;
        params->tree_evict_nodes = tree_evict_nodes;
        params->suffix_hint = suffix_hint;
    }
}

__global__ void __launch_bounds__(32)
set_commit_pos_kernel(DeviceParams* __restrict__ params, int64_t commit_start_pos) {
    if (threadIdx.x == 0) params->commit_start_pos = commit_start_pos;
}

__global__ void __launch_bounds__(1)
write_batch_commit_desc_kernel(BatchCommitDevDesc* __restrict__ dst, BatchCommitDevDesc desc) {
    *dst = desc;
}

__global__ void __launch_bounds__(1)
write_batch_draft_wave_desc_kernel(BatchDraftWaveDesc* __restrict__ dst, BatchDraftWaveDesc desc) {
    *dst = desc;
}

__global__ void __launch_bounds__(32)
set_batch_draft_params_dev_kernel(const BatchDraftWaveDesc* __restrict__ desc,
                                  int32_t mask_token_id, int block_size, int pred_k,
                                  int32_t* __restrict__ block_ids_out, int32_t vocab_size) {
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    DeviceParams* params = desc->params[bi];
    if (tid < block_size) {
        const int32_t* anchor_ptr = desc->anchor_dev[bi];
        int32_t a = anchor_ptr != nullptr ? *anchor_ptr : desc->anchor_token[bi];
        if (a < 0 || (vocab_size > 0 && a >= vocab_size)) a = mask_token_id;
        const int32_t tok = (tid == 0) ? a : mask_token_id;
        params->block_ids[tid] = tok;
        if (block_ids_out != nullptr) {
            block_ids_out[bi * block_size + tid] = tok;
        }
    }
    if (tid == 0) {
        params->prefix_len = desc->prefix_len[bi];
        params->rope_pos_offset = 0;
        params->temperature = desc->temperature[bi];
        params->seed = desc->seed[bi];
        const int cap = desc->slot_cap[bi];
        params->draft_count = (cap > 0 && cap < pred_k) ? cap : pred_k;
        params->tree_target_nodes = desc->tree_target_nodes[bi];
        params->tree_temp = desc->tree_temp[bi];
        params->tree_depth_decay = desc->tree_depth_decay[bi];
        params->tree_max_width = desc->tree_max_width[bi];
        params->tree_evict_nodes = 0;
    }
}

__global__ void __launch_bounds__(256)
gather_tree_taps_dev_vec8_kernel(const __nv_bfloat16* __restrict__ src_taps,
                                 const int32_t* __restrict__ path_indices_dev,
                                 const int32_t* __restrict__ valid_rows_dev,
                                 __nv_bfloat16* __restrict__ dst_taps, int vec8_cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col8 >= vec8_cols) return;
    const int valid_rows = (valid_rows_dev != nullptr) ? *valid_rows_dev : static_cast<int>(gridDim.x);
    const std::size_t dst_off =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(vec8_cols) +
        static_cast<std::size_t>(col8);
    if (row >= valid_rows) {
        reinterpret_cast<uint4*>(dst_taps)[dst_off] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int src_row = (path_indices_dev != nullptr) ? path_indices_dev[row] : row;
    if (src_row < 0) {
        reinterpret_cast<uint4*>(dst_taps)[dst_off] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const std::size_t src_off =
        static_cast<std::size_t>(src_row) * static_cast<std::size_t>(vec8_cols) +
        static_cast<std::size_t>(col8);
    reinterpret_cast<uint4*>(dst_taps)[dst_off] = reinterpret_cast<const uint4*>(src_taps)[src_off];
}

__global__ void __launch_bounds__(256)
gather_tree_taps_dev_scalar_kernel(const __nv_bfloat16* __restrict__ src_taps,
                                   const int32_t* __restrict__ path_indices_dev,
                                   const int32_t* __restrict__ valid_rows_dev,
                                   __nv_bfloat16* __restrict__ dst_taps, int tap_cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= tap_cols) return;
    const int valid_rows = (valid_rows_dev != nullptr) ? *valid_rows_dev : static_cast<int>(gridDim.x);
    const std::size_t dst_off =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(tap_cols) +
        static_cast<std::size_t>(col);
    if (row >= valid_rows) {
        dst_taps[dst_off] = __float2bfloat16_rn(0.0f);
        return;
    }
    const int src_row = (path_indices_dev != nullptr) ? path_indices_dev[row] : row;
    if (src_row < 0) {
        dst_taps[dst_off] = __float2bfloat16_rn(0.0f);
        return;
    }
    dst_taps[dst_off] =
        src_taps[static_cast<std::size_t>(src_row) * static_cast<std::size_t>(tap_cols) +
                 static_cast<std::size_t>(col)];
}

__global__ void __launch_bounds__(256)
pack_commit_taps_batched_dev_vec8_kernel(const BatchCommitDevDesc* __restrict__ desc,
                                         __nv_bfloat16* __restrict__ dst_taps, int vec8_cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col8 >= vec8_cols) return;
    const int bi = static_cast<int>(desc->row_slot[row]);
    const int local_row = static_cast<int>(desc->row_local[row]);
    const __nv_bfloat16* src = desc->src_taps[bi];
    if (src == nullptr) return;
    const std::size_t dst_off =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(vec8_cols) +
        static_cast<std::size_t>(col8);
    if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) {
        const std::size_t src_off =
            static_cast<std::size_t>(local_row) * static_cast<std::size_t>(vec8_cols) +
            static_cast<std::size_t>(col8);
        reinterpret_cast<uint4*>(dst_taps)[dst_off] = reinterpret_cast<const uint4*>(src)[src_off];
    } else {
        const std::size_t tap_cols = static_cast<std::size_t>(vec8_cols) * 8u;
        const __nv_bfloat16* s = src + static_cast<std::size_t>(local_row) * tap_cols +
                                 static_cast<std::size_t>(col8) * 8u;
        __nv_bfloat16* d = dst_taps + dst_off * 8u;
#pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = s[k];
    }
}

__global__ void __launch_bounds__(256)
pack_commit_taps_batched_dev_scalar_kernel(const BatchCommitDevDesc* __restrict__ desc,
                                           __nv_bfloat16* __restrict__ dst_taps, int tap_cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= tap_cols) return;
    const int bi = static_cast<int>(desc->row_slot[row]);
    const int local_row = static_cast<int>(desc->row_local[row]);
    const __nv_bfloat16* src = desc->src_taps[bi];
    if (src == nullptr) return;
    dst_taps[static_cast<std::size_t>(row) * static_cast<std::size_t>(tap_cols) +
             static_cast<std::size_t>(col)] =
        src[static_cast<std::size_t>(local_row) * static_cast<std::size_t>(tap_cols) +
            static_cast<std::size_t>(col)];
}

__global__ void __launch_bounds__(256)
gather_embed_stage_batched_dev_vec8_kernel(const BatchDraftWaveDesc* __restrict__ desc,
                                           __nv_bfloat16* __restrict__ residual, int block_size,
                                           int vec8_hidden) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col8 >= vec8_hidden) return;
    const int bi = out_row / block_size;
    const int local_row = out_row - bi * block_size;
    const __nv_bfloat16* src = desc->embed_stage[bi];
    if (src == nullptr) return;
    const std::size_t dst_off =
        static_cast<std::size_t>(out_row) * static_cast<std::size_t>(vec8_hidden) +
        static_cast<std::size_t>(col8);
    if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) {
        const std::size_t src_off =
            static_cast<std::size_t>(local_row) * static_cast<std::size_t>(vec8_hidden) +
            static_cast<std::size_t>(col8);
        reinterpret_cast<uint4*>(residual)[dst_off] = reinterpret_cast<const uint4*>(src)[src_off];
    } else {
        const std::size_t hidden = static_cast<std::size_t>(vec8_hidden) * 8u;
        const __nv_bfloat16* s = src + static_cast<std::size_t>(local_row) * hidden +
                                 static_cast<std::size_t>(col8) * 8u;
        __nv_bfloat16* d = residual + dst_off * 8u;
#pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = s[k];
    }
}

__global__ void __launch_bounds__(256)
gather_embed_stage_batched_dev_scalar_kernel(const BatchDraftWaveDesc* __restrict__ desc,
                                             __nv_bfloat16* __restrict__ residual, int block_size,
                                             int hidden) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;
    const int bi = out_row / block_size;
    const int local_row = out_row - bi * block_size;
    const __nv_bfloat16* src = desc->embed_stage[bi];
    if (src == nullptr) return;
    residual[static_cast<std::size_t>(out_row) * static_cast<std::size_t>(hidden) +
             static_cast<std::size_t>(col)] =
        src[static_cast<std::size_t>(local_row) * static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(col)];
}

__global__ void __launch_bounds__(256)
gather_pred_hidden_batched_vec8_kernel(const __nv_bfloat16* __restrict__ h_in,
                                       __nv_bfloat16* __restrict__ pred_out, int block_size,
                                       int pred_offset, int num_pred, int vec8_hidden) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int col8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col8 >= vec8_hidden) return;
    const int bi = out_row / num_pred;
    const int pi = out_row - bi * num_pred;
    const int in_row = bi * block_size + pred_offset + pi;
    const std::size_t src_off =
        static_cast<std::size_t>(in_row) * static_cast<std::size_t>(vec8_hidden) +
        static_cast<std::size_t>(col8);
    const std::size_t dst_off =
        static_cast<std::size_t>(out_row) * static_cast<std::size_t>(vec8_hidden) +
        static_cast<std::size_t>(col8);
    reinterpret_cast<uint4*>(pred_out)[dst_off] = reinterpret_cast<const uint4*>(h_in)[src_off];
}

__global__ void __launch_bounds__(256)
gather_pred_hidden_batched_scalar_kernel(const __nv_bfloat16* __restrict__ h_in,
                                         __nv_bfloat16* __restrict__ pred_out, int block_size,
                                         int pred_offset, int num_pred, int hidden) {
    const int out_row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;
    const int bi = out_row / num_pred;
    const int pi = out_row - bi * num_pred;
    const int in_row = bi * block_size + pred_offset + pi;
    pred_out[static_cast<std::size_t>(out_row) * static_cast<std::size_t>(hidden) +
             static_cast<std::size_t>(col)] =
        h_in[static_cast<std::size_t>(in_row) * static_cast<std::size_t>(hidden) +
             static_cast<std::size_t>(col)];
}

__global__ void __launch_bounds__(32)
override_draft_tokens_kernel(DeviceParams* __restrict__ params, DraftTokenPack pack, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        params->draft_tokens[tid] = pack.tokens[tid];
        params->draft_confidences[tid] = 1.0f;
    }
    if (tid == 0) params->draft_count = count;
}

__global__ void __launch_bounds__(128)
quantize_int4_g128_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                          uint32_t* __restrict__ out_qwords,
                          uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_groups = cols >> 7;
    const int gidx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_groups = rows * num_groups;
    if (gidx >= total_groups) return;
    const int row = gidx / num_groups;
    const int grp = gidx - row * num_groups;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = warp_max(local_max);
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)));
    const uint32_t q2 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)));
    const uint32_t q3 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((lane & 1) == 0) {
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(lane >> 1);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        out_scales_f16[gidx] = __half_as_ushort(s_h);
    }
}

__global__ void __launch_bounds__(128)
quantize_int4_g32_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                         uint32_t* __restrict__ out_qwords,
                         uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_sg = cols >> 7;
    const int sg_idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_sg = rows * num_sg;
    if (sg_idx >= total_sg) return;
    const int row = sg_idx / num_sg;
    const int sg = sg_idx - row * num_sg;
    const int s = lane >> 3;
    const int sub = lane & 7;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(sg) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)));
    const uint32_t q2 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)));
    const uint32_t q3 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((sub & 1) == 0) {
        const int t = sub >> 1;
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u +
            static_cast<std::size_t>(s);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (sub == 0) {
        out_scales_f16[static_cast<std::size_t>(sg_idx) * 4u + static_cast<std::size_t>(s)] =
            __half_as_ushort(s_h);
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void int4_g32_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, float (&acc)[MBlocks][4]) {
    const int num_sg = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const std::size_t row_scales = static_cast<std::size_t>(cols >> 5);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * row_scales;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * row_scales;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    auto load_sg = [&](int sg, uint4& av, uint4& bv, uint2& sa_p, uint2& sb_p) {
        const std::size_t w_off =
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a ? seppia::kernels::l2::ld_stream<Evict>(qa_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b ? seppia::kernels::l2::ld_stream<Evict>(qb_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa_p = valid_a ? __ldg(reinterpret_cast<const uint2*>(sa_base +
                                                              static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
        sb_p = valid_b ? __ldg(reinterpret_cast<const uint2*>(sb_base +
                                                              static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (SplitK <= 4);
    uint4 av{}, bv{};
    uint2 sa_p{}, sb_p{};
    if constexpr (k_pipe) {
        if (sk < num_sg) load_sg(sk, av, bv, sa_p, sb_p);
    }

    if (sk < num_sg) {
        for (int sg = sk; sg < num_sg; sg += SplitK) {
            uint4 nav{}, nbv{};
            uint2 nsa_p = make_uint2(0u, 0u), nsb_p = make_uint2(0u, 0u);
            if constexpr (k_pipe) {
                const int nsg = sg + SplitK;
                if (nsg < num_sg) load_sg(nsg, nav, nbv, nsa_p, nsb_p);
            } else {
                load_sg(sg, av, bv, sa_p, sb_p);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t sg_col =
                static_cast<std::size_t>(sg) * 128u + static_cast<std::size_t>(t) * 8u;

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t sa_w = (s < 2) ? sa_p.x : sa_p.y;
                const uint32_t sb_w = (s < 2) ? sb_p.x : sb_p.y;
                if constexpr (MBlocks == 1) {
                    const bool lx = g < m_tile;
                    const uint4 xv =
                        lx ? __ldg(reinterpret_cast<const uint4*>(
                                 x + static_cast<std::size_t>(m_base + g) *
                                         static_cast<std::size_t>(cols) +
                                 sg_col + s * 32))
                           : make_uint4(0u, 0u, 0u, 0u);
                    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        const uint32_t af0[4] = {
                            i4_pair_to_bf16x2(aw[s]), i4_pair_to_bf16x2(bw[s]),
                            i4_pair_to_bf16x2(aw[s] >> 8), i4_pair_to_bf16x2(bw[s] >> 8),
                        };
                        seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                    }
                    {
                        const uint32_t af1[4] = {
                            i4_pair_to_bf16x2(aw[s] >> 16), i4_pair_to_bf16x2(bw[s] >> 16),
                            i4_pair_to_bf16x2(aw[s] >> 24), i4_pair_to_bf16x2(bw[s] >> 24),
                        };
                        seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
                    }
                    const float2 sa_pair = __half22float2(*reinterpret_cast<const __half2*>(&sa_w));
                    const float2 sb_pair = __half22float2(*reinterpret_cast<const __half2*>(&sb_w));
                    const float sa_s = (s & 1) ? sa_pair.y : sa_pair.x;
                    const float sb_s = (s & 1) ? sb_pair.y : sb_pair.x;
                    if (valid_a) {
                        acc[0][0] = fmaf(gacc[0], sa_s, acc[0][0]);
                        acc[0][1] = fmaf(gacc[1], sa_s, acc[0][1]);
                    }
                    if (valid_b) {
                        acc[0][2] = fmaf(gacc[2], sb_s, acc[0][2]);
                        acc[0][3] = fmaf(gacc[3], sb_s, acc[0][3]);
                    }
                } else {
                    const float2 sa_pair = __half22float2(*reinterpret_cast<const __half2*>(&sa_w));
                    const float2 sb_pair = __half22float2(*reinterpret_cast<const __half2*>(&sb_w));
                    const float sa_s = (s & 1) ? sa_pair.y : sa_pair.x;
                    const float sb_s = (s & 1) ? sb_pair.y : sb_pair.x;
                    const uint32_t af0[4] = {
                        i4_pair_to_bf16x2(aw[s]), i4_pair_to_bf16x2(bw[s]),
                        i4_pair_to_bf16x2(aw[s] >> 8), i4_pair_to_bf16x2(bw[s] >> 8),
                    };
                    const uint32_t af1[4] = {
                        i4_pair_to_bf16x2(aw[s] >> 16), i4_pair_to_bf16x2(bw[s] >> 16),
                        i4_pair_to_bf16x2(aw[s] >> 24), i4_pair_to_bf16x2(bw[s] >> 24),
                    };
#pragma unroll
                    for (int mb = 0; mb < MBlocks; ++mb) {
                        const int row_x = mb * 8 + g;
                        const bool lx = row_x < m_tile;
                        const uint4 xv =
                            lx ? __ldg(reinterpret_cast<const uint4*>(
                                     x + static_cast<std::size_t>(m_base + row_x) *
                                             static_cast<std::size_t>(cols) +
                                     sg_col + s * 32))
                               : make_uint4(0u, 0u, 0u, 0u);
                        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                        seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
                        if (valid_a) {
                            acc[mb][0] = fmaf(gacc[0], sa_s, acc[mb][0]);
                            acc[mb][1] = fmaf(gacc[1], sa_s, acc[mb][1]);
                        }
                        if (valid_b) {
                            acc[mb][2] = fmaf(gacc[2], sb_s, acc[mb][2]);
                            acc[mb][3] = fmaf(gacc[3], sb_s, acc[mb][3]);
                        }
                    }
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa_p = nsa_p;
                sb_p = nsb_p;
            }
        }
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void int4_g128_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, float (&acc)[MBlocks][4]) {
    const int num_groups = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * num_groups;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * num_groups;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    auto load_grp = [&](int grp, uint4& av, uint4& bv, float& sa, float& sb) {
        const std::size_t w_off =
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a ? seppia::kernels::l2::ld_stream<Evict>(qa_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b ? seppia::kernels::l2::ld_stream<Evict>(qb_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa = valid_a ? __half2float(__ushort_as_half(__ldg(sa_base + grp))) : 0.0f;
        sb = valid_b ? __half2float(__ushort_as_half(__ldg(sb_base + grp))) : 0.0f;
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (MBlocks <= 3 && SplitK <= 4);
    uint4 av{}, bv{};
    float sa = 0.0f, sb = 0.0f;
    if constexpr (k_pipe) {
        if (sk < num_groups) load_grp(sk, av, bv, sa, sb);
    }

    if (sk < num_groups) {
        for (int grp = sk; grp < num_groups; grp += SplitK) {
            uint4 nav{}, nbv{};
            float nsa = 0.0f, nsb = 0.0f;
            if constexpr (k_pipe) {
                const int ngrp = grp + SplitK;
                if (ngrp < num_groups) load_grp(ngrp, nav, nbv, nsa, nsb);
            } else {
                load_grp(grp, av, bv, sa, sb);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t grp_col =
                static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(t) * 32u;

            float gacc[MBlocks][4];
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                gacc[mb][0] = 0.0f;
                gacc[mb][1] = 0.0f;
                gacc[mb][2] = 0.0f;
                gacc[mb][3] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af0[4] = {
                    i4_pair_to_bf16x2(aw[s]), i4_pair_to_bf16x2(bw[s]),
                    i4_pair_to_bf16x2(aw[s] >> 8), i4_pair_to_bf16x2(bw[s] >> 8),
                };
                const uint32_t af1[4] = {
                    i4_pair_to_bf16x2(aw[s] >> 16), i4_pair_to_bf16x2(bw[s] >> 16),
                    i4_pair_to_bf16x2(aw[s] >> 24), i4_pair_to_bf16x2(bw[s] >> 24),
                };
#pragma unroll
                for (int mb = 0; mb < MBlocks; ++mb) {
                    const int row_x = mb * 8 + g;
                    const bool lx = row_x < m_tile;
                    const uint4 xv =
                        lx ? __ldg(reinterpret_cast<const uint4*>(
                                 x + static_cast<std::size_t>(m_base + row_x) *
                                         static_cast<std::size_t>(cols) +
                                 grp_col + s * 8))
                           : make_uint4(0u, 0u, 0u, 0u);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af0, xv.x, xv.y);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af1, xv.z, xv.w);
                }
            }
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                if (valid_a) {
                    acc[mb][0] = fmaf(gacc[mb][0], sa, acc[mb][0]);
                    acc[mb][1] = fmaf(gacc[mb][1], sa, acc[mb][1]);
                }
                if (valid_b) {
                    acc[mb][2] = fmaf(gacc[mb][2], sb, acc[mb][2]);
                    acc[mb][3] = fmaf(gacc[mb][3], sb, acc[mb][3]);
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa = nsa;
                sb = nsb;
            }
        }
    }
}

template <int SplitK, bool AddToOut, int MBlocks, bool IsG32, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(SplitK * 32)
int4_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                      const uint32_t* __restrict__ qwords,
                      const uint16_t* __restrict__ scales_f16, int rows, int cols,
                      __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;

    float acc[MBlocks][4];
    if constexpr (IsG32) {
        int4_g32_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile,
                                                   warp, g, t, ra, rb, valid_a, valid_b, acc);
    } else {
        int4_g128_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile,
                                                    warp, g, t, ra, rb, valid_a, valid_b, acc);
    }

    __shared__ float cs[SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[warp][2 * t][g] = acc[mb][0];
        cs[warp][2 * t + 1][g] = acc[mb][1];
        cs[warp][2 * t][g + 8] = acc[mb][2];
        cs[warp][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_row = r0 + ri;
            if (out_row < rows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
                __nv_bfloat16* dst =
                    out + static_cast<std::size_t>(m_base + mb * 8 + mi) *
                              static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(out_row);
                if constexpr (AddToOut) {
                    *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
                } else {
                    *dst = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int SplitK, int MBlocks, bool IsG32, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(2 * SplitK * 32)
int4_gemv_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                             const uint32_t* __restrict__ qwords,
                             const uint16_t* __restrict__ scales_f16, int inter, int cols,
                             __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_warp = tid >> 5;
    const int is_up = (raw_warp >= SplitK) ? 1 : 0;
    const int sk = is_up ? (raw_warp - SplitK) : raw_warp;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int row_base = is_up ? (inter + r0) : r0;
    const int ra = row_base + g;
    const int rb = row_base + g + 8;
    const bool valid_a = (r0 + g) < inter;
    const bool valid_b = (r0 + g + 8) < inter;

    float acc[MBlocks][4];
    if constexpr (IsG32) {
        int4_g32_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, sk,
                                                   g, t, ra, rb, valid_a, valid_b, acc);
    } else {
        int4_g128_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, sk,
                                                    g, t, ra, rb, valid_a, valid_b, acc);
    }

    __shared__ float cs[2][SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[is_up][sk][2 * t][g] = acc[mb][0];
        cs[is_up][sk][2 * t + 1][g] = acc[mb][1];
        cs[is_up][sk][2 * t][g + 8] = acc[mb][2];
        cs[is_up][sk][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_col = r0 + ri;
            if (out_col < inter) {
                float g_sum = 0.0f;
                float u_sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) {
                    g_sum += cs[0][w][mi][ri];
                    u_sum += cs[1][w][mi][ri];
                }
                const float y = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
                out[static_cast<std::size_t>(m_base + mb * 8 + mi) *
                        static_cast<std::size_t>(inter) +
                    static_cast<std::size_t>(out_col)] = __float2bfloat16_rn(y);
            }
        }
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
void launch_int4_gemv_split(const dim3& grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                            const uint16_t* sc, int rows, int cols, __nv_bfloat16* out,
                            bool is_g32, bool add_to_out, Stream stream) {
    const dim3 block(static_cast<unsigned>(SplitK * 32));
    if (is_g32) {
        if (add_to_out) {
            int4_gemv_bf16_kernel<SplitK, true, MBlocks, true, Evict>
                <<<grid, block, 0, stream>>>(x, m, qw, sc, rows, cols, out);
        } else {
            int4_gemv_bf16_kernel<SplitK, false, MBlocks, true, Evict>
                <<<grid, block, 0, stream>>>(x, m, qw, sc, rows, cols, out);
        }
    } else if (add_to_out) {
        int4_gemv_bf16_kernel<SplitK, true, MBlocks, false, Evict>
            <<<grid, block, 0, stream>>>(x, m, qw, sc, rows, cols, out);
    } else {
        int4_gemv_bf16_kernel<SplitK, false, MBlocks, false, Evict>
            <<<grid, block, 0, stream>>>(x, m, qw, sc, rows, cols, out);
    }
}

template <int MBlocks, seppia::kernels::l2::Evict Evict>
void dispatch_int4_gemv_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, bool add_to_out, Stream stream) {
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if constexpr (MBlocks <= 2) {
        if (w.rows <= 2560 && num_groups == 16) {
            launch_int4_gemv_split<16, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out,
                                                       is_g32, add_to_out, stream);
            return;
        }
    }
    if (w.rows <= 2560 && num_groups >= 8) {
        launch_int4_gemv_split<8, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                                  add_to_out, stream);
    } else {
        launch_int4_gemv_split<4, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                                  add_to_out, stream);
    }
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_int4_gemv(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                        bool add_to_out, Stream stream) {
    if (m <= 8) dispatch_int4_gemv_mb<1, Evict>(x, m, w, out, add_to_out, stream);
    else if (m <= 16) dispatch_int4_gemv_mb<2, Evict>(x, m, w, out, add_to_out, stream);
    else if (m <= 24) dispatch_int4_gemv_mb<3, Evict>(x, m, w, out, add_to_out, stream);
    else dispatch_int4_gemv_mb<4, Evict>(x, m, w, out, add_to_out, stream);
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
void launch_int4_swiglu_split(const dim3& grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                              const uint16_t* sc, int inter, int cols, __nv_bfloat16* out,
                              bool is_g32, Stream stream) {
    const dim3 block(static_cast<unsigned>(2 * SplitK * 32));
    if (is_g32) {
        int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, true, Evict>
            <<<grid, block, 0, stream>>>(x, m, qw, sc, inter, cols, out);
    } else {
        int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, false, Evict>
            <<<grid, block, 0, stream>>>(x, m, qw, sc, inter, cols, out);
    }
}

template <int MBlocks, seppia::kernels::l2::Evict Evict>
void dispatch_int4_swiglu_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                             __nv_bfloat16* out, Stream stream) {
    const int inter = w.rows >> 1;
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((inter + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if (inter <= 2560 && num_groups >= 8) {
        launch_int4_swiglu_split<8, MBlocks, Evict>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                                    stream);
    } else {
        launch_int4_swiglu_split<4, MBlocks, Evict>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                                    stream);
    }
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_int4_swiglu(const __nv_bfloat16* x, int m, const weights::Dense& w,
                          __nv_bfloat16* out, Stream stream) {
    if (m <= 8) dispatch_int4_swiglu_mb<1, Evict>(x, m, w, out, stream);
    else if (m <= 16) dispatch_int4_swiglu_mb<2, Evict>(x, m, w, out, stream);
    else if (m <= 24) dispatch_int4_swiglu_mb<3, Evict>(x, m, w, out, stream);
    else dispatch_int4_swiglu_mb<4, Evict>(x, m, w, out, stream);
}

template <bool BlockMajor = false>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_dflash2_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float* __restrict__ q8_d) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m * nblocks;
    if (idx >= total) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    const float xf = __bfloat162float(
        __ldg(x + static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
              static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)));
    const float amax = warp_max(fabsf(xf));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        const int32_t packed = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if constexpr (BlockMajor) {
            const std::size_t half = static_cast<std::size_t>(lane >> 4);
            const std::size_t word = static_cast<std::size_t>((lane >> 2) & 3);
            const std::size_t dst =
                ((static_cast<std::size_t>(b) * 2u + half) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)) *
                    4u +
                word;
            q8_qs[dst] = packed;
        } else {
            q8_qs[static_cast<std::size_t>(idx) * 8u + static_cast<std::size_t>(lane >> 2)] =
                packed;
        }
    }
    if (lane == 0) {
        if constexpr (BlockMajor) {
            q8_d[static_cast<std::size_t>(b) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)] = d;
        } else {
            q8_d[idx] = d;
        }
    }
}

struct alignas(16) Q4BlockTile {
    uint2 q[32];
    uint32_t d[8];
};
static_assert(sizeof(Q4BlockTile) == k_q4_tile_bytes);

struct alignas(16) Q4BlockTile2K {
    uint4 q[32];
    uint2 d[8];
};
static_assert(sizeof(Q4BlockTile2K) == 2u * k_q4_tile_bytes);

__device__ __forceinline__ void store_q4_block_paired(Q4BlockTile* __restrict__ dst_tiles,
                                                      int tile_idx, int n_blks, int blk, int lane,
                                                      int gid, int gth, uint32_t q0, uint32_t q1,
                                                      float d0, float d1) {
    auto* row_bytes =
        reinterpret_cast<uint8_t*>(dst_tiles + static_cast<std::size_t>(tile_idx) *
                                                   static_cast<std::size_t>(n_blks));
    const int paired_blks = n_blks & ~1;
    const __half2 dh = __floats2half2_rn(d0, d1);
    const uint32_t dh_bits = *reinterpret_cast<const uint32_t*>(&dh);
    if (blk < paired_blks) {
        auto* dst2 = reinterpret_cast<Q4BlockTile2K*>(row_bytes) + (blk >> 1);
        const int half = blk & 1;
        reinterpret_cast<uint2*>(&dst2->q[lane])[half] = make_uint2(q0, q1);
        if (gth == 0) reinterpret_cast<uint32_t*>(&dst2->d[gid])[half] = dh_bits;
    } else {
        auto* dst1 = reinterpret_cast<Q4BlockTile*>(
            row_bytes + static_cast<std::size_t>(paired_blks) * k_q4_tile_bytes);
        dst1->q[lane] = make_uint2(q0, q1);
        if (gth == 0) dst1->d[gid] = dh_bits;
    }
}

__device__ __forceinline__ void quant_q4_lane_pair(const float (&v_lo)[4], const float (&v_hi)[4],
                                                   uint32_t& q_pack, float& d_out) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 7.0f);
    const float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
    d_out = d;
    uint32_t pack = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ql =
            static_cast<uint32_t>(max(1, min(15, __float2int_rn(v_lo[j] * inv_d) + 8)));
        const uint32_t qh =
            static_cast<uint32_t>(max(1, min(15, __float2int_rn(v_hi[j] * inv_d) + 8)));
        pack |= ((ql | (qh << 4)) << (j * 8));
    }
    q_pack = pack;
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_row_major_to_q4_tiles_kernel(weights::Dense w, int max_rows,
                                    Q4BlockTile* __restrict__ dst_tiles) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int col_lo = blk * 32 + ((gth >> 1) * 8);
    const int col_hi = col_lo + 16;
    const bool hi4 = (gth & 1) != 0;

    auto decode_row = [&](int r, uint32_t& q_pack, float& d_out) {
        float v_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r < max_rows) {
            const float rs = Tile::load_row_scale(w, r);
            float buf8[8];
            const typename Tile::BlockState st_lo =
                Tile::load_block(w, r, col_lo / Tile::k_block_k);
            Tile::decode8_f32(st_lo, col_lo % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_lo[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
            const typename Tile::BlockState st_hi =
                Tile::load_block(w, r, col_hi / Tile::k_block_k);
            Tile::decode8_f32(st_hi, col_hi % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_hi[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
        }
        quant_q4_lane_pair(v_lo, v_hi, q_pack, d_out);
    };

    const int r0 = tile_idx * 16 + gid;
    uint32_t q0 = 0u, q1 = 0u;
    float d0 = 0.0f, d1 = 0.0f;
    decode_row(r0, q0, d0);
    decode_row(r0 + 8, q1, d1);
    store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1);
}

__device__ __forceinline__ void q4_hot_tail_epilogue(
    bool fast_1row, int tid, int m, int top_k, int chunk, int total_chunks,
    float (&sm_vals)[4][8][k_q4_max_top_k], int32_t (&sm_ids)[4][8][k_q4_max_top_k],
    float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    if (fast_1row) {
        for (int idx = tid; idx < m * top_k; idx += 128) {
            const int pm = idx / top_k;
            const int pk = idx - pm * top_k;
            if (pk >= 4) {
                const std::size_t off =
                    (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                     static_cast<std::size_t>(chunk)) *
                        static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(pk);
                stage_vals[off] = -INFINITY;
                stage_ids[off] = 0x7FFFFFFF;
            }
        }
        return;
    }
    __syncthreads();
    if (tid < m) {
        for (int w = 1; w < 4; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][tid][k];
                if (id == 0x7FFFFFFF) break;
                const float val = sm_vals[w][tid][k];
                if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][tid][top_k - 1],
                                                          sm_ids[0][tid][top_k - 1])) {
                    break;
                }
                seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid], top_k,
                                                          val, id);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < m * top_k; idx += 128) {
        const int pm = idx / top_k;
        const int pk = idx - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128, 4)
q4_hot_tail_row_major_kernel(weights::Dense w, const __nv_bfloat16* __restrict__ x, int m,
                             int total_vocab, int top_k, float* __restrict__ stage_vals,
                             int32_t* __restrict__ stage_ids, int start_row, int chunk_offset,
                             int total_chunks) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    __shared__ float sm_vals[4][8][k_q4_max_top_k];
    __shared__ int32_t sm_ids[4][8][k_q4_max_top_k];

    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_chunk = min(8, m - m_off);
    if (m_chunk <= 0) return;
    x += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(w.cols);
    stage_vals += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                  static_cast<std::size_t>(top_k);
    stage_ids += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                 static_cast<std::size_t>(top_k);
    m = m_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    const int hot_count = total_vocab - start_row;
    const bool fast_1row = (hot_count <= static_cast<int>(gridDim.x) * 4) && (top_k >= 4);

    if (!fast_1row) {
        for (int pm = 0; pm < m; ++pm) {
            if (lane < top_k) {
                sm_vals[warp][pm][lane] = -INFINITY;
                sm_ids[warp][pm][lane] = 0x7FFFFFFF;
            }
        }
        __syncwarp();
    }

    const int h_u4 = w.cols >> 3;
    const auto* x4_base = reinterpret_cast<const uint4*>(x);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const int first_row = start_row + static_cast<int>(blockIdx.x) * 4 + warp;

    if (fast_1row) {
        if (first_row < total_vocab) {
            const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + first_row) : first_row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, __ldg(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8), acc[mi]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = seppia::kernels::common::sanitize_topk_logit(
                        warp_sum(acc[mi]) * rs);
                    if (lane == 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = s;
                        stage_ids[off] = first_row;
                    }
                }
            }
        } else if (lane == 0) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const std::size_t off =
                        (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                         static_cast<std::size_t>(chunk)) *
                            static_cast<std::size_t>(top_k) +
                        static_cast<std::size_t>(warp);
                    stage_vals[off] = -INFINITY;
                    stage_ids[off] = 0x7FFFFFFF;
                }
            }
        }
    } else {
        for (int row = first_row; row < total_vocab; row += row_stride) {
            const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, __ldg(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8), acc[mi]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = seppia::kernels::common::sanitize_topk_logit(
                        warp_sum(acc[mi]) * rs);
                    if (lane == 0 && seppia::kernels::common::topk_better(
                                         s, row, sm_vals[warp][mi][top_k - 1],
                                         sm_ids[warp][mi][top_k - 1])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi],
                                                                  sm_ids[warp][mi], top_k, s, row);
                    }
                }
            }
        }
    }

    q4_hot_tail_epilogue(fast_1row, tid, m, top_k, chunk, total_chunks, sm_vals, sm_ids,
                         stage_vals, stage_ids);
}

template <int MB>
__device__ __forceinline__ void q4_mma_block_step(uint32_t qx, uint32_t qy, uint32_t d_bits,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float* __restrict__ q8_d, int blk, int m,
                                                  int rg, int t, int col0, int col1,
                                                  float (&acc)[MB][4]) {
    const uint32_t a[4] = {
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 4) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 4) & 0x0F0F0F0Fu), 0x08080808)),
    };
    const float2 dw = __half22float2(*reinterpret_cast<const __half2*>(&d_bits));
    const std::size_t m_sz = static_cast<std::size_t>(m);
    const std::size_t q_base0 = static_cast<std::size_t>(blk) * 8u * m_sz;
    const std::size_t q_base1 = q_base0 + 4u * m_sz;
    const std::size_t d_base = static_cast<std::size_t>(blk) * m_sz;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        const int row_x = mb * 8 + rg;
        uint32_t b0 = 0u, b1 = 0u;
        if (row_x < m) {
            const std::size_t lane_off =
                static_cast<std::size_t>(row_x) * 4u + static_cast<std::size_t>(t);
            b0 = static_cast<uint32_t>(__ldg(q8_qs + q_base0 + lane_off));
            b1 = static_cast<uint32_t>(__ldg(q8_qs + q_base1 + lane_off));
        }
        int32_t d_int[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int, a, b0, b1);

        const int c0 = mb * 8 + col0;
        const int c1 = mb * 8 + col1;
        const float xd0 = (c0 < m) ? __ldg(q8_d + d_base + c0) : 0.0f;
        const float xd1 = (c1 < m) ? __ldg(q8_d + d_base + c1) : 0.0f;
        acc[mb][0] = fmaf(dw.x * xd0, static_cast<float>(d_int[0]), acc[mb][0]);
        acc[mb][1] = fmaf(dw.x * xd1, static_cast<float>(d_int[1]), acc[mb][1]);
        acc[mb][2] = fmaf(dw.y * xd0, static_cast<float>(d_int[2]), acc[mb][2]);
        acc[mb][3] = fmaf(dw.y * xd1, static_cast<float>(d_int[3]), acc[mb][3]);
    }
}

template <int MB, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, MB >= 4 ? 1 : 2)
q4_topk_mma_ksplit_kernel(const Q4BlockTile* __restrict__ q4_tiles, int cols, int prefix_vocab,
                          int m, int top_k, const int32_t* __restrict__ q8_qs,
                          const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids, int q4_blocks, int total_chunks) {
    constexpr int k_groups = 2;
    constexpr int k_warps_per_grp = 4;
    constexpr int k_threads = k_groups * k_warps_per_grp * 32;
    constexpr int k_m_cap = MB * 8;
    __shared__ float sm_red[2][k_groups][k_warps_per_grp][8][17];
    __shared__ float sm_vals[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ int32_t sm_ids[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ float sm_kth_v[k_groups][k_m_cap];
    __shared__ int32_t sm_kth_i[k_groups][k_m_cap];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    const int n_pairs = nblocks >> 1;
    for (int i = tid; i < k_groups * m * top_k; i += k_threads) {
        const int g_idx = i / (m * top_k);
        const int rem = i - g_idx * (m * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[g_idx][pm][pk] = -INFINITY;
        sm_ids[g_idx][pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < k_groups * m; i += k_threads) {
        const int g_idx = i / m;
        const int pm = i - g_idx * m;
        sm_kth_v[g_idx][pm] = -INFINITY;
        sm_kth_i[g_idx][pm] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int grp = tid >> 7;
    const int ltid = tid & 127;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int p0 = (warp * n_pairs) >> 2;
    const int p1 = ((warp + 1) * n_pairs) >> 2;
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x) * k_groups;
    const int n_tile_iters = (n_tiles + tile_stride - 1) / tile_stride;
    for (int it = 0; it < n_tile_iters; ++it) {
        const int tile_idx = it * tile_stride + static_cast<int>(blockIdx.x) * k_groups + grp;
        const bool tile_valid = (tile_idx < n_tiles);
        float acc[MB][4];
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            acc[mb][0] = 0.0f;
            acc[mb][1] = 0.0f;
            acc[mb][2] = 0.0f;
            acc[mb][3] = 0.0f;
        }

        if (tile_valid) {
            const uint64_t wpol = seppia::kernels::l2::policy<Evict>();
            const uint8_t* row_base = reinterpret_cast<const uint8_t*>(q4_tiles) +
                                      static_cast<std::size_t>(tile_idx) *
                                          static_cast<std::size_t>(nblocks) * k_q4_tile_bytes;
            const auto* pairs = reinterpret_cast<const Q4BlockTile2K*>(row_base);
#pragma unroll 1
            for (int p = p0; p < p1; ++p) {
                const uint4 q_cur =
                    seppia::kernels::l2::ld_stream<Evict>(&pairs[p].q[lane], wpol);
                const uint2 d_cur = __ldg(&pairs[p].d[rg]);
                q4_mma_block_step<MB>(q_cur.x, q_cur.y, d_cur.x, q8_qs, q8_d, p * 2, m, rg, t,
                                      col0, col1, acc);
                q4_mma_block_step<MB>(q_cur.z, q_cur.w, d_cur.y, q8_qs, q8_d, p * 2 + 1, m, rg, t,
                                      col0, col1, acc);
            }
            if ((nblocks & 1) != 0 && warp == 0) {
                const auto* tail = reinterpret_cast<const Q4BlockTile*>(
                    row_base + static_cast<std::size_t>(n_pairs * 2) * k_q4_tile_bytes);
                const uint2 q_tail = ld_stream_u2<Evict>(&tail->q[lane], wpol);
                const uint32_t d_tail = __ldg(&tail->d[rg]);
                q4_mma_block_step<MB>(q_tail.x, q_tail.y, d_tail, q8_qs, q8_d, nblocks - 1, m, rg,
                                      t, col0, col1, acc);
            }
        }

        const int mi = ltid >> 4;
        const int ri = ltid & 15;
        const int half_w = mi & 1;
        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int st = (it * MB + mb) & 1;
            const int c0 = mb * 8 + col0;
            const int c1 = mb * 8 + col1;
            if (c0 < m) {
                sm_red[st][grp][warp][col0][rg] = acc[mb][0];
                sm_red[st][grp][warp][col0][rg + 8] = acc[mb][2];
            }
            if (c1 < m) {
                sm_red[st][grp][warp][col1][rg] = acc[mb][1];
                sm_red[st][grp][warp][col1][rg + 8] = acc[mb][3];
            }
            __syncthreads();

            const int row_m = mb * 8 + mi;
            const bool active = tile_valid && (row_m < m) && (row_id < prefix_vocab);
            const float sum =
                active ? seppia::kernels::common::sanitize_topk_logit(
                             (sm_red[st][grp][0][mi][ri] + sm_red[st][grp][1][mi][ri]) +
                             (sm_red[st][grp][2][mi][ri] + sm_red[st][grp][3][mi][ri]))
                       : -INFINITY;
            const bool beat = active && seppia::kernels::common::topk_better(
                                            sum, row_id, sm_kth_v[grp][row_m],
                                            sm_kth_i[grp][row_m]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][grp][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k_idx = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        seppia::kernels::common::insert_topk_smem(
                            sm_vals[grp][row_m], sm_ids[grp][row_m], top_k,
                            sm_red[st][grp][0][mi][k_idx], r0 + k_idx);
                    }
                    sm_kth_v[grp][row_m] = sm_vals[grp][row_m][top_k - 1];
                    sm_kth_i[grp][row_m] = sm_ids[grp][row_m][top_k - 1];
                }
            }
        }
    }

    __syncthreads();
    for (int pm = tid; pm < m; pm += k_threads) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = sm_ids[1][pm][k];
            if (id == 0x7FFFFFFF) break;
            const float val = sm_vals[1][pm][k];
            if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][pm][top_k - 1],
                                                      sm_ids[0][pm][top_k - 1])) {
                break;
            }
            seppia::kernels::common::insert_topk_smem(sm_vals[0][pm], sm_ids[0][pm], top_k, val,
                                                      id);
        }
    }
    __syncthreads();

    const int active_blocks = static_cast<int>(gridDim.x);
    for (int i = tid; i < m * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(blockIdx.x)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
    for (int pad_chunk = active_blocks + static_cast<int>(blockIdx.x); pad_chunk < q4_blocks;
         pad_chunk += active_blocks) {
        for (int i = tid; i < m * top_k; i += k_threads) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                 static_cast<std::size_t>(pad_chunk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = -INFINITY;
            stage_ids[off] = 0x7FFFFFFF;
        }
    }
}

bool supports_compact_q4_head_base(const weights::Dense& w) noexcept {
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 32) != 0) return false;
    using F = weights::DenseFormat;
    switch (w.format) {
        case F::bf16:
            return true;
        case F::fp8:
        case F::int8:
            return w.scales != nullptr || w.data == nullptr;
        case F::int4:
            return w.group_elems == 128 && (w.cols % 128) == 0 &&
                   (w.scales != nullptr || w.data == nullptr);
        case F::q4_0:
        case F::q5_0:
        case F::q8_0:
        case F::iq4_nl:
        case F::mxfp4:
            return true;
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_xs:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

template <weights::DenseFormat Fmt>
void launch_repack_row_major_fmt(const weights::Dense& w, int max_rows, Q4BlockTile* dst,
                                 const dim3& grid, Stream stream) {
    repack_row_major_to_q4_tiles_kernel<Fmt><<<grid, 128, 0, stream>>>(w, max_rows, dst);
}

template <weights::DenseFormat Fmt>
void launch_q4_hot_tail_row_major_fmt(const weights::Dense& hot_w, const __nv_bfloat16* x, int m,
                                      int total_vocab, int top_k, float* stage_vals,
                                      int32_t* stage_ids, int start_row, int chunk_offset,
                                      int total_chunks, const dim3& grid, Stream stream) {
    q4_hot_tail_row_major_kernel<Fmt><<<grid, 128, 0, stream>>>(
        hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, start_row, chunk_offset,
        total_chunks);
}

void launch_q4_hot_tail(const __nv_bfloat16* x, int m, int prefix_vocab,
                        const weights::Dense& hot_w, int total_vocab, int top_k, int q4_blocks,
                        int hot_blocks, int total_chunks, float* stage_vals, int32_t* stage_ids,
                        Stream stream) {
    if (hot_blocks <= 0) return;
    const int m_chunks = (m + 7) >> 3;
    const dim3 grid(static_cast<unsigned>(hot_blocks), static_cast<unsigned>(m_chunks));
    using F = weights::DenseFormat;
    switch (hot_w.format) {
        case F::bf16: launch_q4_hot_tail_row_major_fmt<F::bf16>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::fp8: launch_q4_hot_tail_row_major_fmt<F::fp8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int8: launch_q4_hot_tail_row_major_fmt<F::int8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int4: launch_q4_hot_tail_row_major_fmt<F::int4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_0: launch_q4_hot_tail_row_major_fmt<F::q4_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_0: launch_q4_hot_tail_row_major_fmt<F::q5_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q8_0: launch_q4_hot_tail_row_major_fmt<F::q8_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_k: launch_q4_hot_tail_row_major_fmt<F::q4_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_k: launch_q4_hot_tail_row_major_fmt<F::q5_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q6_k: launch_q4_hot_tail_row_major_fmt<F::q6_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_nl: launch_q4_hot_tail_row_major_fmt<F::iq4_nl>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_xs: launch_q4_hot_tail_row_major_fmt<F::iq4_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp4: launch_q4_hot_tail_row_major_fmt<F::mxfp4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        default: SEPPIA_CHECK(false, "dflash2::q4_lm_head_topk: unsupported hot format");
    }
    CUDA_CHECK(cudaGetLastError());
}

int pick_q4_wave_blocks(int prefix_vocab, int q4_blocks, int groups) {
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int max_useful = std::min(q4_blocks, std::max(1, (n_tiles + groups - 1) / groups));
    const int sms = std::max(1, current_device_sms());
    if (max_useful < sms) return max_useful;
    return (max_useful / sms) * sms;
}

template <int MB>
void launch_q4_topk_ksplit(const Q4BlockTile* q4_tiles, int k, int prefix_vocab, int m, int top_k,
                           const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                           int32_t* stage_ids, int q4_blocks, int total_chunks, bool use_l2,
                           Stream stream) {
    const int active_blocks = pick_q4_wave_blocks(prefix_vocab, q4_blocks, 2);
    const dim3 grid(static_cast<unsigned>(active_blocks));
    if (use_l2) {
        q4_topk_mma_ksplit_kernel<MB, seppia::kernels::l2::Evict::first>
            <<<grid, 256, 0, stream>>>(q4_tiles, k, prefix_vocab, m, top_k, q8_qs_ws, q8_d_ws,
                                       stage_vals, stage_ids, q4_blocks, total_chunks);
    } else {
        q4_topk_mma_ksplit_kernel<MB, seppia::kernels::l2::Evict::none>
            <<<grid, 256, 0, stream>>>(q4_tiles, k, prefix_vocab, m, top_k, q8_qs_ws, q8_d_ws,
                                       stage_vals, stage_ids, q4_blocks, total_chunks);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
q6k_topk_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 8;
    __shared__ float sm_vals[k_warps][M][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][M][k_max_top_k];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < k_warps * M * top_k; i += 256) {
        const int w_idx = i / (M * top_k);
        const int rem = i - w_idx * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w_idx][pm][pk] = -INFINITY;
        sm_ids[w_idx][pm][pk] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g = lane & 7;
    const int is = g >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int sc_shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float kth_val[M];
    int32_t kth_id[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        kth_val[mi] = -INFINITY;
        kth_id[mi] = 0x7FFFFFFF;
    }

    const int stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = static_cast<int>(blockIdx.x) * k_warps + warp; row < valid_vocab;
         row += stride) {
        float acc[M];
#pragma unroll
        for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;

        const int phys_row = (row_map != nullptr) ? __ldg(row_map + row) : row;
        const std::size_t row_blk0 =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        for (int c = 0; c < nchunks; ++c) {
            const std::size_t global_blk = row_blk0 + static_cast<std::size_t>(c);
            uint32_t u0 = 0u, u1 = 0u;
            bool odd = false;
            seppia::kernels::dense::load_q6k_raw_warp<Evict>(w_data, global_blk, wpol, lane, u0,
                                                             u1, odd);
            const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
            const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
            const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
            const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
            const uint32_t vl =
                odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
            const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
            const float d = seppia::kernels::quant_f16_to_f32(
                static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
            const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
            const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
            const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
            const int32_t q_lo =
                static_cast<int32_t>(seppia::kernels::dense::q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
            const int32_t q_hi =
                static_cast<int32_t>(seppia::kernels::dense::q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
            const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
            const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
            const float ds_lo =
                d * static_cast<float>(static_cast<int8_t>((sc_lo_w >> sc_shift) & 0xFFu));
            const float ds_hi =
                d * static_cast<float>(static_cast<int8_t>((sc_hi_w >> sc_shift) & 0xFFu));
            const int blk_base = c << 3;
#pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_lo);
                const std::size_t b_hi =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_hi);
                const int32_t dp_lo = __dp4a(q_lo, __ldg(q8_qs + b_lo * 8u + g), 0);
                const int32_t dp_hi = __dp4a(q_hi, __ldg(q8_qs + b_hi * 8u + g), 0);
                acc[mi] = fmaf(ds_lo * __ldg(q8_d + b_lo), static_cast<float>(dp_lo), acc[mi]);
                acc[mi] = fmaf(ds_hi * __ldg(q8_d + b_hi), static_cast<float>(dp_hi), acc[mi]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const float v = seppia::kernels::common::sanitize_topk_logit(
                __bfloat162float(__float2bfloat16_rn(warp_sum(acc[mi]))));
            if (lane == 0 && seppia::kernels::common::topk_better(v, row, kth_val[mi], kth_id[mi])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi], sm_ids[warp][mi],
                                                          top_k, v, row);
                kth_val[mi] = sm_vals[warp][mi][top_k - 1];
                kth_id[mi] = sm_ids[warp][mi][top_k - 1];
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        for (int w_idx = 1; w_idx < k_warps; ++w_idx) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w_idx][tid][pk];
                const int32_t id = sm_ids[w_idx][tid][pk];
                if (seppia::kernels::common::topk_better(v, id, sm_vals[0][tid][top_k - 1],
                                                         sm_ids[0][tid][top_k - 1])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid],
                                                              top_k, v, id);
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += 256) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[0][pm][pk];
        stage_ids[out_idx] = sm_ids[0][pm][pk];
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
q6k_topk_mma_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                    int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                    const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                    int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;
    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            float ds[k_tile_rows][17];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_max_top_k];
    __shared__ int32_t sm_ids[M][k_max_top_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab; r0 += stride) {
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] = (row < valid_vocab)
                               ? ((row_map != nullptr) ? __ldg(row_map + row) : row)
                               : 0;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < nchunks; ++c) {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t global_blk =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                    w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                seppia::kernels::dense::unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane,
                                                           sm.q.w[r_local], sm.q.ds[r_local]);
            }
            __syncthreads();

            const int blk_base = c << 3;
#pragma unroll
            for (int ws = 0; ws < 2; ++ws) {
                const int sb = warp * 2 + ws;
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_d + (2 * t) * nblocks + blk_base + sb) : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_d + (2 * t + 1) * nblocks + blk_base + sb) : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t qa = sm.q.w[rg][sb * 8 + p * 4 + t];
                    const uint32_t qb = sm.q.w[rg + 8][sb * 8 + p * 4 + t];
                    const uint32_t bx =
                        (rg < M)
                            ? static_cast<uint32_t>(__ldg(
                                  q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                            : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    const uint32_t a_op[4] = {qa, qb, 0u, 0u};
                    seppia::kernels::mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds[rg][2 * sb + p];
                    const float ds_b = sm.q.ds[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
            __syncthreads();
        }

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
        float v = -INFINITY;
        bool pass = false;
        if (pm < M && (r0 + pr) < valid_vocab) {
            const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                              sm.red[3][pm][pr];
            v = seppia::kernels::common::sanitize_topk_logit(
                __bfloat162float(__float2bfloat16_rn(sum)));
            pass = seppia::kernels::common::topk_better(v, r0 + pr, sm_kth_val[pm], sm_kth_id[pm]);
        }
        const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (warp_mask != 0u) {
            if (pm < M) sm.red[0][pm][pr] = v;
            __syncwarp();
            if (pr == 0 && pm < M) {
                uint32_t mm = (lane == 0) ? (warp_mask & 0xFFFFu) : (warp_mask >> 16);
                while (mm != 0u) {
                    const int ri = __ffs(static_cast<int>(mm)) - 1;
                    mm &= (mm - 1u);
                    const float cv = sm.red[0][pm][ri];
                    const int cid = r0 + ri;
                    if (seppia::kernels::common::topk_better(cv, cid, sm_kth_val[pm],
                                                             sm_kth_id[pm])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k,
                                                                  cv, cid);
                        sm_kth_val[pm] = sm_vals[pm][top_k - 1];
                        sm_kth_id[pm] = sm_ids[pm][top_k - 1];
                    }
                }
            }
        }
        __syncthreads();
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

template <int MM, seppia::kernels::l2::Evict Evict>
void launch_q6k_topk(const dim3& grid, const uint8_t* w_bytes, const int32_t* row_map, int k,
                     int valid_vocab, int top_k, const int32_t* q8_qs_ws, const float* q8_d_ws,
                     float* stage_vals, int32_t* stage_ids, Stream stream) {
    if constexpr (MM >= 4) {
        q6k_topk_mma_kernel<MM, Evict><<<grid, 128, 0, stream>>>(
            w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids);
    } else {
        q6k_topk_kernel<MM, Evict><<<grid, 256, 0, stream>>>(
            w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids);
    }
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_q6k_topk(const dim3& grid, const uint8_t* w_bytes, const int32_t* row_map, int m,
                       int k, int valid_vocab, int top_k, const int32_t* q8_qs_ws,
                       const float* q8_d_ws, float* stage_vals, int32_t* stage_ids,
                       Stream stream) {
    switch (m) {
        case 1:
            launch_q6k_topk<1, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 2:
            launch_q6k_topk<2, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 3:
            launch_q6k_topk<3, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 4:
            launch_q6k_topk<4, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 5:
            launch_q6k_topk<5, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 6:
            launch_q6k_topk<6, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 7:
            launch_q6k_topk<7, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        case 8:
            launch_q6k_topk<8, Evict>(grid, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                                      q8_d_ws, stage_vals, stage_ids, stream);
            break;
        default:
            SEPPIA_CHECK(false, "dflash2::q6k_lm_head_topk: m must be in 1..8");
    }
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    const float e = expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__global__ void __launch_bounds__(256)
grouped_conv_add_norm_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ delta,
                             const __nv_bfloat16* __restrict__ base,
                             const __nv_bfloat16* __restrict__ norm_w,
                             __nv_bfloat16* __restrict__ residual,
                             __nv_bfloat16* __restrict__ h_out, int hidden, int block_size,
                             int taps, int group_size, int num_groups, int delta_row_stride,
                             int delta_side_offset, float rms_norm_eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;

    __shared__ float sm_red[8];

    if (hidden <= 2048 && (hidden & 7) == 0 && (group_size & 7) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(base) |
          reinterpret_cast<std::uintptr_t>(norm_w) | reinterpret_cast<std::uintptr_t>(residual) |
          reinterpret_cast<std::uintptr_t>(h_out)) &
         15u) == 0u) {
        const int col0 = tid * 8;
        float rf[8];
        float ss = 0.0f;
        if (col0 < hidden) {
            const int g = col0 / group_size;
            const auto unpack8 = [](uint4 u, float (&f)[8]) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
                f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
            };
            float bv[8], xv[8], acc[8];
            unpack8(*reinterpret_cast<const uint4*>(base + col0), bv);
            unpack8(*reinterpret_cast<const uint4*>(x + row_off + col0), xv);
            const float d0 = __bfloat162float(d_row[g]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = (bv[i] + d0) * xv[i];
            for (int tap = 1; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const std::size_t prev_off =
                        static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                    unpack8(*reinterpret_cast<const uint4*>(
                                base + static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                col0),
                            bv);
                    unpack8(*reinterpret_cast<const uint4*>(x + prev_off + col0), xv);
                    const float dt = __bfloat162float(d_row[tap * num_groups + g]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(bv[i] + dt, xv[i], acc[i]);
                }
            }
            float cur[8];
            unpack8(*reinterpret_cast<const uint4*>(residual + row_off + col0), cur);
            __nv_bfloat162 out_p[4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float fin = __bfloat162float(__float2bfloat16_rn(acc[i]));
                const __nv_bfloat16 upd = __float2bfloat16_rn(cur[i] + fin);
                rf[i] = __bfloat162float(upd);
                ss = fmaf(rf[i], rf[i], ss);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                out_p[p] = __floats2bfloat162_rn(rf[2 * p], rf[2 * p + 1]);
            }
            *reinterpret_cast<uint4*>(residual + row_off + col0) =
                *reinterpret_cast<const uint4*>(out_p);
        }
        ss = warp_sum(ss);
        if (lane == 0) sm_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
        }
        __syncthreads();
        const float inv = sm_red[0];
        if (col0 < hidden) {
            const uint4 nwu = *reinterpret_cast<const uint4*>(norm_w + col0);
            const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.x));
            const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.y));
            const float2 nw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.z));
            const float2 nw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.w));
            __nv_bfloat162 hp[4];
            hp[0] = __floats2bfloat162_rn(rf[0] * inv * nw0.x, rf[1] * inv * nw0.y);
            hp[1] = __floats2bfloat162_rn(rf[2] * inv * nw1.x, rf[3] * inv * nw1.y);
            hp[2] = __floats2bfloat162_rn(rf[4] * inv * nw2.x, rf[5] * inv * nw2.y);
            hp[3] = __floats2bfloat162_rn(rf[6] * inv * nw3.x, rf[7] * inv * nw3.y);
            *reinterpret_cast<uint4*>(h_out + row_off + col0) = *reinterpret_cast<const uint4*>(hp);
        }
        return;
    }

    float ss = 0.0f;
    for (int col = tid; col < hidden; col += 256) {
        const int g = col / group_size;
        const float coef = __bfloat162float(base[col]) + __bfloat162float(d_row[g]);
        float acc = coef * __bfloat162float(x[row_off + static_cast<std::size_t>(col)]);
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                const float c_tap =
                    __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                          static_cast<std::size_t>(col)]) +
                    __bfloat162float(d_row[tap * num_groups + g]);
                const std::size_t prev_off =
                    static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                acc = fmaf(c_tap, __bfloat162float(x[prev_off + static_cast<std::size_t>(col)]), acc);
            }
        }
        const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
        const float cur = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const __nv_bfloat16 updated = __float2bfloat16_rn(cur + __bfloat162float(fin));
        residual[row_off + static_cast<std::size_t>(col)] = updated;
        const float rf = __bfloat162float(updated);
        ss = fmaf(rf, rf, ss);
    }

    ss = warp_sum(ss);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];

    for (int col = tid; col < hidden; col += 256) {
        const float rf = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const float nw = __bfloat162float(norm_w[col]);
        h_out[row_off + static_cast<std::size_t>(col)] = __float2bfloat16_rn(rf * inv * nw);
    }
}

template <int HeadDim>
__device__ __forceinline__ void
fused_qkv_norm_rope_impl(const __nv_bfloat16* __restrict__ qkv,
                         const __nv_bfloat16* __restrict__ q_norm_w,
                         const __nv_bfloat16* __restrict__ k_norm_w,
                         __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                         __nv_bfloat16* __restrict__ v, int token, int h_idx, int lane,
                         int q_heads, int kv_heads, float rms_norm_eps,
                         float neg_2_log_theta_over_d, int64_t pos) {
    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* src_row =
        qkv + static_cast<std::size_t>(token) * static_cast<std::size_t>(qkv_stride);

    if (h_idx >= q_heads + kv_heads) {
        const int vh = h_idx - q_heads - kv_heads;
        const __nv_bfloat16* v_src = src_row + static_cast<std::size_t>(q_dim) +
                                     static_cast<std::size_t>(kv_dim) +
                                     static_cast<std::size_t>(vh) * HeadDim;
        __nv_bfloat16* v_dst =
            v + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) +
            static_cast<std::size_t>(vh) * HeadDim;
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] = reinterpret_cast<const uint2*>(v_src)[lane];
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                reinterpret_cast<const uint32_t*>(v_src)[lane];
        }
        return;
    }

    const bool is_q = h_idx < q_heads;
    const int head = is_q ? h_idx : (h_idx - q_heads);
    const __nv_bfloat16* src =
        src_row + static_cast<std::size_t>(is_q ? 0 : q_dim) +
        static_cast<std::size_t>(head) * HeadDim;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_dim) +
           static_cast<std::size_t>(head) * HeadDim)
        : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) +
           static_cast<std::size_t>(head) * HeadDim);

    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 64]);
        const float b0 = __bfloat162float(src[lane + 32]);
        const float b1 = __bfloat162float(src[lane + 96]);
        const float ss = warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 64])));
        const float nb0 = __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(nw[lane + 32])));
        const float nb1 = __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(nw[lane + 96])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 32]);
        const float ss = warp_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 32])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ q_norm_w,
                           const __nv_bfloat16* __restrict__ k_norm_w,
                           __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                           __nv_bfloat16* __restrict__ v, int q_heads, int kv_heads,
                           float rms_norm_eps, float neg_2_log_theta_over_d,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                           const int64_t* __restrict__ rope_pos_offset_dev) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t pos_off = (rope_pos_offset_dev != nullptr) ? *rope_pos_offset_dev : int64_t{0};
    const int64_t pos = (prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar) +
                        pos_off + static_cast<int64_t>(token);
    fused_qkv_norm_rope_impl<HeadDim>(qkv, q_norm_w, k_norm_w, q, k, v, token, h_idx, lane,
                                      q_heads, kv_heads, rms_norm_eps, neg_2_log_theta_over_d, pos);
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_qkv_norm_rope_batched_dev_kernel(const __nv_bfloat16* __restrict__ qkv,
                                       const __nv_bfloat16* __restrict__ q_norm_w,
                                       const __nv_bfloat16* __restrict__ k_norm_w,
                                       __nv_bfloat16* __restrict__ q,
                                       __nv_bfloat16* __restrict__ k,
                                       __nv_bfloat16* __restrict__ v, int block_size, int q_heads,
                                       int kv_heads, float rms_norm_eps,
                                       float neg_2_log_theta_over_d,
                                       const BatchDraftWaveDesc* __restrict__ desc) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int bi = token / block_size;
    const int local_tok = token - bi * block_size;
    const int64_t pos = desc->prefix_len[bi] + static_cast<int64_t>(local_tok);
    fused_qkv_norm_rope_impl<HeadDim>(qkv, q_norm_w, k_norm_w, q, k, v, token, h_idx, lane,
                                      q_heads, kv_heads, rms_norm_eps, neg_2_log_theta_over_d, pos);
}

template <int HeadDim>
__device__ __forceinline__ void
fused_kv_norm_rope_store_impl(const __nv_bfloat16* __restrict__ kv,
                              const __nv_bfloat16* __restrict__ k_norm_w,
                              __nv_bfloat16* __restrict__ k_ring,
                              __nv_bfloat16* __restrict__ v_ring, int token, int h_idx, int lane,
                              int kv_heads, float rms_norm_eps, float neg_2_log_theta_over_d,
                              int64_t pos, int ring_slots) {
    const int kv_dim = kv_heads * HeadDim;
    const int64_t slot = pos % static_cast<int64_t>(ring_slots);
    const __nv_bfloat16* src_row =
        kv + static_cast<std::size_t>(token) * static_cast<std::size_t>(2 * kv_dim);

    if (h_idx >= kv_heads) {
        const int vh = h_idx - kv_heads;
        const __nv_bfloat16* v_src =
            src_row + static_cast<std::size_t>(kv_dim) + static_cast<std::size_t>(vh) * HeadDim;
        __nv_bfloat16* v_dst =
            v_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
            static_cast<std::size_t>(vh) * HeadDim;
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] = reinterpret_cast<const uint2*>(v_src)[lane];
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                reinterpret_cast<const uint32_t*>(v_src)[lane];
        }
        return;
    }

    const __nv_bfloat16* src = src_row + static_cast<std::size_t>(h_idx) * HeadDim;
    __nv_bfloat16* dst =
        k_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(h_idx) * HeadDim;
    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 64]);
        const float b0 = __bfloat162float(src[lane + 32]);
        const float b1 = __bfloat162float(src[lane + 96]);
        const float ss = warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 64])));
        const float nb0 = __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(k_norm_w[lane + 32])));
        const float nb1 = __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(k_norm_w[lane + 96])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 32]);
        const float ss = warp_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 32])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_kv_norm_rope_store_kernel(const __nv_bfloat16* __restrict__ kv,
                                const __nv_bfloat16* __restrict__ k_norm_w,
                                __nv_bfloat16* __restrict__ k_ring,
                                __nv_bfloat16* __restrict__ v_ring, int kv_heads,
                                float rms_norm_eps, float neg_2_log_theta_over_d,
                                const int64_t* __restrict__ start_pos_dev,
                                int64_t start_pos_scalar, int ring_slots,
                                const int32_t* __restrict__ valid_rows_dev) {
    const int token = static_cast<int>(blockIdx.x);
    if (valid_rows_dev != nullptr && token >= *valid_rows_dev) return;
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t pos = (start_pos_dev != nullptr ? *start_pos_dev : start_pos_scalar) +
                        static_cast<int64_t>(token);
    fused_kv_norm_rope_store_impl<HeadDim>(kv, k_norm_w, k_ring, v_ring, token, h_idx, lane,
                                           kv_heads, rms_norm_eps, neg_2_log_theta_over_d, pos,
                                           ring_slots);
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_kv_norm_rope_store_batched_dev_kernel(
    const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ k_norm_w,
    const BatchCommitDevDesc* __restrict__ desc, std::size_t layer_k_off_elems,
    std::size_t layer_v_off_elems, int kv_heads, float rms_norm_eps, float neg_2_log_theta_over_d,
    int ring_slots) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int bi = static_cast<int>(desc->row_slot[token]);
    const int local_row = static_cast<int>(desc->row_local[token]);
    const int64_t pos = desc->start_pos[bi] + static_cast<int64_t>(local_row);
    __nv_bfloat16* base = desc->kv_ring_base[bi];
    fused_kv_norm_rope_store_impl<HeadDim>(kv, k_norm_w, base + layer_k_off_elems,
                                           base + layer_v_off_elems, token, h_idx, lane, kv_heads,
                                           rms_norm_eps, neg_2_log_theta_over_d, pos, ring_slots);
}

__global__ void __launch_bounds__(256)
grouped_conv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out,
                    int hidden, int block_size, int taps, int group_size, int num_groups,
                    int delta_row_stride, int delta_side_offset, bool add_to_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;

    const int g = col / group_size;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset + g;

    float coef = __bfloat162float(base[col]) + __bfloat162float(d_row[0]);
    float acc = coef * __bfloat162float(x[row_off + static_cast<std::size_t>(col)]);

    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                      static_cast<std::size_t>(col)]) +
                __bfloat162float(d_row[tap * num_groups]);
            const std::size_t prev_off =
                static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
            acc = fmaf(c_tap, __bfloat162float(x[prev_off + static_cast<std::size_t>(col)]), acc);
        }
    }

    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    if (add_to_out) {
        const float cur = __bfloat162float(out[row_off + static_cast<std::size_t>(col)]);
        out[row_off + static_cast<std::size_t>(col)] =
            __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + static_cast<std::size_t>(col)] = fin;
    }
}

__global__ void __launch_bounds__(256)
split_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q,
                 __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, int q_dim,
                 int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int total = q_dim + 2 * kv_dim;
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= total) return;

    const __nv_bfloat16 val =
        qkv[static_cast<std::size_t>(row) * static_cast<std::size_t>(total) +
            static_cast<std::size_t>(col)];
    if (col < q_dim) {
        q[static_cast<std::size_t>(row) * static_cast<std::size_t>(q_dim) +
          static_cast<std::size_t>(col)] = val;
    } else if (col < q_dim + kv_dim) {
        k[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim)] = val;
    } else {
        v[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim - kv_dim)] = val;
    }
}

__global__ void __launch_bounds__(256)
store_ring_kv_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                     __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
                     int64_t start_pos, int ring_slots, int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= kv_dim) return;

    const int64_t slot = (start_pos + static_cast<int64_t>(row)) % static_cast<int64_t>(ring_slots);
    const std::size_t src =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    const std::size_t dst =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

constexpr int k_attn_tile = 16;
constexpr int k_attn_max_splits = 64;
constexpr int k_attn_max_partial_slots = 8192;

struct AttnScratchDev {
    float* ws_o = nullptr;
    float* ws_ml = nullptr;
};

int current_device_sms() {
    thread_local int cache[16] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (dev >= 0 && dev < 16) cache[dev] = sms;
    return sms;
}

AttnScratchDev attn_scratch_for_current_device() {
    constexpr std::size_t k_o_bytes =
        static_cast<std::size_t>(k_attn_max_partial_slots) * 128u * sizeof(float);
    constexpr std::size_t k_ml_bytes =
        static_cast<std::size_t>(k_attn_max_partial_slots) * 2u * sizeof(float);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < static_cast<int>(bufs.size()), "dflash2: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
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
            bufs[d] = cuda::DeviceBuffer(k_o_bytes + k_ml_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return AttnScratchDev{reinterpret_cast<float*>(base),
                          reinterpret_cast<float*>(base + k_o_bytes)};
}

template <int HeadDim, int Warps>
union AttnSmem {
    uint16_t qs[Warps * 8 * HeadDim];
    struct {
        uint16_t kt[2][k_attn_tile * HeadDim];
        uint16_t vt[2][k_attn_tile * HeadDim];
    } kv;
};

template <int HeadDim, int Warps, bool DirectOut>
__device__ __forceinline__ void
block_attention_mma_impl(AttnSmem<HeadDim, Warps>& sm, const __nv_bfloat16* __restrict__ q,
                         const __nv_bfloat16* __restrict__ k_blk,
                         const __nv_bfloat16* __restrict__ v_blk,
                         const __nv_bfloat16* __restrict__ k_ring,
                         const __nv_bfloat16* __restrict__ v_ring,
                         __nv_bfloat16* __restrict__ out, float* __restrict__ ws_o,
                         float* __restrict__ ws_ml, int block_size, int q_heads, int kv_heads,
                         int64_t prefix_len, int ring_slots, int sliding_window, bool is_causal) {
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(Warps == 4 || Warps == 8);
    constexpr int k_threads = Warps * 32;
    constexpr int k_q_tile = Warps * 8;
    constexpr int k_chunks8 = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_kv_u4 = k_attn_tile * k_chunks8;
    constexpr float k_scale_log2e = (HeadDim == 128) ? (0.08838834764831845f * 1.4426950408889634f)
                                                     : (0.125f * 1.4426950408889634f);

    const int split = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int kv_q_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const int q_tiles = (queries_per_kv + k_q_tile - 1) / k_q_tile;
    const int kvh = kv_q_idx / q_tiles;
    const int qt = kv_q_idx - kvh * q_tiles;
    const int q_local_base = qt * k_q_tile;
    const int total_queries = q_heads * block_size;
    const int kv_dim = kv_heads * HeadDim;

    int64_t k_min_base = 0;
    if (sliding_window > 0) {
        const int64_t w_lo0 = prefix_len - static_cast<int64_t>(sliding_window - 1);
        if (w_lo0 > k_min_base) k_min_base = w_lo0;
    }
    const int64_t r_lo = prefix_len - static_cast<int64_t>(ring_slots);
    if (r_lo > k_min_base) k_min_base = r_lo;
    const int64_t ctx_count = (prefix_len > k_min_base) ? (prefix_len - k_min_base) : 0;
    const int64_t total_union_k = ctx_count + static_cast<int64_t>(block_size);

    const int64_t tiles_total = (total_union_k + k_attn_tile - 1) / k_attn_tile;
    const int64_t base_t = tiles_total / num_splits;
    const int64_t rem_t = tiles_total - base_t * num_splits;
    const int64_t tile_begin =
        static_cast<int64_t>(split) * base_t + min(static_cast<int64_t>(split), rem_t);
    const int64_t tile_end = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int64_t split_lo = tile_begin * k_attn_tile;
    const int64_t split_hi = min(tile_end * k_attn_tile, total_union_k);

    if (split_lo >= split_hi) {
        if constexpr (!DirectOut) {
            if (tid < k_q_tile) {
                const int q_idx = q_local_base + tid;
                if (q_idx < queries_per_kv) {
                    const int q_global = kvh * queries_per_kv + q_idx;
                    const std::size_t slot_idx =
                        static_cast<std::size_t>(split) * static_cast<std::size_t>(total_queries) +
                        static_cast<std::size_t>(q_global);
                    *reinterpret_cast<float2*>(ws_ml + slot_idx * 2u) = make_float2(-INFINITY, 0.0f);
                }
            }
        }
        return;
    }

    constexpr int k_q_iters = (k_q_tile * k_chunks8) / k_threads;
    {
        uint4 qv[k_q_iters];
#pragma unroll
        for (int j = 0; j < k_q_iters; ++j) {
            const int idx = tid + k_threads * j;
            const int r = idx / k_chunks8;
            const int piece = idx - r * k_chunks8;
            const int q_idx = q_local_base + r;
            if (q_idx < queries_per_kv) {
                const int qh = kvh * gqa + (q_idx / block_size);
                const int qi = q_idx - (q_idx / block_size) * block_size;
                const std::size_t q_off =
                    (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
                     static_cast<std::size_t>(qh)) *
                        HeadDim +
                    static_cast<std::size_t>(piece) * 8u;
                qv[j] = *reinterpret_cast<const uint4*>(q + q_off);
            } else {
                qv[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int j = 0; j < k_q_iters; ++j) {
            const int idx = tid + k_threads * j;
            const int r = idx / k_chunks8;
            const int piece = idx - r * k_chunks8;
            *reinterpret_cast<uint4*>(
                &sm.qs[seppia::kernels::swizzle_chunk<k_chunks8>(r, piece)]) = qv[j];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gl = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int lr = lane & 7;

    uint32_t qb[k_d16][2];
#pragma unroll
    for (int s = 0; s < k_d16; ++s) {
        seppia::kernels::ldmatrix_x2(
            qb[s], &sm.qs[seppia::kernels::swizzle_chunk<k_chunks8>(warp * 8 + lr,
                                                                    2 * s + (lm & 1))]);
    }
    __syncthreads();

    int rel_lo[2];
    int rel_hi[2];
    bool q_valid[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int q_idx = q_local_base + warp * 8 + 2 * t + e;
        q_valid[e] = (q_idx < queries_per_kv);
        if (q_valid[e]) {
            const int qi = q_idx - (q_idx / block_size) * block_size;
            int64_t k_min_q = k_min_base;
            if (sliding_window > 0) {
                const int64_t w_lo = prefix_len + static_cast<int64_t>(qi) -
                                     static_cast<int64_t>(sliding_window - 1);
                if (w_lo > k_min_q) k_min_q = w_lo;
            }
            const int64_t t_lo = min(ctx_count, k_min_q - k_min_base);
            const int64_t t_hi =
                ctx_count +
                (is_causal ? static_cast<int64_t>(qi + 1) : static_cast<int64_t>(block_size));
            const int64_t qlo = max(t_lo, split_lo);
            const int64_t qhi = min(t_hi, split_hi);
            if (qlo < qhi) {
                rel_lo[e] = static_cast<int>(qlo - split_lo);
                rel_hi[e] = static_cast<int>(qhi - split_lo);
            } else {
                rel_lo[e] = 1;
                rel_hi[e] = 0;
            }
        } else {
            rel_lo[e] = 1;
            rel_hi[e] = 0;
        }
    }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    float oacc[k_d16][4];
#pragma unroll
    for (int d = 0; d < k_d16; ++d) {
        oacc[d][0] = 0.0f;
        oacc[d][1] = 0.0f;
        oacc[d][2] = 0.0f;
        oacc[d][3] = 0.0f;
    }

    auto wrap_slot = [&](int s) {
        while (s >= ring_slots) s -= ring_slots;
        return s;
    };

    auto issue_kv = [&](int stage, int64_t t0, int slot_t0) {
        if constexpr (k_threads <= k_kv_u4) {
            constexpr int k_iters = k_kv_u4 / k_threads;
#pragma unroll
            for (int j = 0; j < k_iters; ++j) {
                const int idx = tid + k_threads * j;
                const int key_local = idx / k_chunks8;
                const int piece = idx - key_local * k_chunks8;
                const int64_t key = t0 + key_local;
                const bool live = key < split_hi;
                const __nv_bfloat16* k_src = k_blk;
                const __nv_bfloat16* v_src = v_blk;
                if (live) {
                    if (key < ctx_count) {
                        const int slot = wrap_slot(slot_t0 + key_local);
                        const std::size_t off =
                            static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * HeadDim +
                            static_cast<std::size_t>(piece) * 8u;
                        k_src = k_ring + off;
                        v_src = v_ring + off;
                    } else {
                        const std::size_t bi = static_cast<std::size_t>(key - ctx_count);
                        const std::size_t off = bi * static_cast<std::size_t>(kv_dim) +
                                                static_cast<std::size_t>(kvh) * HeadDim +
                                                static_cast<std::size_t>(piece) * 8u;
                        k_src = k_blk + off;
                        v_src = v_blk + off;
                    }
                }
                const int sm_idx = seppia::kernels::swizzle_chunk<k_chunks8>(key_local, piece);
                seppia::kernels::cp_async16(&sm.kv.kt[stage][sm_idx], k_src, live ? 16 : 0);
                seppia::kernels::cp_async16(&sm.kv.vt[stage][sm_idx], v_src, live ? 16 : 0);
            }
        } else {
            const bool is_v = tid >= k_kv_u4;
            const int idx = is_v ? (tid - k_kv_u4) : tid;
            const int key_local = idx / k_chunks8;
            const int piece = idx - key_local * k_chunks8;
            const int64_t key = t0 + key_local;
            const bool live = key < split_hi;
            const __nv_bfloat16* src = is_v ? v_blk : k_blk;
            if (live) {
                if (key < ctx_count) {
                    const int slot = wrap_slot(slot_t0 + key_local);
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim +
                        static_cast<std::size_t>(piece) * 8u;
                    src = (is_v ? v_ring : k_ring) + off;
                } else {
                    const std::size_t bi = static_cast<std::size_t>(key - ctx_count);
                    const std::size_t off = bi * static_cast<std::size_t>(kv_dim) +
                                            static_cast<std::size_t>(kvh) * HeadDim +
                                            static_cast<std::size_t>(piece) * 8u;
                    src = (is_v ? v_blk : k_blk) + off;
                }
            }
            const int sm_idx = seppia::kernels::swizzle_chunk<k_chunks8>(key_local, piece);
            uint16_t* dst = is_v ? &sm.kv.vt[stage][sm_idx] : &sm.kv.kt[stage][sm_idx];
            seppia::kernels::cp_async16(dst, src, live ? 16 : 0);
        }
        seppia::kernels::cp_async_commit();
    };

    auto compute_tile = [&](int buf, int tile_rel) {
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < k_d16; ++s) {
            uint32_t a[4];
            seppia::kernels::ldmatrix_x4(
                a, &sm.kv.kt[buf][seppia::kernels::swizzle_chunk<k_chunks8>(8 * (lm & 1) + lr,
                                                                            2 * s + (lm >> 1))]);
            seppia::kernels::mma_m16n8k16_bf16(sc, a, qb[s]);
        }

        float alpha[2];
        uint16_t pb16[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int k0 = tile_rel + gl;
            const int k1 = k0 + 8;
            const bool v0 = (k0 >= rel_lo[e]) && (k0 < rel_hi[e]);
            const bool v1 = (k1 >= rel_lo[e]) && (k1 < rel_hi[e]);
            const float x0 = v0 ? (sc[e] * k_scale_log2e) : -INFINITY;
            const float x1 = v1 ? (sc[2 + e] * k_scale_log2e) : -INFINITY;
            float mt = fmaxf(x0, x1);
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) {
                mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, sh));
            }
            const float m_new = fmaxf(m_run[e], mt);
            alpha[e] = (m_new == m_run[e])
                           ? 1.0f
                           : ((m_run[e] == -INFINITY)
                                  ? 0.0f
                                  : seppia::kernels::ex2_approx_ftz(m_run[e] - m_new));
            pb16[e][0] = seppia::kernels::f32_to_bf16_bits(
                v0 ? seppia::kernels::ex2_approx_ftz(x0 - m_new) : 0.0f);
            pb16[e][1] = seppia::kernels::f32_to_bf16_bits(
                v1 ? seppia::kernels::ex2_approx_ftz(x1 - m_new) : 0.0f);
            float ps = seppia::kernels::bf16_bits_to_f32(pb16[e][0]) +
                       seppia::kernels::bf16_bits_to_f32(pb16[e][1]);
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) {
                ps += __shfl_xor_sync(0xFFFFFFFFu, ps, sh);
            }
            l_run[e] = fmaf(l_run[e], alpha[e], ps);
            m_run[e] = m_new;
        }

        const uint32_t p0 =
            static_cast<uint32_t>(pb16[0][0]) | (static_cast<uint32_t>(pb16[1][0]) << 16);
        const uint32_t p1 =
            static_cast<uint32_t>(pb16[0][1]) | (static_cast<uint32_t>(pb16[1][1]) << 16);
        const uint32_t pf[2] = {seppia::kernels::movmatrix_x1(p0),
                                seppia::kernels::movmatrix_x1(p1)};

        const bool rescale = __any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f);
#pragma unroll
        for (int d = 0; d < k_d16; ++d) {
            if (rescale) {
                oacc[d][0] *= alpha[0];
                oacc[d][1] *= alpha[1];
                oacc[d][2] *= alpha[0];
                oacc[d][3] *= alpha[1];
            }
            uint32_t a[4];
            seppia::kernels::ldmatrix_x4_trans(
                a, &sm.kv.vt[buf][seppia::kernels::swizzle_chunk<k_chunks8>(8 * (lm >> 1) + lr,
                                                                            2 * d + (lm & 1))]);
            seppia::kernels::mma_m16n8k16_bf16(oacc[d], a, pf);
        }
    };

    int slot_t0 = static_cast<int>((k_min_base + split_lo) % static_cast<int64_t>(ring_slots));
    issue_kv(0, split_lo, slot_t0);
    int step = 0;
    for (int64_t t0 = split_lo; t0 < split_hi; t0 += k_attn_tile, ++step) {
        const int cur = step & 1;
        const bool has_next = (t0 + k_attn_tile) < split_hi;
        if (has_next) {
            slot_t0 = wrap_slot(slot_t0 + k_attn_tile);
            issue_kv(cur ^ 1, t0 + k_attn_tile, slot_t0);
            seppia::kernels::cp_async_wait<1>();
        } else {
            seppia::kernels::cp_async_wait<0>();
        }
        __syncthreads();
        compute_tile(cur, static_cast<int>(t0 - split_lo));
        if (has_next) __syncthreads();
    }

    auto emit_query = [&](int e, bool valid, float m_val, float l_val) {
        if (!valid) return;
        const int q_idx = q_local_base + warp * 8 + 2 * t + e;
        if constexpr (DirectOut) {
            const int qh = kvh * gqa + (q_idx / block_size);
            const int qi = q_idx - (q_idx / block_size) * block_size;
            const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            __nv_bfloat16* dst =
                out + (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
                       static_cast<std::size_t>(qh)) *
                          HeadDim;
#pragma unroll
            for (int d = 0; d < k_d16; ++d) {
                const float v0 = (e == 0) ? oacc[d][0] : oacc[d][1];
                const float v1 = (e == 0) ? oacc[d][2] : oacc[d][3];
                dst[16 * d + gl] = __float2bfloat16_rn(v0 * inv);
                dst[16 * d + gl + 8] = __float2bfloat16_rn(v1 * inv);
            }
        } else {
            const int q_global = kvh * queries_per_kv + q_idx;
            const std::size_t slot_idx =
                static_cast<std::size_t>(split) * static_cast<std::size_t>(total_queries) +
                static_cast<std::size_t>(q_global);
            if (m_val != -INFINITY) {
                float* dst_o = ws_o + slot_idx * HeadDim;
#pragma unroll
                for (int d = 0; d < k_d16; ++d) {
                    dst_o[16 * d + gl] = (e == 0) ? oacc[d][0] : oacc[d][1];
                    dst_o[16 * d + gl + 8] = (e == 0) ? oacc[d][2] : oacc[d][3];
                }
            }
            if (gl == 0) {
                *reinterpret_cast<float2*>(ws_ml + slot_idx * 2u) = make_float2(m_val, l_val);
            }
        }
    };
    emit_query(0, q_valid[0], m_run[0], l_run[0]);
    emit_query(1, q_valid[1], m_run[1], l_run[1]);
}

template <int HeadDim, int Warps, bool DirectOut>
__global__ void __launch_bounds__(Warps * 32)
block_attention_mma_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k_blk,
                           const __nv_bfloat16* __restrict__ v_blk,
                           const __nv_bfloat16* __restrict__ k_ring,
                           const __nv_bfloat16* __restrict__ v_ring,
                           __nv_bfloat16* __restrict__ out, float* __restrict__ ws_o,
                           float* __restrict__ ws_ml, int block_size, int q_heads, int kv_heads,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                           int ring_slots, int sliding_window, bool is_causal) {
    __shared__ __align__(16) AttnSmem<HeadDim, Warps> sm;
    const int64_t prefix_len = prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar;
    block_attention_mma_impl<HeadDim, Warps, DirectOut>(
        sm, q, k_blk, v_blk, k_ring, v_ring, out, ws_o, ws_ml, block_size, q_heads, kv_heads,
        prefix_len, ring_slots, sliding_window, is_causal);
}

template <int HeadDim, int Warps, bool DirectOut>
__global__ void
__launch_bounds__(Warps * 32, HeadDim <= 64 ? (Warps == 8 ? 3 : 4) : 2)
block_attention_mma_batched_dev_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk, const BatchDraftWaveDesc* __restrict__ desc,
    std::size_t layer_k_off_elems, std::size_t layer_v_off_elems, __nv_bfloat16* __restrict__ out,
    float* __restrict__ ws_o, float* __restrict__ ws_ml, int block_size, int q_heads, int kv_heads,
    int ring_slots, int sliding_window, bool is_causal) {
    __shared__ __align__(16) AttnSmem<HeadDim, Warps> sm;
    const int bi = static_cast<int>(blockIdx.z);
    const std::size_t q_slot_stride =
        static_cast<std::size_t>(block_size) * static_cast<std::size_t>(q_heads * HeadDim);
    const std::size_t kv_slot_stride =
        static_cast<std::size_t>(block_size) * static_cast<std::size_t>(kv_heads * HeadDim);
    const std::size_t partial_off =
        static_cast<std::size_t>(bi) * static_cast<std::size_t>(gridDim.x) *
        static_cast<std::size_t>(q_heads * block_size);
    const __nv_bfloat16* base = desc->kv_ring_base[bi];
    block_attention_mma_impl<HeadDim, Warps, DirectOut>(
        sm, q + static_cast<std::size_t>(bi) * q_slot_stride,
        k_blk + static_cast<std::size_t>(bi) * kv_slot_stride,
        v_blk + static_cast<std::size_t>(bi) * kv_slot_stride, base + layer_k_off_elems,
        base + layer_v_off_elems, out + static_cast<std::size_t>(bi) * q_slot_stride,
        ws_o != nullptr ? (ws_o + partial_off * HeadDim) : nullptr,
        ws_ml != nullptr ? (ws_ml + partial_off * 2u) : nullptr, block_size, q_heads, kv_heads,
        desc->prefix_len[bi], ring_slots, sliding_window, is_causal);
}

struct CombineSmem {
    float sh_m[2];
    float sh_l[2];
    float sh_f[k_attn_max_splits];
};

template <int HeadDim>
__device__ __forceinline__ void
block_attention_combine_impl(CombineSmem& sm, const float* __restrict__ ws_o,
                             const float* __restrict__ ws_ml, int num_splits, int block_size,
                             int q_heads, int kv_heads, __nv_bfloat16* __restrict__ out) {
    const int q_global = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int warp = d >> 5;
    const int lane = d & 31;
    const int total_queries = q_heads * block_size;

    float mc = -INFINITY;
    float lc = 0.0f;
    if (d < num_splits) {
        const std::size_t idx =
            static_cast<std::size_t>(d) * static_cast<std::size_t>(total_queries) +
            static_cast<std::size_t>(q_global);
        const float2 ml = *reinterpret_cast<const float2*>(ws_ml + idx * 2u);
        mc = ml.x;
        lc = ml.y;
    }
    if (warp < 2) {
        const float wm = warp_max(mc);
        if (lane == 0) sm.sh_m[warp] = wm;
    }
    __syncthreads();
    const float m_all = fmaxf(sm.sh_m[0], sm.sh_m[1]);
    if (warp < 2) {
        const float fc = (d < num_splits && mc != -INFINITY && lc > 0.0f)
                             ? seppia::kernels::ex2_approx_ftz(mc - m_all)
                             : 0.0f;
        if (d < k_attn_max_splits) sm.sh_f[d] = fc;
        const float wl = warp_sum(lc * fc);
        if (lane == 0) sm.sh_l[warp] = wl;
    }
    __syncthreads();
    const float l_all = sm.sh_l[0] + sm.sh_l[1];

    float o = 0.0f;
    for (int c = 0; c < num_splits; ++c) {
        const float w = sm.sh_f[c];
        if (w != 0.0f) {
            const std::size_t idx =
                static_cast<std::size_t>(c) * static_cast<std::size_t>(total_queries) +
                static_cast<std::size_t>(q_global);
            o = fmaf(ws_o[idx * HeadDim + d], w, o);
        }
    }
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const int kvh = q_global / queries_per_kv;
    const int q_in_kv = q_global - kvh * queries_per_kv;
    const int qh = kvh * gqa + (q_in_kv / block_size);
    const int qi = q_in_kv - (q_in_kv / block_size) * block_size;
    const std::size_t out_off =
        (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
         static_cast<std::size_t>(qh)) *
            HeadDim +
        static_cast<std::size_t>(d);
    out[out_off] = __float2bfloat16_rn(l_all > 0.0f ? (o / l_all) : 0.0f);
}

template <int HeadDim>
__global__ void __launch_bounds__(HeadDim)
block_attention_combine_kernel(const float* __restrict__ ws_o, const float* __restrict__ ws_ml,
                               int num_splits, int block_size, int q_heads, int kv_heads,
                               __nv_bfloat16* __restrict__ out) {
    __shared__ CombineSmem sm;
    block_attention_combine_impl<HeadDim>(sm, ws_o, ws_ml, num_splits, block_size, q_heads,
                                          kv_heads, out);
}

template <int HeadDim>
__global__ void __launch_bounds__(HeadDim)
block_attention_combine_batched_kernel(const float* __restrict__ ws_o,
                                       const float* __restrict__ ws_ml, int num_splits,
                                       int block_size, int q_heads, int kv_heads,
                                       __nv_bfloat16* __restrict__ out) {
    __shared__ CombineSmem sm;
    const int bi = static_cast<int>(blockIdx.y);
    const int total_queries = q_heads * block_size;
    const std::size_t partial_off = static_cast<std::size_t>(bi) *
                                    static_cast<std::size_t>(num_splits) *
                                    static_cast<std::size_t>(total_queries);
    const std::size_t out_slot_stride =
        static_cast<std::size_t>(block_size) * static_cast<std::size_t>(q_heads * HeadDim);
    block_attention_combine_impl<HeadDim>(
        sm, ws_o + partial_off * HeadDim, ws_ml + partial_off * 2u, num_splits, block_size, q_heads,
        kv_heads, out + static_cast<std::size_t>(bi) * out_slot_stride);
}

template <int HeadDim>
void launch_block_attention_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                                const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size,
                                int q_heads, int kv_heads, const int64_t* prefix_len_dev,
                                int64_t prefix_len, int ring_slots, int sliding_window,
                                bool is_causal, Stream stream) {
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const bool use_8_warps = queries_per_kv > 32;
    const int q_tile = use_8_warps ? 64 : 32;
    const int q_tiles = (queries_per_kv + q_tile - 1) / q_tile;
    const int base_ctas = kv_heads * q_tiles;
    const int total_queries = q_heads * block_size;

    int max_ctx = (sliding_window > 0 && sliding_window < ring_slots) ? sliding_window : ring_slots;
    if (prefix_len_dev == nullptr && prefix_len < max_ctx) {
        max_ctx = static_cast<int>(prefix_len);
    }
    const int max_k = max_ctx + block_size;
    const int sms = current_device_sms();
    const int target_ctas = sms > 0 ? sms : 74;
    const int want_splits = std::max(1, (target_ctas + base_ctas - 1) / base_ctas);
    const int max_by_k = std::max(1, (max_k + 47) / 48);
    const int max_by_buf = std::max(1, k_attn_max_partial_slots / total_queries);
    const int num_splits = std::min({want_splits, max_by_k, max_by_buf, k_attn_max_splits});

    const dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(base_ctas));
    if (num_splits == 1) {
        if (use_8_warps) {
            block_attention_mma_kernel<HeadDim, 8, true><<<grid, 256, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, nullptr, nullptr, block_size, q_heads,
                kv_heads, prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
        } else {
            block_attention_mma_kernel<HeadDim, 4, true><<<grid, 128, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, nullptr, nullptr, block_size, q_heads,
                kv_heads, prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
        }
        return;
    }

    const AttnScratchDev ws = attn_scratch_for_current_device();
    if (use_8_warps) {
        block_attention_mma_kernel<HeadDim, 8, false><<<grid, 256, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, ws.ws_o, ws.ws_ml, block_size, q_heads, kv_heads,
            prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
    } else {
        block_attention_mma_kernel<HeadDim, 4, false><<<grid, 128, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, ws.ws_o, ws.ws_ml, block_size, q_heads, kv_heads,
            prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
    }
    CUDA_CHECK(cudaGetLastError());
    block_attention_combine_kernel<HeadDim>
        <<<static_cast<unsigned>(total_queries), HeadDim, 0, stream>>>(
            ws.ws_o, ws.ws_ml, num_splits, block_size, q_heads, kv_heads, out);
}

template <int HeadDim>
void launch_block_attention_mma_batched_dev(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                            const __nv_bfloat16* v_blk,
                                            const BatchDraftWaveDesc* desc_dev,
                                            std::size_t layer_k_off_elems,
                                            std::size_t layer_v_off_elems, __nv_bfloat16* out,
                                            int batch_size, int block_size, int q_heads,
                                            int kv_heads, int ring_slots, int sliding_window,
                                            bool is_causal, Stream stream) {
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const bool use_8_warps = queries_per_kv > 32;
    const int q_tile = use_8_warps ? 64 : 32;
    const int q_tiles = (queries_per_kv + q_tile - 1) / q_tile;
    const int base_ctas = kv_heads * q_tiles;
    const int total_queries = q_heads * block_size;

    const int max_ctx =
        (sliding_window > 0 && sliding_window < ring_slots) ? sliding_window : ring_slots;
    const int max_k = max_ctx + block_size;
    const int sms = current_device_sms();
    const int target_ctas = sms > 0 ? sms : 74;
    const int base_total = base_ctas * batch_size;
    const int want_splits = std::max(1, (target_ctas + base_total - 1) / base_total);
    const int max_by_k = std::max(1, (max_k + 47) / 48);
    const int denom = total_queries * batch_size;
    const int num_splits =
        (denom > k_attn_max_partial_slots)
            ? 1
            : std::min({want_splits, max_by_k, k_attn_max_partial_slots / denom, k_attn_max_splits});

    const dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(base_ctas),
                    static_cast<unsigned>(batch_size));
    if (num_splits == 1) {
        if (use_8_warps) {
            block_attention_mma_batched_dev_kernel<HeadDim, 8, true><<<grid, 256, 0, stream>>>(
                q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, nullptr,
                nullptr, block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal);
        } else {
            block_attention_mma_batched_dev_kernel<HeadDim, 4, true><<<grid, 128, 0, stream>>>(
                q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, nullptr,
                nullptr, block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal);
        }
        return;
    }

    const AttnScratchDev ws = attn_scratch_for_current_device();
    if (use_8_warps) {
        block_attention_mma_batched_dev_kernel<HeadDim, 8, false><<<grid, 256, 0, stream>>>(
            q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, ws.ws_o, ws.ws_ml,
            block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal);
    } else {
        block_attention_mma_batched_dev_kernel<HeadDim, 4, false><<<grid, 128, 0, stream>>>(
            q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, ws.ws_o, ws.ws_ml,
            block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal);
    }
    CUDA_CHECK(cudaGetLastError());
    const dim3 cgrid(static_cast<unsigned>(total_queries), static_cast<unsigned>(batch_size));
    block_attention_combine_batched_kernel<HeadDim><<<cgrid, HeadDim, 0, stream>>>(
        ws.ws_o, ws.ws_ml, num_splits, block_size, q_heads, kv_heads, out);
}

template <int U>
__device__ __forceinline__ void warp_extract_topk(float (&vals)[U], int32_t (&ids)[U], int top_k,
                                                  int lane, float* dst_vals, int32_t* dst_ids) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
        vals[u] = seppia::kernels::common::sanitize_topk_logit(vals[u]);
    }
    for (int r = 0; r < top_k; ++r) {
        float my_v = vals[0];
        int32_t my_i = ids[0];
        int best_u = 0;
#pragma unroll
        for (int u = 1; u < U; ++u) {
            if (seppia::kernels::common::topk_better(vals[u], ids[u], my_v, my_i)) {
                my_v = vals[u];
                my_i = ids[u];
                best_u = u;
            }
        }
        float bv = my_v;
        int32_t bi = my_i;
        seppia::kernels::common::warp_argmax_id(bv, bi);
        if (lane == 0) {
            dst_vals[r] = bv;
            dst_ids[r] = bi;
        }
        const uint32_t match =
            __ballot_sync(0xFFFFFFFFu, bi != 0x7FFFFFFF && my_i == bi && my_v == bv);
        if (match != 0u && (__ffs(static_cast<int>(match)) - 1) == lane) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (u == best_u) {
                    vals[u] = -INFINITY;
                    ids[u] = 0x7FFFFFFF;
                }
            }
        }
    }
}

__device__ __forceinline__ void block_seed_topk_1024(float (&vals)[4], int32_t (&ids)[4], int tid,
                                                     int top_k, float* sm_vals, int32_t* sm_ids,
                                                     float* sm_wvals, int32_t* sm_wids,
                                                     float* sm_kth_val, int32_t* sm_kth_id) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    warp_extract_topk<4>(vals, ids, top_k, lane, sm_wvals + warp * top_k, sm_wids + warp * top_k);
    __syncthreads();
    if (warp == 0) {
        const int n_cand = 8 * top_k;
        if (n_cand <= 128) {
            float cv[4];
            int32_t ci[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p = u * 32 + lane;
                cv[u] = (p < n_cand) ? sm_wvals[p] : -INFINITY;
                ci[u] = (p < n_cand) ? sm_wids[p] : 0x7FFFFFFF;
            }
            warp_extract_topk<4>(cv, ci, top_k, lane, sm_vals, sm_ids);
        } else {
            float cv[8];
            int32_t ci[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int p = u * 32 + lane;
                cv[u] = (p < n_cand) ? sm_wvals[p] : -INFINITY;
                ci[u] = (p < n_cand) ? sm_wids[p] : 0x7FFFFFFF;
            }
            warp_extract_topk<8>(cv, ci, top_k, lane, sm_vals, sm_ids);
        }
        if (lane == 0) {
            *sm_kth_val = sm_vals[top_k - 1];
            *sm_kth_id = sm_ids[top_k - 1];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void merge_smem_tile4(const float (&vals)[4], const int32_t (&ids)[4],
                                                 const bool (&pass)[4], int local_cnt, int tid,
                                                 int top_k, float* sm_vals, int32_t* sm_ids,
                                                 float* sm_cvals, int32_t* sm_cids, int* sm_count,
                                                 float* sm_kth_val, int32_t* sm_kth_id) {
    if (!__syncthreads_or(local_cnt > 0)) return;
    if (local_cnt > 0) {
        int slot = atomicAdd(sm_count, local_cnt);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (pass[u]) {
                sm_cvals[slot] = vals[u];
                sm_cids[slot] = ids[u];
                ++slot;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int n = *sm_count;
        for (int i = 0; i < n; ++i) {
            seppia::kernels::common::insert_topk_smem(sm_vals, sm_ids, top_k, sm_cvals[i],
                                                      sm_cids[i]);
        }
        *sm_kth_val = sm_vals[top_k - 1];
        *sm_kth_id = sm_ids[top_k - 1];
        *sm_count = 0;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[1024];
    __shared__ int32_t sm_cids[1024];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid == 0) sm_count = 0;

    const float* row_ptr = logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    float svals[4];
    int32_t sids[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = begin + u * 256 + tid;
        const bool in_bounds = (idx < end);
        svals[u] = in_bounds ? seppia::kernels::common::sanitize_topk_logit(__ldg(row_ptr + idx))
                             : -INFINITY;
        sids[u] = in_bounds ? idx : 0x7FFFFFFF;
    }
    block_seed_topk_1024(svals, sids, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_kth_val,
                         &sm_kth_id);

    for (int base = begin + 1024; base < end; base += 1024) {
        const float kth_v = sm_kth_val;
        const int32_t kth_i = sm_kth_id;
        float vals[4];
        int32_t ids[4];
        bool pass[4];
        int local_cnt = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = base + u * 256 + tid;
            const bool in_bounds = idx < end;
            const float v =
                in_bounds ? seppia::kernels::common::sanitize_topk_logit(__ldg(row_ptr + idx))
                          : -INFINITY;
            const bool p = in_bounds && seppia::kernels::common::topk_better(v, idx, kth_v, kth_i);
            vals[u] = v;
            ids[u] = idx;
            pass[u] = p;
            local_cnt += p ? 1 : 0;
        }
        merge_smem_tile4(vals, ids, pass, local_cnt, tid, top_k, sm_vals, sm_ids, sm_cvals,
                         sm_cids, &sm_count, &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[tid];
        stage_ids[out_idx] = sm_ids[tid];
    }
}

__global__ void __launch_bounds__(256)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   int num_chunks, int top_k, float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out,
                   const int32_t* __restrict__ row_map) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total = num_chunks * top_k;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[1024];
    __shared__ int32_t sm_cids[1024];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid == 0) sm_count = 0;

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);
    float svals[4];
    int32_t sids[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = u * 256 + tid;
        const bool in_bounds = (i < total);
        const int32_t raw_id =
            in_bounds ? __ldg(stage_ids + row_off + static_cast<std::size_t>(i)) : 0x7FFFFFFF;
        const bool valid = in_bounds && raw_id >= 0 && raw_id != 0x7FFFFFFF;
        const int32_t id = valid ? ((row_map != nullptr) ? __ldg(row_map + raw_id) : raw_id)
                                 : 0x7FFFFFFF;
        svals[u] = valid ? seppia::kernels::common::sanitize_topk_logit(
                               __ldg(stage_vals + row_off + static_cast<std::size_t>(i)))
                         : -INFINITY;
        sids[u] = valid ? id : 0x7FFFFFFF;
    }
    block_seed_topk_1024(svals, sids, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_kth_val,
                         &sm_kth_id);

    for (int base = 1024; base < total; base += 1024) {
        const float kth_v = sm_kth_val;
        const int32_t kth_i = sm_kth_id;
        float vals[4];
        int32_t ids[4];
        bool pass[4];
        int local_cnt = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = base + u * 256 + tid;
            const bool in_bounds = i < total;
            const int32_t raw_id =
                in_bounds ? __ldg(stage_ids + row_off + static_cast<std::size_t>(i)) : 0x7FFFFFFF;
            const bool valid = in_bounds && raw_id >= 0 && raw_id != 0x7FFFFFFF;
            const int32_t id = valid ? ((row_map != nullptr) ? __ldg(row_map + raw_id) : raw_id)
                                     : 0x7FFFFFFF;
            const float v = valid ? seppia::kernels::common::sanitize_topk_logit(
                                        __ldg(stage_vals + row_off + static_cast<std::size_t>(i)))
                                  : -INFINITY;
            const bool p = valid && seppia::kernels::common::topk_better(v, id, kth_v, kth_i);
            vals[u] = v;
            ids[u] = id;
            pass[u] = p;
            local_cnt += p ? 1 : 0;
        }
        merge_smem_tile4(vals, ids, pass, local_cnt, tid, top_k, sm_vals, sm_ids, sm_cvals,
                         sm_cids, &sm_count, &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        const int32_t id = sm_ids[tid];
        float v = -INFINITY;
        if (id != 0x7FFFFFFF) {
            v = sm_vals[tid] * output_multiplier;
            if (pre_softcap > 0.0f) v = pre_softcap * fast_tanh_f32(v / pre_softcap);
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = id;
        unary_logits_out[out_idx] = v;
    }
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

enum class CodebookFmt : uint8_t { bf16, int8, int4 };

template <CodebookFmt Fmt>
__device__ __forceinline__ float read_codebook(const void* data, const void* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Fmt == CodebookFmt::int4) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const uint16_t*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 3) +
            static_cast<std::size_t>(col >> 3);
        const int q = static_cast<int>((qw[word_idx] >> ((col & 7) * 4)) & 0x0Fu) - 8;
        const std::size_t g_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 7) +
            static_cast<std::size_t>(col >> 7);
        return static_cast<float>(q) * __half2float(__ushort_as_half(sc[g_idx]));
    } else if constexpr (Fmt == CodebookFmt::int8) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const float*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * sc[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

template <CodebookFmt Fmt, int Threads>
__device__ __forceinline__ void load_pred_h_to_smem(const void* __restrict__ pred_data,
                                                    const void* __restrict__ pred_scales,
                                                    const __nv_bfloat16* __restrict__ h_sel,
                                                    int32_t pred_tok, int32_t pred_vocab,
                                                    std::size_t h_off, int rank, int tid,
                                                    float* __restrict__ sm_ph) {
    if (pred_tok < 0 || (pred_vocab > 0 && pred_tok >= pred_vocab)) {
        for (int r = tid; r < rank; r += Threads) sm_ph[r] = 0.0f;
        return;
    }
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ps =
                __ldg(static_cast<const float*>(pred_scales) + pred_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = tid * 8; r < rank; r += Threads * 8) {
                const uint2 qw = __ldg(reinterpret_cast<const uint2*>(prow + (r >> 2)));
                float hf[8];
                seppia::kernels::unpack_bf16x8(
                    __ldg(reinterpret_cast<const uint4*>(h_sel + h_off + r)), hf);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l0) * ps * hf[0],
                    seppia::kernels::bf16_hi_to_f32(l0) * ps * hf[1],
                    seppia::kernels::bf16_lo_to_f32(h0) * ps * hf[2],
                    seppia::kernels::bf16_hi_to_f32(h0) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l1) * ps * hf[4],
                    seppia::kernels::bf16_hi_to_f32(l1) * ps * hf[5],
                    seppia::kernels::bf16_lo_to_f32(h1) * ps * hf[6],
                    seppia::kernels::bf16_hi_to_f32(h1) * ps * hf[7]);
            }
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* prow = static_cast<const __nv_bfloat16*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
            for (int r = tid * 8; r < rank; r += Threads * 8) {
                float pf[8], hf[8];
                seppia::kernels::unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(prow + r)), pf);
                seppia::kernels::unpack_bf16x8(
                    __ldg(reinterpret_cast<const uint4*>(h_sel + h_off + r)), hf);
                *reinterpret_cast<float4*>(sm_ph + r) =
                    make_float4(pf[0] * hf[0], pf[1] * hf[1], pf[2] * hf[2], pf[3] * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) =
                    make_float4(pf[4] * hf[4], pf[5] * hf[5], pf[6] * hf[6], pf[7] * hf[7]);
            }
        } else {
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* psc = static_cast<const uint16_t*>(pred_scales) +
                              static_cast<std::size_t>(pred_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = tid * 8; r < rank; r += Threads * 8) {
                const uint32_t w = __ldg(prow + (r >> 3));
                const float ps = __half2float(__ushort_as_half(__ldg(psc + (r >> 7))));
                float hf[8];
                seppia::kernels::unpack_bf16x8(
                    __ldg(reinterpret_cast<const uint4*>(h_sel + h_off + r)), hf);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    static_cast<float>(static_cast<int>(w & 0xFu) - 8) * ps * hf[0],
                    static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * ps * hf[1],
                    static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * ps * hf[2],
                    static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * ps * hf[4],
                    static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * ps * hf[5],
                    static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * ps * hf[6],
                    static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * ps * hf[7]);
            }
        }
    } else {
        for (int r = tid; r < rank; r += Threads) {
            const float pv = read_codebook<Fmt>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv = __bfloat162float(__ldg(h_sel + h_off + static_cast<std::size_t>(r)));
            sm_ph[r] = pv * hv;
        }
    }
}

template <CodebookFmt Fmt>
__device__ __forceinline__ float dot_succ_warp(const void* __restrict__ succ_data,
                                               const void* __restrict__ succ_scales,
                                               const float* __restrict__ sm_ph, int32_t cand_tok,
                                               int32_t succ_vocab, int rank, int lane) {
    if (cand_tok < 0 || (succ_vocab > 0 && cand_tok >= succ_vocab)) return 0.0f;
    float acc = 0.0f;
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ss =
                __ldg(static_cast<const float*>(succ_scales) + cand_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint2 qw = __ldg(reinterpret_cast<const uint2*>(srow + (r >> 2)));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                acc = fmaf(ph0.x, seppia::kernels::bf16_lo_to_f32(l0), acc);
                acc = fmaf(ph0.y, seppia::kernels::bf16_hi_to_f32(l0), acc);
                acc = fmaf(ph0.z, seppia::kernels::bf16_lo_to_f32(h0), acc);
                acc = fmaf(ph0.w, seppia::kernels::bf16_hi_to_f32(h0), acc);
                acc = fmaf(ph1.x, seppia::kernels::bf16_lo_to_f32(l1), acc);
                acc = fmaf(ph1.y, seppia::kernels::bf16_hi_to_f32(l1), acc);
                acc = fmaf(ph1.z, seppia::kernels::bf16_lo_to_f32(h1), acc);
                acc = fmaf(ph1.w, seppia::kernels::bf16_hi_to_f32(h1), acc);
            }
            acc *= ss;
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* srow = static_cast<const __nv_bfloat16*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            for (int r = lane * 8; r < rank; r += 256) {
                float sf[8];
                seppia::kernels::unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(srow + r)), sf);
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                acc = fmaf(ph0.x, sf[0], acc);
                acc = fmaf(ph0.y, sf[1], acc);
                acc = fmaf(ph0.z, sf[2], acc);
                acc = fmaf(ph0.w, sf[3], acc);
                acc = fmaf(ph1.x, sf[4], acc);
                acc = fmaf(ph1.y, sf[5], acc);
                acc = fmaf(ph1.z, sf[6], acc);
                acc = fmaf(ph1.w, sf[7], acc);
            }
        } else {
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* ssc = static_cast<const uint16_t*>(succ_scales) +
                              static_cast<std::size_t>(cand_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint32_t w = __ldg(srow + (r >> 3));
                const float ss = __half2float(__ushort_as_half(__ldg(ssc + (r >> 7))));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                float gacc = ph0.x * static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                gacc = fmaf(ph0.y, static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.z, static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.w, static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.x, static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.y, static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.z, static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.w, static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8), gacc);
                acc = fmaf(gacc, ss, acc);
            }
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            acc = fmaf(sm_ph[r], read_codebook<Fmt>(succ_data, succ_scales, cand_tok, r, rank), acc);
        }
    }
    return warp_sum(acc);
}

struct alignas(16) SelectorSmem {
    float sm_ph[k_max_selector_rank];
    float sm_scores[k_max_top_k];
    int32_t sm_pred_tok;
};

template <CodebookFmt Fmt>
__device__ __forceinline__ void
selector_walk_impl(SelectorSmem& sm, const int32_t* __restrict__ cand_ids,
                   const float* __restrict__ unary_logits, const __nv_bfloat16* __restrict__ h_sel,
                   const void* __restrict__ pred_data, const void* __restrict__ pred_scales,
                   const void* __restrict__ succ_data, const void* __restrict__ succ_scales,
                   int32_t pred_vocab, int32_t succ_vocab, const int32_t* __restrict__ anchor_dev,
                   int32_t anchor_scalar, const float* __restrict__ temp_dev, float temp_scalar,
                   int slots, int top_k, int rank, float post_softcap,
                   int32_t* __restrict__ draft_tokens_out, int32_t* __restrict__ draft_count_out,
                   float* __restrict__ draft_confidences_out, float conf_threshold) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t draft_count = 0;
    bool prefix_open = true;
    float cum_prob = 1.0f;

    if (tid == 0) {
        sm.sm_pred_tok = anchor_dev != nullptr ? *anchor_dev : anchor_scalar;
    }

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm.sm_pred_tok;
        const std::size_t h_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt, 256>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                      rank, tid, sm.sm_ph);
        __syncthreads();

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += 8) {
            const int32_t cand_tok = __ldg(cand_ids + c_base + static_cast<std::size_t>(c));
            const bool valid_cand = cand_tok >= 0 && (succ_vocab <= 0 || cand_tok < succ_vocab);
            const float dot =
                valid_cand ? dot_succ_warp<Fmt>(succ_data, succ_scales, sm.sm_ph, cand_tok,
                                                succ_vocab, rank, lane)
                           : 0.0f;
            if (lane == 0) {
                if (!valid_cand) {
                    sm.sm_scores[c] = -INFINITY;
                } else {
                    float s = __ldg(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
                    if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                    sm.sm_scores[c] = s;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_idx = 0;
            float best_val = -INFINITY;
            for (int c = 0; c < top_k; ++c) {
                const float v = sm.sm_scores[c];
                if (v != v) {
                    best_idx = c;
                    best_val = v;
                    break;
                }
                if (c == 0 || v > best_val) {
                    best_val = v;
                    best_idx = c;
                }
            }
            const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
            draft_tokens_out[slot] = chosen;
            sm.sm_pred_tok = chosen;
            if (conf_threshold > 0.0f || draft_confidences_out != nullptr) {
                const float temperature = temp_dev != nullptr ? *temp_dev : temp_scalar;
                const float inv_t =
                    (temperature > 0.0f) ? (1.0f / fmaxf(temperature, 1e-6f)) : 1.0f;
                float sum_p = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    sum_p += expf((sm.sm_scores[c] - best_val) * inv_t);
                }
                const float max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                if (conf_threshold > 0.0f) {
                    cum_prob *= max_prob;
                    const bool pass = prefix_open && (cum_prob >= conf_threshold);
                    if (pass) {
                        draft_count = slot + 1;
                    } else {
                        prefix_open = false;
                    }
                    if (draft_confidences_out != nullptr) {
                        draft_confidences_out[slot] = (pass || slot == 0) ? 1.0f : 0.0f;
                    }
                } else {
                    draft_confidences_out[slot] = max_prob;
                    draft_count = slot + 1;
                }
            } else {
                draft_count = slot + 1;
            }
        }
    }

    if (tid == 0) {
        if (draft_count < 1 && slots > 0) draft_count = 1;
        if (draft_count_out != nullptr) *draft_count_out = draft_count;
    }
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(256, 1)
selector_walk_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
                     const int32_t* __restrict__ anchor_dev, int32_t anchor_scalar,
                     const float* __restrict__ temp_dev, float temp_scalar, int slots, int top_k,
                     int rank, float post_softcap, int32_t* __restrict__ draft_tokens_out,
                     int32_t* __restrict__ draft_count_out,
                     float* __restrict__ draft_confidences_out, float conf_threshold) {
    __shared__ SelectorSmem sm;
    selector_walk_impl<Fmt>(sm, cand_ids, unary_logits, h_sel, pred_data, pred_scales, succ_data,
                            succ_scales, pred_vocab, succ_vocab, anchor_dev, anchor_scalar,
                            temp_dev, temp_scalar, slots, top_k, rank, post_softcap,
                            draft_tokens_out, draft_count_out, draft_confidences_out,
                            conf_threshold);
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(256, 1)
selector_walk_batched_dev_kernel(
    const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
    const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
    const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
    const BatchDraftWaveDesc* __restrict__ desc, int slots, int top_k, int rank, float post_softcap,
    bool write_confidences, float conf_threshold) {
    __shared__ SelectorSmem sm;
    const int bi = static_cast<int>(blockIdx.x);
    DeviceParams* p = desc->params[bi];
    const int cap = desc->slot_cap[bi];
    const int eff_slots = (cap > 0 && cap < slots) ? cap : slots;
    const std::size_t row_base = static_cast<std::size_t>(bi) * static_cast<std::size_t>(slots);
    selector_walk_impl<Fmt>(
        sm, cand_ids + row_base * static_cast<std::size_t>(top_k),
        unary_logits + row_base * static_cast<std::size_t>(top_k),
        h_sel + row_base * static_cast<std::size_t>(rank), pred_data, pred_scales, succ_data,
        succ_scales, pred_vocab, succ_vocab, &p->block_ids[0], 0, &p->temperature, 0.0f, eff_slots,
        top_k, rank, post_softcap, p->draft_tokens, &p->draft_count,
        write_confidences ? p->draft_confidences : nullptr, conf_threshold);
}

template <int MaxNodes>
__device__ __forceinline__ void pack_dfs_tree_spec(
    int n_nodes, const int32_t (&sm_raw_tok)[MaxNodes], const int8_t (&sm_raw_par)[MaxNodes],
    const int8_t (&sm_raw_dep)[MaxNodes], int8_t (&sm_first_ch)[MaxNodes],
    int8_t (&sm_next_sib)[MaxNodes], int8_t (&sm_sub_sz)[MaxNodes], int8_t (&sm_stk)[MaxNodes],
    int8_t (&sm_raw_to_dfs)[MaxNodes], int8_t (&sm_dfs_to_raw)[MaxNodes], TreeSpec& ts,
    int32_t* draft_tokens_out) {
    for (int i = 0; i < MaxNodes; ++i) {
        sm_first_ch[i] = -1;
        sm_next_sib[i] = -1;
        sm_sub_sz[i] = 1;
    }
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        ts.parent[i] = -1;
        ts.depth[i] = 0;
        ts.attn_mask[i] = 0ULL;
        ts.tokens[i] = 0;
    }
    ts.pad[0] = 0u;
    ts.pad[1] = 0u;

    for (int r = n_nodes - 1; r >= 1; --r) {
        const int p = static_cast<int>(sm_raw_par[r]);
        sm_sub_sz[p] =
            static_cast<int8_t>(static_cast<int>(sm_sub_sz[p]) + static_cast<int>(sm_sub_sz[r]));
        sm_next_sib[r] = sm_first_ch[p];
        sm_first_ch[p] = static_cast<int8_t>(r);
    }

    int top = 0;
    int n_dfs = 0;
    sm_stk[top++] = 0;
    while (top > 0) {
        const int r = static_cast<int>(sm_stk[--top]);
        sm_raw_to_dfs[r] = static_cast<int8_t>(n_dfs);
        sm_dfs_to_raw[n_dfs] = static_cast<int8_t>(r);
        ++n_dfs;

        const int base = top;
        for (int c = static_cast<int>(sm_first_ch[r]); c >= 0;
             c = static_cast<int>(sm_next_sib[c])) {
            sm_stk[top++] = static_cast<int8_t>(c);
        }
        for (int i = base + 1; i < top; ++i) {
            const int8_t key = sm_stk[i];
            const int key_sz = static_cast<int>(sm_sub_sz[key]);
            int j = i - 1;
            while (j >= base &&
                   (static_cast<int>(sm_sub_sz[sm_stk[j]]) < key_sz ||
                    (static_cast<int>(sm_sub_sz[sm_stk[j]]) == key_sz && sm_stk[j] > key))) {
                sm_stk[j + 1] = sm_stk[j];
                --j;
            }
            sm_stk[j + 1] = key;
        }
    }

    ts.count = n_nodes;
    int max_dep = 0;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        ts.tokens[b] = sm_raw_tok[r];
        if (b > 0 && b <= k_max_block_size && draft_tokens_out != nullptr) {
            draft_tokens_out[b - 1] = sm_raw_tok[r];
        }
        const int par =
            (b == 0) ? -1 : static_cast<int>(sm_raw_to_dfs[static_cast<int>(sm_raw_par[r])]);
        const int dep = static_cast<int>(sm_raw_dep[r]);
        ts.parent[b] = static_cast<int8_t>(par);
        ts.depth[b] = static_cast<int8_t>(dep);
        if (dep > max_dep) max_dep = dep;
        if (b > 0) {
            ts.attn_mask[b] = ts.attn_mask[par] | (uint64_t{1} << b);
        } else {
            ts.attn_mask[0] = 1ULL;
        }
    }
    ts.max_depth = max_dep;
}

__device__ __forceinline__ void write_linear_tree_spec(TreeSpec& ts, int n_nodes, int32_t anchor) {
    ts.count = n_nodes;
    ts.max_depth = (n_nodes > 0) ? (n_nodes - 1) : 0;
    ts.pad[0] = 0u;
    ts.pad[1] = 0u;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        if (i < n_nodes) {
            const int par = (i == 0) ? -1 : (i - 1);
            ts.parent[i] = static_cast<int8_t>(par);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = prefix_bitmask_u64(i + 1);
            ts.tokens[i] = (i == 0) ? anchor : 0;
        } else {
            ts.parent[i] = -1;
            ts.depth[i] = 0;
            ts.attn_mask[i] = 0ULL;
            ts.tokens[i] = 0;
        }
    }
}

__device__ __forceinline__ void copy_tree_spec(TreeSpec& dst, const TreeSpec& src) {
    dst.count = src.count;
    dst.max_depth = src.max_depth;
    dst.pad[0] = src.pad[0];
    dst.pad[1] = src.pad[1];
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        dst.parent[i] = src.parent[i];
        dst.depth[i] = src.depth[i];
        dst.attn_mask[i] = src.attn_mask[i];
        dst.tokens[i] = src.tokens[i];
    }
}

__device__ __forceinline__ void zero_tree_meta(TreeDraftMeta& meta) {
    meta.probe_count = 0;
    meta.spine_len = 0;
    meta.deep_prob = 0.0f;
    meta.exp_spine = 0.0f;
    for (int i = 0; i < k_max_tree_probes; ++i) {
        meta.probe_nodes[i] = 0;
        meta.probe_exp_tokens[i] = 0.0f;
    }
    for (int i = 0; i < k_max_tree_nodes; ++i) meta.spine_tokens[i] = 0;
}

template <int MaxNodes>
__device__ __forceinline__ void fill_tree_meta(int actual_nodes, int evict_nodes,
                                               const int32_t (&sm_raw_tok)[MaxNodes],
                                               const int8_t (&sm_raw_par)[MaxNodes],
                                               const int8_t (&sm_raw_dep)[MaxNodes],
                                               const float (&sm_true_prob)[MaxNodes],
                                               int (&sm_probes)[k_max_tree_probes],
                                               TreeDraftMeta& meta) {
    zero_tree_meta(meta);
    int pcnt = 0;
    auto push_probe = [&](int k) {
        if (k < 1 || k > actual_nodes) return;
        for (int i = 0; i < pcnt; ++i) {
            if (sm_probes[i] == k) return;
        }
        if (pcnt < k_max_tree_probes) sm_probes[pcnt++] = k;
    };

    if (actual_nodes <= 4) {
        push_probe(actual_nodes);
    } else if (actual_nodes <= 8) {
        const int p0 = (evict_nodes >= 4 && evict_nodes < actual_nodes)
                           ? evict_nodes
                           : max(4, (actual_nodes * 5) / 8);
        push_probe(p0);
        push_probe(actual_nodes);
    } else {
        int q0 = max(4, actual_nodes / 4);
        int q1 = max(q0 + 1, actual_nodes / 2);
        int q2 = max(q1 + 1, (actual_nodes * 3) / 4);
        if (evict_nodes >= 4 && evict_nodes < actual_nodes) {
            const int d0 = abs(evict_nodes - q0);
            const int d1 = abs(evict_nodes - q1);
            const int d2 = abs(evict_nodes - q2);
            if (d0 <= d1 && d0 <= d2) q0 = evict_nodes;
            else if (d1 <= d2) q1 = evict_nodes;
            else q2 = evict_nodes;
        }
        push_probe(q0);
        push_probe(q1);
        push_probe(q2);
        push_probe(actual_nodes);
        for (int i = 1; i < pcnt; ++i) {
            const int key = sm_probes[i];
            int j = i - 1;
            while (j >= 0 && sm_probes[j] > key) {
                sm_probes[j + 1] = sm_probes[j];
                --j;
            }
            sm_probes[j + 1] = key;
        }
    }

    meta.probe_count = pcnt;
    float cum_e = 1.0f;
    int r = 1;
    for (int pi = 0; pi < pcnt; ++pi) {
        const int k = sm_probes[pi];
        while (r < k) {
            cum_e += sm_true_prob[r];
            ++r;
        }
        meta.probe_nodes[pi] = static_cast<int8_t>(k);
        meta.probe_exp_tokens[pi] = cum_e;
    }

    const int min_cascade_depth = min(5, max(1, actual_nodes - 1));
    int best_leaf = -1;
    int best_depth = 0;
    float best_leaf_prob = 0.0f;
    for (int i = 1; i < actual_nodes; ++i) {
        const int dep = static_cast<int>(sm_raw_dep[i]);
        if (dep < min_cascade_depth) continue;
        const float p = sm_true_prob[i];
        const bool better_high = (p >= 0.35f && best_leaf_prob < 0.35f);
        const bool both_high = (p >= 0.35f && best_leaf_prob >= 0.35f);
        const bool deeper = (dep > best_depth);
        if (best_leaf < 0 || better_high ||
            (both_high && (deeper || (dep == best_depth && p > best_leaf_prob))) ||
            (!both_high && best_leaf_prob < 0.35f &&
             (deeper || (dep == best_depth && p > best_leaf_prob)))) {
            best_leaf = i;
            best_depth = dep;
            best_leaf_prob = p;
        }
    }
    meta.deep_prob = best_leaf_prob;
    if (best_leaf >= 0) {
        meta.spine_len = best_depth + 1;
        float spine_e = 0.0f;
        int cur = best_leaf;
        for (int d = best_depth; d >= 0; --d) {
            meta.spine_tokens[d] = sm_raw_tok[cur];
            spine_e += sm_true_prob[cur];
            cur = static_cast<int>(sm_raw_par[cur]);
        }
        meta.exp_spine = spine_e;
    } else {
        meta.spine_len = 0;
        meta.exp_spine = 0.0f;
    }
}

template <CodebookFmt Fmt, int MaxNodes, bool IsSolo>
__device__ __forceinline__ void selector_tree_impl(
    const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
    const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
    const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
    DeviceParams* __restrict__ solo_params, const BatchDraftWaveDesc* __restrict__ desc,
    int pred_slots, int top_k, int rank, float post_softcap) {
    const int bi = IsSolo ? 0 : static_cast<int>(blockIdx.x);
    DeviceParams* params = IsSolo ? solo_params : desc->params[bi];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ uint8_t sm_cand_valid[k_max_top_k];
    __shared__ float sm_cand_prob[MaxNodes][k_max_top_k];
    __shared__ float sm_cand_true_prob[MaxNodes][k_max_top_k];
    __shared__ uint8_t sm_cand_used[MaxNodes][k_max_top_k];
    __shared__ int32_t sm_raw_tok[MaxNodes];
    __shared__ float sm_raw_prob[MaxNodes];
    __shared__ float sm_true_prob[MaxNodes];
    __shared__ int8_t sm_raw_par[MaxNodes];
    __shared__ int8_t sm_raw_dep[MaxNodes];
    __shared__ int8_t sm_raw_nch[MaxNodes];
    __shared__ int8_t sm_raw_on_suf[MaxNodes];
    __shared__ int8_t sm_suf_slot[MaxNodes];
    __shared__ int8_t sm_suf_inj[MaxNodes];
    __shared__ float sm_wbest_p[16];
    __shared__ int sm_wbest_i[16];
    __shared__ int sm_expand_u;
    __shared__ int sm_actual_nodes;
    __shared__ int sm_exhausted;
    __shared__ int8_t sm_first_ch[MaxNodes];
    __shared__ int8_t sm_next_sib[MaxNodes];
    __shared__ int8_t sm_sub_sz[MaxNodes];
    __shared__ int8_t sm_stk[MaxNodes];
    __shared__ int8_t sm_raw_to_dfs[MaxNodes];
    __shared__ int8_t sm_dfs_to_raw[MaxNodes];
    __shared__ int sm_probes[k_max_tree_probes];

    const float raw_temp = IsSolo ? params->temperature : desc->temperature[bi];
    const float raw_tree_temp = IsSolo ? params->tree_temp : desc->tree_temp[bi];
    const float tree_temp =
        IsSolo ? raw_tree_temp
               : ((raw_tree_temp > 0.0f) ? raw_tree_temp : ((raw_temp <= 0.0f) ? 1.25f : 1.60f));
    const float raw_decay = IsSolo ? params->tree_depth_decay : desc->tree_depth_decay[bi];
    const float depth_decay = (raw_decay > 0.0f) ? raw_decay : 0.95f;
    const int raw_width = IsSolo ? params->tree_max_width : desc->tree_max_width[bi];
    const int max_width =
        IsSolo ? min(top_k, max(1, raw_width)) : min(top_k, raw_width > 0 ? raw_width : 4);
    const int req_target = IsSolo ? params->tree_target_nodes : desc->tree_target_nodes[bi];
    const int default_target = min(MaxNodes, pred_slots + 1);
    const int target_nodes =
        (req_target > 0) ? min(MaxNodes, max(1, req_target)) : default_target;
    const int req_evict = IsSolo ? params->tree_evict_nodes : 0;
    const int suf_ml = IsSolo ? params->suffix_hint.match_len : 0;
    const int suf_cnt = IsSolo ? params->suffix_hint.count : 0;

    const std::size_t slot_c_base =
        IsSolo ? std::size_t{0}
               : static_cast<std::size_t>(bi * pred_slots) * static_cast<std::size_t>(top_k);
    const std::size_t slot_h_base =
        IsSolo ? std::size_t{0}
               : static_cast<std::size_t>(bi * pred_slots) * static_cast<std::size_t>(rank);

    const int32_t anchor_tok =
        IsSolo ? params->block_ids[0]
               : ((desc->anchor_dev[bi] != nullptr) ? *desc->anchor_dev[bi]
                                                    : desc->anchor_token[bi]);

    if (tree_temp <= 0.0f || max_width <= 1) {
        const int lin_nodes = min(target_nodes, pred_slots + 1);
        const int lin_slots = lin_nodes - 1;
        const int evict_n = (req_evict >= 4) ? min(req_evict, lin_nodes) : 0;
        if (tid == 0) {
            sm_raw_tok[0] = anchor_tok;
            write_linear_tree_spec(params->tree_spec, lin_nodes, anchor_tok);
            if (evict_n >= 4 && evict_n < lin_nodes) {
                write_linear_tree_spec(params->tree_spec_evict, evict_n, anchor_tok);
            } else {
                write_linear_tree_spec(params->tree_spec_evict, lin_nodes, anchor_tok);
            }
            zero_tree_meta(params->tree_meta);
            if (evict_n >= 4 && evict_n < lin_nodes) {
                params->tree_meta.probe_count = 2;
                params->tree_meta.probe_nodes[0] = static_cast<int8_t>(evict_n);
                params->tree_meta.probe_nodes[1] = static_cast<int8_t>(lin_nodes);
                params->tree_meta.probe_exp_tokens[0] = static_cast<float>(evict_n);
                params->tree_meta.probe_exp_tokens[1] = static_cast<float>(lin_nodes);
            } else {
                params->tree_meta.probe_count = 1;
                params->tree_meta.probe_nodes[0] = static_cast<int8_t>(lin_nodes);
                params->tree_meta.probe_exp_tokens[0] = static_cast<float>(lin_nodes);
            }
            params->draft_count = lin_slots;
        }
        __syncthreads();
        for (int s = 0; s < lin_slots; ++s) {
            const int32_t pred_tok = sm_raw_tok[s];
            const std::size_t h_off =
                slot_h_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt, 512>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab,
                                          h_off, rank, tid, sm_ph);
            __syncthreads();
            for (int c = warp; c < top_k; c += 16) {
                const std::size_t c_idx =
                    slot_c_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(c);
                const int32_t cand_tok = __ldg(cand_ids + c_idx);
                const bool vc = cand_tok >= 0 && (succ_vocab <= 0 || cand_tok < succ_vocab);
                const float dot = vc ? dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok,
                                                          succ_vocab, rank, lane)
                                     : 0.0f;
                if (lane == 0) {
                    if (!vc) {
                        sm_scores[c] = -INFINITY;
                    } else {
                        float sc = __ldg(unary_logits + c_idx) + dot;
                        if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                        sm_scores[c] = sc;
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                int best_c = 0;
                float best_v = sm_scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (sm_scores[k] > best_v) {
                        best_v = sm_scores[k];
                        best_c = k;
                    }
                }
                const int32_t chosen =
                    cand_ids[slot_c_base +
                             static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                             static_cast<std::size_t>(best_c)];
                sm_raw_tok[s + 1] = chosen;
                params->tree_spec.tokens[s + 1] = chosen;
                if (s + 1 < params->tree_spec_evict.count) {
                    params->tree_spec_evict.tokens[s + 1] = chosen;
                }
                if (s < k_max_block_size) {
                    params->draft_tokens[s] = chosen;
                    params->draft_confidences[s] = 1.0f;
                }
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        sm_raw_tok[0] = anchor_tok;
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_raw_on_suf[0] = (IsSolo && suf_ml >= 6 && suf_cnt > 0) ? 1 : 0;
        sm_expand_u = (pred_slots > 0 && target_nodes > 1) ? 0 : -1;
        sm_actual_nodes = target_nodes;
        sm_exhausted = 0;
        for (int i = 0; i < MaxNodes; ++i) {
            sm_suf_slot[i] = -1;
            sm_suf_inj[i] = 0;
        }
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float eff_raw_temp = (raw_temp > 0.0f) ? (raw_temp * k_draft_temp_scale) : 0.0f;
    const float inv_t_raw = (eff_raw_temp > 0.0f) ? (1.0f / fmaxf(eff_raw_temp, 1e-6f)) : 1.0f;

    const int max_steps = target_nodes - 1;
    for (int step = 0; step < max_steps; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off =
                slot_h_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt, 512>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab,
                                          h_off, rank, tid, sm_ph);
            __syncthreads();

            for (int c = warp; c < top_k; c += 16) {
                const std::size_t c_idx =
                    slot_c_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(c);
                const int32_t cand_tok = __ldg(cand_ids + c_idx);
                const bool vc = cand_tok >= 0 && (succ_vocab <= 0 || cand_tok < succ_vocab);
                const float dot = vc ? dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok,
                                                          succ_vocab, rank, lane)
                                     : 0.0f;
                if (lane == 0) {
                    sm_cand_valid[c] = vc ? uint8_t{1} : uint8_t{0};
                    if (!vc) {
                        sm_scores[c] = -INFINITY;
                    } else {
                        float sc = __ldg(unary_logits + c_idx) + dot;
                        if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                        sm_scores[c] = sc;
                    }
                }
            }
            __syncthreads();

            const bool on_suf = IsSolo && (sm_raw_on_suf[u] != 0) && (suf_ml >= 6) && (s < suf_cnt);
            if constexpr (IsSolo) {
                if (on_suf && tid == 0) {
                    const int32_t st = params->suffix_hint.tokens[s];
                    const std::size_t c_base =
                        static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k);
                    int hit = -1;
                    for (int k = 0; k < top_k; ++k) {
                        if (cand_ids[c_base + static_cast<std::size_t>(k)] == st) {
                            hit = k;
                            break;
                        }
                    }
                    if (hit >= 0) {
                        sm_scores[hit] += 0.35f * static_cast<float>(suf_ml - 5);
                        sm_suf_slot[u] = static_cast<int8_t>(hit);
                        sm_suf_inj[u] = 0;
                    } else {
                        int kmin = 0;
                        float vmin = sm_scores[0];
                        for (int k = 1; k < top_k; ++k) {
                            if (sm_scores[k] < vmin) {
                                vmin = sm_scores[k];
                                kmin = k;
                            }
                        }
                        sm_suf_slot[u] = static_cast<int8_t>(kmin);
                        sm_suf_inj[u] = 1;
                        sm_cand_valid[kmin] = 1;
                    }
                }
                __syncthreads();
            }

            if (tid < 32) {
                const bool valid_k = (tid < top_k) && (sm_cand_valid[tid] != 0);
                const float sc = valid_k ? sm_scores[tid] : -INFINITY;
                float mx = sc;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                }
                const float e = (valid_k && mx != -INFINITY) ? __expf((sc - mx) * inv_t) : 0.0f;
                const float e_raw =
                    (valid_k && mx != -INFINITY) ? __expf((sc - mx) * inv_t_raw) : 0.0f;
                float sum_e = e;
                float sum_e_raw = e_raw;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
                    sum_e_raw += __shfl_xor_sync(0xFFFFFFFFu, sum_e_raw, off);
                }
                float prob = e * ((sm_raw_prob[u] * depth_decay) / fmaxf(sum_e, 1e-30f));
                float true_prob = sm_true_prob[u] * (e_raw / fmaxf(sum_e_raw, 1e-30f));
                if constexpr (IsSolo) {
                    if (on_suf && sm_suf_inj[u] != 0 && tid == static_cast<int>(sm_suf_slot[u])) {
                        const float p_cond =
                            (u == 0) ? fminf(0.50f, 0.08f * static_cast<float>(suf_ml - 4)) : 0.80f;
                        prob = sm_raw_prob[u] * p_cond;
                        true_prob = sm_true_prob[u] * p_cond;
                    }
                }
                sm_cand_prob[u][tid] = prob;
                sm_cand_true_prob[u][tid] = true_prob;
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        float my_p = -1.0f;
        int my_idx = 0;
        for (int ui = warp; ui <= step; ui += 16) {
            if (static_cast<int>(sm_raw_dep[ui]) < pred_slots &&
                static_cast<int>(sm_raw_nch[ui]) < max_width && sm_cand_used[ui][lane] == 0) {
                const float cp = sm_cand_prob[ui][lane];
                const int ci = (ui << 5) | lane;
                if (cp > my_p || (cp == my_p && ci < my_idx)) {
                    my_p = cp;
                    my_idx = ci;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float op = __shfl_down_sync(0xFFFFFFFFu, my_p, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, my_idx, off);
            if (op > my_p || (op == my_p && oi < my_idx)) {
                my_p = op;
                my_idx = oi;
            }
        }
        if (lane == 0) {
            sm_wbest_p[warp] = my_p;
            sm_wbest_i[warp] = my_idx;
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 16; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            if (best_p < 0.0f) {
                sm_actual_nodes = step + 1;
                sm_exhausted = 1;
                sm_expand_u = -1;
            } else {
                const int best_u = best_idx >> 5;
                const int best_c = best_idx & 31;
                const int v = step + 1;
                const int s_par = static_cast<int>(sm_raw_dep[best_u]);
                sm_cand_used[best_u][best_c] = 1;
                sm_raw_nch[best_u]++;
                const bool picked_suf =
                    IsSolo && (sm_raw_on_suf[best_u] != 0) &&
                    (best_c == static_cast<int>(sm_suf_slot[best_u]));
                sm_raw_tok[v] =
                    (IsSolo && picked_suf && sm_suf_inj[best_u] != 0)
                        ? params->suffix_hint.tokens[s_par]
                        : cand_ids[slot_c_base +
                                   static_cast<std::size_t>(s_par) * static_cast<std::size_t>(top_k) +
                                   static_cast<std::size_t>(best_c)];
                sm_raw_par[v] = static_cast<int8_t>(best_u);
                sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
                sm_raw_nch[v] = 0;
                sm_raw_prob[v] = best_p;
                sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
                sm_raw_on_suf[v] = picked_suf ? 1 : 0;
                sm_expand_u =
                    (static_cast<int>(sm_raw_dep[v]) < pred_slots && step + 1 < max_steps) ? v : -1;
            }
        }
        __syncthreads();
        if (sm_exhausted != 0) break;
    }

    if (tid == 0) {
        const int actual_nodes = sm_actual_nodes;
        pack_dfs_tree_spec<MaxNodes>(actual_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_first_ch,
                                     sm_next_sib, sm_sub_sz, sm_stk, sm_raw_to_dfs, sm_dfs_to_raw,
                                     params->tree_spec, params->draft_tokens);
        const int copy_c = min(actual_nodes - 1, k_max_block_size);
        for (int s = 0; s < copy_c; ++s) {
            params->draft_confidences[s] = sm_true_prob[static_cast<int>(sm_dfs_to_raw[s + 1])];
        }
        const int evict_nodes = (IsSolo && req_evict >= 4) ? min(req_evict, actual_nodes) : 0;
        if (IsSolo && evict_nodes >= 4 && evict_nodes < actual_nodes) {
            pack_dfs_tree_spec<MaxNodes>(evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                         sm_first_ch, sm_next_sib, sm_sub_sz, sm_stk,
                                         sm_raw_to_dfs, sm_dfs_to_raw, params->tree_spec_evict,
                                         nullptr);
        } else {
            copy_tree_spec(params->tree_spec_evict, params->tree_spec);
        }
        fill_tree_meta<MaxNodes>(actual_nodes, evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                 sm_true_prob, sm_probes, params->tree_meta);
        params->draft_count = actual_nodes - 1;
    }
}

template <CodebookFmt Fmt, int MaxNodes>
__global__ void __launch_bounds__(512, 1)
selector_tree_solo_kernel(const int32_t* __restrict__ cand_ids,
                          const float* __restrict__ unary_logits,
                          const __nv_bfloat16* __restrict__ h_sel,
                          const void* __restrict__ pred_data,
                          const void* __restrict__ pred_scales,
                          const void* __restrict__ succ_data,
                          const void* __restrict__ succ_scales, int32_t pred_vocab,
                          int32_t succ_vocab, DeviceParams* __restrict__ params, int pred_slots,
                          int top_k, int rank, float post_softcap) {
    selector_tree_impl<Fmt, MaxNodes, true>(cand_ids, unary_logits, h_sel, pred_data, pred_scales,
                                            succ_data, succ_scales, pred_vocab, succ_vocab, params,
                                            nullptr, pred_slots, top_k, rank, post_softcap);
}

template <CodebookFmt Fmt, int MaxNodes>
__global__ void __launch_bounds__(512, 1)
selector_tree_batched_dev_kernel(const int32_t* __restrict__ cand_ids,
                                 const float* __restrict__ unary_logits,
                                 const __nv_bfloat16* __restrict__ h_sel,
                                 const void* __restrict__ pred_data,
                                 const void* __restrict__ pred_scales,
                                 const void* __restrict__ succ_data,
                                 const void* __restrict__ succ_scales, int32_t pred_vocab,
                                 int32_t succ_vocab, const BatchDraftWaveDesc* __restrict__ desc,
                                 int pred_slots, int top_k, int rank, float post_softcap) {
    selector_tree_impl<Fmt, MaxNodes, false>(cand_ids, unary_logits, h_sel, pred_data, pred_scales,
                                             succ_data, succ_scales, pred_vocab, succ_vocab,
                                             nullptr, desc, pred_slots, top_k, rank, post_softcap);
}

}

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                uint64_t seed, Stream stream, int64_t rope_pos_offset, float tree_temp,
                float tree_depth_decay, int32_t tree_max_width, int32_t tree_target_nodes,
                int32_t tree_evict_nodes, SuffixHint suffix_hint, int32_t vocab_size) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, 0, false, prefix_len, nullptr,
                                            rope_pos_offset, temperature, seed, nullptr, tree_temp,
                                            tree_depth_decay, tree_max_width, tree_target_nodes,
                                            tree_evict_nodes, suffix_hint, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

void set_params_dev(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                    int32_t mask_token_id, int block_size, int64_t prefix_len_scalar,
                    const int64_t* prefix_len_dev, float temperature, uint64_t seed, Stream stream,
                    int64_t rope_pos_offset, float tree_temp, float tree_depth_decay,
                    int32_t tree_max_width, int32_t tree_target_nodes, int32_t tree_evict_nodes,
                    SuffixHint suffix_hint, int32_t vocab_size, const uint64_t* seed_dev) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params_dev: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, 0, false, prefix_len_scalar, prefix_len_dev,
                                            rope_pos_offset, temperature, seed, seed_dev, tree_temp,
                                            tree_depth_decay, tree_max_width, tree_target_nodes,
                                            tree_evict_nodes, suffix_hint, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && commit_start_pos >= 0,
                 "dflash2::set_commit_pos: invalid arguments");
    set_commit_pos_kernel<<<1, 32, 0, stream>>>(params_dev, commit_start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        uint64_t seed, Stream stream, int64_t rope_pos_offset, float tree_temp,
                        float tree_depth_decay, int32_t tree_max_width, int32_t tree_target_nodes,
                        int32_t tree_evict_nodes, SuffixHint suffix_hint, int32_t vocab_size) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size &&
                     commit_start_pos >= 0,
                 "dflash2::set_advance_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, commit_start_pos, true, prefix_len, nullptr,
                                            rope_pos_offset, temperature, seed, nullptr, tree_temp,
                                            tree_depth_decay, tree_max_width, tree_target_nodes,
                                            tree_evict_nodes, suffix_hint, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_max_batch_commit_rows && w.format == weights::DenseFormat::int4 &&
           (w.group_elems == 128 || w.group_elems == 32) && w.zeros == nullptr &&
           w.row_map == nullptr && w.rows > 0 && w.cols > 0 && (w.cols % 128) == 0;
}

bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept {
    return supports_int4_gemv(w, m) && (w.rows % 2) == 0;
}

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g128: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g128: cols must be positive multiple of 128");
    const int total_groups = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_groups + 3) / 4));
    quantize_int4_g128_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                        out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g32: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g32: cols must be positive multiple of 128");
    const int total_sg = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_sg + 3) / 4));
    quantize_int4_g32_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                       out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, Stream stream, bool use_l2) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv(w, m), "dflash2::int4_gemv_bf16: unsupported shape or format");
    if (use_l2) {
        dispatch_int4_gemv<seppia::kernels::l2::Evict::first>(x, m, w, out, add_to_out, stream);
    } else {
        dispatch_int4_gemv<seppia::kernels::l2::Evict::none>(x, m, w, out, add_to_out, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, Stream stream, bool use_l2) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_swiglu_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv_swiglu(w, m),
                 "dflash2::int4_gemv_swiglu_bf16: unsupported shape or format");
    if (use_l2) {
        dispatch_int4_swiglu<seppia::kernels::l2::Evict::first>(x, m, w, out, stream);
    } else {
        dispatch_int4_swiglu<seppia::kernels::l2::Evict::none>(x, m, w, out, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool supports_compact_q4_head(const weights::Dense& w) noexcept {
    return w.row_map == nullptr && supports_compact_q4_head_base(w);
}

bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_max_batch_commit_rows && top_k >= 1 && top_k <= k_q4_max_top_k &&
           supports_compact_q4_head_base(w);
}

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream) {
    SEPPIA_CHECK(w.data != nullptr && dst_q4_tiles != nullptr && supports_compact_q4_head(w) &&
                     max_rows > 0 && max_rows <= w.rows,
                 "dflash2::repack_to_q4_tiles: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    auto* dst = static_cast<Q4BlockTile*>(dst_q4_tiles);
    using F = weights::DenseFormat;
    switch (w.format) {
        case F::bf16: launch_repack_row_major_fmt<F::bf16>(w, max_rows, dst, grid, stream); break;
        case F::fp8: launch_repack_row_major_fmt<F::fp8>(w, max_rows, dst, grid, stream); break;
        case F::int8: launch_repack_row_major_fmt<F::int8>(w, max_rows, dst, grid, stream); break;
        case F::int4: launch_repack_row_major_fmt<F::int4>(w, max_rows, dst, grid, stream); break;
        case F::q4_0: launch_repack_row_major_fmt<F::q4_0>(w, max_rows, dst, grid, stream); break;
        case F::q5_0: launch_repack_row_major_fmt<F::q5_0>(w, max_rows, dst, grid, stream); break;
        case F::q8_0: launch_repack_row_major_fmt<F::q8_0>(w, max_rows, dst, grid, stream); break;
        case F::q4_k: launch_repack_row_major_fmt<F::q4_k>(w, max_rows, dst, grid, stream); break;
        case F::q5_k: launch_repack_row_major_fmt<F::q5_k>(w, max_rows, dst, grid, stream); break;
        case F::q6_k: launch_repack_row_major_fmt<F::q6_k>(w, max_rows, dst, grid, stream); break;
        case F::iq4_nl: launch_repack_row_major_fmt<F::iq4_nl>(w, max_rows, dst, grid, stream); break;
        case F::iq4_xs: launch_repack_row_major_fmt<F::iq4_xs>(w, max_rows, dst, grid, stream); break;
        case F::mxfp4: launch_repack_row_major_fmt<F::mxfp4>(w, max_rows, dst, grid, stream); break;
        default: SEPPIA_CHECK(false, "dflash2::repack_to_q4_tiles: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids, Stream stream,
                     bool use_l2) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && q4_tiles != nullptr && hot_w.data != nullptr &&
                     q8_qs_ws != nullptr && q8_d_ws != nullptr && stage_vals != nullptr &&
                     stage_ids != nullptr,
                 "dflash2::q4_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q4_lm_head_topk(hot_w, m, top_k) && k == hot_w.cols &&
                     prefix_vocab > 0 && prefix_vocab <= total_vocab && total_vocab <= hot_w.rows,
                 "dflash2::q4_lm_head_topk: invalid shape");
    const int nblocks = k >> 5;
    const auto* tiles = static_cast<const Q4BlockTile*>(q4_tiles);
    const int q4_blocks = q4_topk_blocks(prefix_vocab);
    const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
    const int total_chunks = q4_blocks + hot_blocks;
    for (int m_off = 0; m_off < m; m_off += 32) {
        const int chunk = std::min(32, m - m_off);
        const __nv_bfloat16* x_p = x + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(k);
        int32_t* qs_p = q8_qs_ws + static_cast<std::size_t>(m_off) * nblocks * 8u;
        float* d_p = q8_d_ws + static_cast<std::size_t>(m_off) * nblocks;
        float* sv_p = stage_vals + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        int32_t* si_p = stage_ids + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        const dim3 qgrid(static_cast<unsigned>((chunk * nblocks + 3) / 4));
        quantize_x_q8_1_dflash2_kernel<true><<<qgrid, 128, 0, stream>>>(
            x_p, chunk, k, nblocks, qs_p, d_p);
        CUDA_CHECK(cudaGetLastError());
        if (chunk <= 8) {
            launch_q4_topk_ksplit<1>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, stream);
        } else if (chunk <= 16) {
            launch_q4_topk_ksplit<2>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, stream);
        } else if (chunk <= 24) {
            launch_q4_topk_ksplit<3>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, stream);
        } else {
            launch_q4_topk_ksplit<4>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, stream);
        }
        launch_q4_hot_tail(x_p, chunk, prefix_vocab, hot_w, total_vocab, top_k, q4_blocks,
                           hot_blocks, total_chunks, sv_p, si_p, stream);
    }
}

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= 8 && top_k >= 1 && top_k <= k_max_top_k &&
           w.format == weights::DenseFormat::q6_k && w.rows > 0 && w.cols > 0 &&
           (w.cols % 256) == 0 &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u);
}

void q6k_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream, bool use_l2) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && q8_qs_ws != nullptr && q8_d_ws != nullptr &&
                     stage_vals != nullptr && stage_ids != nullptr,
                 "dflash2::q6k_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q6k_lm_head_topk(w, m, top_k) && k == w.cols &&
                     valid_vocab >= top_k && valid_vocab <= w.rows,
                 "dflash2::q6k_lm_head_topk: invalid shape or format");
    const int nblocks = k >> 5;
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    quantize_x_q8_1_dflash2_kernel<false><<<qgrid, 128, 0, stream>>>(
        x, m, k, nblocks, q8_qs_ws, q8_d_ws);
    CUDA_CHECK(cudaGetLastError());

    const int n_blocks = q6k_topk_blocks(valid_vocab);
    const dim3 grid(static_cast<unsigned>(n_blocks));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    if (use_l2) {
        dispatch_q6k_topk<seppia::kernels::l2::Evict::first>(
            grid, w_bytes, w.row_map, m, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals,
            stage_ids, stream);
    } else {
        dispatch_q6k_topk<seppia::kernels::l2::Evict::none>(
            grid, w_bytes, w.row_map, m, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals,
            stage_ids, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && norm_w != nullptr &&
                     residual != nullptr && h_out != nullptr,
                 "dflash2::grouped_conv_add_norm: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv_add_norm: invalid shape");
    const int num_groups = hidden / group_size;
    grouped_conv_add_norm_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        x, delta, base, norm_w, residual, h_out, hidden, block_size, taps, group_size, num_groups,
        delta_row_stride, delta_side_offset, rms_norm_eps);
    CUDA_CHECK(cudaGetLastError());
}

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int tokens, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_len_dev,
                         int64_t prefix_len, Stream stream,
                         const int64_t* rope_pos_offset_dev) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q_norm_w != nullptr && k_norm_w != nullptr && q != nullptr &&
                     k != nullptr && v != nullptr,
                 "dflash2::fused_qkv_norm_rope: null pointer");
    SEPPIA_CHECK(q_heads > 0 && kv_heads > 0 && rope_theta > 1.0f,
                 "dflash2::fused_qkv_norm_rope: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(q_heads + 2 * kv_heads));
    if (head_dim == 128) {
        fused_qkv_norm_rope_kernel<128><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, prefix_len_dev, prefix_len, rope_pos_offset_dev);
    } else if (head_dim == 64) {
        fused_qkv_norm_rope_kernel<64><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, prefix_len_dev, prefix_len, rope_pos_offset_dev);
    } else {
        throw std::invalid_argument("dflash2::fused_qkv_norm_rope: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream, const int32_t* valid_rows_dev) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k_norm_w != nullptr && k_ring != nullptr && v_ring != nullptr,
                 "dflash2::fused_kv_norm_rope_store: null pointer");
    SEPPIA_CHECK(kv_heads > 0 && ring_slots > 0 && rope_theta > 1.0f,
                 "dflash2::fused_kv_norm_rope_store: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(2 * kv_heads));
    if (head_dim == 128) {
        fused_kv_norm_rope_store_kernel<128><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, k_ring, v_ring, kv_heads, rms_norm_eps, neg_2_log_theta_over_d,
            start_pos_dev, start_pos, ring_slots, valid_rows_dev);
    } else if (head_dim == 64) {
        fused_kv_norm_rope_store_kernel<64><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, k_ring, v_ring, kv_heads, rms_norm_eps, neg_2_log_theta_over_d,
            start_pos_dev, start_pos, ring_slots, valid_rows_dev);
    } else {
        throw std::invalid_argument("dflash2::fused_kv_norm_rope_store: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gather_tree_taps_dev(const __nv_bfloat16* src_taps, const int32_t* path_indices_dev,
                          const int32_t* valid_rows_dev, __nv_bfloat16* dst_taps, int max_rows,
                          int tap_cols, Stream stream) {
    if (max_rows <= 0) return;
    SEPPIA_CHECK(src_taps != nullptr && dst_taps != nullptr && tap_cols > 0,
                 "dflash2::gather_tree_taps_dev: invalid arguments");
    const bool aligned16 = ((tap_cols & 7) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(src_taps) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(dst_taps) & 15u) == 0u);
    if (aligned16) {
        const int vec8 = tap_cols >> 3;
        const dim3 grid(static_cast<unsigned>(max_rows), static_cast<unsigned>((vec8 + 255) / 256));
        gather_tree_taps_dev_vec8_kernel<<<grid, 256, 0, stream>>>(
            src_taps, path_indices_dev, valid_rows_dev, dst_taps, vec8);
    } else {
        const dim3 grid(static_cast<unsigned>(max_rows),
                        static_cast<unsigned>((tap_cols + 255) / 256));
        gather_tree_taps_dev_scalar_kernel<<<grid, 256, 0, stream>>>(
            src_taps, path_indices_dev, valid_rows_dev, dst_taps, tap_cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && count >= 0 && count <= k_max_block_size,
                 "dflash2::override_draft_tokens: invalid arguments");
    DraftTokenPack pack{};
    for (int i = 0; i < count; ++i) pack.tokens[i] = host_tokens[i];
    override_draft_tokens_kernel<<<1, 32, 0, stream>>>(params_dev, pack, count);
    CUDA_CHECK(cudaGetLastError());
}

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && out != nullptr,
                 "dflash2::grouped_conv: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv: invalid shape");
    const int num_groups = hidden / group_size;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((hidden + 255) / 256));
    grouped_conv_kernel<<<grid, 256, 0, stream>>>(x, delta, base, out, hidden, block_size, taps,
                                                  group_size, num_groups, delta_row_stride,
                                                  delta_side_offset, add_to_out);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
               int tokens, int q_dim, int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q != nullptr && k != nullptr && v != nullptr,
                 "dflash2::split_qkv: null pointer");
    const int total = q_dim + 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q, k, v, q_dim, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void split_kv(const __nv_bfloat16* kv, __nv_bfloat16* k, __nv_bfloat16* v, int tokens, int kv_dim,
              Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k != nullptr && v != nullptr, "dflash2::split_kv: null pointer");
    const int total = 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_qkv_kernel<<<grid, 256, 0, stream>>>(kv, nullptr, k, v, 0, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void store_ring_kv(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_ring,
                   __nv_bfloat16* v_ring, int tokens, int64_t start_pos, int ring_slots,
                   int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(k != nullptr && v != nullptr && k_ring != nullptr && v_ring != nullptr &&
                     ring_slots > 0 && kv_dim > 0,
                 "dflash2::store_ring_kv: invalid arguments");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((kv_dim + 255) / 256));
    store_ring_kv_kernel<<<grid, 256, 0, stream>>>(k, v, k_ring, v_ring, start_pos, ring_slots,
                                                   kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream) {
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && k_ring != nullptr &&
                     v_ring != nullptr && out != nullptr,
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    SEPPIA_CHECK(((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(k_blk) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(v_blk) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(k_ring) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(v_ring) & 15u) == 0u),
                 "dflash2::block_attention: Q/K/V pointers must be 16B-aligned");
    if (head_dim == 128) {
        launch_block_attention_mma<128>(q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads,
                                        kv_heads, prefix_len_dev, prefix_len, ring_slots,
                                        sliding_window, is_causal, stream);
    } else if (head_dim == 64) {
        launch_block_attention_mma<64>(q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads,
                                       kv_heads, prefix_len_dev, prefix_len, ring_slots,
                                       sliding_window, is_causal, stream);
    } else {
        throw std::invalid_argument("dflash2::block_attention: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "dflash2::topk_merge: null pointer");
    SEPPIA_CHECK(num_chunks >= 1 && top_k >= 1 && top_k <= k_max_top_k,
                 "dflash2::topk_merge: invalid shape");
    topk_stage2_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        stage_vals, stage_ids, num_chunks, top_k, output_multiplier, pre_softcap, cand_ids_out,
        unary_logits_out, row_map);
    CUDA_CHECK(cudaGetLastError());
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "dflash2::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= 1 && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_max_top_k,
                 "dflash2::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    topk_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, valid_vocab, row_stride, top_k,
                                                  stage_vals, stage_ids);
    CUDA_CHECK(cudaGetLastError());
    topk_merge(stage_vals, stage_ids, rows, k_topk_chunks, top_k, output_multiplier, pre_softcap,
               cand_ids_out, unary_logits_out, stream, row_map);
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, const uint64_t* seed_dev, uint64_t seed, int slots,
                   int top_k, int rank, float post_softcap, int32_t* draft_tokens_out,
                   int32_t* draft_count_out, float* draft_confidences_out, float conf_threshold,
                   Stream stream) {
    (void)seed_dev;
    (void)seed;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_walk: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector_walk: int4 codebooks require group-128 scales");
        selector_walk_kernel<CodebookFmt::int4><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k, rank,
            post_softcap, draft_tokens_out, draft_count_out, draft_confidences_out, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_walk: int8 codebooks require scales");
        selector_walk_kernel<CodebookFmt::int8><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k, rank,
            post_softcap, draft_tokens_out, draft_count_out, draft_confidences_out, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_walk_kernel<CodebookFmt::bf16><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr, succ_codebook.data,
            nullptr, pred_codebook.rows, succ_codebook.rows, anchor_dev, anchor_token,
            temperature_dev, temperature, slots, top_k, rank, post_softcap, draft_tokens_out,
            draft_count_out, draft_confidences_out, conf_threshold);
    } else {
        throw std::invalid_argument("dflash2::selector_walk: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int pred_slots, int top_k, int rank,
                   float post_softcap, Stream stream) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree: null pointer");
    SEPPIA_CHECK(pred_slots >= 1 && pred_slots < k_max_block_size && top_k >= 1 &&
                     top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_tree: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector_tree: int4 codebooks require group-128 scales");
        selector_tree_solo_kernel<CodebookFmt::int4, k_max_dflash_tree_nodes><<<1, 512, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            params_dev, pred_slots, top_k, rank, post_softcap);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_tree: int8 codebooks require scales");
        selector_tree_solo_kernel<CodebookFmt::int8, k_max_dflash_tree_nodes><<<1, 512, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            params_dev, pred_slots, top_k, rank, post_softcap);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_tree_solo_kernel<CodebookFmt::bf16, k_max_dflash_tree_nodes><<<1, 512, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr, succ_codebook.data,
            nullptr, pred_codebook.rows, succ_codebook.rows, params_dev, pred_slots, top_k, rank,
            post_softcap);
    } else {
        throw std::invalid_argument("dflash2::selector_tree: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gather_pred_hidden_batched(const __nv_bfloat16* h_in, __nv_bfloat16* pred_out, int batch_size,
                                int block_size, int pred_offset, int num_pred, int hidden,
                                Stream stream) {
    if (batch_size <= 0 || num_pred <= 0) return;
    SEPPIA_CHECK(h_in != nullptr && pred_out != nullptr && block_size > 0 && pred_offset >= 0 &&
                     pred_offset + num_pred <= block_size && hidden > 0,
                 "dflash2::gather_pred_hidden_batched: invalid arguments");
    const int total_pred = batch_size * num_pred;
    const bool aligned16 = ((hidden & 7) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(h_in) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(pred_out) & 15u) == 0u);
    if (aligned16) {
        const int vec8 = hidden >> 3;
        const dim3 grid(static_cast<unsigned>(total_pred), static_cast<unsigned>((vec8 + 255) / 256));
        gather_pred_hidden_batched_vec8_kernel<<<grid, 256, 0, stream>>>(
            h_in, pred_out, block_size, pred_offset, num_pred, vec8);
    } else {
        const dim3 grid(static_cast<unsigned>(total_pred),
                        static_cast<unsigned>((hidden + 255) / 256));
        gather_pred_hidden_batched_scalar_kernel<<<grid, 256, 0, stream>>>(
            h_in, pred_out, block_size, pred_offset, num_pred, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

void pack_commit_taps_batched_dev(const BatchCommitDevDesc* desc_dev, __nv_bfloat16* dst_taps,
                                  int total_rows, int tap_cols, Stream stream) {
    if (total_rows <= 0) return;
    SEPPIA_CHECK(desc_dev != nullptr && dst_taps != nullptr && tap_cols > 0 &&
                     total_rows <= k_max_batch_commit_rows,
                 "dflash2::pack_commit_taps_batched_dev: invalid arguments");
    const bool aligned16 =
        ((tap_cols & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(dst_taps) & 15u) == 0u);
    if (aligned16) {
        const int vec8 = tap_cols >> 3;
        const dim3 grid(static_cast<unsigned>(total_rows), static_cast<unsigned>((vec8 + 255) / 256));
        pack_commit_taps_batched_dev_vec8_kernel<<<grid, 256, 0, stream>>>(desc_dev, dst_taps, vec8);
    } else {
        const dim3 grid(static_cast<unsigned>(total_rows),
                        static_cast<unsigned>((tap_cols + 255) / 256));
        pack_commit_taps_batched_dev_scalar_kernel<<<grid, 256, 0, stream>>>(desc_dev, dst_taps,
                                                                             tap_cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_kv_norm_rope_store_batched_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                          const BatchCommitDevDesc* desc_dev,
                                          std::size_t layer_k_off_elems,
                                          std::size_t layer_v_off_elems, int total_rows,
                                          int kv_heads, int head_dim, float rms_norm_eps,
                                          float rope_theta, int ring_slots, Stream stream) {
    if (total_rows <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k_norm_w != nullptr && desc_dev != nullptr,
                 "dflash2::fused_kv_norm_rope_store_batched_dev: null pointer");
    SEPPIA_CHECK(total_rows <= k_max_batch_commit_rows && kv_heads > 0 && ring_slots > 0 &&
                     rope_theta > 1.0f,
                 "dflash2::fused_kv_norm_rope_store_batched_dev: invalid arguments");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(total_rows), static_cast<unsigned>(2 * kv_heads));
    if (head_dim == 128) {
        fused_kv_norm_rope_store_batched_dev_kernel<128><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, desc_dev, layer_k_off_elems, layer_v_off_elems, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, ring_slots);
    } else if (head_dim == 64) {
        fused_kv_norm_rope_store_batched_dev_kernel<64><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, desc_dev, layer_k_off_elems, layer_v_off_elems, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, ring_slots);
    } else {
        throw std::invalid_argument(
            "dflash2::fused_kv_norm_rope_store_batched_dev: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void write_batch_commit_desc_dev(BatchCommitDevDesc* dst_dev, const BatchCommitDevDesc& desc,
                                 Stream stream) {
    SEPPIA_CHECK(dst_dev != nullptr, "dflash2::write_batch_commit_desc_dev: null dst");
    write_batch_commit_desc_kernel<<<1, 1, 0, stream>>>(dst_dev, desc);
    CUDA_CHECK(cudaGetLastError());
}

void write_batch_draft_wave_desc_dev(BatchDraftWaveDesc* dst_dev, const BatchDraftWaveDesc& desc,
                                     Stream stream) {
    SEPPIA_CHECK(dst_dev != nullptr, "dflash2::write_batch_draft_wave_desc_dev: null dst");
    write_batch_draft_wave_desc_kernel<<<1, 1, 0, stream>>>(dst_dev, desc);
    CUDA_CHECK(cudaGetLastError());
}

void set_batch_draft_params_dev(const BatchDraftWaveDesc* desc_dev, int batch_size,
                                int32_t mask_token_id, int block_size, int pred_k,
                                int32_t* block_ids_out, Stream stream, int32_t vocab_size) {
    SEPPIA_CHECK(desc_dev != nullptr && batch_size >= 1 && batch_size <= k_max_draft_wave_slots &&
                     block_size >= 1 && block_size <= k_max_block_size && pred_k >= 1 &&
                     pred_k <= k_max_block_size,
                 "dflash2::set_batch_draft_params_dev: invalid arguments");
    set_batch_draft_params_dev_kernel<<<static_cast<unsigned>(batch_size), 32, 0, stream>>>(
        desc_dev, mask_token_id, block_size, pred_k, block_ids_out, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

void gather_embed_stage_batched_dev(const BatchDraftWaveDesc* desc_dev, __nv_bfloat16* residual,
                                    int batch_size, int block_size, int hidden, Stream stream) {
    if (batch_size <= 0 || block_size <= 0) return;
    SEPPIA_CHECK(desc_dev != nullptr && residual != nullptr &&
                     batch_size <= k_max_draft_wave_slots && block_size <= k_max_block_size &&
                     hidden > 0,
                 "dflash2::gather_embed_stage_batched_dev: invalid arguments");
    const int total_rows = batch_size * block_size;
    const bool aligned16 =
        ((hidden & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(residual) & 15u) == 0u);
    if (aligned16) {
        const int vec8 = hidden >> 3;
        const dim3 grid(static_cast<unsigned>(total_rows), static_cast<unsigned>((vec8 + 255) / 256));
        gather_embed_stage_batched_dev_vec8_kernel<<<grid, 256, 0, stream>>>(desc_dev, residual,
                                                                             block_size, vec8);
    } else {
        const dim3 grid(static_cast<unsigned>(total_rows),
                        static_cast<unsigned>((hidden + 255) / 256));
        gather_embed_stage_batched_dev_scalar_kernel<<<grid, 256, 0, stream>>>(desc_dev, residual,
                                                                               block_size, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_qkv_norm_rope_batched_dev(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                     const __nv_bfloat16* k_norm_w, __nv_bfloat16* q,
                                     __nv_bfloat16* k, __nv_bfloat16* v, int batch_size,
                                     int block_size, int q_heads, int kv_heads, int head_dim,
                                     float rms_norm_eps, float rope_theta,
                                     const BatchDraftWaveDesc* desc_dev, Stream stream) {
    if (batch_size <= 0 || block_size <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q_norm_w != nullptr && k_norm_w != nullptr && q != nullptr &&
                     k != nullptr && v != nullptr && desc_dev != nullptr,
                 "dflash2::fused_qkv_norm_rope_batched_dev: null pointer");
    SEPPIA_CHECK(batch_size <= k_max_draft_wave_slots && q_heads > 0 && kv_heads > 0 &&
                     rope_theta > 1.0f,
                 "dflash2::fused_qkv_norm_rope_batched_dev: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(batch_size * block_size),
                    static_cast<unsigned>(q_heads + 2 * kv_heads));
    if (head_dim == 128) {
        fused_qkv_norm_rope_batched_dev_kernel<128><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, block_size, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, desc_dev);
    } else if (head_dim == 64) {
        fused_qkv_norm_rope_batched_dev_kernel<64><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, block_size, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, desc_dev);
    } else {
        throw std::invalid_argument(
            "dflash2::fused_qkv_norm_rope_batched_dev: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void block_attention_batched_dev(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                 const __nv_bfloat16* v_blk, const BatchDraftWaveDesc* desc_dev,
                                 std::size_t layer_k_off_elems, std::size_t layer_v_off_elems,
                                 __nv_bfloat16* out, int batch_size, int block_size, int q_heads,
                                 int kv_heads, int head_dim, int ring_slots, int sliding_window,
                                 bool is_causal, Stream stream) {
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && desc_dev != nullptr &&
                     out != nullptr,
                 "dflash2::block_attention_batched_dev: null pointer");
    SEPPIA_CHECK(batch_size >= 1 && batch_size <= k_max_draft_wave_slots && block_size > 0 &&
                     q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 && ring_slots > 0,
                 "dflash2::block_attention_batched_dev: invalid shape");
    SEPPIA_CHECK(((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(k_blk) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(v_blk) & 15u) == 0u) &&
                     ((layer_k_off_elems & 7u) == 0u) && ((layer_v_off_elems & 7u) == 0u),
                 "dflash2::block_attention_batched_dev: pointers and layer offsets must be 16B-aligned");
    if (head_dim == 128) {
        launch_block_attention_mma_batched_dev<128>(
            q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, batch_size,
            block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal, stream);
    } else if (head_dim == 64) {
        launch_block_attention_mma_batched_dev<64>(
            q, k_blk, v_blk, desc_dev, layer_k_off_elems, layer_v_off_elems, out, batch_size,
            block_size, q_heads, kv_heads, ring_slots, sliding_window, is_causal, stream);
    } else {
        throw std::invalid_argument("dflash2::block_attention_batched_dev: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void selector_walk_batched_dev(const int32_t* cand_ids, const float* unary_logits,
                               const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                               const weights::Dense& succ_codebook,
                               const BatchDraftWaveDesc* desc_dev, int batch_size, int slots,
                               int top_k, int rank, float post_softcap, bool write_confidences,
                               float conf_threshold, Stream stream) {
    if (batch_size <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     desc_dev != nullptr,
                 "dflash2::selector_walk_batched_dev: null pointer");
    SEPPIA_CHECK(batch_size <= k_max_draft_wave_slots && slots >= 1 && top_k >= 1 &&
                     top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_walk_batched_dev: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_walk_batched_dev: codebook formats must match");
    const auto grid = static_cast<unsigned>(batch_size);
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector_walk_batched_dev: int4 codebooks require group-128 scales");
        selector_walk_batched_dev_kernel<CodebookFmt::int4><<<grid, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            desc_dev, slots, top_k, rank, post_softcap, write_confidences, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_walk_batched_dev: int8 codebooks require scales");
        selector_walk_batched_dev_kernel<CodebookFmt::int8><<<grid, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
            desc_dev, slots, top_k, rank, post_softcap, write_confidences, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_walk_batched_dev_kernel<CodebookFmt::bf16><<<grid, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr, succ_codebook.data,
            nullptr, pred_codebook.rows, succ_codebook.rows, desc_dev, slots, top_k, rank,
            post_softcap, write_confidences, conf_threshold);
    } else {
        throw std::invalid_argument(
            "dflash2::selector_walk_batched_dev: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void selector_tree_batched_dev(const int32_t* cand_ids, const float* unary_logits,
                               const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                               const weights::Dense& succ_codebook,
                               const BatchDraftWaveDesc* desc_dev, int batch_size, int pred_slots,
                               int top_k, int rank, float post_softcap, Stream stream) {
    if (batch_size <= 0 || pred_slots <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     desc_dev != nullptr,
                 "dflash2::selector_tree_batched_dev: null pointer");
    SEPPIA_CHECK(batch_size <= k_max_draft_wave_slots && pred_slots < k_max_block_size &&
                     top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_tree_batched_dev: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_tree_batched_dev: codebook formats must match");
    const auto grid = static_cast<unsigned>(batch_size);
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector_tree_batched_dev: int4 codebooks require group-128 scales");
        selector_tree_batched_dev_kernel<CodebookFmt::int4, k_max_dflash_tree_nodes>
            <<<grid, 512, 0, stream>>>(cand_ids, unary_logits, h_sel, pred_codebook.data,
                                       pred_codebook.scales, succ_codebook.data,
                                       succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
                                       desc_dev, pred_slots, top_k, rank, post_softcap);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_tree_batched_dev: int8 codebooks require scales");
        selector_tree_batched_dev_kernel<CodebookFmt::int8, k_max_dflash_tree_nodes>
            <<<grid, 512, 0, stream>>>(cand_ids, unary_logits, h_sel, pred_codebook.data,
                                       pred_codebook.scales, succ_codebook.data,
                                       succ_codebook.scales, pred_codebook.rows, succ_codebook.rows,
                                       desc_dev, pred_slots, top_k, rank, post_softcap);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_tree_batched_dev_kernel<CodebookFmt::bf16, k_max_dflash_tree_nodes>
            <<<grid, 512, 0, stream>>>(cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr,
                                       succ_codebook.data, nullptr, pred_codebook.rows,
                                       succ_codebook.rows, desc_dev, pred_slots, top_k, rank,
                                       post_softcap);
    } else {
        throw std::invalid_argument(
            "dflash2::selector_tree_batched_dev: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}
