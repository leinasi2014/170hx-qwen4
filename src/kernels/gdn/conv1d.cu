#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_decode_threads = 64;
constexpr int k_prefill_threads = 256;
constexpr int k_prefill_tile_t = 32;
constexpr int k_decode_max_tokens = 16;

template <class WeightT, int k_conv>
__device__ __forceinline__ void load_weights(const WeightT* __restrict__ weight, int c,
                                             float (&w)[k_conv]) {
    if constexpr (k_conv == 4 && std::is_same_v<WeightT, float>) {
        const float4 v = detail::load_conv_w4(weight, c);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else if constexpr (k_conv == 4 && std::is_same_v<WeightT, __nv_bfloat16>) {
        const uint2 u =
            __ldg(reinterpret_cast<const uint2*>(weight + static_cast<std::size_t>(c) * 4));
        w[0] = bf16_lo_to_f32(u.x);
        w[1] = bf16_hi_to_f32(u.x);
        w[2] = bf16_lo_to_f32(u.y);
        w[3] = bf16_hi_to_f32(u.y);
    } else {
        const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) {
            w[j] = detail::to_f32(weight[base + j]);
        }
    }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_decode_threads)
conv1d_decode_m1_kernel(const __nv_bfloat16* __restrict__ x, const WeightT* __restrict__ weight,
                        const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                        int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    pdl_wait();
    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state_in[static_cast<std::size_t>(j) * channels + c];
    }

    const float xt = __bfloat162float(x[c]);
    float acc = w[0] * hist[0];
#pragma unroll
    for (int j = 1; j < k_conv - 1; ++j) {
        acc = fmaf(w[j], hist[j], acc);
    }
    acc = fmaf(w[k_conv - 1], xt, acc);
    out[c] = __float2bfloat16_rn(detail::silu_f32(acc));
    pdl_trigger();

#pragma unroll
    for (int j = 0; j < k_conv - 2; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = hist[j + 1];
    }
    state_out[static_cast<std::size_t>(k_conv - 2) * channels + c] = xt;
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_decode_threads, 16)
conv1d_decode_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                     const WeightT* __restrict__ weight, const float* state_in, float* state_out,
                     __nv_bfloat16* __restrict__ out, float* __restrict__ state_snapshots,
                     int tokens, int channels, int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    pdl_wait();
    float hist[k_conv - 1];
    float commit_hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const float v = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
        hist[j] = v;
        commit_hist[j] = v;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[x_idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[out_idx] = __float2bfloat16_rn(detail::silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;

        if (state_snapshots) {
            const std::size_t snap_base =
                static_cast<std::size_t>(t) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                state_snapshots[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
        if (t + 1 == eff_commit) {
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                commit_hist[j] = hist[j];
            }
        }
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state_out[static_cast<std::size_t>(j) * channels + c] = commit_hist[j];
        }
    }
    pdl_trigger();
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
conv1d_prefill_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                      const WeightT* __restrict__ weight, const float* __restrict__ state_in,
                      __nv_bfloat16* __restrict__ out, int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_prefill_tile_t;
    const int t_end = t_base + k_prefill_tile_t < tokens ? t_base + k_prefill_tile_t : tokens;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[x_idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        out[out_idx] = __float2bfloat16_rn(detail::silu_f32(acc));

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
conv1d_state_epilogue_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                             const float* state_in, float* state_out, int channels,
                             int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = eff_commit - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            next_s[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            next_s[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

template <class WeightT, int k_conv>
void launch_conv1d_k(const __nv_bfloat16* x, int x_row_stride, const WeightT* weight,
                     const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                     int channels, cudaStream_t stream, float* state_snapshots, int eff_commit) {
    if (tokens == 1 && state_snapshots == nullptr && eff_commit == 1 && state_in != nullptr &&
        state_out != nullptr && out != nullptr) {
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        detail::launch_maybe_pdl(conv1d_decode_m1_kernel<WeightT, k_conv>,
                                 dim3(static_cast<unsigned>(grid_c)), dim3(k_decode_threads), 0,
                                 stream, detail::pdl_device_enabled(), x, weight, state_in,
                                 state_out, out, channels);
        return;
    }

    if (tokens <= k_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        detail::launch_maybe_pdl(conv1d_decode_kernel<WeightT, k_conv>,
                                 dim3(static_cast<unsigned>(grid_c)), dim3(k_decode_threads), 0,
                                 stream, detail::pdl_device_enabled(), x, x_row_stride, weight,
                                 state_in, state_out, out, state_snapshots, tokens, channels,
                                 eff_commit);
        return;
    }

    const int grid_c = math::ceil_div(channels, k_prefill_threads);
    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_prefill_tile_t)));
    conv1d_prefill_kernel<WeightT, k_conv><<<grid, k_prefill_threads, 0, stream>>>(
        x, x_row_stride, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());

    if (state_out) {
        conv1d_state_epilogue_kernel<k_conv><<<grid_c, k_prefill_threads, 0, stream>>>(
            x, x_row_stride, state_in, state_out, channels, eff_commit);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class WeightT>
void launch_conv1d(const __nv_bfloat16* x, int x_row_stride, const WeightT* weight,
                   const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                   int channels, int conv_k, cudaStream_t stream, float* state_snapshots,
                   int commit_tokens) {
    if (tokens < 0 || channels <= 0 || x_row_stride < channels) {
        throw std::invalid_argument("gdn::conv1d_silu: invalid tokens, channels, or stride");
    }
    if (conv_k < 2 || conv_k > 4) {
        throw std::invalid_argument("gdn::conv1d_silu: conv_k must be in [2, 4]");
    }
    if (commit_tokens > tokens) {
        throw std::invalid_argument("gdn::conv1d_silu: commit_tokens exceeds tokens");
    }
    if (tokens == 0) return;
    if (!x || !weight) {
        throw std::invalid_argument("gdn::conv1d_silu: null x or weight pointer");
    }
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    switch (conv_k) {
        case 2:
            launch_conv1d_k<WeightT, 2>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit);
            break;
        case 3:
            launch_conv1d_k<WeightT, 3>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit);
            break;
        case 4:
            launch_conv1d_k<WeightT, 4>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit);
            break;
    }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_decode_threads)
conv1d_batched_kernel(const __nv_bfloat16* __restrict__ x, const WeightT* __restrict__ weight,
                      const BatchSlotPointers* __restrict__ slots_dev,
                      const BatchLaneControl* __restrict__ lanes_dev,
                      __nv_bfloat16* __restrict__ out, int m_stride, int channels,
                      bool save_snapshots, bool update_state) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    pdl_wait();
    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    const std::size_t lane_row_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    if (!lane.active) {
        if (out) {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int r = 0; r < m_stride; ++r) {
                out[(lane_row_base + static_cast<std::size_t>(r)) * channels + c] = z;
            }
        }
        pdl_trigger();
        return;
    }

    const int valid = lane.m_valid < 0 ? 0 : (lane.m_valid > m_stride ? m_stride : lane.m_valid);
    const BatchSlotPointers slot = slots_dev[lane.phys_slot];
    float* const conv_state = slot.conv_state;
    float* const conv_snap = save_snapshots ? slot.conv_snap : nullptr;

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = conv_state ? conv_state[static_cast<std::size_t>(j) * channels + c] : 0.0f;
    }

    for (int r = 0; r < valid; ++r) {
        const std::size_t idx = (lane_row_base + static_cast<std::size_t>(r)) * channels + c;
        const float xt = __bfloat162float(x[idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[idx] = __float2bfloat16_rn(detail::silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;

        if (conv_snap) {
            const std::size_t snap_base =
                static_cast<std::size_t>(r) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                conv_snap[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
    }

    if (out) {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int r = valid; r < m_stride; ++r) {
            out[(lane_row_base + static_cast<std::size_t>(r)) * channels + c] = z;
        }
    }

    pdl_trigger();
    if (update_state && conv_state && valid > 0) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            conv_state[static_cast<std::size_t>(j) * channels + c] = hist[j];
        }
    }
}

__global__ void __launch_bounds__(k_prefill_threads)
conv1d_commit_batched_kernel(const BatchSlotPointers* __restrict__ slots_dev,
                             const BatchLaneControl* __restrict__ lanes_dev,
                             const int32_t* __restrict__ accepted_idx_dev, int m_stride,
                             std::size_t state_elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_prefill_threads +
                            static_cast<std::size_t>(threadIdx.x);
    if (idx >= state_elems) return;

    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    if (!lane.active) return;
    const int acc = accepted_idx_dev ? accepted_idx_dev[b] : lane.accepted_idx;
    if (acc < 0) return;

    const BatchSlotPointers slot = slots_dev[lane.phys_slot];
    if (!slot.conv_state || !slot.conv_snap) return;

    const int last_idx = acc < (m_stride - 1) ? acc : (m_stride - 1);
    slot.conv_state[idx] =
        slot.conv_snap[static_cast<std::size_t>(last_idx) * state_elems + idx];
}

template <class WeightT>
void launch_conv1d_batched(const __nv_bfloat16* x, const WeightT* weight,
                           const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           __nv_bfloat16* out, int b_bucket, int m_stride, int channels, int conv_k,
                           cudaStream_t stream, bool save_snapshots, bool update_state) {
    if (b_bucket < 0 || m_stride <= 0 || channels <= 0) {
        throw std::invalid_argument("gdn::conv1d_silu_batched: invalid batch, stride, or channels");
    }
    if (conv_k < 2 || conv_k > 4) {
        throw std::invalid_argument("gdn::conv1d_silu_batched: conv_k must be in [2, 4]");
    }
    if (b_bucket == 0) return;
    if (!x || !weight || !slots_dev || !lanes_dev) {
        throw std::invalid_argument("gdn::conv1d_silu_batched: null pointer");
    }

    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_decode_threads)),
                    static_cast<unsigned>(b_bucket));
    const bool use_pdl = detail::pdl_device_enabled();
    switch (conv_k) {
        case 2:
            detail::launch_maybe_pdl(conv1d_batched_kernel<WeightT, 2>, grid,
                                     dim3(k_decode_threads), 0, stream, use_pdl, x, weight,
                                     slots_dev, lanes_dev, out, m_stride, channels, save_snapshots,
                                     update_state);
            break;
        case 3:
            detail::launch_maybe_pdl(conv1d_batched_kernel<WeightT, 3>, grid,
                                     dim3(k_decode_threads), 0, stream, use_pdl, x, weight,
                                     slots_dev, lanes_dev, out, m_stride, channels, save_snapshots,
                                     update_state);
            break;
        case 4:
            detail::launch_maybe_pdl(conv1d_batched_kernel<WeightT, 4>, grid,
                                     dim3(k_decode_threads), 0, stream, use_pdl, x, weight,
                                     slots_dev, lanes_dev, out, m_stride, channels, save_snapshots,
                                     update_state);
            break;
    }
}

}  // namespace

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens) {
    launch_conv1d<float>(x, channels, weight, state_in, state_out, out, tokens, channels, conv_k,
                         stream, state_snapshots, commit_tokens);
}

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens) {
    launch_conv1d<__nv_bfloat16>(x, channels, weight, state_in, state_out, out, tokens, channels,
                                 conv_k, stream, state_snapshots, commit_tokens);
}

void conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                         const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                         int channels, int conv_k, cudaStream_t stream, float* state_snapshots,
                         int commit_tokens) {
    launch_conv1d<float>(x, x_row_stride, weight, state_in, state_out, out, tokens, channels,
                         conv_k, stream, state_snapshots, commit_tokens);
}

void conv1d_silu_batched(const __nv_bfloat16* x, const float* weight,
                         const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                         __nv_bfloat16* out, int b_bucket, int m_stride, int channels, int conv_k,
                         cudaStream_t stream, bool save_snapshots, bool update_state) {
    launch_conv1d_batched<float>(x, weight, slots_dev, lanes_dev, out, b_bucket, m_stride, channels,
                                 conv_k, stream, save_snapshots, update_state);
}

void conv1d_silu_batched(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                         const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                         __nv_bfloat16* out, int b_bucket, int m_stride, int channels, int conv_k,
                         cudaStream_t stream, bool save_snapshots, bool update_state) {
    launch_conv1d_batched<__nv_bfloat16>(x, weight, slots_dev, lanes_dev, out, b_bucket, m_stride,
                                         channels, conv_k, stream, save_snapshots, update_state);
}

void conv1d_commit_batched(const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           int b_bucket, int m_stride, int channels, int conv_k,
                           cudaStream_t stream, const int32_t* accepted_idx_dev) {
    if (b_bucket < 0 || m_stride <= 0 || channels <= 0) {
        throw std::invalid_argument(
            "gdn::conv1d_commit_batched: invalid batch, stride, or channels");
    }
    if (conv_k < 2 || conv_k > 4) {
        throw std::invalid_argument("gdn::conv1d_commit_batched: conv_k must be in [2, 4]");
    }
    if (b_bucket == 0) return;
    if (!slots_dev || !lanes_dev) {
        throw std::invalid_argument("gdn::conv1d_commit_batched: null pointer");
    }
    const std::size_t state_elems =
        static_cast<std::size_t>(conv_k - 1) * static_cast<std::size_t>(channels);
    const unsigned grid_x =
        static_cast<unsigned>((state_elems + static_cast<std::size_t>(k_prefill_threads) - 1) /
                              static_cast<std::size_t>(k_prefill_threads));
    const dim3 grid(grid_x, static_cast<unsigned>(b_bucket));
    conv1d_commit_batched_kernel<<<grid, k_prefill_threads, 0, stream>>>(
        slots_dev, lanes_dev, accepted_idx_dev, m_stride, state_elems);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::gdn
