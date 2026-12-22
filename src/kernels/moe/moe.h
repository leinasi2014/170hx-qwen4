#pragma once

#include "core/host/check.h"
#include "core/host/math.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_tile_rows_decode = 16;
inline constexpr int k_down_tiles = 2304 / k_tile_rows_decode;
inline constexpr std::size_t k_workspace_align_bytes = 256;

enum class TileSpec : uint8_t {
    unsupported = 0,
    h2304_i1152_e128,
    h2048_i512_e256,
    h2048_i256_e256,
    h2048_i128_e256,
};

struct Shape {
    int hidden = 2304;
    int inter = 1152;
    int experts = 128;
    int top_k = 8;
    bool softcap_act = true;

    constexpr bool matches(int h, int i, int e, int k = 8) const noexcept {
        return hidden == h && inter == i && experts == e && top_k == k;
    }

    constexpr TileSpec tile_spec() const noexcept {
        if (matches(2304, 1152, 128)) return TileSpec::h2304_i1152_e128;
        if (matches(2048, 512, 256)) return TileSpec::h2048_i512_e256;
        if (matches(2048, 256, 256)) return TileSpec::h2048_i256_e256;
        if (matches(2048, 128, 256)) return TileSpec::h2048_i128_e256;
        return TileSpec::unsupported;
    }

    constexpr bool has_fast_tile() const noexcept {
        return tile_spec() != TileSpec::unsupported;
    }

    static constexpr Shape from(const ModelConfig& cfg, bool has_softcap = false) noexcept {
        return Shape{
            .hidden = cfg.hidden,
            .inter = cfg.inter_size,
            .experts = cfg.experts,
            .top_k = cfg.top_k,
            .softcap_act = has_softcap,
        };
    }
};

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

struct alignas(16) TileDesc {
    int32_t expert = 0;
    int32_t pair_begin = 0;
    int32_t pairs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(TileDesc) == 16 && alignof(TileDesc) == 16);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<TileDesc>);

struct RouteWork {
    int32_t* counts = nullptr;
    int32_t* tiles_n = nullptr;
    TileDesc* tiles = nullptr;
    int32_t* pair_token = nullptr;
    int32_t* pair_dst = nullptr;
    int max_tiles = 0;
    int tile_rows = 0;
    Shape shape{};
};

constexpr int down_tiles(int hidden = 2304) noexcept {
    return hidden > 0 ? math::ceil_div(hidden, k_tile_rows_decode) : 0;
}

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape = {}) noexcept {
    if (tokens <= 0) return 0;
    return math::ceil_div(tokens * shape.top_k, tile_rows(tokens)) + shape.experts;
}

constexpr int tiles_capacity(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const int small = max_tiles(max_prefill_tokens < 512 ? max_prefill_tokens : 512, shape);
    const int full = max_tiles(max_prefill_tokens, shape);
    return small > full ? small : full;
}

constexpr std::size_t decode_scratch_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0) return 0;
    const int m = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const std::size_t elems = static_cast<std::size_t>(down_tiles(shape.hidden)) *
                              static_cast<std::size_t>(shape.top_k * m) *
                              static_cast<std::size_t>(k_tile_rows_decode) *
                              static_cast<std::size_t>(m);
    return math::align_up(elems * sizeof(uint16_t), k_workspace_align_bytes);
}

constexpr std::size_t decode_counter_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(down_tiles(shape.hidden)) * sizeof(uint32_t),
                          k_workspace_align_bytes);
}

constexpr std::size_t route_scratch_bytes(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    const std::size_t cap_tiles = static_cast<std::size_t>(tiles_capacity(max_prefill_tokens, shape));
    std::size_t bytes = 0;
    bytes += math::align_up(static_cast<std::size_t>(shape.experts) * sizeof(int32_t),
                            k_workspace_align_bytes);
    bytes += math::align_up(sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(cap_tiles * sizeof(TileDesc), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    return bytes;
}

constexpr WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths,
                                         int max_m, int max_prefill_tokens,
                                         const Shape& shape = {}) noexcept {
    const bool need_decode_split =
        paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k ||
        paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k ||
        (facts.sms >= 100 && max_m > 1);
    const int m_clamped = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const std::size_t q8_dec =
        (m_clamped >= 1 && shape.inter > 0)
            ? math::align_up(static_cast<std::size_t>(m_clamped) * shape.top_k *
                                 static_cast<std::size_t>(shape.inter / 32) * 48u,
                             k_workspace_align_bytes)
            : 0;
    const std::size_t split_dec = need_decode_split ? decode_scratch_bytes(max_m, shape) : 0;
    const std::size_t dec = split_dec > q8_dec ? split_dec : q8_dec;
    const std::size_t pre = route_scratch_bytes(max_prefill_tokens, shape);
    return WorkspaceBytes{dec > pre ? dec : pre,
                          need_decode_split ? decode_counter_bytes(max_m, shape) : 0};
}

inline RouteWork bind_route_work(const Workspace& ws, int max_prefill_tokens,
                                 const Shape& shape = {}) {
    SEPPIA_CHECK(max_prefill_tokens > 0, "moe::bind_route_work: max_prefill_tokens must be > 0");
    const std::size_t need = route_scratch_bytes(max_prefill_tokens, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::bind_route_work: insufficient workspace scratch");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t n_bytes) -> void* {
        void* p = base + off;
        off += math::align_up(n_bytes, k_workspace_align_bytes);
        return p;
    };
    const int cap_tiles = tiles_capacity(max_prefill_tokens, shape);
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    RouteWork w{};
    w.counts =
        static_cast<int32_t*>(take(static_cast<std::size_t>(shape.experts) * sizeof(int32_t)));
    w.tiles_n = static_cast<int32_t*>(take(sizeof(int32_t)));
    w.tiles = static_cast<TileDesc*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileDesc)));
    w.pair_token = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.pair_dst = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.max_tiles = cap_tiles;
    w.tile_rows = tile_rows(max_prefill_tokens);
    w.shape = shape;
    return w;
}

inline bool supports_q8_fused_up_down(const weights::Expert& expert, const Shape& shape) noexcept {
    if (shape.hidden != 2048 ||
        (shape.inter != 512 && shape.inter != 256 && shape.inter != 128) ||
        shape.experts != 256 || shape.top_k != 8) {
        return false;
    }
    if (expert.w13_format != weights::ExpertFormat::q8_0 ||
        expert.w2_format != weights::ExpertFormat::q8_0 || expert.w13 == nullptr ||
        expert.w13_scale == nullptr || expert.w2 == nullptr || expert.w2_scale == nullptr) {
        return false;
    }
    const auto a13 = reinterpret_cast<std::uintptr_t>(expert.w13);
    const auto s13 = reinterpret_cast<std::uintptr_t>(expert.w13_scale);
    const auto a2 = reinterpret_cast<std::uintptr_t>(expert.w2);
    const auto s2 = reinterpret_cast<std::uintptr_t>(expert.w2_scale);
    return ((a13 | a2) & 15u) == 0u && ((s13 | s2) & 3u) == 0u;
}

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
        uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
        const Shape& shape = {}, const int32_t* x_q8_qs = nullptr,
        const float* x_q8_ds = nullptr, void* out_q8_act = nullptr);

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const weights::Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream, const Shape& shape = {},
          bool act_q8_ready = false);

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
               const Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
               Stream stream, const Shape& shape = {});

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols,
                     weights::ExpertFormat format, uint16_t* out_bf16, Stream stream);

constexpr std::size_t q8_0_split_qs_bytes(std::size_t num_blocks) noexcept {
    return num_blocks * 32;
}

constexpr std::size_t q8_0_split_ds_bytes(std::size_t num_blocks) noexcept {
    return num_blocks * sizeof(uint16_t);
}

void split_q8_0_experts(const void* src_raw, std::size_t num_blocks, void* dst_qs, void* dst_ds,
                        Stream stream);

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, Stream stream, const Shape& shape = {}, bool use_softmax = false,
          const int32_t* active_rows_dev = nullptr);

void route(const int32_t* idx, int tokens, const RouteWork& work, Stream stream);

void wgemm_gate_up(const weights::Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const gpu::Facts& facts,
                   Stream stream);

void wgemm_down(const weights::Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const gpu::Facts& facts,
                Stream stream);

bool wgemm_fp8_supported(weights::ExpertFormat format, weights::GateUpLayout layout,
                         bool is_up, const gpu::Facts& facts, const Shape& shape = {}) noexcept;

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, Stream stream);

void wgemm_gate_up_fp8(const weights::Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const gpu::Facts& facts, Stream stream);

void wgemm_down_fp8(const weights::Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const gpu::Facts& facts, Stream stream);

bool wgemm_int8_supported(weights::ExpertFormat format, weights::GateUpLayout layout,
                          bool is_up, const gpu::Facts& facts, const Shape& shape = {}) noexcept;

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, Stream stream);

void wgemm_gate_up_int8(const weights::Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const gpu::Facts& facts, Stream stream);

void wgemm_down_int8(const weights::Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const gpu::Facts& facts, Stream stream);

bool wgemm_q8_supported(weights::ExpertFormat format, weights::GateUpLayout layout, bool is_up,
                        const gpu::Facts& facts, const Shape& shape = {}) noexcept;

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 Stream stream);

void wgemm_gate_up_q8(const weights::Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const gpu::Facts& facts, Stream stream);

void wgemm_down_q8(const weights::Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const gpu::Facts& facts, Stream stream);

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             Stream stream, const Shape& shape = {});

}  // namespace seppia::kernels::moe
