#pragma once

#include "seppia/array.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::draft {

inline constexpr int k_max_tree_nodes = 64;
inline constexpr int k_max_tree_probes = 4;
inline constexpr int k_max_batch_tree_slots = 16;

enum class TreeMode : uint8_t {
    auto_pick = 0,
    off = 1,
    fixed = 2,
};

inline constexpr auto k_tree_mode_names = seppia::to_array<std::pair<std::string_view, TreeMode>>({
    {"auto", TreeMode::auto_pick},
    {"off", TreeMode::off},
    {"fixed", TreeMode::fixed},
});

struct TreeConfig {
    bool enabled = false;
    int target_nodes = 0;
    int evict_nodes = 0;
    float temp = 1.25f;
    float depth_decay = 0.95f;
    int max_width = 4;
};

static_assert(std::is_trivially_copyable_v<TreeConfig>);
static_assert(!std::is_polymorphic_v<TreeConfig>);

struct TreeDraftMeta {
    int32_t probe_count = 0;
    int8_t probe_nodes[k_max_tree_probes]{};
    float probe_exp_tokens[k_max_tree_probes]{};
    float exp_spine = 0.0f;
    float deep_prob = 0.0f;
    int32_t spine_len = 0;
    int32_t spine_tokens[k_max_tree_nodes]{};
};

static_assert(std::is_trivially_copyable_v<TreeDraftMeta>);
static_assert(!std::is_polymorphic_v<TreeDraftMeta>);

struct GraphStepIo {
    const uint16_t* taps_bf16_dev = nullptr;
    const int32_t* anchor_token_dev = nullptr;
    const int32_t* accepted_count_dev = nullptr;
    const int64_t* commit_start_pos_dev = nullptr;
    const int64_t* next_pos_dev = nullptr;
    const void* tree_commit_dev = nullptr;
    int max_rows = 0;
    int active_slots = 1;
    bool tree_mode = false;
    bool use_preprojected_ctx = false;
    bool skip_draft = false;
};

static_assert(std::is_trivially_copyable_v<GraphStepIo>);
static_assert(!std::is_polymorphic_v<GraphStepIo>);

enum class Kind : uint8_t {
    none,
    dspark,
    dflash2,
    mtp,
    suffix,
    hybrid,
};

inline constexpr auto k_kind_names = seppia::to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"dspark", Kind::dspark},
    {"dflash2", Kind::dflash2},
    {"mtp", Kind::mtp},
    {"suffix", Kind::suffix},
    {"hybrid", Kind::hybrid},
});

enum class Mode : uint8_t {
    distribution,
    greedy_only,
};

struct Settings {
    float min_confidence = 0.8f;
    bool min_confidence_explicit = false;
    std::optional<std::filesystem::path> weights_path;
    std::optional<std::filesystem::path> shortlist_path;
    std::optional<std::filesystem::path> suffix_corpus_path;
    int max_tokens = 7;
    weights::DenseFormat weight_format = weights::DenseFormat::bf16;
    bool max_tokens_explicit = false;
    int max_verify_nodes = 0;
    TreeMode tree_mode = TreeMode::auto_pick;
    int tree_nodes = 0;
    bool weight_format_explicit = false;
    std::optional<bool> host_codebooks;
    bool has_dflash2_suffix = true;
    std::size_t vram_reserve_bytes = 0;
};

struct Proposal {
    Mode mode = Mode::greedy_only;
    const int32_t* tokens_dev = nullptr;
    const float* logits_dev = nullptr;
    const float* confidences_dev = nullptr;
    const int32_t* count_dev = nullptr;
    int logits_stride_elems = 0;
    int max_tokens = 0;
    int host_count = -1;
    const int32_t* sparse_ids_dev = nullptr;
    const float* sparse_probs_dev = nullptr;
    int sparse_stride_elems = 0;
    int sparse_k_elems = 0;
    const void* tree_spec_dev = nullptr;
    const void* tree_spec_evict_dev = nullptr;
    const TreeDraftMeta* tree_meta_dev = nullptr;
};

struct ShardedUnembedTopk {
    using Fn = void (*)(const void* ctx, const void* pred_hidden_bf16_dev, int rows,
                        int valid_vocab, int top_k, float output_multiplier, float pre_cap,
                        int32_t* cand_ids_out, float* unary_logits_out, Stream stream,
                        bool use_graph);
    const void* ctx = nullptr;
    Fn fn = nullptr;

    explicit operator bool() const noexcept { return fn != nullptr; }
    void operator()(const void* pred_hidden_bf16_dev, int rows, int valid_vocab, int top_k,
                    float output_multiplier, float pre_cap, int32_t* cand_ids_out,
                    float* unary_logits_out, Stream stream, bool use_graph) const {
        fn(ctx, pred_hidden_bf16_dev, rows, valid_vocab, top_k, output_multiplier, pre_cap,
           cand_ids_out, unary_logits_out, stream, use_graph);
    }
};

struct SharedWeights {
    weights::Dense embed{};
    const float* embed_norm_dev = nullptr;
    weights::Dense unembed{};
    int valid_vocab_size = 0;
    bool embed_on_host = false;
    ShardedUnembedTopk sharded_unembed{};
};

struct BatchAdvanceReq {
    int slot = 0;
    std::span<const int32_t> verified_tokens;
    const int32_t* verified_tokens_dev = nullptr;
    const uint16_t* verified_taps_bf16_dev = nullptr;
    int first_verified_pos = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
    bool skip_draft = false;
    int max_draft_tokens = 0;
    bool want_tree = false;
    int tree_nodes = 0;
};

class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::string_view display_name() const noexcept { return {}; }
    virtual bool has_taps() const noexcept = 0;
    virtual std::span<const int> requested_tap_layers() const noexcept { return {}; }
    virtual int max_tokens() const noexcept = 0;
    virtual int max_verify_nodes() const noexcept { return max_tokens() + 1; }
    virtual float resolved_min_confidence() const noexcept { return -1.0f; }
    virtual uint64_t fingerprint_hash() const noexcept = 0;
    virtual Proposal proposal_buffers() const noexcept = 0;

    virtual void set_sampling(int32_t, float) noexcept {}
    virtual bool supports_tree_mode() const noexcept { return false; }
    virtual void set_tree_config(const TreeConfig&) noexcept {}
    virtual void set_max_verify_nodes(int) noexcept {}
    virtual void set_suffix_hint(int, std::span<const int32_t>) noexcept {}
    virtual bool emit_graph_draft_step(const GraphStepIo&, Stream) { return false; }
    virtual int cascade_draft_tokens(int32_t, int, int, float, uint64_t, std::span<int32_t>,
                                     std::span<float>, Stream) {
        return 0;
    }

    virtual void reset(Stream stream) = 0;

    virtual void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) = 0;

    virtual Proposal propose(int32_t anchor_token, int token_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    virtual Proposal advance(std::span<const int32_t> verified_tokens,
                             const int32_t* verified_tokens_dev,
                             const uint16_t* verified_taps_bf16_dev,
                             int first_verified_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    virtual void finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev,
                              int first_accepted_pos, Stream stream) = 0;

    virtual void save_checkpoint(Stream stream) = 0;
    virtual void restore_checkpoint(Stream stream) = 0;
    virtual std::vector<ConstDeviceSpan> checkpoint_read_spans() const = 0;
    virtual std::vector<DeviceSpan> checkpoint_write_spans() = 0;
    virtual std::span<const int32_t> context_tokens() const noexcept = 0;
    virtual void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) = 0;

    virtual bool supports_multi_slot() const noexcept { return false; }
    virtual int num_slots() const noexcept { return 1; }

    virtual void configure_slots(int slots, Stream stream) {
        (void)stream;
        if (slots != 1) {
            throw std::runtime_error("drafter does not support multi-slot batching");
        }
    }

    virtual std::size_t extra_slot_vram_bytes(int max_ctx_tokens) const noexcept {
        (void)max_ctx_tokens;
        return 0;
    }

    virtual std::size_t extra_slots_vram_bytes(int total_slots,
                                               int max_ctx_tokens) const noexcept {
        if (total_slots <= 1) return 0;
        return static_cast<std::size_t>(total_slots - 1) * extra_slot_vram_bytes(max_ctx_tokens);
    }

    virtual Proposal proposal_buffers_slot(int slot) const {
        require_single_slot(slot, "draft::Drafter::proposal_buffers_slot: slot out of range");
        return proposal_buffers();
    }

    virtual void reset_slot(int slot, Stream stream) {
        require_single_slot(slot, "draft::Drafter::reset_slot: slot out of range");
        reset(stream);
    }

    virtual void note_prompt_slot(int slot, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
        require_single_slot(slot, "draft::Drafter::note_prompt_slot: slot out of range");
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    virtual Proposal propose_slot(int slot, int32_t anchor_token, int token_pos, float temperature,
                                  uint64_t seed, Stream stream) {
        require_single_slot(slot, "draft::Drafter::propose_slot: slot out of range");
        return propose(anchor_token, token_pos, temperature, seed, stream);
    }

    virtual Proposal advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                  const int32_t* verified_tokens_dev,
                                  const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                  float temperature, uint64_t seed, Stream stream) {
        require_single_slot(slot, "draft::Drafter::advance_slot: slot out of range");
        return advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                       first_verified_pos, temperature, seed, stream);
    }

    virtual void finish_round_slot(int slot, std::span<const int32_t> accepted_tokens,
                                   const int32_t* accepted_tokens_dev,
                                   const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                   Stream stream) {
        require_single_slot(slot, "draft::Drafter::finish_round_slot: slot out of range");
        finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                     first_accepted_pos, stream);
    }

    virtual void advance_batch(std::span<const BatchAdvanceReq> reqs, Stream stream) {
        for (const BatchAdvanceReq& r : reqs) {
            if (r.skip_draft) {
                const std::span<const int32_t> acc =
                    r.verified_tokens.empty()
                        ? std::span<const int32_t>{}
                        : r.verified_tokens.subspan(0, r.verified_tokens.size() - 1);
                finish_round_slot(r.slot, acc, r.verified_tokens_dev, r.verified_taps_bf16_dev,
                                  r.first_verified_pos, stream);
            } else {
                (void)advance_slot(r.slot, r.verified_tokens, r.verified_tokens_dev,
                                   r.verified_taps_bf16_dev, r.first_verified_pos, r.temperature,
                                   r.seed, stream);
            }
        }
    }

    virtual void save_checkpoint_slot(int slot, Stream stream) {
        require_single_slot(slot, "draft::Drafter::save_checkpoint_slot: slot out of range");
        save_checkpoint(stream);
    }

    virtual void restore_checkpoint_slot(int slot, Stream stream) {
        require_single_slot(slot, "draft::Drafter::restore_checkpoint_slot: slot out of range");
        restore_checkpoint(stream);
    }

    virtual void clone_checkpoint_slot(int src_slot, int dst_slot, Stream stream) {
        (void)stream;
        if (src_slot != 0 || dst_slot != 0) {
            throw std::runtime_error("drafter does not support multi-slot checkpoint cloning");
        }
    }

    virtual std::vector<ConstDeviceSpan> checkpoint_read_spans_slot(int slot) const {
        require_single_slot(slot, "draft::Drafter::checkpoint_read_spans_slot: slot out of range");
        return checkpoint_read_spans();
    }

    virtual std::vector<DeviceSpan> checkpoint_write_spans_slot(int slot) {
        require_single_slot(slot, "draft::Drafter::checkpoint_write_spans_slot: slot out of range");
        return checkpoint_write_spans();
    }

    virtual std::span<const int32_t> context_tokens_slot(int slot) const {
        require_single_slot(slot, "draft::Drafter::context_tokens_slot: slot out of range");
        return context_tokens();
    }

    virtual void adopt_checkpoint_slot(int slot, std::span<const int32_t> ctx_tokens,
                                       Stream stream) {
        require_single_slot(slot, "draft::Drafter::adopt_checkpoint_slot: slot out of range");
        adopt_checkpoint(ctx_tokens, stream);
    }

  private:
    static void require_single_slot(int slot, const char* msg) {
        if (slot != 0) throw std::runtime_error(msg);
    }
};

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }
constexpr std::optional<Kind> parse(std::string_view s) noexcept { return lookup_value(k_kind_names, s); }
constexpr std::string_view name_of(TreeMode mode) noexcept {
    return lookup_name(k_tree_mode_names, mode);
}
constexpr std::optional<TreeMode> parse_tree_mode(std::string_view s) noexcept {
    return lookup_value(k_tree_mode_names, s);
}

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings,
                              const gpu::Facts& facts, bool use_cuda_graphs,
                              const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights,
                              int max_ctx_tokens, Stream stream);

}
