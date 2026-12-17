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
#include <utility>
#include <vector>

namespace seppia::draft {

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
};

class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::string_view display_name() const noexcept { return {}; }
    virtual bool has_taps() const noexcept = 0;
    virtual std::span<const int> requested_tap_layers() const noexcept { return {}; }
    virtual int max_tokens() const noexcept = 0;
    virtual float resolved_min_confidence() const noexcept { return -1.0f; }
    virtual uint64_t fingerprint_hash() const noexcept = 0;
    virtual Proposal proposal_buffers() const noexcept = 0;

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

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings,
                              const gpu::Facts& facts, bool use_cuda_graphs,
                              const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights,
                              int max_ctx_tokens, Stream stream);

}
