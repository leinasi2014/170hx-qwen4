#include "engine/cuda/slot_pool.h"
#include "engine/host/options.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;

class ContractDrafter final : public draft::Drafter {
  public:
    explicit ContractDrafter(int slots = 1) : slots_(static_cast<std::size_t>(std::max(1, slots))) {}

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    bool supports_multi_slot() const noexcept override { return true; }
    int num_slots() const noexcept override { return static_cast<int>(slots_.size()); }

    void configure_slots(int slots, Stream) override {
        if (slots < 1 || slots > k_max_batch_limit) {
            throw std::runtime_error("ContractDrafter::configure_slots: invalid slot count");
        }
        slots_.assign(static_cast<std::size_t>(slots), SlotData{});
    }

    void reset(Stream s) override { reset_slot(0, s); }

    void reset_slot(int slot, Stream) override {
        SlotData& st = at(slot);
        st.live_tokens.clear();
        st.ckpt_tokens.clear();
        st.ckpt_payload = 0;
        st.live_payload = 0;
        st.has_ckpt = false;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps, int start_token_pos,
                     Stream s) override {
        note_prompt_slot(0, tokens, taps, start_token_pos, s);
    }

    void note_prompt_slot(int slot, std::span<const int32_t> tokens, const uint16_t*,
                          int start_token_pos, Stream) override {
        if (tokens.empty()) {
            throw std::runtime_error("ContractDrafter::note_prompt_slot: empty tokens");
        }
        SlotData& st = at(slot);
        if (start_token_pos != static_cast<int>(st.live_tokens.size())) {
            throw std::runtime_error("ContractDrafter::note_prompt_slot: start_token_pos desync");
        }
        st.live_tokens.insert(st.live_tokens.end(), tokens.begin(), tokens.end());
        st.live_payload = checksum(st.live_tokens);
    }

    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}

    void save_checkpoint(Stream s) override { save_checkpoint_slot(0, s); }

    void save_checkpoint_slot(int slot, Stream) override {
        SlotData& st = at(slot);
        st.ckpt_tokens = st.live_tokens;
        st.ckpt_payload = st.live_payload;
        st.has_ckpt = true;
    }

    void restore_checkpoint(Stream s) override { restore_checkpoint_slot(0, s); }

    void restore_checkpoint_slot(int slot, Stream) override {
        SlotData& st = at(slot);
        if (!st.has_ckpt) throw std::runtime_error("ContractDrafter::restore: no checkpoint");
        st.live_tokens = st.ckpt_tokens;
        st.live_payload = st.ckpt_payload;
    }

    void clone_checkpoint_slot(int src_slot, int dst_slot, Stream) override {
        const SlotData& src = at(src_slot);
        if (!src.has_ckpt) {
            throw std::runtime_error("ContractDrafter::clone_checkpoint_slot: no checkpoint");
        }
        SlotData& dst = at(dst_slot);
        dst.ckpt_tokens = src.ckpt_tokens;
        dst.ckpt_payload = src.ckpt_payload;
        dst.has_ckpt = true;
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return checkpoint_read_spans_slot(0);
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans_slot(int slot) const override {
        const SlotData& st = at(slot);
        return {ConstDeviceSpan{&st.ckpt_payload, sizeof(uint64_t), 0, 1}};
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return checkpoint_write_spans_slot(0);
    }

    std::vector<DeviceSpan> checkpoint_write_spans_slot(int slot) override {
        SlotData& st = at(slot);
        return {DeviceSpan{&st.ckpt_payload, sizeof(uint64_t), 0, 1}};
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return slots_[0].ckpt_tokens;
    }

    std::span<const int32_t> context_tokens_slot(int slot) const override {
        return at(slot).ckpt_tokens;
    }

    void adopt_checkpoint(std::span<const int32_t> ctx, Stream s) override {
        adopt_checkpoint_slot(0, ctx, s);
    }

    void adopt_checkpoint_slot(int slot, std::span<const int32_t> ctx, Stream) override {
        SlotData& st = at(slot);
        st.ckpt_tokens.assign(ctx.begin(), ctx.end());
        st.has_ckpt = true;
    }

    void advance_live_slot(int slot, std::span<const int32_t> toks) {
        SlotData& st = at(slot);
        st.live_tokens.insert(st.live_tokens.end(), toks.begin(), toks.end());
        st.live_payload = checksum(st.live_tokens);
    }

    const std::vector<int32_t>& live_tokens(int slot = 0) const { return at(slot).live_tokens; }
    uint64_t live_payload(int slot = 0) const { return at(slot).live_payload; }

    static uint64_t checksum(std::span<const int32_t> toks) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t t : toks) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
            h *= 1099511628211ULL;
        }
        return h;
    }

  private:
    struct SlotData {
        std::vector<int32_t> live_tokens;
        std::vector<int32_t> ckpt_tokens;
        uint64_t ckpt_payload = 0;
        uint64_t live_payload = 0;
        bool has_ckpt = false;
    };

    SlotData& at(int slot) {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) {
            throw std::out_of_range("ContractDrafter: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    const SlotData& at(int slot) const {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) {
            throw std::out_of_range("ContractDrafter: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    std::vector<SlotData> slots_;
};

class ContractRuntime final : public models::ModelRuntime {
  public:
    explicit ContractRuntime(int max_ctx = 128, int slots = 1)
        : max_ctx_(max_ctx), slots_(static_cast<std::size_t>(std::max(1, slots))) {
        const std::size_t blob_len = static_cast<std::size_t>(std::max(max_ctx_, 64)) + 1;
        for (SlotState& st : slots_) {
            st.ckpt_blob.assign(blob_len, 0);
        }
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 42; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    int vocab_size() const noexcept override { return 1024; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv::Format::seal42; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= 8; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    bool supports_continuous_batch() const noexcept override { return slots_.size() > 1; }
    int num_slots() const noexcept override { return static_cast<int>(slots_.size()); }

    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* d) override { drafter_ = d; }
    void finalize_ctx_and_graphs(int ctx) override {
        max_ctx_ = ctx;
        const std::size_t blob_len = static_cast<std::size_t>(std::max(max_ctx_, 64)) + 1;
        for (SlotState& st : slots_) {
            st.ckpt_blob.assign(blob_len, 0);
        }
    }

    void reset_state() override { reset_slot(0); }

    void reset_slot(int slot) override {
        SlotState& st = at(slot);
        st.live_tokens.clear();
        st.ckpt_tokens.clear();
        std::fill(st.ckpt_blob.begin(), st.ckpt_blob.end(), 0);
        st.has_ckpt = false;
        st.prefill_active = false;
        st.prefill_tokens.clear();
        st.prefill_start_pos = 0;
        st.prefill_cursor = 0;
        st.prefill_drafter = nullptr;
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logits_; }
    const float* run_step_eager(int) override { return &dummy_logits_; }
    void run_greedy_step1() override {}

    const float* decode_logits(int32_t token, int position) override {
        return decode_logits_slot(0, token, position);
    }

    const float* decode_logits_slot(int slot, int32_t token, int position) {
        SlotState& st = at(slot);
        if (position != static_cast<int>(st.live_tokens.size())) {
            throw std::runtime_error("ContractRuntime::decode_logits_slot: position desync");
        }
        st.live_tokens.push_back(token);
        return &st.logits;
    }

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        return prefill_slot(0, req, drafter);
    }

    models::PrefillResult prefill_slot(int slot, const models::PrefillRequest& req,
                                       draft::Drafter* drafter) {
        if (req.tokens.empty()) {
            throw std::runtime_error("ContractRuntime::prefill_slot: empty tokens");
        }
        SlotState& st = at(slot);
        if (req.start_pos != static_cast<int>(st.live_tokens.size())) {
            throw std::runtime_error(
                "ContractRuntime::prefill_slot: start_pos does not match materialized GPU state");
        }
        if (req.cancel.is_requested()) {
            st.live_tokens.push_back(req.tokens[0]);
            return models::PrefillResult{nullptr, 1, true};
        }
        last_prefill_slot_ = slot;
        last_prefill_start_ = req.start_pos;
        last_prefill_len_ = static_cast<int>(req.tokens.size());
        total_prefill_tokens_ += static_cast<int>(req.tokens.size());
        st.live_tokens.insert(st.live_tokens.end(), req.tokens.begin(), req.tokens.end());
        if (drafter != nullptr) {
            drafter->note_prompt_slot(slot, req.tokens, nullptr, req.start_pos, nullptr);
        }
        st.logits = static_cast<float>(st.live_tokens.back());
        return models::PrefillResult{&st.logits, static_cast<int>(req.tokens.size()), false};
    }

    void begin_slot_prefill(int slot, const models::PrefillRequest& req,
                            draft::Drafter* drafter = nullptr) override {
        SlotState& st = at(slot);
        if (req.start_pos != static_cast<int>(st.live_tokens.size())) {
            throw std::runtime_error(
                "ContractRuntime::begin_slot_prefill: start_pos does not match live state");
        }
        st.prefill_tokens.assign(req.tokens.begin(), req.tokens.end());
        st.prefill_start_pos = req.start_pos;
        st.prefill_cursor = 0;
        st.prefill_drafter = drafter != nullptr ? drafter : drafter_;
        st.prefill_active = !st.prefill_tokens.empty();
    }

    models::PrefillSliceStatus advance_slot_prefill(int slot, int max_slice_tokens,
                                                    CancelToken cancel = {}) override {
        SlotState& st = at(slot);
        const int total = static_cast<int>(st.prefill_tokens.size());
        if (!st.prefill_active || st.prefill_cursor >= total) {
            st.prefill_active = false;
            return models::PrefillSliceStatus{0, total, total, true, false};
        }
        if (cancel.is_requested()) {
            return models::PrefillSliceStatus{0, st.prefill_cursor, total, false, true};
        }
        const int rem = total - st.prefill_cursor;
        const int take = max_slice_tokens > 0 ? std::min(max_slice_tokens, rem) : rem;
        const int pos0 = st.prefill_start_pos + st.prefill_cursor;
        if (pos0 != static_cast<int>(st.live_tokens.size())) {
            throw std::runtime_error("ContractRuntime::advance_slot_prefill: live state desync");
        }
        const std::span<const int32_t> slice(
            st.prefill_tokens.data() + static_cast<std::size_t>(st.prefill_cursor),
            static_cast<std::size_t>(take));
        st.live_tokens.insert(st.live_tokens.end(), slice.begin(), slice.end());
        if (st.prefill_drafter != nullptr) {
            st.prefill_drafter->note_prompt_slot(slot, slice, nullptr, pos0, nullptr);
        }
        st.prefill_cursor += take;
        total_prefill_tokens_ += take;
        last_prefill_slot_ = slot;
        last_prefill_start_ = pos0;
        last_prefill_len_ = take;
        const bool done = st.prefill_cursor >= total;
        if (done) {
            st.logits = static_cast<float>(st.live_tokens.back());
            st.prefill_active = false;
        }
        return models::PrefillSliceStatus{take, st.prefill_cursor, total, done, false};
    }

    models::SpecStats run_plain_decode(const float*, int, int, const Sampling&,
                                       std::span<const int32_t>,
                                       const std::function<bool(std::span<const int32_t>)>&,
                                       CancelToken, std::span<const int32_t>) override {
        return {};
    }

    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>) override {
        return {};
    }

    std::size_t checkpoint_bytes() const noexcept override {
        return slots_.empty() ? 0 : slots_[0].ckpt_blob.size() * sizeof(int32_t);
    }
    std::size_t full_rows_bytes(int) const noexcept override { return 0; }

    void save_device_checkpoint() override { save_slot_checkpoint(0); }

    void save_slot_checkpoint(int slot) override {
        SlotState& st = at(slot);
        if (st.live_tokens.size() > st.ckpt_blob.size() - 1) {
            throw std::runtime_error("ContractRuntime::save_slot_checkpoint: exceeds test cap");
        }
        st.ckpt_tokens = st.live_tokens;
        std::fill(st.ckpt_blob.begin(), st.ckpt_blob.end(), 0);
        st.ckpt_blob[0] = static_cast<int32_t>(st.ckpt_tokens.size());
        for (std::size_t i = 0; i < st.ckpt_tokens.size(); ++i) {
            st.ckpt_blob[i + 1] = st.ckpt_tokens[i];
        }
        st.ckpt_logits = st.logits;
        st.has_ckpt = true;
    }

    void restore_device_checkpoint() override { restore_slot_checkpoint(0); }

    void restore_slot_checkpoint(int slot) override {
        SlotState& st = at(slot);
        if (!st.has_ckpt) throw std::runtime_error("ContractRuntime::restore: no checkpoint");
        st.live_tokens = st.ckpt_tokens;
        st.logits = st.ckpt_logits;
        st.prefill_active = false;
    }

    void clone_slot_checkpoint(int src_slot, int dst_slot, int prefix_tokens) override {
        const SlotState& src = at(src_slot);
        if (!src.has_ckpt) {
            throw std::runtime_error("ContractRuntime::clone_slot_checkpoint: no checkpoint");
        }
        if (prefix_tokens != static_cast<int>(src.ckpt_tokens.size())) {
            throw std::runtime_error(
                "ContractRuntime::clone_slot_checkpoint: prefix_tokens must match checkpoint");
        }
        if (src_slot == dst_slot) {
            throw std::runtime_error("ContractRuntime::clone_slot_checkpoint: identical slots");
        }
        ++clone_checkpoint_calls_;
        SlotState& dst = at(dst_slot);
        dst.ckpt_tokens = src.ckpt_tokens;
        dst.live_tokens = src.ckpt_tokens;
        dst.ckpt_blob = src.ckpt_blob;
        dst.ckpt_logits = src.ckpt_logits;
        dst.logits = src.ckpt_logits;
        dst.has_ckpt = true;
        dst.prefill_active = false;
    }

    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override {
        return slot_checkpoint_read_spans(0, tokens);
    }

    std::vector<ConstDeviceSpan> slot_checkpoint_read_spans(int slot,
                                                            int prefix_tokens) const override {
        const SlotState& st = at(slot);
        if (!st.has_ckpt || prefix_tokens != static_cast<int>(st.ckpt_tokens.size())) {
            throw std::runtime_error("ContractRuntime::slot_checkpoint_read_spans: length mismatch");
        }
        return {ConstDeviceSpan{st.ckpt_blob.data(), st.ckpt_blob.size() * sizeof(int32_t), 0, 1}};
    }

    std::vector<DeviceSpan> park_write_spans(int tokens) override {
        return slot_checkpoint_write_spans(0, tokens);
    }

    std::vector<DeviceSpan> slot_checkpoint_write_spans(int slot, int prefix_tokens) override {
        if (prefix_tokens <= 0 ||
            static_cast<std::size_t>(prefix_tokens) > at(slot).ckpt_blob.size() - 1) {
            throw std::runtime_error("ContractRuntime::slot_checkpoint_write_spans: invalid len");
        }
        SlotState& st = at(slot);
        return {DeviceSpan{st.ckpt_blob.data(), st.ckpt_blob.size() * sizeof(int32_t), 0, 1}};
    }

    void adopt_slot_checkpoint(int slot, int prefix_tokens) override {
        SlotState& st = at(slot);
        const int stored_len = st.ckpt_blob[0];
        if (stored_len != prefix_tokens) {
            throw std::runtime_error("ContractRuntime::adopt_slot_checkpoint: blob length mismatch");
        }
        st.ckpt_tokens.assign(st.ckpt_blob.begin() + 1,
                              st.ckpt_blob.begin() + 1 + static_cast<std::ptrdiff_t>(stored_len));
        st.live_tokens = st.ckpt_tokens;
        st.ckpt_logits = st.ckpt_tokens.empty() ? 0.0f : static_cast<float>(st.ckpt_tokens.back());
        st.logits = st.ckpt_logits;
        st.has_ckpt = true;
        st.prefill_active = false;
    }

    const float* checkpoint_logits_dev() const noexcept override {
        return &slots_[0].ckpt_logits;
    }

    const float* slot_checkpoint_logits_dev(int slot) const override {
        return &at(slot).ckpt_logits;
    }

    void abort_slot(int slot, draft::Drafter* drafter) override {
        ++abort_slot_calls_;
        reset_slot(slot);
        if (drafter != nullptr) drafter->reset_slot(slot, nullptr);
    }

    void copy_logits_to_host(const float*, std::span<float>) const override {}

    const std::vector<int32_t>& live_tokens(int slot = 0) const { return at(slot).live_tokens; }
    const std::vector<int32_t>& ckpt_tokens(int slot = 0) const { return at(slot).ckpt_tokens; }
    int last_prefill_slot() const noexcept { return last_prefill_slot_; }
    int last_prefill_start() const noexcept { return last_prefill_start_; }
    int last_prefill_len() const noexcept { return last_prefill_len_; }
    int total_prefill_tokens() const noexcept { return total_prefill_tokens_; }
    int clone_checkpoint_calls() const noexcept { return clone_checkpoint_calls_; }
    int abort_slot_calls() const noexcept { return abort_slot_calls_; }

  private:
    struct SlotState {
        std::vector<int32_t> live_tokens;
        std::vector<int32_t> ckpt_tokens;
        std::vector<int32_t> ckpt_blob;
        float logits = 0.0f;
        float ckpt_logits = 0.0f;
        bool has_ckpt = false;
        bool prefill_active = false;
        std::vector<int32_t> prefill_tokens;
        int prefill_start_pos = 0;
        int prefill_cursor = 0;
        draft::Drafter* prefill_drafter = nullptr;
    };

    SlotState& at(int slot) {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) {
            throw std::out_of_range("ContractRuntime: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    const SlotState& at(int slot) const {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) {
            throw std::out_of_range("ContractRuntime: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    std::array<int, 8> widths_{1, 2, 3, 4, 5, 6, 7, 8};
    draft::Drafter* drafter_ = nullptr;
    int max_ctx_ = 128;
    float dummy_logits_ = 0.0f;
    std::vector<SlotState> slots_;
    int last_prefill_slot_ = -1;
    int last_prefill_start_ = -1;
    int last_prefill_len_ = -1;
    int total_prefill_tokens_ = 0;
    int clone_checkpoint_calls_ = 0;
    int abort_slot_calls_ = 0;
};

class ContractStore final : public tier::Store {
  public:
    tier::Kind kind() const noexcept override { return tier::Kind::host_ram; }

    std::optional<tier::PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                                 int min_tokens) const override {
        if (prompt.empty()) {
            throw std::invalid_argument("ContractStore::find_prefix: empty prompt");
        }
        const std::size_t min_len = min_tokens > 0 ? static_cast<std::size_t>(min_tokens) : 0;
        const StoredItem* best = nullptr;
        for (const StoredItem& item : items_) {
            const auto& toks = item.meta->entry.tokens;
            if (toks.size() < min_len || toks.size() >= prompt.size()) continue;
            if (best != nullptr && toks.size() <= best->meta->entry.tokens.size()) continue;
            if (std::equal(toks.begin(), toks.end(), prompt.begin())) {
                best = &item;
            }
        }
        if (best == nullptr) return std::nullopt;
        return tier::PrefixMatch{best->meta->id,
                                 static_cast<int>(best->meta->entry.tokens.size()),
                                 tier::Location::host_ram};
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        for (const StoredItem& item : items_) {
            if (item.meta->id == id) return item.meta;
        }
        return nullptr;
    }

    std::optional<uint64_t> park(tier::Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream) override {
        if (entry.tokens.empty() || src.empty()) {
            throw std::invalid_argument("ContractStore::park: invalid empty entry or spans");
        }
        std::vector<std::byte> blob;
        for (const ConstDeviceSpan& sp : src) {
            if (sp.ptr == nullptr || sp.packed_bytes() == 0) {
                throw std::invalid_argument("ContractStore::park: null or empty span");
            }
            const auto* bytes = static_cast<const std::byte*>(sp.ptr);
            blob.insert(blob.end(), bytes, bytes + sp.packed_bytes());
        }
        return park_bytes(std::move(entry), blob);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream) override {
        if (dst.empty()) {
            throw std::invalid_argument("ContractStore::restore: empty dst spans");
        }
        std::size_t total = 0;
        for (const DeviceSpan& sp : dst) {
            if (sp.ptr == nullptr || sp.packed_bytes() == 0) {
                throw std::invalid_argument("ContractStore::restore: null or empty span");
            }
            total += sp.packed_bytes();
        }
        std::vector<std::byte> blob(total);
        if (!restore_bytes(id, blob)) return false;
        std::size_t off = 0;
        for (const DeviceSpan& sp : dst) {
            std::memcpy(sp.ptr, blob.data() + off, sp.packed_bytes());
            off += sp.packed_bytes();
        }
        return true;
    }

    std::optional<uint64_t> park_bytes(tier::Entry entry,
                                       std::span<const std::byte> blob) override {
        if (entry.tokens.empty() || blob.empty()) {
            throw std::invalid_argument("ContractStore::park_bytes: empty tokens or blob");
        }
        const uint64_t id = next_id_++;
        auto m = std::make_shared<tier::Meta>();
        m->id = id;
        m->entry = std::move(entry);
        m->payload_bytes = blob.size();
        m->resident = tier::Location::host_ram;

        items_.erase(
            std::remove_if(items_.begin(), items_.end(),
                           [&](const StoredItem& existing) {
                               const auto& et = existing.meta->entry.tokens;
                               const auto& nt = m->entry.tokens;
                               return et.size() <= nt.size() &&
                                      std::equal(et.begin(), et.end(), nt.begin());
                           }),
            items_.end());

        items_.push_back(StoredItem{m, std::vector<std::byte>(blob.begin(), blob.end())});
        ++usage_.park_ops;
        usage_.bytes_written += blob.size();
        usage_.slots_used = static_cast<int>(items_.size());
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        for (const StoredItem& item : items_) {
            if (item.meta->id == id) {
                if (out_blob.size() != item.blob.size()) {
                    throw std::runtime_error("ContractStore::restore_bytes: payload size mismatch");
                }
                std::memcpy(out_blob.data(), item.blob.data(), out_blob.size());
                ++usage_.restore_ops;
                usage_.bytes_read += out_blob.size();
                return true;
            }
        }
        return false;
    }

    void note_skipped_park() noexcept override { ++usage_.skipped_parks; }

    void remove(uint64_t id) override {
        items_.erase(std::remove_if(items_.begin(), items_.end(),
                                    [id](const StoredItem& i) { return i.meta->id == id; }),
                     items_.end());
        usage_.slots_used = static_cast<int>(items_.size());
    }

    void clear() override {
        items_.clear();
        usage_.slots_used = 0;
    }

    tier::Stats stats() const override { return tier::Stats{usage_, std::nullopt}; }

    uint64_t park_ops() const noexcept { return usage_.park_ops; }
    uint64_t restore_ops() const noexcept { return usage_.restore_ops; }
    uint64_t skipped_parks() const noexcept { return usage_.skipped_parks; }

  private:
    struct StoredItem {
        std::shared_ptr<tier::Meta> meta;
        std::vector<std::byte> blob;
    };

    uint64_t next_id_ = 1;
    std::vector<StoredItem> items_;
    tier::Usage usage_{};
};

void run_slot_turn(ContractRuntime& rt, ContractDrafter* drafter, SlotPool& pool,
                   std::span<const int32_t> prompt_ids, std::span<const int32_t> decode_toks,
                   ReuseMode expect_reuse, int expect_reused) {
    const SlotPool::AcquiredSlot acq = pool.acquire(prompt_ids);
    SEPPIA_TEST_CHECK(acq.reuse == expect_reuse);
    SEPPIA_TEST_EQ(acq.reused_tokens, expect_reused);

    if (static_cast<std::size_t>(acq.reused_tokens) < prompt_ids.size()) {
        const models::PrefillRequest req{
            .tokens = prompt_ids.subspan(static_cast<std::size_t>(acq.reused_tokens)),
            .images = {},
            .start_pos = acq.reused_tokens,
            .record_taps = drafter != nullptr,
            .cancel = {},
        };
        const models::PrefillResult pre = rt.prefill_slot(acq.slot, req, drafter);
        SEPPIA_TEST_CHECK(!pre.cancelled);
        pool.note_prefill_complete(acq.slot, prompt_ids);
    }

    int pos = static_cast<int>(prompt_ids.size());
    for (int32_t tok : decode_toks) {
        rt.decode_logits_slot(acq.slot, tok, pos++);
    }
    if (drafter != nullptr && !decode_toks.empty()) {
        drafter->advance_live_slot(acq.slot, decode_toks);
    }
    pool.note_decoded(acq.slot, decode_toks, true);
    pool.release_slot(acq.slot, false);
}

void test_cancel_after_decode_logits_accounting() {
    ContractRuntime rt(64, 1);
    SlotPool pool(rt, nullptr, nullptr, 256);

    const std::vector<int32_t> p1_ids{10, 20, 30, 40};
    const Prompt p1{p1_ids, {}};
    const SlotPool::PrefillOutcome o1 = pool.prepare_and_prefill(p1, {});
    SEPPIA_TEST_CHECK(o1.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(pool.used_ctx_tokens(), 4);

    rt.decode_logits(50, 4);
    const draft::Drafter* no_drafter = nullptr;
    models::SpecStats dec{};
    dec.generated_tokens = 1;
    dec.materialized_tokens = 1;
    dec.drafter_synced = false;
    dec.finish = FinishReason::cancelled;
    const std::vector<int32_t> generated{50};
    pool.note_decoded(
        o1.slot,
        std::span<const int32_t>(generated.data(),
                                 static_cast<std::size_t>(dec.materialized_tokens)),
        (no_drafter == nullptr) || dec.drafter_synced);
    pool.release_slot(o1.slot, true);
    SEPPIA_TEST_EQ(pool.used_ctx_tokens(), 5);
    SEPPIA_TEST_EQ(rt.live_tokens().size(), std::size_t{5});

    const std::vector<int32_t> p2_ids{10, 20, 30, 40, 50, 60, 70};
    const Prompt p2{p2_ids, {}};
    const SlotPool::PrefillOutcome o2 = pool.prepare_and_prefill(p2, {});
    SEPPIA_TEST_CHECK(o2.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o2.reused_tokens, 5);
    SEPPIA_TEST_EQ(rt.last_prefill_start(), 5);
    SEPPIA_TEST_EQ(rt.last_prefill_len(), 2);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p2_ids);

    rt.decode_logits(80, 7);
    const std::vector<int32_t> gen2{80};
    pool.note_decoded(o2.slot, gen2, true);
    pool.release_slot(o2.slot, false);

    const std::vector<int32_t> p3_ids{10, 20, 30, 40, 50, 60, 70, 99};
    const Prompt p3{p3_ids, {}};
    const SlotPool::PrefillOutcome o3 = pool.prepare_and_prefill(p3, {});
    SEPPIA_TEST_CHECK(o3.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o3.reused_tokens, 7);
    SEPPIA_TEST_EQ(rt.last_prefill_start(), 7);
    SEPPIA_TEST_EQ(rt.last_prefill_len(), 1);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p3_ids);
    pool.release_slot(o3.slot, false);
}

void test_forced_fallback_drafter_sync_truth() {
    ContractRuntime rt(64, 1);
    ContractDrafter drafter(1);
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, nullptr, 256);

    const std::vector<int32_t> p1_ids{1, 2, 3, 4};
    const Prompt p1{p1_ids, {}};
    const SlotPool::PrefillOutcome o1 = pool.prepare_and_prefill(p1, {});
    SEPPIA_TEST_CHECK(o1.reuse == ReuseMode::none);
    SEPPIA_TEST_CHECK(rt.live_tokens() == drafter.live_tokens());

    rt.decode_logits(10, 4);
    rt.decode_logits(11, 5);
    const std::vector<int32_t> forced_mat{10, 11};
    pool.note_decoded(o1.slot, forced_mat, false);
    pool.release_slot(o1.slot, false);
    SEPPIA_TEST_EQ(pool.used_ctx_tokens(), 6);
    SEPPIA_TEST_EQ(drafter.live_tokens().size(), std::size_t{4});

    const std::vector<int32_t> p2_ids{1, 2, 3, 4, 10, 11, 12};
    const Prompt p2{p2_ids, {}};
    const SlotPool::PrefillOutcome o2 = pool.prepare_and_prefill(p2, {});
    SEPPIA_TEST_CHECK(o2.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o2.reused_tokens, 4);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p2_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p2_ids);

    rt.decode_logits(13, 7);
    rt.decode_logits(14, 8);
    const std::vector<int32_t> spec_mat{13, 14};
    drafter.advance_live_slot(0, spec_mat);
    pool.note_decoded(o2.slot, spec_mat, true);
    pool.release_slot(o2.slot, false);

    const std::vector<int32_t> p3_ids{1, 2, 3, 4, 10, 11, 12, 13, 14, 15};
    const Prompt p3{p3_ids, {}};
    const SlotPool::PrefillOutcome o3 = pool.prepare_and_prefill(p3, {});
    SEPPIA_TEST_CHECK(o3.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o3.reused_tokens, 9);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p3_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p3_ids);

    pool.note_decoded(o3.slot, {}, true);
    pool.release_slot(o3.slot, false);

    const std::vector<int32_t> p4_ids{1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16};
    const Prompt p4{p4_ids, {}};
    const SlotPool::PrefillOutcome o4 = pool.prepare_and_prefill(p4, {});
    SEPPIA_TEST_CHECK(o4.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o4.reused_tokens, 10);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p4_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p4_ids);
    pool.release_slot(o4.slot, false);
}

void test_parked_restore_and_dirty_checkpoint_skip() {
    ContractRuntime rt(128, 1);
    ContractDrafter drafter(1);
    ContractStore store;
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, &store, 4);

    const std::vector<int32_t> conv_a{11, 12, 13, 14, 15, 16};
    const std::vector<int32_t> gen_a{17, 18};
    run_slot_turn(rt, &drafter, pool, conv_a, gen_a, ReuseMode::none, 0);
    SEPPIA_TEST_CHECK(pool.is_checkpoint_dirty(0));
    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{0});

    const std::vector<int32_t> conv_b{21, 22, 23, 24, 25};
    const std::vector<int32_t> gen_b{26};
    run_slot_turn(rt, &drafter, pool, conv_b, gen_b, ReuseMode::none, 0);
    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{1});
    SEPPIA_TEST_EQ(store.restore_ops(), uint64_t{0});

    const std::vector<int32_t> conv_a2{11, 12, 13, 14, 15, 16, 17, 18, 19};
    const SlotPool::AcquiredSlot acq_a2 = pool.acquire(conv_a2);
    SEPPIA_TEST_CHECK(acq_a2.reuse == ReuseMode::parked);
    SEPPIA_TEST_EQ(acq_a2.reused_tokens, 6);
    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{2});
    SEPPIA_TEST_EQ(store.restore_ops(), uint64_t{1});
    SEPPIA_TEST_CHECK(!pool.is_checkpoint_dirty(0));
    SEPPIA_TEST_CHECK(rt.live_tokens(0) == conv_a);
    SEPPIA_TEST_CHECK(drafter.live_tokens(0) == conv_a);
    SEPPIA_TEST_EQ(drafter.live_payload(0), ContractDrafter::checksum(conv_a));

    pool.release_slot(acq_a2.slot, true);
    SEPPIA_TEST_CHECK(pool.has_checkpoint(0));
    SEPPIA_TEST_CHECK(!pool.is_checkpoint_dirty(0));

    const std::vector<int32_t> conv_c{31, 32, 33, 34};
    const SlotPool::AcquiredSlot acq_c = pool.acquire(conv_c);
    SEPPIA_TEST_CHECK(acq_c.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{2});
    SEPPIA_TEST_EQ(store.skipped_parks(), uint64_t{1});
    pool.release_slot(acq_c.slot, true);
}

void test_multi_slot_residency_zero_ping_pong() {
    ContractRuntime rt(128, 4);
    ContractDrafter drafter(4);
    ContractStore store;
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, &store, 4);

    std::vector<int32_t> conv_a{101, 102, 103, 104};
    std::vector<int32_t> conv_b{201, 202, 203, 204};

    for (int turn = 0; turn < 4; ++turn) {
        const int prev_a = turn == 0 ? 0 : static_cast<int>(conv_a.size());
        if (turn > 0) {
            conv_a.push_back(120 + turn * 2);
            conv_a.push_back(121 + turn * 2);
        }
        const std::array<int32_t, 2> dec_a{150 + turn * 2, 151 + turn * 2};
        run_slot_turn(rt, &drafter, pool, conv_a, dec_a,
                      turn == 0 ? ReuseMode::none : ReuseMode::extend, prev_a);
        conv_a.insert(conv_a.end(), dec_a.begin(), dec_a.end());

        const int prev_b = turn == 0 ? 0 : static_cast<int>(conv_b.size());
        if (turn > 0) {
            conv_b.push_back(220 + turn * 2);
            conv_b.push_back(221 + turn * 2);
        }
        const std::array<int32_t, 2> dec_b{250 + turn * 2, 251 + turn * 2};
        run_slot_turn(rt, &drafter, pool, conv_b, dec_b,
                      turn == 0 ? ReuseMode::none : ReuseMode::extend, prev_b);
        conv_b.insert(conv_b.end(), dec_b.begin(), dec_b.end());
    }

    std::vector<int32_t> conv_c{301, 302, 303, 304};
    std::vector<int32_t> conv_d{401, 402, 403, 404};
    const std::array<int32_t, 1> dec_c{310};
    const std::array<int32_t, 1> dec_d{410};
    run_slot_turn(rt, &drafter, pool, conv_c, dec_c, ReuseMode::none, 0);
    run_slot_turn(rt, &drafter, pool, conv_d, dec_d, ReuseMode::none, 0);

    std::vector<int32_t> conv_a_next = conv_a;
    conv_a_next.push_back(199);
    run_slot_turn(rt, &drafter, pool, conv_a_next, std::array<int32_t, 1>{198}, ReuseMode::extend,
                  static_cast<int>(conv_a.size()));

    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{0});
    SEPPIA_TEST_EQ(store.restore_ops(), uint64_t{0});
}

void test_busy_slot_exact_checkpoint_fork_clone() {
    ContractRuntime rt(128, 3);
    ContractDrafter drafter(3);
    ContractStore store;
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, &store, 4);

    const std::vector<int32_t> shared_sys{10, 20, 30, 40, 50};
    const SlotPool::AcquiredSlot s0 = pool.acquire(shared_sys);
    SEPPIA_TEST_EQ(s0.slot, 0);
    SEPPIA_TEST_CHECK(s0.reuse == ReuseMode::none);

    const models::PrefillRequest req0{
        .tokens = shared_sys,
        .images = {},
        .start_pos = 0,
        .record_taps = true,
        .cancel = {},
    };
    (void)rt.prefill_slot(0, req0, &drafter);
    pool.note_prefill_complete(0, shared_sys);
    rt.decode_logits_slot(0, 60, 5);
    rt.decode_logits_slot(0, 70, 6);
    const std::array<int32_t, 2> s0_live{60, 70};
    drafter.advance_live_slot(0, s0_live);
    SEPPIA_TEST_CHECK(pool.is_slot_busy(0));

    const std::vector<int32_t> partial_prefix{10, 20, 30, 999};
    const SlotPool::AcquiredSlot partial = pool.acquire(partial_prefix);
    SEPPIA_TEST_CHECK(partial.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(partial.reused_tokens, 0);
    SEPPIA_TEST_EQ(rt.clone_checkpoint_calls(), 0);
    pool.release_slot(partial.slot, true);

    const std::vector<int32_t> branch_req{10, 20, 30, 40, 50, 88, 89};
    const SlotPool::AcquiredSlot forked = pool.acquire(branch_req);
    SEPPIA_TEST_CHECK(forked.slot != 0);
    SEPPIA_TEST_CHECK(forked.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(forked.reused_tokens, 5);
    SEPPIA_TEST_EQ(rt.clone_checkpoint_calls(), 1);
    SEPPIA_TEST_CHECK(!pool.is_checkpoint_dirty(forked.slot));
    SEPPIA_TEST_CHECK(rt.live_tokens(forked.slot) == shared_sys);
    SEPPIA_TEST_CHECK(drafter.live_tokens(forked.slot) == shared_sys);
    SEPPIA_TEST_EQ(drafter.live_payload(forked.slot), ContractDrafter::checksum(shared_sys));

    const std::vector<int32_t> expected_s0{10, 20, 30, 40, 50, 60, 70};
    SEPPIA_TEST_CHECK(rt.live_tokens(0) == expected_s0);
    SEPPIA_TEST_CHECK(drafter.live_tokens(0) == expected_s0);

    const models::PrefillRequest req_fork{
        .tokens = std::span<const int32_t>(branch_req).subspan(5),
        .images = {},
        .start_pos = 5,
        .record_taps = true,
        .cancel = {},
    };
    (void)rt.prefill_slot(forked.slot, req_fork, &drafter);
    pool.note_prefill_complete(forked.slot, branch_req);
    SEPPIA_TEST_CHECK(pool.is_checkpoint_dirty(forked.slot));
    SEPPIA_TEST_CHECK(rt.live_tokens(forked.slot) == branch_req);
    SEPPIA_TEST_CHECK(drafter.live_tokens(forked.slot) == branch_req);

    const std::vector<int32_t> branch2{10, 20, 30, 40, 50, 77};
    const SlotPool::AcquiredSlot forked2 = pool.acquire(branch2);
    SEPPIA_TEST_CHECK(forked2.slot != 0 && forked2.slot != forked.slot);
    SEPPIA_TEST_CHECK(forked2.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(forked2.reused_tokens, 5);
    SEPPIA_TEST_CHECK(!pool.is_checkpoint_dirty(forked2.slot));
    pool.release_slot(forked2.slot, true);
    SEPPIA_TEST_CHECK(pool.has_checkpoint(forked2.slot));
    SEPPIA_TEST_CHECK(!pool.is_checkpoint_dirty(forked2.slot));

    const std::vector<int32_t> cold_req{500, 501, 502, 503};
    const SlotPool::AcquiredSlot cold = pool.acquire(cold_req);
    SEPPIA_TEST_EQ(cold.slot, forked2.slot);
    SEPPIA_TEST_CHECK(cold.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(store.park_ops(), uint64_t{0});
    SEPPIA_TEST_EQ(store.skipped_parks(), uint64_t{1});

    pool.release_slot(cold.slot, true);
    pool.release_slot(forked.slot, false);
    pool.note_decoded(0, s0_live, true);
    pool.release_slot(0, false);
}

void test_slot_isolated_cancellation_and_forget() {
    ContractRuntime rt(128, 3);
    ContractDrafter drafter(3);
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, nullptr, 4);

    const std::vector<int32_t> p0{1, 2, 3, 4};
    const SlotPool::AcquiredSlot s0 = pool.acquire(p0);
    SEPPIA_TEST_EQ(s0.slot, 0);
    (void)rt.prefill_slot(0, {p0, {}, 0, true, {}}, &drafter);
    pool.note_prefill_complete(0, p0);
    rt.decode_logits_slot(0, 5, 4);
    const std::array<int32_t, 1> d0{5};
    drafter.advance_live_slot(0, d0);

    const std::vector<int32_t> p1_turn1{100, 101, 102, 103};
    run_slot_turn(rt, &drafter, pool, p1_turn1, {}, ReuseMode::none, 0);

    std::atomic<bool> cancel_flag{true};
    const std::vector<int32_t> p1_turn2{100, 101, 102, 103, 104, 105};
    const SlotPool::AcquiredSlot s1 = pool.acquire(p1_turn2);
    SEPPIA_TEST_EQ(s1.slot, 1);
    SEPPIA_TEST_CHECK(s1.reuse == ReuseMode::extend);
    const models::PrefillResult cancelled_pre = rt.prefill_slot(
        1, {std::span<const int32_t>(p1_turn2).subspan(4), {}, 4, true, CancelToken{&cancel_flag}},
        &drafter);
    SEPPIA_TEST_CHECK(cancelled_pre.cancelled);
    SEPPIA_TEST_EQ(rt.live_tokens(1).size(), std::size_t{5});

    pool.release_slot(1, true);
    SEPPIA_TEST_CHECK(pool.is_slot_busy(0));
    SEPPIA_TEST_CHECK(!pool.is_slot_busy(1));
    SEPPIA_TEST_CHECK(rt.live_tokens(1) == p1_turn1);
    SEPPIA_TEST_CHECK(drafter.live_tokens(1) == p1_turn1);

    const std::vector<int32_t> p2_cold{300, 301, 302};
    const SlotPool::AcquiredSlot s2 = pool.acquire(p2_cold);
    SEPPIA_TEST_EQ(s2.slot, 2);
    (void)rt.prefill_slot(2, {p2_cold, {}, 0, true, CancelToken{&cancel_flag}}, &drafter);
    pool.release_slot(2, true);
    SEPPIA_TEST_CHECK(!pool.has_checkpoint(2));
    SEPPIA_TEST_EQ(rt.live_tokens(2).size(), std::size_t{0});

    const SlotPool::AcquiredSlot s2_err = pool.acquire(p2_cold);
    SEPPIA_TEST_EQ(s2_err.slot, 2);
    pool.forget_slot(2);
    SEPPIA_TEST_EQ(rt.abort_slot_calls(), 1);
    SEPPIA_TEST_CHECK(pool.is_slot_busy(0));
    const std::vector<int32_t> expected_s0{1, 2, 3, 4, 5};
    SEPPIA_TEST_CHECK(rt.live_tokens(0) == expected_s0);

    pool.note_decoded(0, d0, true);
    pool.release_slot(0, true);
    SEPPIA_TEST_CHECK(!pool.is_slot_busy(0));

    const std::vector<int32_t> p0_next{1, 2, 3, 4, 5, 6};
    const SlotPool::AcquiredSlot s0_reuse = pool.acquire(p0_next);
    SEPPIA_TEST_EQ(s0_reuse.slot, 0);
    SEPPIA_TEST_CHECK(s0_reuse.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(s0_reuse.reused_tokens, 5);
    pool.release_slot(0, true);
}

void test_multi_slot_vram_fit_and_fixed_oom_guard() {
    const ModelConfig qwen4 = ModelConfig::qwen4_35b_a3b();
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_mib = std::size_t{1} << 20;

    gpu::Profile auto_prof{};
    auto_prof.precision.kv = kv::Format::seal42;
    auto_prof.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 512000};

    const int fit_b1 = fit_multi_slot_ctx_or_throw(auto_prof, 6 * k_gib, 320 * k_mib, "test",
                                                   qwen4, 1, 0);
    const int ref_b1 =
        gpu::fit_ctx(6 * k_gib, 320 * k_mib, kv::Format::seal42, 512000, qwen4);
    SEPPIA_TEST_EQ(fit_b1, ref_b1);

    const std::size_t overhead_4 = 2 * k_gib;
    const int fit_b4 = fit_multi_slot_ctx_or_throw(auto_prof, 6 * k_gib, 320 * k_mib, "test",
                                                   qwen4, 4, overhead_4);
    const std::size_t expected_per_slot = ((6 * k_gib - 320 * k_mib) - overhead_4) / 4;
    const int ref_b4 =
        gpu::fit_ctx(expected_per_slot, 0, kv::Format::seal42, 512000, qwen4);
    SEPPIA_TEST_EQ(fit_b4, ref_b4);
    SEPPIA_TEST_CHECK(fit_b4 < fit_b1);

    gpu::Profile fixed_oom{};
    fixed_oom.precision.kv = kv::Format::int8;
    fixed_oom.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
    bool threw_oom = false;
    try {
        (void)fit_multi_slot_ctx_or_throw(fixed_oom, 64 * k_gib, 320 * k_mib, "open_engine", qwen4,
                                          8, 2 * k_gib);
    } catch (const std::runtime_error&) {
        threw_oom = true;
    }
    SEPPIA_TEST_CHECK(threw_oom);

    Options opts{};
    opts.max_batch = 6;
    opts.prefill_slice_tokens = 2048;
    gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 9;
    facts.vram_bytes = 24 * k_gib;
    facts.sms = 128;
    facts.has_fp8 = true;
    const ResolvedOptions resolved = resolve_options(opts, facts);
    const models::RuntimeConfig rcfg = make_runtime_config(resolved, facts, true, true);
    SEPPIA_TEST_EQ(rcfg.max_batch, 6);
    SEPPIA_TEST_EQ(rcfg.prefill_slice_tokens, 2048);
}

std::vector<int32_t> make_seq_tokens(int32_t base, int count) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = base + i;
    }
    return out;
}

std::vector<int32_t> concat_tokens(std::initializer_list<std::span<const int32_t>> parts) {
    std::vector<int32_t> out;
    std::size_t total = 0;
    for (const auto p : parts) total += p.size();
    out.reserve(total);
    for (const auto p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

struct CoopSlotJob {
    int slot = -1;
    std::vector<int32_t> prompt;
    int remaining = 0;
    int age_slices = 0;
    int reused_tokens = 0;
    ReuseMode reuse = ReuseMode::none;
    int64_t start_order = 0;
    bool done = false;
    bool cancelled = false;
    std::atomic<bool> cancel_flag{false};
};

void step_cooperative_prefill_once(ContractRuntime& rt, ContractDrafter* drafter, SlotPool& pool,
                                   std::vector<std::unique_ptr<CoopSlotJob>>& jobs,
                                   int slice_tokens, int starvation_slices = 4) {
    std::vector<PrefillSlotView> views;
    std::array<CoopSlotJob*, k_max_batch_limit> by_slot{};
    for (auto& j : jobs) {
        if (j->done || j->cancelled) continue;
        by_slot[static_cast<std::size_t>(j->slot)] = j.get();
        const int prompt_len = static_cast<int>(j->prompt.size());
        views.push_back(PrefillSlotView{
            .slot = j->slot,
            .prompt_ids = j->prompt,
            .cur_pos = prompt_len - j->remaining,
            .remaining_prefill_tokens = j->remaining,
            .age_slices = j->age_slices,
            .start_order = j->start_order,
            .fork_eligible = rt.num_slots() > 1,
        });
    }
    const PrefillSlicePlan plan = plan_cooperative_prefill(views, starvation_slices);
    if (plan.slot < 0) return;

    for (auto& j : jobs) {
        if (j->done || j->cancelled) continue;
        if (j->slot == plan.slot) {
            j->age_slices = 0;
        } else if (!plan.age_shielded[static_cast<std::size_t>(j->slot)]) {
            ++j->age_slices;
        }
    }

    CoopSlotJob& leader = *by_slot[static_cast<std::size_t>(plan.slot)];
    const int prompt_len = static_cast<int>(leader.prompt.size());
    const int leader_cur = prompt_len - leader.remaining;
    int step_cap = slice_tokens;
    if (plan.target_fork_pos > leader_cur && plan.target_fork_pos < prompt_len) {
        const int to_fork = plan.target_fork_pos - leader_cur;
        step_cap = step_cap > 0 ? std::min(step_cap, to_fork) : to_fork;
    }

    const models::PrefillSliceStatus st =
        rt.advance_slot_prefill(leader.slot, step_cap, CancelToken{&leader.cancel_flag});
    if (st.cancelled || leader.cancel_flag.load(std::memory_order_relaxed)) {
        leader.cancelled = true;
        pool.release_slot(leader.slot, true);
        return;
    }

    leader.remaining = std::max(0, st.total_tokens - st.cursor);
    if (st.done) {
        leader.remaining = 0;
        pool.note_prefill_complete(leader.slot, leader.prompt);
        leader.done = true;
        return;
    }

    const int leader_new = prompt_len - leader.remaining;
    if (plan.target_fork_pos > leader_cur && leader_new == plan.target_fork_pos) {
        const std::span<const int32_t> prefix(leader.prompt.data(),
                                              static_cast<std::size_t>(plan.target_fork_pos));
        std::vector<CoopSlotJob*> peers;
        for (auto& j : jobs) {
            if (j->done || j->cancelled || j->slot == leader.slot ||
                j->cancel_flag.load(std::memory_order_relaxed)) {
                continue;
            }
            const int j_len = static_cast<int>(j->prompt.size());
            const int j_cur = j_len - j->remaining;
            if (j_cur >= plan.target_fork_pos || j_len <= plan.target_fork_pos) continue;
            if (!std::equal(prefix.begin(), prefix.end(), j->prompt.begin())) continue;
            peers.push_back(j.get());
        }
        if (peers.empty()) return;

        pool.save_shared_prefix_checkpoint(leader.slot, prefix);
        for (CoopSlotJob* peer : peers) {
            pool.clone_shared_prefix_to_slot(leader.slot, peer->slot, plan.target_fork_pos);
            const models::PrefillRequest suffix_req{
                .tokens = std::span<const int32_t>(peer->prompt)
                              .subspan(static_cast<std::size_t>(plan.target_fork_pos)),
                .images = {},
                .start_pos = plan.target_fork_pos,
                .record_taps = drafter != nullptr,
                .cancel = CancelToken{&peer->cancel_flag},
            };
            rt.begin_slot_prefill(peer->slot, suffix_req, drafter);
            peer->remaining = static_cast<int>(peer->prompt.size()) - plan.target_fork_pos;
            peer->reused_tokens = plan.target_fork_pos;
            peer->reuse = ReuseMode::checkpoint;
            peer->age_slices = 0;
        }
    }
}

void test_shared_prefix_fork_checkpoint_preservation_and_no_logits_guard() {
    static_assert(align_fork_prefix(0) == 0);
    static_assert(align_fork_prefix(511) == 0);
    static_assert(align_fork_prefix(512) == 512);
    static_assert(align_fork_prefix(527) == 512);
    static_assert(align_fork_prefix(1039) == 1024);

    ContractRuntime rt(4096, 2);
    ContractDrafter drafter(2);
    ContractStore store;
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, &store, 512);

    const std::vector<int32_t> prefix = make_seq_tokens(1000, 1024);
    const std::vector<int32_t> suf0 = make_seq_tokens(50000, 64);
    const std::vector<int32_t> suf1 = make_seq_tokens(60000, 80);
    const std::vector<int32_t> p0 = concat_tokens({prefix, suf0});
    const std::vector<int32_t> p1 = concat_tokens({prefix, suf1});

    const SlotPool::AcquiredSlot a0 = pool.acquire(p0);
    const SlotPool::AcquiredSlot a1 = pool.acquire(p1);
    SEPPIA_TEST_EQ(a0.slot, 0);
    SEPPIA_TEST_EQ(a1.slot, 1);

    (void)rt.prefill_slot(0, {prefix, {}, 0, true, {}}, &drafter);
    pool.save_shared_prefix_checkpoint(0, prefix);
    pool.clone_shared_prefix_to_slot(0, 1, 1024);
    SEPPIA_TEST_CHECK(rt.live_tokens(1) == prefix);
    SEPPIA_TEST_CHECK(drafter.live_tokens(1) == prefix);

    (void)rt.prefill_slot(0, {suf0, {}, 1024, true, {}}, &drafter);
    pool.note_prefill_complete(0, p0);
    (void)rt.prefill_slot(1, {suf1, {}, 1024, true, {}}, &drafter);
    pool.note_prefill_complete(1, p1);

    SEPPIA_TEST_CHECK(std::equal(pool.slot_checkpoint_tokens(0).begin(),
                                 pool.slot_checkpoint_tokens(0).end(), prefix.begin(),
                                 prefix.end()));
    SEPPIA_TEST_EQ(pool.slot_tokens(0).size(), p0.size());
    SEPPIA_TEST_EQ(pool.slot_checkpoint_tokens(1).size(), p1.size());

    const std::array<int32_t, 2> dec0{9001, 9002};
    rt.decode_logits_slot(0, dec0[0], static_cast<int>(p0.size()));
    rt.decode_logits_slot(0, dec0[1], static_cast<int>(p0.size()) + 1);
    drafter.advance_live_slot(0, dec0);
    pool.note_decoded(0, dec0, true);
    pool.release_slot(0, false);
    pool.release_slot(1, false);

    const SlotPool::AcquiredSlot exact = pool.acquire(prefix);
    SEPPIA_TEST_CHECK(exact.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(exact.reused_tokens, 0);
    SEPPIA_TEST_CHECK(exact.last_logits_dev == nullptr);
    SEPPIA_TEST_EQ(exact.slot, 1);
    pool.release_slot(exact.slot, true);

    const std::vector<int32_t> turn2_extra{9010, 9011};
    const std::vector<int32_t> p0_turn2 = concat_tokens({p0, dec0, turn2_extra});
    const SlotPool::AcquiredSlot ext0 = pool.acquire(p0_turn2);
    SEPPIA_TEST_EQ(ext0.slot, 0);
    SEPPIA_TEST_CHECK(ext0.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(ext0.reused_tokens, static_cast<int>(p0.size()) + 2);
    (void)rt.prefill_slot(0, {turn2_extra, {}, ext0.reused_tokens, true, {}}, &drafter);
    pool.note_prefill_complete(0, p0_turn2);
    SEPPIA_TEST_EQ(pool.slot_checkpoint_tokens(0).size(), prefix.size());
    pool.release_slot(0, false);

    const std::vector<int32_t> w2_s0 = make_seq_tokens(70000, 48);
    const std::vector<int32_t> w2_s1 = make_seq_tokens(75000, 56);
    const std::vector<int32_t> w2_p0 = concat_tokens({prefix, w2_s0});
    const std::vector<int32_t> w2_p1 = concat_tokens({prefix, w2_s1});

    const SlotPool::AcquiredSlot w2_a0 = pool.acquire(w2_p0);
    SEPPIA_TEST_CHECK(w2_a0.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(w2_a0.reused_tokens, 1024);
    SEPPIA_TEST_CHECK(w2_a0.last_logits_dev == nullptr);

    const SlotPool::AcquiredSlot w2_a1 = pool.acquire(w2_p1);
    SEPPIA_TEST_CHECK(w2_a1.slot != w2_a0.slot);
    SEPPIA_TEST_CHECK(w2_a1.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(w2_a1.reused_tokens, 1024);
    SEPPIA_TEST_CHECK(w2_a1.last_logits_dev == nullptr);

    (void)rt.prefill_slot(w2_a0.slot, {w2_s0, {}, 1024, true, {}}, &drafter);
    pool.note_prefill_complete(w2_a0.slot, w2_p0);
    (void)rt.prefill_slot(w2_a1.slot, {w2_s1, {}, 1024, true, {}}, &drafter);
    pool.note_prefill_complete(w2_a1.slot, w2_p1);
    pool.release_slot(w2_a0.slot, false);
    pool.release_slot(w2_a1.slot, false);

    const std::vector<int32_t> cold1 = make_seq_tokens(80000, 32);
    const std::vector<int32_t> cold2 = make_seq_tokens(85000, 32);
    const SlotPool::AcquiredSlot c1 = pool.acquire(cold1);
    SEPPIA_TEST_EQ(c1.slot, 1);
    SEPPIA_TEST_CHECK(c1.reuse == ReuseMode::none);
    const SlotPool::AcquiredSlot c2 = pool.acquire(cold2);
    SEPPIA_TEST_EQ(c2.slot, 0);
    SEPPIA_TEST_CHECK(c2.reuse == ReuseMode::none);
    SEPPIA_TEST_CHECK(store.park_ops() >= uint64_t{1});
    pool.release_slot(c1.slot, true);
    pool.release_slot(c2.slot, true);

    const std::vector<int32_t> w3_p = concat_tokens({prefix, make_seq_tokens(90000, 24)});
    const SlotPool::AcquiredSlot parked_acq = pool.acquire(w3_p);
    SEPPIA_TEST_CHECK(parked_acq.reuse == ReuseMode::parked);
    SEPPIA_TEST_EQ(parked_acq.reused_tokens, 1024);
    SEPPIA_TEST_CHECK(parked_acq.last_logits_dev == nullptr);
    pool.release_slot(parked_acq.slot, true);

    const SlotPool::AcquiredSlot exact_after_park = pool.acquire(prefix);
    SEPPIA_TEST_CHECK(exact_after_park.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(exact_after_park.reused_tokens, 0);
    SEPPIA_TEST_CHECK(exact_after_park.last_logits_dev == nullptr);
    pool.release_slot(exact_after_park.slot, true);
}

void test_cooperative_hierarchical_prefix_tree_forking() {
    ContractRuntime rt(4096, 4);
    ContractDrafter drafter(4);
    rt.bind_drafter(&drafter);
    SlotPool pool(rt, &drafter, nullptr, 4096);

    const std::vector<int32_t> part_a = make_seq_tokens(1000, 1024);
    const std::vector<int32_t> part_b = make_seq_tokens(10000, 1024);
    const std::vector<int32_t> part_c = make_seq_tokens(20000, 1024);
    const std::vector<int32_t> s1 = make_seq_tokens(30000, 128);
    const std::vector<int32_t> s2 = make_seq_tokens(40000, 192);
    const std::vector<int32_t> s3 = make_seq_tokens(50000, 144);
    const std::vector<int32_t> s4 = make_seq_tokens(60000, 208);

    const std::array<std::vector<int32_t>, 4> prompts = {
        concat_tokens({part_a, part_b, s1}),
        concat_tokens({part_a, part_b, s2}),
        concat_tokens({part_a, part_c, s3}),
        concat_tokens({part_a, part_c, s4}),
    };

    std::vector<std::unique_ptr<CoopSlotJob>> jobs;
    for (int i = 0; i < 4; ++i) {
        const SlotPool::AcquiredSlot acq = pool.acquire(prompts[static_cast<std::size_t>(i)]);
        SEPPIA_TEST_CHECK(acq.reuse == ReuseMode::none);
        auto j = std::make_unique<CoopSlotJob>();
        j->slot = acq.slot;
        j->prompt = prompts[static_cast<std::size_t>(i)];
        j->remaining = static_cast<int>(j->prompt.size());
        j->start_order = i;
        rt.begin_slot_prefill(j->slot, {j->prompt, {}, 0, true, {}}, &drafter);
        jobs.push_back(std::move(j));
    }

    int guard = 0;
    while (std::any_of(jobs.begin(), jobs.end(), [](const auto& j) { return !j->done; })) {
        SEPPIA_TEST_CHECK(++guard < 64);
        step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
    }

    SEPPIA_TEST_EQ(rt.total_prefill_tokens(), 1024 + 1024 + 1024 + 128 + 192 + 144 + 208);
    int forked_at_2048 = 0;
    for (const auto& j : jobs) {
        SEPPIA_TEST_CHECK(rt.live_tokens(j->slot) == j->prompt);
        SEPPIA_TEST_CHECK(drafter.live_tokens(j->slot) == j->prompt);
        if (j->reused_tokens == 2048 && j->reuse == ReuseMode::checkpoint) ++forked_at_2048;
        pool.release_slot(j->slot, false);
    }
    SEPPIA_TEST_EQ(forked_at_2048, 2);

    const std::vector<int32_t> w2_ab = concat_tokens({part_a, part_b, make_seq_tokens(70000, 64)});
    const std::vector<int32_t> w2_ac = concat_tokens({part_a, part_c, make_seq_tokens(80000, 64)});
    const SlotPool::AcquiredSlot hit_ab = pool.acquire(w2_ab);
    const SlotPool::AcquiredSlot hit_ac = pool.acquire(w2_ac);
    SEPPIA_TEST_CHECK(hit_ab.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(hit_ab.reused_tokens, 2048);
    SEPPIA_TEST_CHECK(hit_ac.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(hit_ac.reused_tokens, 2048);
    pool.release_slot(hit_ab.slot, true);
    pool.release_slot(hit_ac.slot, true);
}

void test_cooperative_prefill_cancellation_and_fairness() {
    {
        ContractRuntime rt(4096, 3);
        ContractDrafter drafter(3);
        rt.bind_drafter(&drafter);
        SlotPool pool(rt, &drafter, nullptr, 4096);

        const std::vector<int32_t> shared = make_seq_tokens(1000, 1536);
        const std::array<std::vector<int32_t>, 3> prompts = {
            concat_tokens({shared, make_seq_tokens(20000, 64)}),
            concat_tokens({shared, make_seq_tokens(30000, 96)}),
            concat_tokens({shared, make_seq_tokens(40000, 128)}),
        };

        std::vector<std::unique_ptr<CoopSlotJob>> jobs;
        for (int i = 0; i < 3; ++i) {
            const SlotPool::AcquiredSlot acq = pool.acquire(prompts[static_cast<std::size_t>(i)]);
            auto j = std::make_unique<CoopSlotJob>();
            j->slot = acq.slot;
            j->prompt = prompts[static_cast<std::size_t>(i)];
            j->remaining = static_cast<int>(j->prompt.size());
            j->start_order = i;
            rt.begin_slot_prefill(j->slot, {j->prompt, {}, 0, true, {}}, &drafter);
            jobs.push_back(std::move(j));
        }

        step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
        SEPPIA_TEST_EQ(rt.total_prefill_tokens(), 512);
        jobs[0]->cancel_flag.store(true, std::memory_order_relaxed);
        step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
        SEPPIA_TEST_CHECK(jobs[0]->cancelled);
        SEPPIA_TEST_CHECK(!pool.is_slot_busy(jobs[0]->slot));
        SEPPIA_TEST_CHECK(!pool.has_checkpoint(jobs[0]->slot));

        int guard = 0;
        while (std::any_of(jobs.begin(), jobs.end(),
                           [](const auto& j) { return !j->done && !j->cancelled; })) {
            SEPPIA_TEST_CHECK(++guard < 32);
            step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
        }
        SEPPIA_TEST_EQ(rt.total_prefill_tokens(), 512 + 1536 + 96 + 128);
        SEPPIA_TEST_EQ(jobs[2]->reused_tokens, 1536);
        SEPPIA_TEST_CHECK(rt.live_tokens(jobs[1]->slot) == prompts[1]);
        SEPPIA_TEST_CHECK(rt.live_tokens(jobs[2]->slot) == prompts[2]);
        pool.release_slot(jobs[1]->slot, false);
        pool.release_slot(jobs[2]->slot, false);
    }

    {
        ContractRuntime rt(4096, 3);
        ContractDrafter drafter(3);
        rt.bind_drafter(&drafter);
        SlotPool pool(rt, &drafter, nullptr, 4096);

        const std::vector<int32_t> shared = make_seq_tokens(5000, 1536);
        const std::array<std::vector<int32_t>, 3> prompts = {
            concat_tokens({shared, make_seq_tokens(50000, 64)}),
            concat_tokens({shared, make_seq_tokens(60000, 96)}),
            concat_tokens({shared, make_seq_tokens(70000, 128)}),
        };

        std::vector<std::unique_ptr<CoopSlotJob>> jobs;
        for (int i = 0; i < 3; ++i) {
            const SlotPool::AcquiredSlot acq = pool.acquire(prompts[static_cast<std::size_t>(i)]);
            auto j = std::make_unique<CoopSlotJob>();
            j->slot = acq.slot;
            j->prompt = prompts[static_cast<std::size_t>(i)];
            j->remaining = static_cast<int>(j->prompt.size());
            j->start_order = i;
            rt.begin_slot_prefill(j->slot, {j->prompt, {}, 0, true, {}}, &drafter);
            jobs.push_back(std::move(j));
        }

        jobs[2]->cancel_flag.store(true, std::memory_order_relaxed);
        for (int s = 0; s < 3; ++s) {
            step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
        }
        SEPPIA_TEST_EQ(jobs[1]->reused_tokens, 1536);
        SEPPIA_TEST_EQ(jobs[2]->reused_tokens, 0);

        jobs[0]->cancel_flag.store(true, std::memory_order_relaxed);
        step_cooperative_prefill_once(rt, &drafter, pool, jobs, 512);
        SEPPIA_TEST_CHECK(jobs[0]->cancelled);
        SEPPIA_TEST_CHECK(rt.live_tokens(jobs[0]->slot) == shared);
        SEPPIA_TEST_CHECK(drafter.live_tokens(jobs[0]->slot) == shared);

        pool.release_slot(jobs[1]->slot, true);
        pool.release_slot(jobs[2]->slot, true);

        const std::vector<int32_t> w2 = concat_tokens({shared, make_seq_tokens(80000, 32)});
        const SlotPool::AcquiredSlot hit = pool.acquire(w2);
        SEPPIA_TEST_CHECK(hit.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(hit.reused_tokens, 1536);
        const std::vector<int32_t> w2_b = concat_tokens({shared, make_seq_tokens(81000, 32)});
        const SlotPool::AcquiredSlot hit_b = pool.acquire(w2_b);
        SEPPIA_TEST_CHECK(hit_b.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(hit_b.reused_tokens, 1536);
        const std::vector<int32_t> w2_c = concat_tokens({shared, make_seq_tokens(82000, 32)});
        const SlotPool::AcquiredSlot hit_c = pool.acquire(w2_c);
        SEPPIA_TEST_CHECK(hit_c.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(hit_c.reused_tokens, 1536);
        pool.release_slot(hit_c.slot, true);
        pool.release_slot(hit_b.slot, true);
        pool.release_slot(hit.slot, true);
    }

    {
        ContractRuntime rt(4096, 4);
        SlotPool pool(rt, nullptr, nullptr, 4096);

        const std::vector<int32_t> shared = make_seq_tokens(1000, 3072);
        const std::vector<int32_t> unrelated = make_seq_tokens(90000, 256);
        const std::array<std::vector<int32_t>, 4> prompts = {
            concat_tokens({shared, make_seq_tokens(20000, 64)}),
            concat_tokens({shared, make_seq_tokens(30000, 80)}),
            concat_tokens({shared, make_seq_tokens(40000, 96)}),
            unrelated,
        };

        std::vector<std::unique_ptr<CoopSlotJob>> jobs;
        for (int i = 0; i < 4; ++i) {
            const SlotPool::AcquiredSlot acq = pool.acquire(prompts[static_cast<std::size_t>(i)]);
            auto j = std::make_unique<CoopSlotJob>();
            j->slot = acq.slot;
            j->prompt = prompts[static_cast<std::size_t>(i)];
            j->remaining = static_cast<int>(j->prompt.size());
            j->start_order = i;
            rt.begin_slot_prefill(j->slot, {j->prompt, {}, 0, false, {}}, nullptr);
            jobs.push_back(std::move(j));
        }

        for (int slice = 0; slice < 5; ++slice) {
            step_cooperative_prefill_once(rt, nullptr, pool, jobs, 512, 4);
        }
        SEPPIA_TEST_CHECK(jobs[3]->done);
        SEPPIA_TEST_EQ(jobs[1]->age_slices, 0);
        SEPPIA_TEST_EQ(jobs[2]->age_slices, 0);
        SEPPIA_TEST_EQ(jobs[1]->remaining, static_cast<int>(prompts[1].size()));
        SEPPIA_TEST_EQ(jobs[2]->remaining, static_cast<int>(prompts[2].size()));

        int guard = 0;
        while (std::any_of(jobs.begin(), jobs.end(), [](const auto& j) { return !j->done; })) {
            SEPPIA_TEST_CHECK(++guard < 32);
            step_cooperative_prefill_once(rt, nullptr, pool, jobs, 512, 4);
        }
        SEPPIA_TEST_EQ(rt.total_prefill_tokens(), 3072 + 256 + 64 + 80 + 96);
        for (const auto& j : jobs) pool.release_slot(j->slot, false);
    }

    {
        ContractRuntime rt(4096, 2);
        SlotPool pool(rt, nullptr, nullptr, 4096);
        const std::vector<int32_t> identical = make_seq_tokens(1234, 1024);
        SEPPIA_TEST_EQ(shared_fork_prefix_tokens(identical, identical), 1008);

        std::vector<std::unique_ptr<CoopSlotJob>> jobs;
        for (int i = 0; i < 2; ++i) {
            const SlotPool::AcquiredSlot acq = pool.acquire(identical);
            auto j = std::make_unique<CoopSlotJob>();
            j->slot = acq.slot;
            j->prompt = identical;
            j->remaining = static_cast<int>(j->prompt.size());
            j->start_order = i;
            rt.begin_slot_prefill(j->slot, {j->prompt, {}, 0, false, {}}, nullptr);
            jobs.push_back(std::move(j));
        }
        int guard = 0;
        while (std::any_of(jobs.begin(), jobs.end(), [](const auto& j) { return !j->done; })) {
            SEPPIA_TEST_CHECK(++guard < 16);
            step_cooperative_prefill_once(rt, nullptr, pool, jobs, 512, 4);
        }
        SEPPIA_TEST_EQ(rt.total_prefill_tokens(), 1008 + 16 + 16);
        SEPPIA_TEST_EQ(jobs[1]->reused_tokens, 1008);
        for (const auto& j : jobs) {
            SEPPIA_TEST_CHECK(rt.live_tokens(j->slot) == identical);
            pool.release_slot(j->slot, false);
        }
    }
}

void test_stable_prefix_checkpoint_preservation_on_loop_recovery() {
    {
        ContractRuntime rt(8192, 2);
        ContractDrafter drafter(2);
        rt.bind_drafter(&drafter);
        SlotPool pool(rt, &drafter, nullptr, 4096);

        const std::vector<int32_t> orig_prompt = make_seq_tokens(100, 1024);
        const SlotPool::AcquiredSlot acq1 = pool.acquire(orig_prompt);
        SEPPIA_TEST_CHECK(acq1.reuse == ReuseMode::none);
        rt.begin_slot_prefill(acq1.slot, {orig_prompt, {}, 0, true, {}}, &drafter);
        const models::PrefillSliceStatus st1 = rt.advance_slot_prefill(acq1.slot, 2048, {});
        SEPPIA_TEST_CHECK(st1.done);
        pool.note_prefill_complete(acq1.slot, orig_prompt);
        SEPPIA_TEST_CHECK(pool.has_checkpoint(acq1.slot));
        SEPPIA_TEST_EQ(pool.slot_checkpoint_tokens(acq1.slot).size(), orig_prompt.size());
        SEPPIA_TEST_CHECK(pool.is_checkpoint_dirty(acq1.slot));

        const std::vector<int32_t> looped_gen = make_seq_tokens(5000, 128);
        pool.note_decoded(acq1.slot, looped_gen, false);
        pool.release_slot(acq1.slot, true);

        const std::vector<int32_t> clean_suffix = make_seq_tokens(8000, 64);
        const std::vector<int32_t> rebase_prompt = concat_tokens({orig_prompt, clean_suffix});
        const SlotPool::AcquiredSlot acq_rebase = pool.acquire(rebase_prompt);
        SEPPIA_TEST_CHECK(acq_rebase.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(acq_rebase.reused_tokens, static_cast<int>(orig_prompt.size()));
        const std::span<const int32_t> tail =
            std::span<const int32_t>(rebase_prompt).subspan(orig_prompt.size());
        rt.begin_slot_prefill(acq_rebase.slot, {tail, {}, static_cast<int>(orig_prompt.size()), true, {}},
                              &drafter);
        const models::PrefillSliceStatus st_rebase = rt.advance_slot_prefill(acq_rebase.slot, 2048, {});
        SEPPIA_TEST_CHECK(st_rebase.done);
        pool.note_prefill_complete(acq_rebase.slot, rebase_prompt,
                                   static_cast<int>(orig_prompt.size()));

        SEPPIA_TEST_CHECK(pool.has_checkpoint(acq_rebase.slot));
        SEPPIA_TEST_EQ(pool.slot_checkpoint_tokens(acq_rebase.slot).size(), orig_prompt.size());
        SEPPIA_TEST_CHECK(std::equal(orig_prompt.begin(), orig_prompt.end(),
                                     pool.slot_checkpoint_tokens(acq_rebase.slot).begin()));
        SEPPIA_TEST_EQ(pool.slot_tokens(acq_rebase.slot).size(), rebase_prompt.size());
        pool.note_decoded(acq_rebase.slot, make_seq_tokens(9000, 32), true);
        pool.release_slot(acq_rebase.slot, false);

        const std::vector<int32_t> next_turn =
            concat_tokens({orig_prompt, make_seq_tokens(12000, 96)});
        const SlotPool::AcquiredSlot acq_next = pool.acquire(next_turn);
        SEPPIA_TEST_CHECK(acq_next.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(acq_next.reused_tokens, static_cast<int>(orig_prompt.size()));
        pool.release_slot(acq_next.slot, true);
    }

    {
        ContractRuntime rt(4096, 1);
        SlotPool pool(rt, nullptr, nullptr, 4096);
        const std::vector<int32_t> orig_prompt = make_seq_tokens(200, 256);
        const SlotPool::PrefillOutcome p1 = pool.prepare_and_prefill(Prompt{orig_prompt, {}}, {});
        SEPPIA_TEST_CHECK(!p1.cancelled);
        SEPPIA_TEST_CHECK(p1.reuse == ReuseMode::none);
        pool.note_decoded(p1.slot, make_seq_tokens(999, 32), true);
        pool.release_slot(p1.slot, true);

        const std::vector<int32_t> rebase_prompt =
            concat_tokens({orig_prompt, make_seq_tokens(3000, 40)});
        const SlotPool::PrefillOutcome p_rec = pool.prepare_and_prefill(
            Prompt{rebase_prompt, {}, static_cast<int>(orig_prompt.size())}, {});
        SEPPIA_TEST_CHECK(!p_rec.cancelled);
        SEPPIA_TEST_CHECK(p_rec.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(p_rec.reused_tokens, static_cast<int>(orig_prompt.size()));
        SEPPIA_TEST_EQ(pool.slot_checkpoint_tokens(p_rec.slot).size(), orig_prompt.size());
        pool.release_slot(p_rec.slot, false);

        const std::vector<int32_t> next_turn =
            concat_tokens({orig_prompt, make_seq_tokens(4000, 48)});
        const SlotPool::AcquiredSlot acq_next = pool.acquire(next_turn);
        SEPPIA_TEST_CHECK(acq_next.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(acq_next.reused_tokens, static_cast<int>(orig_prompt.size()));
        pool.release_slot(acq_next.slot, true);
    }

    {
        ContractRuntime rt(4096, 1);
        SlotPool pool(rt, nullptr, nullptr, 4096);
        const std::vector<int32_t> cold_rebase = make_seq_tokens(700, 300);
        const SlotPool::PrefillOutcome p_cold =
            pool.prepare_and_prefill(Prompt{cold_rebase, {}, 256}, {});
        SEPPIA_TEST_CHECK(!p_cold.cancelled);
        SEPPIA_TEST_CHECK(p_cold.reuse == ReuseMode::none);
        SEPPIA_TEST_CHECK(!pool.has_checkpoint(p_cold.slot));
        pool.release_slot(p_cold.slot, false);
    }
}

}

int main() {
    return seppia::test::run("engine_session", [] {
        test_cancel_after_decode_logits_accounting();
        test_forced_fallback_drafter_sync_truth();
        test_parked_restore_and_dirty_checkpoint_skip();
        test_multi_slot_residency_zero_ping_pong();
        test_busy_slot_exact_checkpoint_fork_clone();
        test_slot_isolated_cancellation_and_forget();
        test_multi_slot_vram_fit_and_fixed_oom_guard();
        test_shared_prefix_fork_checkpoint_preservation_and_no_logits_guard();
        test_cooperative_hierarchical_prefix_tree_forking();
        test_cooperative_prefill_cancellation_and_fairness();
        test_stable_prefix_checkpoint_preservation_on_loop_recovery();
    });
}
