#include "seppia/engine.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "engine/cuda/slot_pool.h"
#include "engine/host/options.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{320} << 20;
constexpr std::size_t k_vision_fit_margin_bytes = std::size_t{256} << 20;
constexpr int k_image_tile_px = 40;
constexpr int k_srpf_starvation_slices = 4;
constexpr int k_interleaved_decode_burst = 2;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int image_tile_tokens(const PromptImage& img, int tile_px) noexcept {
    if (img.height_px <= 0 || img.width_px <= 0) return 0;
    const int step = tile_px > 0 ? tile_px : k_image_tile_px;
    const int rows = math::ceil_div(img.height_px, step);
    const int cols = math::ceil_div(img.width_px, step);
    return rows * cols;
}

void validate_prompt_images(const Prompt& prompt, bool has_vision, int tile_px,
                            const char* caller) {
    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument(std::string(caller) +
                                    ": prompt has images but vision is disabled");
    }
    const int64_t n = static_cast<int64_t>(prompt.ids.size());
    int64_t end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument(std::string(caller) + ": invalid prompt image dimensions");
        }
        const int tokens = image_tile_tokens(img, tile_px);
        if (img.token_pos < end || static_cast<int64_t>(img.token_pos) + tokens > n) {
            throw std::invalid_argument(std::string(caller) +
                                        ": prompt images overlap or out of bounds");
        }
        end = static_cast<int64_t>(img.token_pos) + tokens;
        total_img_tokens += tokens;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = negative_count == total_img_tokens;
    for (const PromptImage& img : prompt.images) {
        const int tokens = image_tile_tokens(img, tile_px);
        for (int k = 0; covered && k < tokens; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(std::string(caller) +
                                    ": negative token ids do not match prompt image spans");
    }
}

std::string derive_model_id(std::string_view family, edit::Kind edit_kind) {
    const std::string base = (family == "qwen4") ? "qwen4-35b-a3b" : "inkling-2-mini";
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        const auto t_start = std::chrono::steady_clock::now();
        const std::vector<int> devices = resolved_devices(options);
        const int front_device = devices.front();
        head_device_ = options.parallel == ParallelMode::pp ? devices.back() : front_device;
        CUDA_CHECK(cudaSetDevice(front_device));

        const gpu::Facts facts = gpu::read(front_device);
        for (std::size_t i = 1; i < devices.size(); ++i) {
            const gpu::Facts other = gpu::read(devices[i]);
            if (other.cc() != facts.cc() || other.sms != facts.sms) {
                throw std::invalid_argument(
                    "open_engine: multi-GPU devices must be identical GPU models (device " +
                    std::to_string(devices[i]) + " differs from device " +
                    std::to_string(front_device) + ")");
            }
        }
        CUDA_CHECK(cudaSetDevice(front_device));
        const ResolvedOptions resolved = resolve_options(options, facts);
        prefill_slice_tokens_ = resolved.options.prefill_slice_tokens;

#ifdef NDEBUG
        for (const int dev : devices) {
            const cuda::ScopedDevice guard(dev);
            (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
        }
#endif

        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr);

        register_builtin_models();
        const bool has_dflash2_path =
            resolved.options.drafter.weights_path.has_value() &&
            dflash2::is_dflash2_checkpoint(*resolved.options.drafter.weights_path);
        const bool enable_spec =
            resolved.profile.drafter != draft::Kind::none ||
            (!resolved.options.overrides.drafter.has_value() && has_dflash2_path);
        const models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, resolved.options.use_pruned_unembed, enable_spec);
        runtime_ = models::open_model(cfg, std::move(edit_plan));
        CUDA_CHECK(cudaSetDevice(head_device_));

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        const bool has_native_mtp = runtime_->has_native_mtp();
        draft::Kind drafter_kind = resolved.profile.drafter;
        if (runtime_->family_name() != "inkling2" && !resolved.options.overrides.drafter) {
            if (has_dflash2_path) {
                drafter_kind = draft::Kind::dflash2;
            } else if (has_native_mtp) {
                drafter_kind = draft::Kind::mtp;
            } else if (drafter_kind == draft::Kind::dspark ||
                       drafter_kind == draft::Kind::hybrid ||
                       drafter_kind == draft::Kind::mtp) {
                drafter_kind = draft::Kind::none;
            }
        }
        if (shared_weights.embed.data == nullptr &&
            (drafter_kind == draft::Kind::dspark || drafter_kind == draft::Kind::dflash2 ||
             drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::hybrid)) {
            drafter_kind = draft::Kind::none;
        }
        draft::Settings draft_settings = resolved.options.drafter;
        if (resolved.options.overrides.draft.has_value()) {
            draft_settings.weight_format = *resolved.options.overrides.draft;
        } else if (drafter_kind == draft::Kind::dflash2 ||
                   (drafter_kind == draft::Kind::hybrid && has_dflash2_path)) {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::bf16)
                    ? weights::DenseFormat::bf16
                    : weights::DenseFormat::int8;
        } else {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::int8)
                    ? weights::DenseFormat::int8
                    : weights::DenseFormat::bf16;
        }
        const bool use_native_mtp =
            has_native_mtp &&
            (drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
             (drafter_kind == draft::Kind::hybrid && !has_dflash2_path));
        if (use_native_mtp) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings,
                                                     resolved.profile.ctx.tokens);
        } else {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, resolved.profile.ctx.tokens, runtime_->stream());
        }
        if (resolved.options.max_batch > 1 && drafter_ != nullptr &&
            !drafter_->supports_multi_slot()) {
            throw std::invalid_argument(
                "selected drafter does not support --max-batch > 1; use dflash2, hybrid, or --drafter none");
        }
        runtime_->bind_drafter(drafter_.get());

        gpu::Profile fit_profile = resolved.profile;
        fit_profile.precision.kv = runtime_->kv_format();
        const std::vector<models::DeviceShare> shares = runtime_->device_shares();
        const ModelConfig fit_model =
            fit_model_for_parallel(runtime_->config(), options.parallel, shares);
        const std::size_t fit_margin =
            k_auto_fit_margin_bytes + (runtime_->has_vision() ? k_vision_fit_margin_bytes : 0);
        const int fit_slots =
            runtime_->supports_continuous_batch() ? std::max(1, resolved.options.max_batch) : 1;
        const std::size_t extra_drafter_bytes =
            (fit_slots > 1 && drafter_ != nullptr)
                ? drafter_->extra_slots_vram_bytes(fit_slots, fit_profile.ctx.tokens)
                : 0;
        const std::size_t multi_slot_overhead =
            fit_slots > 1 ? (runtime_->multi_slot_overhead_bytes(fit_slots) + extra_drafter_bytes)
                          : 0;
        const int fitted_ctx = fit_ctx_or_throw(fit_profile, fit_margin, "open_engine", fit_model,
                                                shares, fit_slots, multi_slot_overhead);
        if (fit_slots > 1 && drafter_ != nullptr) {
            drafter_->configure_slots(fit_slots, runtime_->stream());
        }
        runtime_->finalize_ctx_and_graphs(fitted_ctx);

        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fp.layout_version = 2;

        std::size_t drafter_ckpt_bytes = 0;
        if (drafter_) {
            for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans_slot(0)) {
                drafter_ckpt_bytes += sp.packed_bytes();
            }
        }
        const std::size_t full_snapshot_bytes =
            runtime_->checkpoint_bytes() + runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
            drafter_ckpt_bytes;
        tier::Settings tier_settings = resolved.options.tier;
        if (options.parallel != ParallelMode::none) {
            const bool host_enabled =
                tier_settings.host_mode == tier::HostMode::auto_size ||
                (tier_settings.host_mode == tier::HostMode::fixed_bytes &&
                 tier_settings.host_budget_bytes > 0);
            const bool disk_enabled =
                tier_settings.disk_dir.has_value() && !tier_settings.disk_dir->empty();
            tier_settings.host_mode = tier::HostMode::disabled;
            tier_settings.disk_dir.reset();
            if (host_enabled || disk_enabled) {
                perf::state().note(
                    options.parallel == ParallelMode::pp ? "pp_park_disabled" : "tp_park_disabled",
                    "KV parking spans several devices; parking disabled under multi-GPU parallelism");
            }
        }
        store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        slot_pool_ = std::make_unique<SlotPool>(*runtime_, drafter_.get(), store_.get(),
                                                resolved.options.tier.min_park_tokens);

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->family_name(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        char pci_buf[32]{};
        if (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), head_device_) ==
            cudaSuccess) {
            st.gpu_pci_bus_id = pci_buf;
        }
        st.gpu_cc = facts.cc();
        st.gpu_sms = facts.sms;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        st.dense_summary = weights::summarize(resolved_policy);
        st.kv_format = kv_format_;
        st.kv_bytes = runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
                      kv::fixed_bytes(kv_format_, runtime_->config());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) st.drafter_label = std::string(drafter_->display_name());
        st.drafter_min_confidence =
            (drafter_ && drafter_->resolved_min_confidence() >= 0.0f)
                ? drafter_->resolved_min_confidence()
                : resolved.options.drafter.min_confidence;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.parking = store_ ? store_->stats() : tier::Stats{};
        st.active_slots = 0;
        st.max_batch = slot_pool_->num_slots();

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (runtime_) {
            (void)cudaSetDevice(head_device_);
            cuda::drain_teardown(runtime_->stream());
        }
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }
    int head_device() const noexcept override { return head_device_; }
    int max_batch() const noexcept override { return slot_pool_ ? slot_pool_->num_slots() : 1; }
    bool supports_continuous_batch() const noexcept override {
        return runtime_->supports_continuous_batch();
    }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (store_) out.parking = store_->stats();
        return out;
    }

    int begin_request(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                      std::span<const int32_t> stop_ids, CancelToken cancel,
                      std::atomic<int>* reused_tokens_out) override {
        if (!runtime_->supports_continuous_batch()) {
            throw std::runtime_error("LiveEngine::begin_request: continuous batching not supported");
        }
        validate_generation_args(prompt, max_new_tokens, "LiveEngine::begin_request");
        CUDA_CHECK(cudaSetDevice(head_device_));

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        const DecodePlan plan = plan_decode(prompt_tokens, max_ctx, max_new_tokens,
                                            sampling.forced.size(), drafter_ != nullptr);

        const auto t_req = std::chrono::steady_clock::now();
        const SlotPool::AcquiredSlot acq = slot_pool_->acquire(prompt.ids);
        if (prompt.stable_prefix_tokens > 0 && acq.reused_tokens < prompt.stable_prefix_tokens) {
            perf::state().note(
                "loop_recovery_cold",
                "loop recovery checkpoint shorter than stable prompt prefix; re-prefilling delta");
        }
        const int slot = acq.slot;
        if (reused_tokens_out != nullptr) {
            reused_tokens_out->store(acq.reused_tokens, std::memory_order_release);
        }

        try {
            ActiveRequest& req = active_requests_[static_cast<std::size_t>(slot)];
            req = ActiveRequest{};
            req.slot = slot;
            req.prompt_ids.assign(prompt.ids.begin(), prompt.ids.end());
            req.prompt_images.assign(prompt.images.begin(), prompt.images.end());
            req.stable_prefix_tokens = prompt.stable_prefix_tokens;
            req.stop_ids.assign(stop_ids.begin(), stop_ids.end());
            req.forced_ids.assign(sampling.forced.begin(), sampling.forced.end());
            req.sampling = sampling;
            req.sampling.forced = req.forced_ids;
            req.cancel = cancel;
            req.budget = plan.budget;
            req.hit_ctx_cap = plan.hit_ctx_cap;
            req.use_spec = plan.use_spec;
            req.committed_pos = acq.reused_tokens;
            req.t_start = t_req;
            req.t_decode_start = t_req;
            if (plan.budget > 0) {
                req.generated_tokens_buf.reserve(
                    static_cast<std::size_t>(std::min(plan.budget, 4096)));
            }

            req.stats.prompt_tokens = prompt_tokens;
            req.stats.reused_tokens = acq.reused_tokens;
            req.stats.reuse = acq.reuse;
            req.stats.max_batch = max_batch();
            req.stats.avg_active_batch = 1.0;

            if (acq.reused_tokens < prompt_tokens) {
                req.remaining_prefill_tokens = prompt_tokens - acq.reused_tokens;
                req.phase = RequestPhase::prefill;
                const models::PrefillRequest prefill_req{
                    .tokens = std::span<const int32_t>(req.prompt_ids)
                                  .subspan(static_cast<std::size_t>(acq.reused_tokens)),
                    .images = req.prompt_images,
                    .start_pos = acq.reused_tokens,
                    .record_taps = drafter_ != nullptr && drafter_->has_taps(),
                    .cancel = req.cancel,
                };
                runtime_->begin_slot_prefill(slot, prefill_req, drafter_.get());
            } else {
                req.remaining_prefill_tokens = 0;
                req.committed_pos = prompt_tokens;
                req.phase = RequestPhase::ready_for_decode;
            }
            sync_live_slot_counts();
            return slot;
        } catch (...) {
            slot_pool_->forget_slot(slot);
            active_requests_[static_cast<std::size_t>(slot)] = ActiveRequest{};
            refresh_vram_cache();
            throw;
        }
    }

    void step_requests(std::span<const int> slot_handles,
                       std::vector<EngineSlotStep>& out) override {
        if (!runtime_->supports_continuous_batch()) {
            throw std::runtime_error("LiveEngine::step_requests: continuous batching not supported");
        }
        out.assign(slot_handles.size(), EngineSlotStep{});
        if (slot_handles.empty()) return;

        CUDA_CHECK(cudaSetDevice(head_device_));

        std::array<int, k_max_batch_limit> slot_to_out{};
        slot_to_out.fill(-1);
        int active_count = 0;

        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            out[i].slot_handle = h;
            if (h < 0 || h >= max_batch() || slot_to_out[static_cast<std::size_t>(h)] >= 0) {
                out[i].failure = "LiveEngine::step_requests: invalid or duplicate slot_handle";
                out[i].finished = true;
                continue;
            }
            ActiveRequest& req = active_requests_[static_cast<std::size_t>(h)];
            if (req.phase == RequestPhase::idle) {
                out[i].failure = "LiveEngine::step_requests: slot_handle is not active";
                out[i].finished = true;
                continue;
            }
            slot_to_out[static_cast<std::size_t>(h)] = static_cast<int>(i);
            if (req.phase == RequestPhase::finished) {
                out[i].prefill_done = (req.remaining_prefill_tokens == 0);
                out[i].finished = true;
                out[i].stats = req.stats;
                continue;
            }
            ++active_count;
        }

        if (active_count == 0) return;

        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h < 0 || h >= max_batch() ||
                slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                continue;
            }
            ActiveRequest& req = active_requests_[static_cast<std::size_t>(h)];
            if (req.phase != RequestPhase::finished && req.cancel.is_requested()) {
                complete_cancelled_slot(req, out[i]);
            }
        }

        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h < 0 || h >= max_batch() ||
                slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                continue;
            }
            ActiveRequest& req = active_requests_[static_cast<std::size_t>(h)];
            if (req.phase == RequestPhase::ready_for_decode) {
                transition_slot_to_decode(req, out[i], active_count);
            }
        }

        bool has_prefill = false;
        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h >= 0 && h < max_batch() &&
                slot_to_out[static_cast<std::size_t>(h)] == static_cast<int>(i) &&
                active_requests_[static_cast<std::size_t>(h)].phase == RequestPhase::prefill) {
                has_prefill = true;
                break;
            }
        }

        const int burst_limit = has_prefill ? k_interleaved_decode_burst : 1;
        for (int burst = 0; burst < burst_limit; ++burst) {
            std::array<int, k_max_batch_limit> decode_slots{};
            int decode_count = 0;
            for (std::size_t i = 0; i < slot_handles.size(); ++i) {
                const int h = slot_handles[i];
                if (h < 0 || h >= max_batch() ||
                    slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                    continue;
                }
                ActiveRequest& req = active_requests_[static_cast<std::size_t>(h)];
                if (req.phase != RequestPhase::decode) continue;
                if (req.cancel.is_requested()) {
                    complete_cancelled_slot(req, out[i]);
                    continue;
                }
                decode_slots[static_cast<std::size_t>(decode_count++)] = h;
            }
            if (decode_count == 0) break;

            std::array<models::SlotStepResult, k_max_batch_limit> results{};
            try {
                runtime_->step_decode_batch(
                    std::span<const int>(decode_slots.data(),
                                         static_cast<std::size_t>(decode_count)),
                    std::span<models::SlotStepResult>(results.data(),
                                                      static_cast<std::size_t>(decode_count)));
            } catch (const std::exception& e) {
                for (int k = 0; k < decode_count; ++k) {
                    const int s = decode_slots[static_cast<std::size_t>(k)];
                    fail_slot(s, out[static_cast<std::size_t>(slot_to_out[static_cast<std::size_t>(s)])],
                              e.what());
                }
                refresh_vram_cache();
                break;
            }

            const int batch_now = count_active_handles(slot_handles, slot_to_out);
            for (int k = 0; k < decode_count; ++k) {
                const int s = decode_slots[static_cast<std::size_t>(k)];
                ActiveRequest& req = active_requests_[static_cast<std::size_t>(s)];
                EngineSlotStep& step_out =
                    out[static_cast<std::size_t>(slot_to_out[static_cast<std::size_t>(s)])];
                apply_decode_step_result(req, results[static_cast<std::size_t>(k)], step_out,
                                         std::max(1, batch_now));
            }
        }

        const PrefillSlicePlan prefill_plan = build_prefill_plan(slot_handles, slot_to_out);
        if (prefill_plan.slot >= 0) {
            for (std::size_t i = 0; i < slot_handles.size(); ++i) {
                const int h = slot_handles[i];
                if (h < 0 || h >= max_batch() ||
                    slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                    continue;
                }
                ActiveRequest& other = active_requests_[static_cast<std::size_t>(h)];
                if (other.phase == RequestPhase::prefill) {
                    if (h == prefill_plan.slot) {
                        other.age_slices = 0;
                    } else if (!prefill_plan.age_shielded[static_cast<std::size_t>(h)]) {
                        ++other.age_slices;
                    }
                }
            }

            ActiveRequest& req = active_requests_[static_cast<std::size_t>(prefill_plan.slot)];
            EngineSlotStep& step_out = out[static_cast<std::size_t>(
                slot_to_out[static_cast<std::size_t>(prefill_plan.slot)])];
            const int batch_now = std::max(1, count_active_handles(slot_handles, slot_to_out));
            run_one_prefill_slice(req, step_out, batch_now, prefill_plan.target_fork_pos,
                                  slot_handles, slot_to_out, out);
        }

        sync_live_slot_counts();
    }

    void release_request(int slot_handle, bool cancelled) noexcept override {
        try {
            if (slot_handle < 0 || slot_handle >= max_batch()) return;
            ActiveRequest& req = active_requests_[static_cast<std::size_t>(slot_handle)];
            if (req.phase == RequestPhase::idle) return;

            const cuda::ScopedDevice guard(head_device_);
            if (!req.decoded_committed && slot_pool_->is_prefill_completed(slot_handle)) {
                const int mat = std::clamp(req.committed_pos - req.stats.prompt_tokens, 0,
                                           static_cast<int>(req.generated_tokens_buf.size()));
                const bool incomplete = cancelled || req.phase != RequestPhase::finished;
                const bool synced = (drafter_ == nullptr) || (!incomplete && req.stats.drafter_synced);
                req.stats.materialized_tokens = mat;
                req.stats.drafter_synced = synced;
                slot_pool_->note_decoded(
                    slot_handle,
                    std::span<const int32_t>(req.generated_tokens_buf.data(),
                                             static_cast<std::size_t>(mat)),
                    synced);
                req.decoded_committed = true;
            }

            if (!req.metrics_emitted) {
                if (req.saw_first_token) {
                    req.stats.decode_s =
                        req.stats.generated_tokens > 1 ? seconds_since(req.t_decode_start) : 0.0;
                } else {
                    req.stats.prefill_s = seconds_since(req.t_start);
                    req.stats.ttft_s = req.stats.prefill_s;
                    req.stats.decode_s = 0.0;
                }
                if (cancelled) req.stats.finish = FinishReason::cancelled;
                req.stats.avg_active_batch =
                    req.batch_step_count > 0
                        ? static_cast<double>(req.batch_width_sum) /
                              static_cast<double>(req.batch_step_count)
                        : 1.0;
                finalize_slot_metrics(req);
            }

            slot_pool_->release_slot(slot_handle, cancelled);
            req = ActiveRequest{};
            refresh_vram_cache();
        } catch (...) {
            slot_pool_->forget_slot(slot_handle);
            if (slot_handle >= 0 && slot_handle < k_max_batch_limit) {
                active_requests_[static_cast<std::size_t>(slot_handle)] = ActiveRequest{};
            }
            refresh_vram_cache();
        }
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           std::atomic<int>* reused_tokens_out) override {
        if (supports_continuous_batch() && max_batch() > 1) {
            return generate_via_slots(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                                      reused_tokens_out);
        }

        validate_generation_args(prompt, max_new_tokens, "LiveEngine::generate");
        CUDA_CHECK(cudaSetDevice(head_device_));

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        const DecodePlan plan =
            plan_decode(prompt_tokens, max_ctx, max_new_tokens, sampling.forced.size(),
                        drafter_ != nullptr);
        const int budget = plan.budget;
        const bool hit_ctx_cap = plan.hit_ctx_cap;
        const bool use_spec = plan.use_spec;

        GenerateStats stats{};
        stats.prompt_tokens = prompt_tokens;
        const auto t_req = std::chrono::steady_clock::now();

        try {
            const SlotPool::PrefillOutcome pre = slot_pool_->prepare_and_prefill(prompt, cancel);
            sync_live_slot_counts();
            stats.reuse = pre.reuse;
            stats.reused_tokens = pre.reused_tokens;
            if (reused_tokens_out != nullptr) {
                reused_tokens_out->store(pre.reused_tokens, std::memory_order_release);
            }

            if (pre.cancelled) {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = FinishReason::cancelled;
                finalize_request_metrics(stats);
                return stats;
            }

            if (budget == 0) {
                cuda::sync_download(runtime_->stream());
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                slot_pool_->release_slot(pre.slot, false);
                finalize_request_metrics(stats);
                return stats;
            }

            bool saw_first = false;
            auto decode_t0 = t_req;
            std::vector<int32_t> generated;
            generated.reserve(static_cast<std::size_t>(budget));
            auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
                if (!saw_first && !chunk.empty()) {
                    const auto t_first = std::chrono::steady_clock::now();
                    stats.ttft_s = std::chrono::duration<double>(t_first - t_req).count();
                    stats.prefill_s = stats.ttft_s;
                    decode_t0 = t_first;
                    saw_first = true;
                }
                generated.insert(generated.end(), chunk.begin(), chunk.end());
                return on_tokens ? on_tokens(chunk) : true;
            };

            const models::SpecStats dec =
                use_spec
                    ? runtime_->run_spec_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                stop_ids, *drafter_, emit_cb, cancel, prompt.ids)
                    : runtime_->run_plain_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                 stop_ids, emit_cb, cancel, prompt.ids);
            cuda::sync_download(runtime_->stream());

            if (saw_first) {
                stats.decode_s = dec.generated_tokens > 1 ? seconds_since(decode_t0) : 0.0;
            } else {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.decode_s = 0.0;
            }
            stats.generated_tokens = dec.generated_tokens;
            stats.spec_rounds = dec.rounds;
            stats.spec_accepted_tokens = dec.accepted_tokens;
            stats.finish = (hit_ctx_cap && dec.finish == FinishReason::length)
                               ? FinishReason::ctx_limit
                               : dec.finish;

            SEPPIA_CHECK(dec.materialized_tokens >= 0 &&
                             static_cast<std::size_t>(dec.materialized_tokens) <= generated.size(),
                         "LiveEngine::generate: materialized_tokens out of range");
            const auto materialized = static_cast<std::size_t>(dec.materialized_tokens);
            const bool drafter_synced = (drafter_ == nullptr) || dec.drafter_synced;
            stats.materialized_tokens = dec.materialized_tokens;
            stats.drafter_synced = drafter_synced;
            slot_pool_->note_decoded(pre.slot,
                                     std::span<const int32_t>(generated.data(), materialized),
                                     drafter_synced);
            slot_pool_->release_slot(pre.slot, stats.finish == FinishReason::cancelled);
            finalize_request_metrics(stats);
            return stats;
        } catch (...) {
            slot_pool_->forget_slot(0);
            refresh_vram_cache();
            throw;
        }
    }

  private:
    enum class RequestPhase : uint8_t {
        idle,
        prefill,
        ready_for_decode,
        decode,
        finished,
    };

    struct ActiveRequest {
        RequestPhase phase = RequestPhase::idle;
        int slot = -1;
        std::vector<int32_t> prompt_ids;
        std::vector<PromptImage> prompt_images;
        int stable_prefix_tokens = 0;
        std::vector<int32_t> stop_ids;
        std::vector<int32_t> forced_ids;
        std::vector<int32_t> generated_tokens_buf;
        Sampling sampling{};
        CancelToken cancel{};
        int budget = 0;
        bool hit_ctx_cap = false;
        bool use_spec = false;
        int remaining_prefill_tokens = 0;
        int age_slices = 0;
        int committed_pos = 0;
        bool saw_first_token = false;
        bool decoded_committed = false;
        bool metrics_emitted = false;
        std::chrono::steady_clock::time_point t_start{};
        std::chrono::steady_clock::time_point t_decode_start{};
        uint64_t batch_width_sum = 0;
        uint64_t batch_step_count = 0;
        GenerateStats stats{};
    };

    void validate_generation_args(const Prompt& prompt, int max_new_tokens,
                                  const char* caller) const {
        if (prompt.ids.empty()) {
            throw std::invalid_argument(std::string(caller) + ": prompt is empty");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument(std::string(caller) +
                                        ": max_new_tokens must be non-negative");
        }
        validate_prompt_images(prompt, runtime_->has_vision(), runtime_->vision_tile_px(), caller);
        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        if (prompt.stable_prefix_tokens < 0 || prompt.stable_prefix_tokens > prompt_tokens) {
            throw std::invalid_argument(std::string(caller) +
                                        ": stable_prefix_tokens out of range");
        }
        const int max_ctx = runtime_->max_ctx_tokens();
        if (prompt_tokens >= max_ctx) {
            throw std::invalid_argument(std::string(caller) + ": prompt of " +
                                        std::to_string(prompt_tokens) +
                                        " tokens does not fit max_ctx " + std::to_string(max_ctx));
        }
    }

    int count_active_handles(
        std::span<const int> slot_handles,
        const std::array<int, k_max_batch_limit>& slot_to_out) const noexcept {
        int count = 0;
        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h >= 0 && h < max_batch() &&
                slot_to_out[static_cast<std::size_t>(h)] == static_cast<int>(i)) {
                const RequestPhase ph = active_requests_[static_cast<std::size_t>(h)].phase;
                if (ph != RequestPhase::idle && ph != RequestPhase::finished) ++count;
            }
        }
        return count;
    }

    PrefillSlicePlan build_prefill_plan(
        std::span<const int> slot_handles,
        const std::array<int, k_max_batch_limit>& slot_to_out) const noexcept {
        std::array<PrefillSlotView, k_max_batch_limit> views{};
        int count = 0;
        const bool multi_slot = runtime_->num_slots() > 1;
        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h < 0 || h >= max_batch() ||
                slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                continue;
            }
            const ActiveRequest& req = active_requests_[static_cast<std::size_t>(h)];
            if (req.phase != RequestPhase::prefill) continue;
            const int prompt_len = static_cast<int>(req.prompt_ids.size());
            const int cur_pos = std::clamp(prompt_len - req.remaining_prefill_tokens, 0, prompt_len);
            views[static_cast<std::size_t>(count++)] = PrefillSlotView{
                .slot = h,
                .prompt_ids = req.prompt_ids,
                .cur_pos = cur_pos,
                .remaining_prefill_tokens = req.remaining_prefill_tokens,
                .age_slices = req.age_slices,
                .start_order = static_cast<int64_t>(req.t_start.time_since_epoch().count()),
                .fork_eligible = multi_slot && req.prompt_images.empty() &&
                                 req.stable_prefix_tokens == 0,
            };
        }
        return plan_cooperative_prefill(
            std::span<const PrefillSlotView>(views.data(), static_cast<std::size_t>(count)),
            k_srpf_starvation_slices);
    }

    void fail_slot(int slot, EngineSlotStep& step_out, std::string message) noexcept {
        slot_pool_->forget_slot(slot);
        ActiveRequest& req = active_requests_[static_cast<std::size_t>(slot)];
        req.decoded_committed = true;
        req.metrics_emitted = true;
        req.phase = RequestPhase::finished;
        step_out.failure = std::move(message);
        step_out.finished = true;
    }

    void complete_cancelled_slot(ActiveRequest& req, EngineSlotStep& step_out) {
        if (req.saw_first_token) {
            req.stats.decode_s =
                req.stats.generated_tokens > 1 ? seconds_since(req.t_decode_start) : 0.0;
        } else {
            req.stats.prefill_s = seconds_since(req.t_start);
            req.stats.ttft_s = req.stats.prefill_s;
            req.stats.decode_s = 0.0;
        }
        req.stats.finish = FinishReason::cancelled;
        req.stats.avg_active_batch =
            req.batch_step_count > 0
                ? static_cast<double>(req.batch_width_sum) /
                      static_cast<double>(req.batch_step_count)
                : 1.0;

        if (!req.decoded_committed && slot_pool_->is_prefill_completed(req.slot)) {
            const int mat = std::clamp(req.committed_pos - req.stats.prompt_tokens, 0,
                                       static_cast<int>(req.generated_tokens_buf.size()));
            const bool synced = (drafter_ == nullptr) || (mat == 0 && req.stats.drafter_synced);
            req.stats.materialized_tokens = mat;
            req.stats.drafter_synced = synced;
            slot_pool_->note_decoded(req.slot,
                                     std::span<const int32_t>(req.generated_tokens_buf.data(),
                                                              static_cast<std::size_t>(mat)),
                                     synced);
            req.decoded_committed = true;
        }

        req.phase = RequestPhase::finished;
        step_out.prefill_done = slot_pool_->is_prefill_completed(req.slot);
        step_out.finished = true;
        step_out.stats = req.stats;
        finalize_slot_metrics(req);
    }

    void apply_decode_step_result(ActiveRequest& req, const models::SlotStepResult& res,
                                  EngineSlotStep& step_out, int batch_now) {
        perf::state().decode_graph.hit(res.decode_graph_on, res.graph_off_reason);
        if (req.use_spec) {
            perf::state().spec_graph.hit(res.spec_graph_on, res.graph_off_reason);
        }

        req.batch_width_sum += static_cast<uint64_t>(batch_now);
        ++req.batch_step_count;

        const std::span<const int32_t> emitted = res.emitted();
        if (!emitted.empty()) {
            if (!req.saw_first_token) {
                const auto t_first = std::chrono::steady_clock::now();
                req.stats.ttft_s = std::chrono::duration<double>(t_first - req.t_start).count();
                req.stats.prefill_s = req.stats.ttft_s;
                req.t_decode_start = t_first;
                req.saw_first_token = true;
            }
            step_out.tokens.insert(step_out.tokens.end(), emitted.begin(), emitted.end());
            req.generated_tokens_buf.insert(req.generated_tokens_buf.end(), emitted.begin(),
                                            emitted.end());
            req.stats.generated_tokens += res.token_count;
        }

        if (req.use_spec) {
            req.stats.spec_rounds += res.rounds;
            req.stats.spec_accepted_tokens += res.draft_accepted;
        }
        if (res.new_pos >= req.stats.prompt_tokens) {
            req.committed_pos = res.new_pos;
        }
        req.stats.drafter_synced = (drafter_ == nullptr) || res.drafter_synced;
        step_out.prefill_done = true;

        if (res.finished || req.cancel.is_requested()) {
            cuda::sync_download(runtime_->stream());
            if (req.saw_first_token) {
                req.stats.decode_s =
                    req.stats.generated_tokens > 1 ? seconds_since(req.t_decode_start) : 0.0;
            } else {
                req.stats.prefill_s = seconds_since(req.t_start);
                req.stats.ttft_s = req.stats.prefill_s;
                req.stats.decode_s = 0.0;
            }
            if (!res.finished && req.cancel.is_requested()) {
                req.stats.finish = FinishReason::cancelled;
                if (drafter_ != nullptr) req.stats.drafter_synced = false;
            } else {
                req.stats.finish = (req.hit_ctx_cap && res.finish == FinishReason::length)
                                       ? FinishReason::ctx_limit
                                       : res.finish;
            }

            const int mat = std::clamp(req.committed_pos - req.stats.prompt_tokens, 0,
                                       static_cast<int>(req.generated_tokens_buf.size()));
            req.stats.materialized_tokens = mat;
            req.stats.avg_active_batch =
                req.batch_step_count > 0
                    ? static_cast<double>(req.batch_width_sum) /
                          static_cast<double>(req.batch_step_count)
                    : 1.0;

            slot_pool_->note_decoded(req.slot,
                                     std::span<const int32_t>(req.generated_tokens_buf.data(),
                                                              static_cast<std::size_t>(mat)),
                                     req.stats.drafter_synced);
            req.decoded_committed = true;
            req.phase = RequestPhase::finished;
            step_out.finished = true;
            step_out.stats = req.stats;
            finalize_slot_metrics(req);
        }
    }

    void transition_slot_to_decode(ActiveRequest& req, EngineSlotStep& step_out, int batch_now) {
        step_out.prefill_done = true;
        if (req.budget == 0) {
            cuda::sync_download(runtime_->stream());
            req.stats.prefill_s = seconds_since(req.t_start);
            req.stats.ttft_s = req.stats.prefill_s;
            req.stats.decode_s = 0.0;
            req.stats.finish = req.hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
            req.stats.drafter_synced = true;
            req.stats.avg_active_batch =
                req.batch_step_count > 0
                    ? static_cast<double>(req.batch_width_sum) /
                          static_cast<double>(req.batch_step_count)
                    : static_cast<double>(std::max(1, batch_now));
            req.decoded_committed = true;
            req.phase = RequestPhase::finished;
            step_out.finished = true;
            step_out.stats = req.stats;
            finalize_slot_metrics(req);
            return;
        }

        try {
            draft::Drafter* slot_drafter = req.use_spec ? drafter_.get() : nullptr;
            const models::SlotStepResult first = runtime_->begin_slot_decode(
                req.slot, req.budget, req.sampling, req.prompt_ids, req.stop_ids, slot_drafter,
                req.cancel);
            req.phase = RequestPhase::decode;
            apply_decode_step_result(req, first, step_out, std::max(1, batch_now));
        } catch (const std::exception& e) {
            fail_slot(req.slot, step_out, e.what());
            refresh_vram_cache();
        }
    }

    void fork_shared_prefix_to_peers(
        const ActiveRequest& leader, int target_fork_pos, std::span<const int> slot_handles,
        const std::array<int, k_max_batch_limit>& slot_to_out,
        std::vector<EngineSlotStep>& out) {
        if (target_fork_pos < k_min_shared_prefix_fork_tokens ||
            target_fork_pos >= static_cast<int>(leader.prompt_ids.size()) ||
            !leader.prompt_images.empty() || leader.stable_prefix_tokens > 0 ||
            runtime_->num_slots() <= 1) {
            return;
        }
        const std::span<const int32_t> prefix(leader.prompt_ids.data(),
                                              static_cast<std::size_t>(target_fork_pos));

        std::array<int, k_max_batch_limit> peers{};
        int peer_count = 0;
        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h < 0 || h >= max_batch() || h == leader.slot ||
                slot_to_out[static_cast<std::size_t>(h)] != static_cast<int>(i)) {
                continue;
            }
            const ActiveRequest& other = active_requests_[static_cast<std::size_t>(h)];
            if (other.phase != RequestPhase::prefill || !other.prompt_images.empty() ||
                other.stable_prefix_tokens > 0 || other.cancel.is_requested()) {
                continue;
            }
            const int other_len = static_cast<int>(other.prompt_ids.size());
            const int other_cur_pos =
                std::clamp(other_len - other.remaining_prefill_tokens, 0, other_len);
            if (other_cur_pos >= target_fork_pos || other_len <= target_fork_pos) continue;
            if (!std::equal(prefix.begin(), prefix.end(), other.prompt_ids.begin())) continue;
            peers[static_cast<std::size_t>(peer_count++)] = h;
        }
        if (peer_count == 0) return;

        slot_pool_->save_shared_prefix_checkpoint(leader.slot, prefix);

        for (int k = 0; k < peer_count; ++k) {
            const int peer_slot = peers[static_cast<std::size_t>(k)];
            ActiveRequest& peer = active_requests_[static_cast<std::size_t>(peer_slot)];
            EngineSlotStep& peer_out =
                out[static_cast<std::size_t>(slot_to_out[static_cast<std::size_t>(peer_slot)])];
            if (peer.cancel.is_requested()) continue;
            try {
                slot_pool_->clone_shared_prefix_to_slot(leader.slot, peer_slot, target_fork_pos);
                const models::PrefillRequest suffix_req{
                    .tokens = std::span<const int32_t>(peer.prompt_ids)
                                  .subspan(static_cast<std::size_t>(target_fork_pos)),
                    .images = peer.prompt_images,
                    .start_pos = target_fork_pos,
                    .record_taps = drafter_ != nullptr && drafter_->has_taps(),
                    .cancel = peer.cancel,
                };
                runtime_->begin_slot_prefill(peer_slot, suffix_req, drafter_.get());
                peer.committed_pos = target_fork_pos;
                peer.remaining_prefill_tokens =
                    static_cast<int>(peer.prompt_ids.size()) - target_fork_pos;
                peer.stats.reused_tokens = target_fork_pos;
                peer.stats.reuse = ReuseMode::checkpoint;
                peer.age_slices = 0;
            } catch (const std::exception& e) {
                fail_slot(peer_slot, peer_out, e.what());
                refresh_vram_cache();
            }
        }
    }

    void run_one_prefill_slice(ActiveRequest& req, EngineSlotStep& step_out, int batch_now,
                               int target_fork_pos, std::span<const int> slot_handles,
                               const std::array<int, k_max_batch_limit>& slot_to_out,
                               std::vector<EngineSlotStep>& out) {
        try {
            const int prompt_len = static_cast<int>(req.prompt_ids.size());
            const int leader_cur_pos =
                std::clamp(prompt_len - req.remaining_prefill_tokens, 0, prompt_len);
            int slice_tokens = prefill_slice_tokens_;
            if (target_fork_pos > leader_cur_pos && target_fork_pos < prompt_len) {
                const int to_fork = target_fork_pos - leader_cur_pos;
                slice_tokens = slice_tokens > 0 ? std::min(slice_tokens, to_fork) : to_fork;
            }

            const models::PrefillSliceStatus st =
                runtime_->advance_slot_prefill(req.slot, slice_tokens, req.cancel);
            req.batch_width_sum += static_cast<uint64_t>(batch_now);
            ++req.batch_step_count;

            if (st.cancelled || req.cancel.is_requested()) {
                complete_cancelled_slot(req, step_out);
                return;
            }

            if (st.total_tokens > 0) {
                req.remaining_prefill_tokens = std::max(0, st.total_tokens - st.cursor);
            } else {
                req.remaining_prefill_tokens =
                    std::max(0, req.remaining_prefill_tokens - st.processed_tokens);
            }

            if (st.done) {
                req.remaining_prefill_tokens = 0;
                req.committed_pos = req.stats.prompt_tokens;
                slot_pool_->note_prefill_complete(req.slot, req.prompt_ids,
                                                  req.stable_prefix_tokens);
                transition_slot_to_decode(req, step_out, batch_now);
                return;
            }

            const int leader_new_pos =
                std::clamp(prompt_len - req.remaining_prefill_tokens, 0, prompt_len);
            req.committed_pos = leader_new_pos;
            if (target_fork_pos > leader_cur_pos && leader_new_pos == target_fork_pos) {
                fork_shared_prefix_to_peers(req, target_fork_pos, slot_handles, slot_to_out, out);
            }
        } catch (const std::exception& e) {
            fail_slot(req.slot, step_out, e.what());
            refresh_vram_cache();
        }
    }

    GenerateStats generate_via_slots(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        std::atomic<int>* reused_tokens_out) {
        const int handle = begin_request(prompt, max_new_tokens, sampling, stop_ids, cancel,
                                         reused_tokens_out);
        const std::array<int, 1> handles{handle};
        std::vector<EngineSlotStep> steps;
        GenerateStats final_stats{};
        bool cancelled_out = false;
        try {
            for (;;) {
                step_requests(handles, steps);
                SEPPIA_CHECK(steps.size() == 1,
                             "LiveEngine::generate: unexpected step_requests size");
                EngineSlotStep& step = steps[0];
                if (step.failure.has_value()) {
                    const std::string err = *step.failure;
                    release_request(handle, true);
                    throw std::runtime_error(err);
                }
                bool keep_going = true;
                if (!step.tokens.empty() && on_tokens) {
                    keep_going = on_tokens(step.tokens);
                }
                if (step.finished) {
                    final_stats = step.stats;
                    cancelled_out = (final_stats.finish == FinishReason::cancelled);
                    break;
                }
                if (!keep_going) {
                    ActiveRequest& req = active_requests_[static_cast<std::size_t>(handle)];
                    if (req.saw_first_token) {
                        req.stats.decode_s = req.stats.generated_tokens > 1
                                                 ? seconds_since(req.t_decode_start)
                                                 : 0.0;
                    } else {
                        req.stats.prefill_s = seconds_since(req.t_start);
                        req.stats.ttft_s = req.stats.prefill_s;
                    }
                    req.stats.finish = FinishReason::stop;
                    const int mat =
                        std::clamp(req.committed_pos - req.stats.prompt_tokens, 0,
                                   static_cast<int>(req.generated_tokens_buf.size()));
                    const bool synced = (drafter_ == nullptr);
                    req.stats.materialized_tokens = mat;
                    req.stats.drafter_synced = synced;
                    req.stats.avg_active_batch =
                        req.batch_step_count > 0
                            ? static_cast<double>(req.batch_width_sum) /
                                  static_cast<double>(req.batch_step_count)
                            : 1.0;
                    if (slot_pool_->is_prefill_completed(handle)) {
                        slot_pool_->note_decoded(
                            handle,
                            std::span<const int32_t>(req.generated_tokens_buf.data(),
                                                     static_cast<std::size_t>(mat)),
                            synced);
                        req.decoded_committed = true;
                    }
                    finalize_slot_metrics(req);
                    final_stats = req.stats;
                    break;
                }
            }
        } catch (...) {
            release_request(handle, true);
            throw;
        }
        release_request(handle, cancelled_out);
        return final_stats;
    }

    void sync_live_slot_counts() noexcept {
        if (!slot_pool_) return;
        std::lock_guard lock(stats_mu_);
        cached_stats_.active_slots = slot_pool_->active_slots();
        cached_stats_.max_batch = slot_pool_->num_slots();
        cached_stats_.used_ctx_tokens = slot_pool_->used_ctx_tokens();
    }

    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        try {
            const cuda::ScopedDevice guard(head_device_);
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
        } catch (...) {
            return;
        }
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        if (slot_pool_) {
            cached_stats_.active_slots = slot_pool_->active_slots();
            cached_stats_.max_batch = slot_pool_->num_slots();
            cached_stats_.used_ctx_tokens = slot_pool_->used_ctx_tokens();
        }
        if (store_) cached_stats_.parking = store_->stats();
    }

    void emit_perf_line(const GenerateStats& stats) const {
        const perf::Summary summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
        };
        if (stats.max_batch <= 1) {
            perf::state().emit(summary);
            return;
        }
        perf::EmitLines lines = perf::state().take_emit(summary);
        char batch_buf[64]{};
        std::snprintf(batch_buf, sizeof(batch_buf), " batch=%.2f/%d", stats.avg_active_batch,
                      stats.max_batch);
        lines.summary += batch_buf;
        lines.summary += '\n';
        std::fwrite(lines.summary.data(), 1, lines.summary.size(), stderr);
        if (!lines.warning.empty()) {
            lines.warning += '\n';
            std::fwrite(lines.warning.data(), 1, lines.warning.size(), stderr);
        }
    }

    void finalize_slot_metrics(ActiveRequest& req) {
        if (req.metrics_emitted) return;
        req.metrics_emitted = true;
        finalize_request_metrics(req.stats);
    }

    void finalize_request_metrics(const GenerateStats& stats) {
        emit_perf_line(stats);
        refresh_vram_cache();
        std::lock_guard lock(stats_mu_);
        cached_stats_.last_request = stats;
    }

    std::string model_id_;
    int head_device_ = 0;
    int prefill_slice_tokens_ = 4096;
    kv::Format kv_format_ = kv::Format::int8;
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    std::unique_ptr<SlotPool> slot_pool_;
    std::array<ActiveRequest, k_max_batch_limit> active_requests_{};

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
};

}

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}
