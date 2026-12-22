#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/moe/moe.h"
#include "models/common/dflash2.h"
#include "models/common/registry.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align = 256;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{16} << 20;
constexpr std::size_t k_4k_chunk_vram_headroom_bytes = std::size_t{4} << 30;
constexpr std::size_t k_pruned_head_vram_headroom_bytes = std::size_t{256} << 20;

struct ArenaPack {
    std::size_t total_bytes = 0;

    std::size_t add(const char*, std::size_t bytes, std::size_t align) noexcept {
        total_bytes = math::align_up(total_bytes, align);
        const std::size_t off = total_bytes;
        total_bytes += bytes;
        return off;
    }

    std::size_t finish() const noexcept { return math::align_up(total_bytes, k_align); }
};

std::unique_ptr<ModelRuntime> create_qwen4(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

int full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

constexpr int max_batch_bucket(int slots) noexcept {
    return slots <= 1 ? 1 : (slots <= 2 ? 2 : (slots <= 3 ? 3 : (slots <= 4 ? 4 : 8)));
}

}

void register_family() { register_factory(ArchFamily::qwen4, &create_qwen4); }

ModelConfig local_model_config(const ModelConfig& full, int tp_size) {
    if (tp_size <= 1) return full;
    SEPPIA_CHECK(tp_size == 2 || tp_size == 4, "qwen4: only TP=2 or TP=4 is supported");
    const int gdn_k = full.gdn_k_heads > 0 ? full.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v = full.gdn_v_heads > 0 ? full.gdn_v_heads : k_gdn_v_heads;
    const int sh_inter = full.shared_inter_size > 0 ? full.shared_inter_size : k_shared_inter;
    const bool kv_ok =
        full.kv_heads >= 1 &&
        (full.kv_heads >= tp_size ? (full.kv_heads % tp_size) == 0
                                  : (tp_size % full.kv_heads) == 0);
    SEPPIA_CHECK(full.q_heads >= tp_size && (full.q_heads % tp_size) == 0 && kv_ok &&
                     (full.q_heads % full.kv_heads) == 0,
                 "qwen4: attention head counts incompatible with TP=" + std::to_string(tp_size));
    SEPPIA_CHECK(gdn_k >= tp_size && (gdn_k % tp_size) == 0 && gdn_v >= gdn_k &&
                     (gdn_v % gdn_k) == 0 && (gdn_v % tp_size) == 0,
                 "qwen4: GDN head counts incompatible with TP=" + std::to_string(tp_size));
    SEPPIA_CHECK(full.inter_size >= tp_size && (full.inter_size % tp_size) == 0 &&
                     sh_inter >= tp_size && (sh_inter % tp_size) == 0 && (full.hidden % 8) == 0,
                 "qwen4: MLP dimensions incompatible with TP=" + std::to_string(tp_size));
    ModelConfig loc = full;
    loc.q_heads = full.q_heads / tp_size;
    loc.kv_heads = full.kv_heads >= tp_size ? (full.kv_heads / tp_size) : 1;
    loc.gdn_k_heads = gdn_k / tp_size;
    loc.gdn_v_heads = gdn_v / tp_size;
    loc.inter_size = full.inter_size / tp_size;
    loc.shared_inter_size = sh_inter / tp_size;
    return loc;
}

void TpPool::start(int num_ranks) {
    const int want = std::max(0, num_ranks - 1);
    SEPPIA_CHECK(want <= k_max_workers, "qwen4::TpPool::start: too many ranks");
    if (num_workers == want && want > 0 && threads[0].joinable()) return;
    shutdown();
    if (want == 0) return;
    stop.store(false, std::memory_order_relaxed);
    epoch.store(0, std::memory_order_relaxed);
    remaining.store(0, std::memory_order_relaxed);
    sleeping.store(0, std::memory_order_relaxed);
    num_workers = want;
    for (int w = 0; w < want; ++w) {
        threads[static_cast<std::size_t>(w)] = std::thread([this, w] {
            uint64_t seen = 0;
            for (;;) {
                uint64_t cur = epoch.load(std::memory_order_acquire);
                if (cur == seen) {
                    constexpr int k_spin_iters = 4000;
                    for (int s = 0; s < k_spin_iters; ++s) {
                        cur = epoch.load(std::memory_order_acquire);
                        if (cur != seen || stop.load(std::memory_order_acquire)) break;
                        std::this_thread::yield();
                    }
                }
                if (cur == seen && !stop.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(wake_mu);
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    wake_cv.wait(lk, [&] {
                        return stop.load(std::memory_order_seq_cst) ||
                               epoch.load(std::memory_order_seq_cst) != seen;
                    });
                    sleeping.fetch_sub(1, std::memory_order_relaxed);
                    cur = epoch.load(std::memory_order_acquire);
                }
                if (stop.load(std::memory_order_acquire) && cur == seen) return;
                seen = cur;
                if (w < active_workers) {
                    try {
                        invoker(fn_ctx, w + 1);
                    } catch (...) {
                        errors[static_cast<std::size_t>(w)] = std::current_exception();
                    }
                }
                remaining.fetch_sub(1, std::memory_order_release);
            }
        });
    }
}

void TpPool::shutdown() noexcept {
    if (num_workers == 0) return;
    stop.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(wake_mu);
        wake_cv.notify_all();
    }
    for (int w = 0; w < num_workers; ++w) {
        if (threads[static_cast<std::size_t>(w)].joinable()) {
            threads[static_cast<std::size_t>(w)].join();
        }
    }
    num_workers = 0;
}

std::vector<StageSpec> plan_stages(const RuntimeConfig& cfg, const ModelConfig& model) {
    std::vector<int> devices = cfg.devices;
    if (devices.empty()) devices.push_back(cuda::current_device());
    if (cfg.parallel == ParallelMode::none) {
        SEPPIA_CHECK(devices.size() == 1, "qwen4: several devices require --parallel pp or tp");
        return {StageSpec{devices.front(), 0, model.num_layers, 0, 1, true, true}};
    }
    if (cfg.parallel == ParallelMode::tp) {
        const int tp = static_cast<int>(devices.size());
        SEPPIA_CHECK(tp == 2 || tp == 4, "qwen4: tensor parallelism requires 2 or 4 devices");
        const ModelConfig loc = local_model_config(model, tp);
        const kernels::moe::Shape mshape = kernels::moe::Shape::from(loc);
        SEPPIA_CHECK(mshape.has_fast_tile(),
                     "qwen4: TP=" + std::to_string(tp) +
                         " local MoE shape has no supported tile kernel");
        std::vector<StageSpec> out;
        out.reserve(devices.size());
        for (int r = 0; r < tp; ++r) {
            out.push_back(StageSpec{devices[static_cast<std::size_t>(r)], 0, model.num_layers, r,
                                    tp, true, r == 0});
        }
        return out;
    }
    const int stages = static_cast<int>(devices.size());
    SEPPIA_CHECK(stages >= 2 && stages <= k_max_stages,
                 "qwen4: pipeline parallelism needs 2.." + std::to_string(k_max_stages) +
                     " devices");
    const int iv = full_interval(model);
    SEPPIA_CHECK(model.num_layers % iv == 0,
                 "qwen4: num_layers must be a multiple of the full-attention interval");
    const int periods = model.num_layers / iv;
    SEPPIA_CHECK(periods >= stages, "qwen4: too few layer periods for the requested stages");
    std::vector<StageSpec> out;
    out.reserve(devices.size());
    for (int s = 0; s < stages; ++s) {
        out.push_back(StageSpec{devices[static_cast<std::size_t>(s)], periods * s / stages * iv,
                                periods * (s + 1) / stages * iv, 0, 1, s == 0, s + 1 == stages});
    }
    SEPPIA_CHECK(model.ple_layer_idx < 0 || model.ple_layer_idx < out.front().layer_end,
                 "qwen4: the PLE layer must live on the first pipeline stage");
    return out;
}

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      local_model_(local_model_config(
          model_, cfg.parallel == ParallelMode::tp ? static_cast<int>(cfg.devices.size()) : 1)),
      edit_plan_(std::move(edit_plan)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    const std::vector<StageSpec> specs = plan_stages(cfg_, model_);
    num_slots_ = (!is_tp() && specs.size() == 1)
                     ? std::clamp(cfg_.max_batch, 1, kernels_q4::k_max_batch)
                     : 1;
    state_->num_slots = num_slots_;
    state_->dummy_slot = num_slots_;
    const bool solo_tree_cap = (!is_tp() && specs.size() == 1);
    state_->max_decode_rows = std::max(max_batch_bucket(num_slots_) * k_max_decode_m,
                                       solo_tree_cap ? k_max_solo_tree_nodes : k_max_decode_m);
    state_->slots.resize(static_cast<std::size_t>(num_slots_));
    batch_draft_policy_.configure(false);

    const int iv = full_interval(model_);
    state_->stages.resize(specs.size());
    std::vector<Stream> streams;
    streams.reserve(specs.size());
    for (std::size_t s = 0; s < specs.size(); ++s) {
        StageState& st = state_->stages[s];
        st.stage_idx = static_cast<int>(s);
        st.spec = specs[s];
        st.front = specs[s].front;
        st.head = specs[s].head;
        if (st.head) state_->head_stage_idx = static_cast<int>(s);
        for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
            (is_full_attn(il, iv) ? st.full_layers : st.gdn_layers).push_back(il);
        }
        const cuda::ScopedDevice guard(st.spec.device);
        st.stream = cuda::OwnedStream::create(true);
        st.graphs = std::make_unique<model::GraphCache<GraphKey, std::monostate, 320>>();
        st.solo_mega_graphs =
            std::make_unique<model::GraphCache<SoloMegaGraphKey, std::monostate, 128>>();
        st.solo_qsa_commit_graphs =
            std::make_unique<model::GraphCache<QsaTreeCommitKey, std::monostate, 64>>();
        streams.push_back(st.stream.get());
    }

    if (is_tp()) {
        cuda::AllReduceOptions aro{};
        const int max_chunk =
            std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, k_max_prefill_chunk));
        aro.max_rows = std::max(k_max_decode_m, max_chunk);
        aro.hidden = model_.hidden;
        if (cfg_.allreduce == AllReduceMode::bounce) {
            aro.backend = cuda::AllReduceBackend::host_bounce;
            aro.allow_fallback = false;
        } else if (cfg_.allreduce == AllReduceMode::direct) {
            aro.backend = cuda::AllReduceBackend::direct_p2p;
            aro.allow_fallback = false;
        } else {
            aro.backend = cuda::AllReduceBackend::direct_p2p;
            aro.allow_fallback = true;
        }
        std::vector<int> tp_devs;
        tp_devs.reserve(specs.size());
        for (const StageSpec& sp : specs) tp_devs.push_back(sp.device);
        ar_ = cuda::AllReduce::create(tp_devs, aro);
        tp_pool_.start(static_cast<int>(specs.size()));
    } else {
        for (std::size_t s = 0; s + 1 < specs.size(); ++s) {
            links_.emplace_back(specs[s].device, specs[s + 1].device);
        }
    }

    weights_ = load_weights(cfg_, model_, specs, streams);
    if (is_sharded_head()) {
        const cuda::PeerMode peer_mode =
            ar_.is_p2p() ? cuda::PeerMode::direct : cuda::PeerMode::bounce;
        const std::size_t logit_slot_bytes = std::max(
            cuda::PeerLink::k_default_slot_bytes,
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(head_vocab_loc()) *
                sizeof(float));
        tp_logit_links_.reserve(specs.size() - 1u);
        for (std::size_t r = 1; r < specs.size(); ++r) {
            tp_logit_links_.emplace_back(specs[r].device, specs[0].device, logit_slot_bytes,
                                         peer_mode);
        }
        init_sharded_unembed();
    }
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->stages[0].layers[static_cast<std::size_t>(model_.ple_layer_idx)]
                          .ple.valid();

    if (!cfg_.vision_disabled) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            const cuda::ScopedDevice guard(state_->front().spec.device);
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision,
                                                      state_->front().stream.get());
            if (is_tp()) {
                vision_links_.reserve(specs.size() - 1u);
                for (std::size_t r = 1; r < specs.size(); ++r) {
                    vision_links_.emplace_back(specs[0].device, specs[r].device);
                }
            }
        }
    }
    plan_segments();

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    ps.l2_hints.hit(paths.l2_hints == gpu::L2HintMode::evict_first,
                    cfg_.facts.has_l2_evict_first ? "disabled by profile"
                                                  : "requires sm_80+ & CUDA 12.4+",
                    false);
    const LayerWeights& first_lw =
        weights_->stages[0].layers[static_cast<std::size_t>(state_->stages[0].spec.layer_begin)];
    auto is_ampere_int8_dense = [](const weights::Dense& w) noexcept {
        switch (w.format) {
            case weights::DenseFormat::int8:
            case weights::DenseFormat::q4_0:
            case weights::DenseFormat::q5_0:
            case weights::DenseFormat::q8_0:
            case weights::DenseFormat::iq4_nl:
            case weights::DenseFormat::mxfp4:
            case weights::DenseFormat::q4_k:
            case weights::DenseFormat::q5_k:
            case weights::DenseFormat::q6_k:
            case weights::DenseFormat::iq4_xs:
                return w.data != nullptr;
            default:
                return false;
        }
    };
    const weights::Dense& first_hc_down =
        first_lw.hc_attn.has_merged_down_inject() ? first_lw.hc_attn.down_inject
                                                  : first_lw.hc_attn.down;
    const bool ampere_int8_pin =
        (cfg_.facts.cc() == 80 || cfg_.facts.cc() == 86) && !cfg_.facts.has_fp8 &&
        (is_ampere_int8_dense(first_hc_down) || is_ampere_int8_dense(first_lw.gdn.out) ||
         is_ampere_int8_dense(first_lw.qsa.o));
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo ||
                                ampere_int8_pin,
                            "heuristic cuBLASLt", false);
    const kernels::moe::Shape loc_shape = kernels::moe::Shape::from(local_model_);
    const bool q8_split_mma =
        first_lw.moe.experts.w13_format == weights::ExpertFormat::q8_0 &&
        first_lw.moe.experts.w13_scale != nullptr &&
        first_lw.moe.experts.w2_format == weights::ExpertFormat::q8_0 &&
        first_lw.moe.experts.w2_scale != nullptr &&
        kernels::moe::wgemm_q8_supported(first_lw.moe.experts.w13_format,
                                         first_lw.moe.experts.gate_up, true, cfg_.facts,
                                         loc_shape);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || q8_split_mma,
                   "bf16 dequant MMA", false);
}

void Qwen4Runtime::drain_all() noexcept {
    if (!state_) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    for (StageState& st : state_->stages) {
        (void)cudaSetDevice(st.spec.device);
        if (st.ple_copy_stream) cuda::drain_teardown(st.ple_copy_stream.get());
        if (st.aux_stream) cuda::drain_teardown(st.aux_stream.get());
        if (st.stream) cuda::drain_teardown(st.stream.get());
    }
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::clear_graphs() noexcept {
    if (!state_) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    for (StageState& st : state_->stages) {
        (void)cudaSetDevice(st.spec.device);
        if (st.graphs) st.graphs->clear();
        if (st.solo_mega_graphs) st.solo_mega_graphs->clear();
        if (st.solo_qsa_commit_graphs) st.solo_qsa_commit_graphs->clear();
    }
    if (is_sharded_head()) {
        const std::size_t n = std::min(state_->stages.size(), sharded_unembed_.graphs.size());
        for (std::size_t r = 0; r < n; ++r) {
            if (!sharded_unembed_.graphs[r]) continue;
            (void)cudaSetDevice(state_->stages[r].spec.device);
            sharded_unembed_.graphs[r]->clear();
        }
    }
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::check_allreduce() const {
    if (ar_) ar_.check();
}

void Qwen4Runtime::require_valid_slot(int slot, const char* fn) const {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error(std::string(fn) + ": slot out of range");
    }
}

void Qwen4Runtime::sync_slot0_to_legacy() noexcept {
    if (!state_ || state_->slots.empty()) return;
    const SlotState& s0 = state_->slots[0];
    state_->token_history = s0.token_history;
    state_->ckpt_token_history = s0.ckpt_token_history;
    state_->cur_pos = s0.cur_pos;
    state_->sealed_blocks = s0.sealed_blocks;
    state_->ckpt_pos = s0.ckpt_pos;
    state_->rope_pos_delta = s0.rope_pos_delta;
    state_->ckpt_rope_pos_delta = s0.ckpt_rope_pos_delta;
    state_->ckpt_meta_dirty = s0.ckpt_meta_dirty;
}

void Qwen4Runtime::sync_legacy_to_slot0() noexcept {
    if (!state_ || state_->slots.empty()) return;
    SlotState& s0 = state_->slots[0];
    s0.token_history = state_->token_history;
    s0.ckpt_token_history = state_->ckpt_token_history;
    s0.cur_pos = state_->cur_pos;
    s0.sealed_blocks = state_->sealed_blocks;
    s0.ckpt_pos = state_->ckpt_pos;
    s0.rope_pos_delta = state_->rope_pos_delta;
    s0.ckpt_rope_pos_delta = state_->ckpt_rope_pos_delta;
    s0.ckpt_meta_dirty = state_->ckpt_meta_dirty;
    const int n = static_cast<int>(s0.token_history.size());
    s0.prev_tokens_len = std::min(n, 2);
    s0.prev_tokens = {0, 0};
    for (int i = 0; i < s0.prev_tokens_len; ++i) {
        s0.prev_tokens[static_cast<std::size_t>(i)] =
            s0.token_history[static_cast<std::size_t>(n - s0.prev_tokens_len + i)];
    }
    const int cn = static_cast<int>(s0.ckpt_token_history.size());
    s0.ckpt_prev_tokens_len = std::min(cn, 2);
    s0.ckpt_prev_tokens = {0, 0};
    for (int i = 0; i < s0.ckpt_prev_tokens_len; ++i) {
        s0.ckpt_prev_tokens[static_cast<std::size_t>(i)] =
            s0.ckpt_token_history[static_cast<std::size_t>(cn - s0.ckpt_prev_tokens_len + i)];
    }
}

bool Qwen4Runtime::supports_continuous_batch() const noexcept {
    return state_ != nullptr && state_->stages.size() == 1 && !is_tp();
}

std::size_t Qwen4Runtime::multi_slot_overhead_bytes(int slots) const noexcept {
    if (slots <= 1 || !supports_continuous_batch()) return 0;
    const int eff_slots = std::clamp(slots, 1, kernels_q4::k_max_batch);
    if (eff_slots <= 1) return 0;
    const std::size_t extra_slots = static_cast<std::size_t>(eff_slots - 1);
    const int max_b_bucket = max_batch_bucket(eff_slots);
    const int m_max = max_b_bucket * k_max_decode_m;
    const std::size_t delta_m = static_cast<std::size_t>(m_max - k_max_decode_m);
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const std::size_t hc_dim = static_cast<std::size_t>(hc_count * model_.hidden);
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const bool spec_enabled = (drafter_ != nullptr || cfg_.enable_spec);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t nf = static_cast<std::size_t>(state_->num_full);
    const std::size_t ng = static_cast<std::size_t>(state_->num_gdn);
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);

    const std::size_t gdn_live_b =
        ng * (gdn_conv_layer_elems(local_model_) + gdn_rec_layer_elems(local_model_)) *
        sizeof(float);
    const std::size_t ple_live_b = state_->has_ple ? ple_conv_state_bytes(model_) : 0;

    std::size_t snap_slot_b = 0;
    std::size_t gdn_ver_delta_b = 0;
    if (spec_enabled) {
        const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
        const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
        const int gdn_hd =
            local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
        const std::size_t qkv_dim =
            static_cast<std::size_t>(2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd);
        snap_slot_b += ng * static_cast<std::size_t>(k_max_decode_m) *
                       gdn_conv_layer_elems(local_model_) * sizeof(float);
        snap_slot_b += nf * static_cast<std::size_t>(k_max_decode_m) * tail_b;
        if (state_->has_ple) {
            snap_slot_b +=
                static_cast<std::size_t>(k_max_decode_m) * ple_conv_state_bytes(model_);
        }
        gdn_ver_delta_b += 2u * ng * delta_m * qkv_dim * sizeof(__nv_bfloat16);
        const std::size_t a_off_max = gdn_ver_ba_a_offset(gdn_vh, m_max);
        const std::size_t a_off_1 = gdn_ver_ba_a_offset(gdn_vh, k_max_decode_m);
        gdn_ver_delta_b += ng * 2 * (a_off_max - a_off_1) * sizeof(__nv_bfloat16);
        if (num_taps_ > 0) {
            gdn_ver_delta_b += static_cast<std::size_t>(m_max) * static_cast<std::size_t>(num_taps_) *
                               static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        }
    }

    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(local_model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(local_model_) : 0;
    const std::size_t ckpt_slot_b =
        gdn_live_b + ple_live_b + nf * tail_b +
        static_cast<std::size_t>(model_.vocab_size) * sizeof(float) + sizeof(CheckpointMeta) +
        nf * 2 * (sb + wb);
    const std::size_t first_logits_b =
        static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t penalty_b =
        static_cast<std::size_t>(model_.vocab_size) * sizeof(uint32_t);
    const std::size_t verify_resid_b =
        spec_enabled ? kernels::head::verify_resid_bytes(model_.vocab_size) : 0;

    std::size_t io_delta_b = 0;
    io_delta_b += sizeof(BatchInputStageSlot) + sizeof(BatchCommitStageSlot);
    io_delta_b += delta_m * sizeof(int32_t);
    io_delta_b += delta_m * static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16);
    io_delta_b += delta_m * hc_dim * sizeof(__nv_bfloat16);
    io_delta_b += delta_m * static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    io_delta_b += first_logits_b + first_logits_b;
    io_delta_b += delta_m * sizeof(int32_t);
    io_delta_b += (static_cast<std::size_t>(kernels_q4::k_max_batch) - 1u) *
                  sizeof(kernels::head::AcceptResult);
    if (spec_enabled) {
        const std::size_t vp_max = kernels::head::verify_probs_bytes(m_max, model_.vocab_size);
        const std::size_t vp_1 =
            kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size);
        if (vp_max > vp_1) io_delta_b += (vp_max - vp_1);
    }
    io_delta_b += delta_m * sizeof(int32_t);
    if (num_taps_ > 0) {
        io_delta_b += delta_m * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    }
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = std::max(k_idx_top_blocks, idx_budget / ratio);
    const std::size_t union_max = kernels::attn::gqa_batch_sparse_union_scratch_bytes(
        max_b_bucket, k_max_decode_m, top_blocks);
    const std::size_t union_1 = std::size_t{32} << 10;
    if (union_max > union_1) io_delta_b += (union_max - union_1);

    const kernels::moe::Shape loc_mshape = kernels::moe::Shape::from(local_model_);
    const auto mwb_max = kernels::moe::workspace_bytes(
        cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, m_max, loc_mshape);
    const auto mwb_1 = kernels::moe::workspace_bytes(
        cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, 0, loc_mshape);
    if (mwb_max.scratch_bytes > mwb_1.scratch_bytes) {
        io_delta_b += (mwb_max.scratch_bytes - mwb_1.scratch_bytes);
    }
    const auto rwb_max = kernels::dense::workspace_bytes(
        cfg_.facts, cfg_.profile.precision.paths, m_max, loc_mshape.experts);
    const auto rwb_1 = kernels::dense::workspace_bytes(
        cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, loc_mshape.experts);
    if (rwb_max.scratch_bytes > rwb_1.scratch_bytes) {
        io_delta_b += (rwb_max.scratch_bytes - rwb_1.scratch_bytes);
    }

    const int dummy_ctx = sealed ? kv::k_seal_block_tokens : std::max(16, ratio);
    const std::size_t dummy_b =
        kv_cache_bytes(fmt, dummy_ctx, local_model_) + qsa_index_bytes(dummy_ctx, local_model_) +
        gdn_live_b + ple_live_b + snap_slot_b;
    const std::size_t ple_prefill_dev_b = state_->has_ple ? (2u * k_max_ple_ring_bytes) : 0;

    const int q_heads = local_model_.q_heads > 0 ? local_model_.q_heads : k_q_heads;
    const int kv_heads = local_model_.kv_heads > 0 ? local_model_.kv_heads : k_kv_heads;
    const int head_dim = local_model_.head_dim > 0 ? local_model_.head_dim : k_head_dim;
    const kernels::attn::GqaShape gshape{q_heads, kv_heads, head_dim};
    const std::size_t formula_decode_scratch_delta =
        delta_m * (hc_dim * 4 * sizeof(__nv_bfloat16) +
                   static_cast<std::size_t>(q_heads * head_dim * 4) * sizeof(__nv_bfloat16) +
                   static_cast<std::size_t>(top_blocks) * sizeof(int32_t) +
                   static_cast<std::size_t>(16384) * sizeof(float)) +
        kernels::attn::gqa_batch_decode_scratch_bytes(max_b_bucket, k_max_decode_m, gshape);
    std::size_t measured_decode_scratch_delta = 0;
    try {
        const StageState& st0 = state_->stages[0];
        auto measure_for = [&](int bucket_cap) {
            std::size_t peak = 0;
            for (const DecodeSegment& seg : segments_) {
                if (seg.stage != st0.stage_idx) continue;
                auto run_m = [&](int m_tokens, int b_bucket, bool snaps, bool sparse) {
                    nn::Ctx m = nn::Ctx::measure();
                    emit_decode_segment(m, st0, seg, m_tokens, snaps, sparse,
                                        sparse ? state_->max_qsa_blocks : 0, b_bucket);
                    peak = std::max(peak, m.total_bytes());
                };
                for (const bool sparse : {false, true}) {
                    run_m(1, 0, false, sparse);
                    run_m(k_max_decode_m, 0, false, sparse);
                    if (spec_enabled) run_m(k_max_decode_m, 0, true, sparse);
                    for (const int b : {1, 2, 3, 4, 8}) {
                        if (b > bucket_cap) break;
                        for (const int ms : {1, 2, 4, 8}) {
                            if (ms > k_max_decode_m) break;
                            run_m(b * ms, b, false, sparse);
                            if (spec_enabled) run_m(b * ms, b, true, sparse);
                        }
                    }
                }
            }
            return peak;
        };
        const std::size_t s1 = measure_for(1);
        const std::size_t smax = measure_for(max_b_bucket);
        const std::size_t qsa_pad =
            state_->max_qsa_blocks > 0 ? 0 : (delta_m * static_cast<std::size_t>(16384) * sizeof(float));
        measured_decode_scratch_delta = (smax > s1 ? (smax - s1) : 0) + qsa_pad;
    } catch (...) {
        measured_decode_scratch_delta = 0;
    }
    const std::size_t decode_scratch_delta =
        std::max(formula_decode_scratch_delta, measured_decode_scratch_delta);

    return extra_slots * (gdn_live_b + ple_live_b + snap_slot_b + ckpt_slot_b + first_logits_b +
                          penalty_b + verify_resid_b) +
           gdn_ver_delta_b + io_delta_b + dummy_b + ple_prefill_dev_b + decode_scratch_delta;
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    if (state_) state_->ple_prefetch.shutdown();
    tp_pool_.shutdown();
    drain_all();
    clear_graphs();
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (state_) {
        if (!state_->stages.empty()) {
            (void)cudaSetDevice(state_->head().spec.device);
            state_->pruned_head.reset();
        }
        for (StageState& st : state_->stages) {
            (void)cudaSetDevice(st.spec.device);
            if (st.stream) cuda::clear_l2_access_window(st.stream.get());
            if (st.aux_stream) cuda::clear_l2_access_window(st.aux_stream.get());
            st.l2_persist_partition.reset();
        }
        const std::size_t n = std::min(state_->stages.size(), sharded_unembed_.buf.size());
        for (std::size_t r = 0; r < n; ++r) {
            (void)cudaSetDevice(state_->stages[r].spec.device);
            sharded_unembed_.buf[r] = cuda::DeviceBuffer{};
        }
    }
    if (state_ && !state_->stages.empty()) {
        (void)cudaSetDevice(state_->front().spec.device);
    }
    vision_.reset();
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::plan_segments() {
    segments_.clear();
    ple_split_segment_ = -1;
    const int split =
        (state_->has_ple && !has_ple_uva() && model_.ple_layer_idx > 0) ? model_.ple_layer_idx : 0;
    const std::size_t n_seg_stages = is_tp() ? std::size_t{1} : state_->stages.size();
    for (std::size_t s = 0; s < n_seg_stages; ++s) {
        const StageSpec& sp = state_->stages[s].spec;
        const int stage = static_cast<int>(s);
        if (s == 0 && split > sp.layer_begin && split < sp.layer_end) {
            segments_.push_back(DecodeSegment{stage, sp.layer_begin, split, false, false});
            ple_split_segment_ = static_cast<int>(segments_.size()) - 1;
            segments_.push_back(DecodeSegment{stage, split, sp.layer_end, false, false});
        } else {
            segments_.push_back(DecodeSegment{stage, sp.layer_begin, sp.layer_end, false, false});
            if (s == 0 && split == sp.layer_end) {
                ple_split_segment_ = static_cast<int>(segments_.size()) - 1;
            }
        }
    }
    segments_.front().first = true;
    segments_.back().last = true;
}

std::vector<DeviceShare> Qwen4Runtime::device_shares() const {
    std::vector<DeviceShare> out;
    if (is_tp()) {
        const double kv_share = static_cast<double>(local_model_.kv_heads) /
                                static_cast<double>(std::max(1, model_.kv_heads));
        for (const StageState& st : state_->stages) {
            out.push_back(DeviceShare{st.spec.device, kv_share});
        }
        return out;
    }
    const int total = std::max(1, state_->num_full);
    for (const StageState& st : state_->stages) {
        out.push_back(DeviceShare{st.spec.device,
                                  static_cast<double>(std::max(1, st.num_full())) /
                                      static_cast<double>(total)});
    }
    return out;
}

void Qwen4Runtime::sharded_unembed_thunk(const void* ctx, const void* pred_hidden_bf16_dev,
                                         int rows, int valid_vocab, int top_k,
                                         float output_multiplier, float pre_cap,
                                         int32_t* cand_ids_out, float* unary_logits_out,
                                         Stream stream, bool use_graph) {
    static_cast<const Qwen4Runtime*>(ctx)->sharded_unembed_topk(
        pred_hidden_bf16_dev, rows, valid_vocab, top_k, output_multiplier, pre_cap, cand_ids_out,
        unary_logits_out, stream, use_graph);
}

void Qwen4Runtime::init_sharded_unembed() {
    const int tp = tp_size();
    SEPPIA_CHECK(is_sharded_head() && (tp == 2 || tp == 4) &&
                     state_->stages.size() == static_cast<std::size_t>(tp),
                 "qwen4::init_sharded_unembed: requires sharded TP head");
    ShardedUnembedState& su = sharded_unembed_;
    su.max_rows = k_max_decode_m;
    su.max_top_k = dflash2::k_max_top_k;
    su.vocab_loc = head_vocab_loc();
    su.max_blocks = std::max(kernels::dense::gemv_topk_blocks(su.vocab_loc),
                             dflash2::k_topk_chunks);

    const std::size_t stage_elems = static_cast<std::size_t>(su.max_rows) *
                                    static_cast<std::size_t>(su.max_blocks) *
                                    static_cast<std::size_t>(su.max_top_k);
    const std::size_t local_elems =
        static_cast<std::size_t>(su.max_rows) * static_cast<std::size_t>(su.max_top_k);
    const auto tp_u = static_cast<std::size_t>(tp);
    const std::size_t n_peers = tp_u - 1u;

    for (int r = 0; r < tp; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const cuda::ScopedDevice guard(state_->stages[ru].spec.device);
        const weights::Dense& lw = weights_->stages[ru].lm_head;
        const bool need_fb = !kernels::dense::supports_gemv_topk(lw, 1, 1);

        ArenaPack b;
        const std::size_t o_sv = b.add("su_sv", stage_elems * sizeof(float), k_align);
        const std::size_t o_si = b.add("su_si", stage_elems * sizeof(int32_t), k_align);
        const std::size_t o_lv = b.add("su_lv", local_elems * sizeof(float), k_align);
        const std::size_t o_li = b.add("su_li", local_elems * sizeof(int32_t), k_align);
        const std::size_t o_recv =
            (r > 0) ? b.add("su_recv",
                            static_cast<std::size_t>(su.max_rows) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16),
                            k_align)
                    : 0;
        const std::size_t o_pair =
            b.add("su_pair", (r == 0 ? n_peers : std::size_t{1}) * local_elems *
                                 sizeof(kernels_q4::ValId),
                  k_align);
        const std::size_t o_mv =
            (r == 0) ? b.add("su_mv", tp_u * local_elems * sizeof(float), k_align) : 0;
        const std::size_t o_mi =
            (r == 0) ? b.add("su_mi", tp_u * local_elems * sizeof(int32_t), k_align) : 0;
        const std::size_t o_fb =
            need_fb ? b.add("su_fb",
                            static_cast<std::size_t>(su.max_rows) *
                                static_cast<std::size_t>(su.vocab_loc) * sizeof(float),
                            k_align)
                    : 0;

        su.buf[ru] = cuda::DeviceBuffer(b.finish());
        auto* base = static_cast<std::byte*>(su.buf[ru].data());
        su.stage_vals[ru] = reinterpret_cast<float*>(base + o_sv);
        su.stage_ids[ru] = reinterpret_cast<int32_t*>(base + o_si);
        su.local_vals[ru] = reinterpret_cast<float*>(base + o_lv);
        su.local_ids[ru] = reinterpret_cast<int32_t*>(base + o_li);
        if (r == 0) {
            su.peer_buf0 = reinterpret_cast<kernels_q4::ValId*>(base + o_pair);
            su.merge_vals0 = reinterpret_cast<float*>(base + o_mv);
            su.merge_ids0 = reinterpret_cast<int32_t*>(base + o_mi);
            su.recv_hidden[0] = nullptr;
            su.send_buf[0] = nullptr;
        } else {
            su.recv_hidden[ru] = reinterpret_cast<__nv_bfloat16*>(base + o_recv);
            su.send_buf[ru] = reinterpret_cast<kernels_q4::ValId*>(base + o_pair);
        }
        su.fallback_logits[ru] = need_fb ? reinterpret_cast<float*>(base + o_fb) : nullptr;
        su.graphs[ru] =
            std::make_unique<model::GraphCache<ShardedUnembedKey, std::monostate, 16>>();
    }
}

void Qwen4Runtime::sharded_unembed_topk(const void* pred_hidden_bf16_dev, int rows, int valid_vocab,
                                        int top_k, float output_multiplier, float pre_cap,
                                        int32_t* cand_ids_out, float* unary_logits_out,
                                        Stream stream, bool use_graph) const {
    const int tp = tp_size();
    SEPPIA_CHECK(is_sharded_head() && (tp == 2 || tp == 4) &&
                     state_->stages.size() == static_cast<std::size_t>(tp),
                 "qwen4::sharded_unembed_topk: requires sharded TP head");
    ShardedUnembedState& su = sharded_unembed_;
    SEPPIA_CHECK(pred_hidden_bf16_dev != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "qwen4::sharded_unembed_topk: null argument");
    SEPPIA_CHECK(rows >= 1 && rows <= su.max_rows && top_k >= 1 && top_k <= su.max_top_k,
                 "qwen4::sharded_unembed_topk: invalid rows or top_k");
    SEPPIA_CHECK(valid_vocab >= top_k && valid_vocab <= model_.vocab_size,
                 "qwen4::sharded_unembed_topk: invalid valid_vocab");

    const int hidden = model_.hidden;
    const int vocab_loc = su.vocab_loc;
    const std::size_t hidden_bytes = static_cast<std::size_t>(rows) *
                                     static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    const std::size_t pair_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k) * sizeof(kernels_q4::ValId);
    SEPPIA_CHECK(hidden_bytes <= cuda::k_allreduce_small_max_bytes &&
                     pair_bytes <= cuda::k_allreduce_small_max_bytes,
                 "qwen4::sharded_unembed_topk: payload exceeds small mailbox capacity");

    auto run_rank_topk = [&](int r, const void* x_dev, const weights::Dense& w, int valid_r,
                             Stream s) {
        const auto ru = static_cast<std::size_t>(r);
        const int32_t row_off = r * vocab_loc;
        if (valid_r <= 0) {
            if (r > 0) kernels_q4::fill_empty_val_id(su.send_buf[ru], rows * top_k, s);
            return;
        }
        if (kernels::dense::supports_gemv_topk(w, rows, top_k)) {
            const int n_blocks = kernels::dense::gemv_topk_blocks(valid_r);
            kernels::dense::gemv_topk(x_dev, rows, hidden, w, valid_r, top_k, su.stage_vals[ru],
                                      su.stage_ids[ru], cfg_.facts, cfg_.profile.precision.paths, s,
                                      row_off, nullptr);
            dflash2::kernels::topk_merge(su.stage_vals[ru], su.stage_ids[ru], rows, n_blocks, top_k,
                                         1.0f, 0.0f, su.local_ids[ru], su.local_vals[ru], s);
            if (r > 0) {
                kernels_q4::pack_val_id(su.local_vals[ru], su.local_ids[ru], su.send_buf[ru],
                                        rows * top_k, s, 0);
            }
            return;
        }
        SEPPIA_CHECK(su.fallback_logits[ru] != nullptr && kernels::dense::supports_gemv(w, rows),
                     "qwen4::sharded_unembed_topk: unsupported fallback lm_head");
        kernels::dense::gemv(x_dev, rows, hidden, w, su.fallback_logits[ru], cfg_.facts,
                             cfg_.profile.precision.paths, s);
        dflash2::kernels::topk_candidates(su.fallback_logits[ru], rows, valid_r, vocab_loc, top_k,
                                          1.0f, 0.0f, su.stage_vals[ru], su.stage_ids[ru],
                                          su.local_ids[ru], su.local_vals[ru], s);
        if (r > 0) {
            kernels_q4::pack_val_id(su.local_vals[ru], su.local_ids[ru], su.send_buf[ru],
                                    rows * top_k, s, row_off);
        }
    };

    auto emit_rank = [&](int r, Stream s) {
        const auto ru = static_cast<std::size_t>(r);
        const int valid_r = std::clamp(valid_vocab - r * vocab_loc, 0, vocab_loc);
        const weights::Dense& wr = weights_->stages[ru].lm_head;
        if (r == 0) {
            ar_.broadcast_from_rank0(0, pred_hidden_bf16_dev, nullptr, hidden_bytes, s);
            run_rank_topk(0, pred_hidden_bf16_dev, wr, valid_r, s);
            ar_.gather_to_rank0(0, nullptr, su.peer_buf0, pair_bytes, s);
            kernels_q4::pack_topk_chunks(su.local_vals[0], su.local_ids[0], su.peer_buf0, tp,
                                         su.merge_vals0, su.merge_ids0, rows, top_k, s);
            dflash2::kernels::topk_merge(su.merge_vals0, su.merge_ids0, rows, tp, top_k,
                                         output_multiplier, pre_cap, cand_ids_out, unary_logits_out,
                                         s);
        } else {
            ar_.broadcast_from_rank0(r, nullptr, su.recv_hidden[ru], hidden_bytes, s);
            run_rank_topk(r, su.recv_hidden[ru], wr, valid_r, s);
            ar_.gather_to_rank0(r, su.send_buf[ru], nullptr, pair_bytes, s);
        }
    };

    const bool capture = use_graph && graphs_enabled_;
    if (!capture) {
        tp_pool_.run_all(tp, [&](int r) {
            const auto ru = static_cast<std::size_t>(r);
            const StageState& st = state_->stages[ru];
            const cuda::ScopedDevice guard(st.spec.device);
            emit_rank(r, r == 0 ? stream : st.stream.get());
        });
        return;
    }

    uint32_t mult_bits = 0;
    uint32_t cap_bits = 0;
    std::memcpy(&mult_bits, &output_multiplier, sizeof(mult_bits));
    std::memcpy(&cap_bits, &pre_cap, sizeof(cap_bits));
    const ShardedUnembedKey key{
        .pred_hidden = pred_hidden_bf16_dev,
        .cand_ids = cand_ids_out,
        .unary_logits = unary_logits_out,
        .stream0 = stream,
        .rows = rows,
        .valid_vocab = valid_vocab,
        .top_k = top_k,
        .mult_bits = mult_bits,
        .cap_bits = cap_bits,
    };

    std::atomic<bool> graph_fallback{false};
    tp_pool_.run_all(tp, [&](int r) {
        const auto ru = static_cast<std::size_t>(r);
        const StageState& st = state_->stages[ru];
        const Stream sr = (r == 0) ? stream : st.stream.get();
        const cuda::ScopedDevice guard(st.spec.device);
        kernels::dense::ensure_q8_scratch(sr);
        auto emit = [&] { emit_rank(r, sr); };
        const auto res = model::capture_or_replay(*su.graphs[ru], key, sr, emit);
        if (res.status == model::GraphReplay::fallback) {
            perf::state().note("sharded_unembed_graph_fallback",
                               res.error ? res.error : "sharded unembed graph capture failed");
            graph_fallback.store(true, std::memory_order_relaxed);
            emit();
        }
    });
    if (graph_fallback.load(std::memory_order_relaxed)) {
        perf::state().spec_graph.hit(false, "sharded_unembed_graph_fallback");
    }
}

void Qwen4Runtime::sharded_lm_head_logits(const __nv_bfloat16* final_h_rank0, int rows,
                                          float* dst_logits_rank0, Stream stream) const {
    const int tp = tp_size();
    SEPPIA_CHECK(is_sharded_head() && (tp == 2 || tp == 4) &&
                     state_->stages.size() == static_cast<std::size_t>(tp) &&
                     tp_logit_links_.size() == static_cast<std::size_t>(tp - 1),
                 "qwen4::sharded_lm_head_logits: requires sharded TP head");
    SEPPIA_CHECK(final_h_rank0 != nullptr && dst_logits_rank0 != nullptr && rows >= 1 &&
                     rows <= k_max_decode_m,
                 "qwen4::sharded_lm_head_logits: invalid arguments");
    const int vocab_loc = head_vocab_loc();
    const std::size_t hidden_bytes = static_cast<std::size_t>(rows) *
                                     static_cast<std::size_t>(model_.hidden) *
                                     sizeof(__nv_bfloat16);
    const StageState& st0 = state_->stages[0];
    float* const shard0_dst = (rows == 1) ? dst_logits_rank0 : st0.dev_logits_shard;

    tp_pool_.run_all(tp, [&](int r) {
        const auto ru = static_cast<std::size_t>(r);
        const StageState& st = state_->stages[ru];
        const Stream sr = (r == 0) ? stream : st.stream.get();
        const cuda::ScopedDevice guard(st.spec.device);
        nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), sr);
        if (r == 0) {
            ar_.broadcast_from_rank0(0, final_h_rank0, nullptr, hidden_bytes, sr);
            make_stage_lm_head(0).forward(c, {final_h_rank0, rows, model_.hidden},
                                          {shard0_dst, rows, vocab_loc});
        } else {
            ar_.broadcast_from_rank0(r, nullptr, sharded_unembed_.recv_hidden[ru], hidden_bytes,
                                     sr);
            make_stage_lm_head(r).forward(c, {sharded_unembed_.recv_hidden[ru], rows, model_.hidden},
                                          {st.dev_logits_shard, rows, vocab_loc});
        }
    });

    const std::size_t shard_elems =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab_loc);
    const std::size_t shard_bytes = shard_elems * sizeof(float);
    if (rows == 1) {
        for (int r = 1; r < tp; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const StageState& st = state_->stages[ru];
            tp_logit_links_[ru - 1u].copy(st.dev_logits_shard,
                                          dst_logits_rank0 + ru * static_cast<std::size_t>(vocab_loc),
                                          shard_bytes, st.stream.get(), stream);
        }
    } else {
        for (int r = 1; r < tp; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const StageState& st = state_->stages[ru];
            tp_logit_links_[ru - 1u].copy(st.dev_logits_shard,
                                          state_->dev_logits_peer + (ru - 1u) * shard_elems,
                                          shard_bytes, st.stream.get(), stream);
        }
        const cuda::ScopedDevice guard(st0.spec.device);
        kernels_q4::interleave_logit_shards(shard0_dst, state_->dev_logits_peer, tp,
                                            dst_logits_rank0, rows, vocab_loc, stream);
    }
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->head_embed.data != nullptr ? weights_->head_embed : weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.embed_on_host = weights_->embed_on_host;
        if (is_sharded_head()) {
            sw.sharded_unembed =
                draft::ShardedUnembedTopk{this, &Qwen4Runtime::sharded_unembed_thunk};
        }
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    const cuda::ScopedDevice guard(state_->head().spec.device);
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    clear_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        const int head_begin = state_->head().spec.layer_begin;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            SEPPIA_CHECK(layer_id + 1 >= head_begin,
                         "qwen4::bind_drafter: tap layer is produced before the head stage");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_stage_state(StageState& st, int ctx_tokens) {
    const cuda::ScopedDevice guard(st.spec.device);
    for (std::size_t i = 0; i < st.input_h2d_done.size(); ++i) {
        if (st.input_h2d_in_flight[i] && st.input_h2d_done[i]) {
            st.input_h2d_done[i].sync();
        }
        st.input_h2d_done[i] = cuda::Event::create();
        st.input_h2d_in_flight[i] = false;
    }
    for (std::size_t i = 0; i < st.batch_input_h2d_done.size(); ++i) {
        if (st.batch_input_h2d_in_flight[i] && st.batch_input_h2d_done[i]) {
            st.batch_input_h2d_done[i].sync();
        }
        st.batch_input_h2d_done[i] = cuda::Event::create();
        st.batch_input_h2d_in_flight[i] = false;
    }
    for (std::size_t i = 0; i < st.batch_commit_h2d_done.size(); ++i) {
        if (st.batch_commit_h2d_in_flight[i] && st.batch_commit_h2d_done[i]) {
            st.batch_commit_h2d_done[i].sync();
        }
        st.batch_commit_h2d_done[i] = cuda::Event::create();
        st.batch_commit_h2d_in_flight[i] = false;
    }
    for (std::size_t i = 0; i < st.solo_tree_h2d_done.size(); ++i) {
        if (st.solo_tree_h2d_in_flight[i] && st.solo_tree_h2d_done[i]) {
            st.solo_tree_h2d_done[i].sync();
        }
        st.solo_tree_h2d_done[i] = cuda::Event::create();
        st.solo_tree_h2d_in_flight[i] = false;
    }
    for (std::size_t i = 0; i < st.batch_tree_h2d_done.size(); ++i) {
        if (st.batch_tree_h2d_in_flight[i] && st.batch_tree_h2d_done[i]) {
            st.batch_tree_h2d_done[i].sync();
        }
        st.batch_tree_h2d_done[i] = cuda::Event::create();
        st.batch_tree_h2d_in_flight[i] = false;
    }
    for (std::size_t i = 0; i < st.batch_tree_commit_h2d_done.size(); ++i) {
        if (st.batch_tree_commit_h2d_in_flight[i] && st.batch_tree_commit_h2d_done[i]) {
            st.batch_tree_commit_h2d_done[i].sync();
        }
        st.batch_tree_commit_h2d_done[i] = cuda::Event::create();
        st.batch_tree_commit_h2d_in_flight[i] = false;
    }
    if (st.solo_flush_h2d_in_flight && st.solo_flush_h2d_done) {
        st.solo_flush_h2d_done.sync();
    }
    st.solo_flush_h2d_done = cuda::Event::create();
    st.solo_flush_h2d_in_flight = false;
    if (st.penalty_h2d_in_flight && st.penalty_h2d_done) {
        st.penalty_h2d_done.sync();
    }
    st.penalty_h2d_done = cuda::Event::create();
    st.penalty_h2d_in_flight = false;
    if (!st.aux_stream) st.aux_stream = cuda::OwnedStream::create(true);
    if (!st.aux_fork_event) st.aux_fork_event = cuda::Event::create();
    if (!st.aux_join_event) st.aux_join_event = cuda::Event::create();

    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const std::size_t kb = kv::k_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(local_model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(local_model_) : 0;
    const int dummy_ctx = sealed ? kv::k_seal_block_tokens : std::max(16, ratio);
    const std::size_t kb_dummy = kv::k_bytes(fmt, dummy_ctx, local_model_);
    const std::size_t vb_dummy = kv::v_bytes(fmt, dummy_ctx, local_model_);
    const std::size_t ab_dummy = kv::aux_bytes(fmt, dummy_ctx, local_model_);
    const int dummy_qsa_blocks = math::ceil_div(dummy_ctx, ratio);
    st.kv_sink_bytes = sb;
    st.kv_win_bytes = wb;
    const std::size_t nf = st.full_layers.size();
    const std::size_t ng = st.gdn_layers.size();
    const bool spec_enabled = (drafter_ != nullptr || cfg_.enable_spec);
    const bool tree_enabled = spec_enabled && !is_tp() && state_->stages.size() == 1;
    const auto num_gdn = static_cast<std::size_t>(state_->num_gdn);
    const auto num_full = static_cast<std::size_t>(state_->num_full);
    const auto n_live = static_cast<std::size_t>(num_slots_);
    const auto n_phys = n_live + 1u;
    state_->dummy_slot = num_slots_;
    const int b_bucket_max = max_batch_bucket(num_slots_);
    state_->max_decode_rows = std::max(b_bucket_max * k_max_decode_m,
                                       tree_enabled ? k_max_solo_tree_nodes : k_max_decode_m);
    const int m_max = state_->max_decode_rows;
    const bool has_ple_stage = st.front && state_->has_ple;
    const Stream s = st.stream.get();

    st.slots.assign(n_phys, StageSlotState{});
    std::fill(std::begin(st.kv_k), std::end(st.kv_k), nullptr);
    std::fill(std::begin(st.kv_v), std::end(st.kv_v), nullptr);
    std::fill(std::begin(st.kv_aux), std::end(st.kv_aux), nullptr);
    std::fill(std::begin(st.kv_k_sink), std::end(st.kv_k_sink), nullptr);
    std::fill(std::begin(st.kv_v_sink), std::end(st.kv_v_sink), nullptr);
    std::fill(std::begin(st.kv_k_win), std::end(st.kv_k_win), nullptr);
    std::fill(std::begin(st.kv_v_win), std::end(st.kv_v_win), nullptr);
    std::fill(std::begin(st.qsa_k_tail), std::end(st.qsa_k_tail), nullptr);
    std::fill(std::begin(st.qsa_k_tail_snap), std::end(st.qsa_k_tail_snap), nullptr);
    std::fill(std::begin(st.qsa_k_pool), std::end(st.qsa_k_pool), nullptr);
    std::fill(std::begin(st.d_attn_slots), std::end(st.d_attn_slots), nullptr);
    std::fill(std::begin(st.tree_k_idx_stash), std::end(st.tree_k_idx_stash), nullptr);
    st.tree_k_idx_gathered = nullptr;
    st.ple_conv_in_stash = nullptr;
    st.dev_batch_taps_gathered = nullptr;
    st.gdn_conv.assign(num_gdn, nullptr);
    st.gdn_rec.assign(num_gdn, nullptr);
    st.gdn_replay_params = {};
    st.gdn_batch_replay_params = {};
    st.gdn_tree_replay_params = {};
    st.gdn_batch_tree_replay_params = {};
    st.d_slot_gdn_rec_ptrs.clear();
    st.d_slot_gdn_conv_ptrs.clear();
    st.solo_gdn_conv_alt.clear();
    for (int bk = 0; bk < 2; ++bk) {
        st.gdn_ver_conv_out_bank[static_cast<std::size_t>(bk)].clear();
        st.gdn_ver_conv_in_bank[static_cast<std::size_t>(bk)].clear();
        st.gdn_ver_ba_bank[static_cast<std::size_t>(bk)].clear();
    }
    st.gdn_ver_ba_max_rows = {m_max, k_max_solo_tree_nodes};
    st.d_snap_copy_descs = nullptr;
    st.d_batch_snap_descs = nullptr;
    st.snap_copy_count = 0;
    st.d_gdn_slots.assign(num_gdn, nullptr);
    st.d_gdn_slots_table = nullptr;
    st.d_gdn_conv_states.assign(num_gdn, nullptr);
    st.d_gdn_conv_snaps.assign(num_gdn, nullptr);
    st.d_ple_conv_states = nullptr;
    st.d_ple_conv_snaps = nullptr;
    if (spec_enabled) {
        st.gdn_conv_snap.assign(num_gdn, nullptr);
        st.gdn_ver_conv_out.assign(num_gdn, nullptr);
        st.gdn_ver_ba.assign(num_gdn, nullptr);
        if (tree_enabled) {
            st.solo_gdn_conv_alt.assign(num_gdn, nullptr);
            st.d_slot_gdn_rec_ptrs.assign(n_live, nullptr);
            st.d_slot_gdn_conv_ptrs.assign(n_live, nullptr);
            for (int bk = 0; bk < 2; ++bk) {
                st.gdn_ver_conv_out_bank[static_cast<std::size_t>(bk)].assign(num_gdn, nullptr);
                st.gdn_ver_conv_in_bank[static_cast<std::size_t>(bk)].assign(num_gdn, nullptr);
                st.gdn_ver_ba_bank[static_cast<std::size_t>(bk)].assign(num_gdn, nullptr);
            }
        }
    } else {
        st.gdn_conv_snap.clear();
        st.gdn_ver_conv_out.clear();
        st.gdn_ver_ba.clear();
        st.snap_arena = cuda::Arena{};
    }
    st.ple_conv = nullptr;
    st.ple_conv_snap = nullptr;

    if (nf > 0) {
        ArenaPack b;
        std::vector<std::size_t> k_off(n_phys * nf), v_off(n_phys * nf), a_off(n_phys * nf),
            ks_off(n_phys * nf), vs_off(n_phys * nf), kw_off(n_phys * nf), vw_off(n_phys * nf);
        std::size_t dummy_kv_begin = 0;
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            const bool is_dummy = (sl == n_live);
            if (is_dummy) dummy_kv_begin = math::align_up(b.total_bytes, k_align);
            const std::size_t s_kb = is_dummy ? kb_dummy : kb;
            const std::size_t s_vb = is_dummy ? vb_dummy : vb;
            const std::size_t s_ab = is_dummy ? ab_dummy : ab;
            for (std::size_t i = 0; i < nf; ++i) {
                const std::size_t idx = sl * nf + i;
                k_off[idx] = b.add("kv_k", s_kb, k_align);
                v_off[idx] = b.add("kv_v", s_vb, k_align);
                a_off[idx] = s_ab > 0 ? b.add("kv_aux", s_ab, k_align) : 0;
                ks_off[idx] = sb > 0 ? b.add("kv_ksink", sb, k_align) : 0;
                vs_off[idx] = sb > 0 ? b.add("kv_vsink", sb, k_align) : 0;
                kw_off[idx] = wb > 0 ? b.add("kv_kwin", wb, k_align) : 0;
                vw_off[idx] = wb > 0 ? b.add("kv_vwin", wb, k_align) : 0;
            }
        }
        const std::size_t kv_total = b.finish();
        st.kv_arena.resize(kv_total);
        if (kv_total > dummy_kv_begin) {
            CUDA_CHECK(cudaMemsetAsync(st.kv_arena.at(dummy_kv_begin), 0,
                                       kv_total - dummy_kv_begin, s));
        }
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            StageSlotState& ss = st.slots[sl];
            const std::size_t s_ab = (sl == n_live) ? ab_dummy : ab;
            for (std::size_t i = 0; i < nf; ++i) {
                const std::size_t idx = sl * nf + i;
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                ss.kv_k[f] = st.kv_arena.at(k_off[idx]);
                ss.kv_v[f] = st.kv_arena.at(v_off[idx]);
                ss.kv_aux[f] = s_ab > 0 ? st.kv_arena.at(a_off[idx]) : nullptr;
                ss.kv_k_sink[f] = sb > 0 ? st.kv_arena.at(ks_off[idx]) : nullptr;
                ss.kv_v_sink[f] = sb > 0 ? st.kv_arena.at(vs_off[idx]) : nullptr;
                ss.kv_k_win[f] = wb > 0 ? st.kv_arena.at(kw_off[idx]) : nullptr;
                ss.kv_v_win[f] = wb > 0 ? st.kv_arena.at(vw_off[idx]) : nullptr;
                if (sl < n_live && sb > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_k_sink[f], 0, sb, s));
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_v_sink[f], 0, sb, s));
                }
                if (sl < n_live && wb > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_k_win[f], 0, wb, s));
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_v_win[f], 0, wb, s));
                }
            }
        }
    } else {
        st.kv_arena = cuda::Arena{};
    }

    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    if (nf > 0) {
        const std::size_t pool_b =
            static_cast<std::size_t>(state_->max_qsa_blocks) * static_cast<std::size_t>(idx_hd);
        const std::size_t pool_b_dummy =
            static_cast<std::size_t>(dummy_qsa_blocks) * static_cast<std::size_t>(idx_hd);
        ArenaPack b;
        std::vector<std::size_t> t_off(n_phys * nf), p_off(n_phys * nf);
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            const std::size_t s_pb = (sl == n_live) ? pool_b_dummy : pool_b;
            for (std::size_t i = 0; i < nf; ++i) {
                const std::size_t idx = sl * nf + i;
                t_off[idx] = b.add("qsa_tail", tail_b, k_align);
                p_off[idx] = b.add("qsa_pool", s_pb, k_align);
            }
        }
        st.qsa_arena.resize(b.finish());
        CUDA_CHECK(cudaMemsetAsync(st.qsa_arena.data(), 0, st.qsa_arena.capacity_bytes(), s));
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            StageSlotState& ss = st.slots[sl];
            for (std::size_t i = 0; i < nf; ++i) {
                const std::size_t idx = sl * nf + i;
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                ss.qsa_k_tail[f] = reinterpret_cast<float*>(st.qsa_arena.at(t_off[idx]));
                ss.qsa_k_pool[f] = reinterpret_cast<uint8_t*>(st.qsa_arena.at(p_off[idx]));
            }
        }
    } else {
        st.qsa_arena = cuda::Arena{};
    }

    if (st.stream) cuda::clear_l2_access_window(st.stream.get());
    if (st.aux_stream) cuda::clear_l2_access_window(st.aux_stream.get());
    st.l2_persist_partition.reset();

    std::size_t gdn_slot_bytes = 0;
    if (ng > 0) {
        const std::size_t conv_b = gdn_conv_layer_elems(local_model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(local_model_) * sizeof(float);
        ArenaPack slot_b;
        std::vector<std::size_t> c_off(ng), r_off(ng);
        for (std::size_t i = 0; i < ng; ++i) {
            c_off[i] = slot_b.add("gdn_conv", conv_b, k_align);
            r_off[i] = slot_b.add("gdn_rec", rec_b, k_align);
        }
        gdn_slot_bytes = slot_b.finish();
        st.gdn_arena.resize(gdn_slot_bytes * n_phys);
        CUDA_CHECK(cudaMemsetAsync(st.gdn_arena.data(), 0, st.gdn_arena.capacity_bytes(), s));
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            StageSlotState& ss = st.slots[sl];
            ss.gdn_base = st.gdn_arena.at(sl * gdn_slot_bytes);
            ss.gdn_bytes = gdn_slot_bytes;
            ss.gdn_conv.assign(num_gdn, nullptr);
            ss.gdn_rec.assign(num_gdn, nullptr);
            for (std::size_t i = 0; i < ng; ++i) {
                const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
                ss.gdn_conv[g] = reinterpret_cast<float*>(ss.gdn_base + c_off[i]);
                ss.gdn_rec[g] = reinterpret_cast<float*>(ss.gdn_base + r_off[i]);
            }
        }
        const std::size_t active_gdn_bytes = n_live * gdn_slot_bytes;
        const gpu::L2PersistPlan l2_plan =
            gpu::plan_l2_persist(cfg_.facts, cfg_.profile.precision.paths, active_gdn_bytes);
        if (l2_plan.enabled()) {
            st.l2_persist_partition =
                cuda::L2PersistPartition(l2_plan.partition_bytes, st.spec.device);
            if (st.l2_persist_partition.active()) {
                if (st.l2_persist_partition.bytes() < l2_plan.window_bytes) {
                    st.l2_persist_partition.reset();
                    perf::state().l2_persist.hit(false, "working set exceeds persist limit", false);
                } else {
                    const cuda::L2WindowSpec spec{
                        .base_ptr = st.gdn_arena.data(),
                        .num_bytes = l2_plan.window_bytes,
                        .hit_ratio = l2_plan.hit_ratio,
                        .hit_prop = cudaAccessPropertyPersisting,
                        .miss_prop = cudaAccessPropertyNormal,
                    };
                    if (cuda::apply_l2_access_window(s, spec)) {
                        if (st.aux_stream) {
                            (void)cuda::apply_l2_access_window(st.aux_stream.get(), spec);
                        }
                        perf::state().l2_persist.hit(true);
                    } else {
                        st.l2_persist_partition.reset();
                        perf::state().l2_persist.hit(false, "apply_failed", true);
                    }
                }
            } else {
                perf::state().l2_persist.hit(false, "limit_failed", true);
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(
                false,
                gpu::supports_l2_persist(cfg_.facts) ? "disabled by profile"
                                                     : "requires >=32MiB L2 & >=16MiB persist",
                false);
        } else if (gpu::supports_l2_persist(cfg_.facts) &&
                   active_gdn_bytes > gpu::max_l2_persist_budget(cfg_.facts)) {
            perf::state().l2_persist.hit(false, "working set exceeds persist limit", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }
    } else {
        st.gdn_arena = cuda::Arena{};
        for (StageSlotState& ss : st.slots) {
            ss.gdn_conv.assign(num_gdn, nullptr);
            ss.gdn_rec.assign(num_gdn, nullptr);
        }
    }

    std::size_t ple_slot_bytes = 0;
    if (has_ple_stage) {
        ple_slot_bytes = math::align_up(ple_conv_state_bytes(model_), k_align);
        st.ple_state_arena.resize(ple_slot_bytes * n_phys);
        CUDA_CHECK(cudaMemsetAsync(st.ple_state_arena.data(), 0,
                                   st.ple_state_arena.capacity_bytes(), s));
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            st.slots[sl].ple_conv =
                reinterpret_cast<float*>(st.ple_state_arena.at(sl * ple_slot_bytes));
            st.slots[sl].ple_bytes = ple_slot_bytes;
        }
    } else {
        st.ple_state_arena = cuda::Arena{};
    }

    if (spec_enabled) {
        for (StageSlotState& ss : st.slots) {
            ss.gdn_conv_snap.assign(num_gdn, nullptr);
        }
        const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
        const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
        const int gdn_hd =
            local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
        const int gdn_ck = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k;
        const std::size_t qkv_dim =
            static_cast<std::size_t>(2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd);
        const std::size_t conv_b = static_cast<std::size_t>(k_max_decode_m) *
                                   gdn_conv_layer_elems(local_model_) * sizeof(float);
        const std::size_t ver_conv_b =
            static_cast<std::size_t>(m_max) * qkv_dim * sizeof(__nv_bfloat16);
        const std::size_t a_elem_off = gdn_ver_ba_a_offset(gdn_vh, m_max);
        const std::size_t ver_ba_b = 2 * a_elem_off * sizeof(__nv_bfloat16);
        const std::size_t solo_conv_b =
            static_cast<std::size_t>(k_max_solo_tree_nodes) * qkv_dim * sizeof(__nv_bfloat16);
        const std::size_t a_elem_off_b1 = gdn_ver_ba_a_offset(gdn_vh, k_max_solo_tree_nodes);
        const std::size_t solo_ba_b = 2 * a_elem_off_b1 * sizeof(__nv_bfloat16);
        const std::size_t gdn_conv_single_b = gdn_conv_layer_elems(local_model_) * sizeof(float);
        const std::size_t qsa_snap_b = static_cast<std::size_t>(k_max_decode_m) * tail_b;
        const std::size_t ple_snap_b =
            has_ple_stage
                ? static_cast<std::size_t>(k_max_decode_m) * ple_conv_state_bytes(model_)
                : 0;
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const std::size_t hc_dim = static_cast<std::size_t>(hc_count * model_.hidden);
        const int idx_kv =
            model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
        const std::size_t tree_k_idx_b = static_cast<std::size_t>(m_max) *
                                         static_cast<std::size_t>(idx_kv * idx_hd) *
                                         sizeof(__nv_bfloat16);
        const std::size_t batch_taps_b =
            (tree_enabled && st.head && num_taps_ > 0 && num_slots_ > 1)
                ? static_cast<std::size_t>(m_max) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;
        const std::size_t snap_copy_n = ng + nf + (has_ple_stage ? std::size_t{1} : std::size_t{0});

        ArenaPack b;
        std::vector<std::size_t> cs_off(n_phys * ng), qs_off(n_phys * nf), ps_off(n_phys, 0);
        std::vector<std::size_t> vc_off(ng), vb_off(ng);
        std::vector<std::size_t> vci0_off(tree_enabled ? ng : 0), vc1_off(tree_enabled ? ng : 0),
            vci1_off(tree_enabled ? ng : 0), vb1_off(tree_enabled ? ng : 0),
            alt_conv_off(tree_enabled ? ng : 0);
        std::vector<std::size_t> tk_off(tree_enabled ? nf : 0);
        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            for (std::size_t i = 0; i < ng; ++i) {
                cs_off[sl * ng + i] = b.add("gdn_conv_snap", conv_b, k_align);
            }
            for (std::size_t i = 0; i < nf; ++i) {
                qs_off[sl * nf + i] = b.add("qsa_tail_snap", qsa_snap_b, k_align);
            }
            if (has_ple_stage) {
                ps_off[sl] = b.add("ple_conv_snap", ple_snap_b, k_align);
            }
        }
        for (std::size_t i = 0; i < ng; ++i) {
            vc_off[i] = b.add("gdn_ver_conv_out", ver_conv_b, k_align);
            vb_off[i] = b.add("gdn_ver_ba", ver_ba_b, k_align);
            if (tree_enabled) {
                vci0_off[i] = b.add("gdn_ver_conv_in0", ver_conv_b, k_align);
                vc1_off[i] = b.add("gdn_ver_conv_out1", solo_conv_b, k_align);
                vci1_off[i] = b.add("gdn_ver_conv_in1", solo_conv_b, k_align);
                vb1_off[i] = b.add("gdn_ver_ba1", solo_ba_b, k_align);
                alt_conv_off[i] = b.add("solo_gdn_conv_alt", gdn_conv_single_b, k_align);
            }
        }
        const std::size_t o_ple_in_stash =
            (tree_enabled && has_ple_stage)
                ? b.add("ple_conv_in_stash",
                        static_cast<std::size_t>(m_max) * hc_dim * sizeof(__nv_bfloat16), k_align)
                : 0;
        if (tree_enabled) {
            for (std::size_t i = 0; i < nf; ++i) {
                tk_off[i] = b.add("tree_k_idx_stash", tree_k_idx_b, k_align);
            }
        }
        const std::size_t o_tk_gathered =
            (tree_enabled && nf > 0) ? b.add("tree_k_idx_gathered", tree_k_idx_b, k_align) : 0;
        const std::size_t o_btaps_gathered =
            batch_taps_b > 0 ? b.add("batch_taps_gathered", batch_taps_b, k_align) : 0;
        const std::size_t o_rec_ptrs =
            ng > 0 ? b.add("gdn_rec_ptrs", ng * sizeof(float*), k_align) : 0;
        const std::size_t o_vconv_ptrs =
            ng > 0 ? b.add("gdn_ver_conv_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_va_ptrs =
            ng > 0 ? b.add("gdn_ver_a_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_vb_ptrs =
            ng > 0 ? b.add("gdn_ver_b_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_alog_ptrs =
            ng > 0 ? b.add("gdn_a_log_ptrs", ng * sizeof(const float*), k_align) : 0;
        const std::size_t o_dt_ptrs =
            ng > 0 ? b.add("gdn_dt_bias_ptrs", ng * sizeof(const float*), k_align) : 0;
        const std::size_t o_ba_strides =
            ng > 0 ? b.add("gdn_ba_strides", ng * sizeof(int32_t), k_align) : 0;
        const std::size_t o_vconvin0_ptrs =
            (tree_enabled && ng > 0)
                ? b.add("gdn_ver_convin0_ptrs", ng * sizeof(const __nv_bfloat16*), k_align)
                : 0;
        const std::size_t o_vconv1_ptrs =
            (tree_enabled && ng > 0)
                ? b.add("gdn_ver_conv1_ptrs", ng * sizeof(const __nv_bfloat16*), k_align)
                : 0;
        const std::size_t o_vconvin1_ptrs =
            (tree_enabled && ng > 0)
                ? b.add("gdn_ver_convin1_ptrs", ng * sizeof(const __nv_bfloat16*), k_align)
                : 0;
        const std::size_t o_va1_ptrs =
            (tree_enabled && ng > 0)
                ? b.add("gdn_ver_a1_ptrs", ng * sizeof(const __nv_bfloat16*), k_align)
                : 0;
        const std::size_t o_vb1_ptrs =
            (tree_enabled && ng > 0)
                ? b.add("gdn_ver_b1_ptrs", ng * sizeof(const __nv_bfloat16*), k_align)
                : 0;
        std::vector<std::size_t> o_slot_rec_ptrs(tree_enabled && ng > 0 ? n_live : 0);
        std::vector<std::size_t> o_slot_conv_ptrs(tree_enabled && ng > 0 ? n_live : 0);
        if (tree_enabled && ng > 0) {
            for (std::size_t sl = 0; sl < n_live; ++sl) {
                o_slot_rec_ptrs[sl] = b.add("slot_gdn_rec_ptrs", ng * sizeof(float*), k_align);
                o_slot_conv_ptrs[sl] = b.add("slot_gdn_conv_ptrs", ng * sizeof(float*), k_align);
            }
        }
        const std::size_t o_batch_descs =
            snap_copy_n > 0
                ? b.add("batch_snap_descs",
                        n_phys * snap_copy_n * sizeof(kernels_q4::SnapCopyDesc), k_align)
                : 0;
        st.snap_arena.resize(b.finish());

        for (std::size_t sl = 0; sl < n_phys; ++sl) {
            StageSlotState& ss = st.slots[sl];
            for (std::size_t i = 0; i < ng; ++i) {
                const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
                ss.gdn_conv_snap[g] = reinterpret_cast<float*>(st.snap_arena.at(cs_off[sl * ng + i]));
            }
            for (std::size_t i = 0; i < nf; ++i) {
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                ss.qsa_k_tail_snap[f] =
                    reinterpret_cast<float*>(st.snap_arena.at(qs_off[sl * nf + i]));
            }
            if (has_ple_stage) {
                ss.ple_conv_snap = reinterpret_cast<float*>(st.snap_arena.at(ps_off[sl]));
            }
        }
        for (std::size_t i = 0; i < ng; ++i) {
            const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
            st.gdn_ver_conv_out[g] = reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vc_off[i]));
            st.gdn_ver_ba[g] = reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vb_off[i]));
            if (tree_enabled) {
                st.gdn_ver_conv_out_bank[0][g] = st.gdn_ver_conv_out[g];
                st.gdn_ver_ba_bank[0][g] = st.gdn_ver_ba[g];
                st.gdn_ver_conv_in_bank[0][g] =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vci0_off[i]));
                st.gdn_ver_conv_out_bank[1][g] =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vc1_off[i]));
                st.gdn_ver_conv_in_bank[1][g] =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vci1_off[i]));
                st.gdn_ver_ba_bank[1][g] =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vb1_off[i]));
                st.solo_gdn_conv_alt[g] =
                    reinterpret_cast<float*>(st.snap_arena.at(alt_conv_off[i]));
            }
        }
        if (tree_enabled && has_ple_stage) {
            st.ple_conv_in_stash =
                reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(o_ple_in_stash));
        }
        if (tree_enabled) {
            for (std::size_t i = 0; i < nf; ++i) {
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                st.tree_k_idx_stash[f] =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(tk_off[i]));
            }
            if (nf > 0) {
                st.tree_k_idx_gathered =
                    reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(o_tk_gathered));
            }
            if (batch_taps_b > 0) {
                st.dev_batch_taps_gathered =
                    reinterpret_cast<uint16_t*>(st.snap_arena.at(o_btaps_gathered));
            }
        }

        std::vector<float*> h_rec_ptrs;
        std::vector<const __nv_bfloat16*> h_conv_ptrs;
        std::vector<const __nv_bfloat16*> h_a_ptrs;
        std::vector<const __nv_bfloat16*> h_b_ptrs;
        std::vector<const float*> h_alog_ptrs;
        std::vector<const float*> h_dt_ptrs;
        std::vector<int32_t> h_ba_strides;
        if (ng > 0) {
            const StageWeights& sw = weights_->stages[static_cast<std::size_t>(st.stage_idx)];
            const LayerWeights& lw0 = sw.layers[static_cast<std::size_t>(st.gdn_layers[0])];
            const bool a_is_neg_exp = lw0.gdn.a_is_neg_exp;
            const kernels::gdn::HeadMap head_map = lw0.gdn.head_map;

            h_rec_ptrs.resize(ng);
            h_conv_ptrs.resize(ng);
            h_a_ptrs.resize(ng);
            h_b_ptrs.resize(ng);
            h_alog_ptrs.resize(ng);
            h_dt_ptrs.resize(ng);
            h_ba_strides.resize(ng);
            for (std::size_t i = 0; i < ng; ++i) {
                const int il = st.gdn_layers[i];
                const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
                SEPPIA_CHECK(lw.gdn.a_is_neg_exp == a_is_neg_exp && lw.gdn.head_map == head_map,
                             "qwen4: non-uniform GDN layer layout across stage");
                const bool layer_merged_ba = (lw.gdn.ba.data != nullptr);
                const auto g = static_cast<std::size_t>(gdn_index(il, iv));
                const __nv_bfloat16* const ba_base = st.gdn_ver_ba[g];
                h_rec_ptrs[i] = st.slots[0].gdn_rec[g];
                h_conv_ptrs[i] = st.gdn_ver_conv_out[g];
                h_b_ptrs[i] = ba_base;
                h_a_ptrs[i] = layer_merged_ba ? (ba_base + gdn_vh) : (ba_base + a_elem_off);
                h_alog_ptrs[i] = lw.gdn.a_log;
                h_dt_ptrs[i] = lw.gdn.dt_bias;
                h_ba_strides[i] = layer_merged_ba ? (2 * gdn_vh) : gdn_vh;
            }

            auto* d_rec_ptrs = reinterpret_cast<float**>(st.snap_arena.at(o_rec_ptrs));
            auto* d_conv_ptrs =
                reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vconv_ptrs));
            auto* d_a_ptrs = reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_va_ptrs));
            auto* d_b_ptrs = reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vb_ptrs));
            auto* d_alog_ptrs = reinterpret_cast<const float**>(st.snap_arena.at(o_alog_ptrs));
            auto* d_dt_ptrs = reinterpret_cast<const float**>(st.snap_arena.at(o_dt_ptrs));
            auto* d_ba_strides = reinterpret_cast<int32_t*>(st.snap_arena.at(o_ba_strides));

            CUDA_CHECK(cudaMemcpyAsync(d_rec_ptrs, h_rec_ptrs.data(), ng * sizeof(float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_conv_ptrs, h_conv_ptrs.data(),
                                       ng * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(d_a_ptrs, h_a_ptrs.data(), ng * sizeof(const __nv_bfloat16*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_b_ptrs, h_b_ptrs.data(), ng * sizeof(const __nv_bfloat16*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_alog_ptrs, h_alog_ptrs.data(), ng * sizeof(const float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), ng * sizeof(const float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_ba_strides, h_ba_strides.data(), ng * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));

            const kernels::gdn::Shape gshape{
                .k_heads = gdn_kh,
                .v_heads = gdn_vh,
                .head_dim = gdn_hd,
                .conv_k = gdn_ck,
                .rms_eps = model_.rms_norm_eps,
                .head_map = head_map,
                .persist_state_l2 = st.l2_persist_partition.active(),
            };
            st.gdn_replay_params = kernels::gdn::ReplayCommitParams{
                .shape = gshape,
                .num_layers = static_cast<int>(ng),
                .ba_stride = gdn_vh,
                .a_is_neg_exp = a_is_neg_exp,
                .states_dev = d_rec_ptrs,
                .conv_out_dev = d_conv_ptrs,
                .a_dev = d_a_ptrs,
                .b_dev = d_b_ptrs,
                .a_log_dev = d_alog_ptrs,
                .dt_bias_dev = d_dt_ptrs,
                .ba_stride_dev = d_ba_strides,
            };
            st.gdn_batch_replay_params = kernels::gdn::BatchReplayCommitParams{
                .shape = gshape,
                .num_layers = static_cast<int>(ng),
                .b_bucket = 0,
                .m_stride = k_max_decode_m,
                .ba_stride = gdn_vh,
                .a_is_neg_exp = a_is_neg_exp,
                .commit_conv_snap = false,
                .slots_dev = nullptr,
                .lanes_dev = nullptr,
                .accepted_idx_dev = nullptr,
                .conv_out_dev = d_conv_ptrs,
                .a_dev = d_a_ptrs,
                .b_dev = d_b_ptrs,
                .a_log_dev = d_alog_ptrs,
                .dt_bias_dev = d_dt_ptrs,
                .ba_stride_dev = d_ba_strides,
            };

            if (tree_enabled) {
                std::vector<const __nv_bfloat16*> h_convin0_ptrs(ng), h_conv1_ptrs(ng),
                    h_convin1_ptrs(ng), h_a1_ptrs(ng), h_b1_ptrs(ng);
                for (std::size_t i = 0; i < ng; ++i) {
                    const int il = st.gdn_layers[i];
                    const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
                    const bool layer_merged_ba = (lw.gdn.ba.data != nullptr);
                    const auto g = static_cast<std::size_t>(gdn_index(il, iv));
                    const __nv_bfloat16* const ba1_base = st.gdn_ver_ba_bank[1][g];
                    h_convin0_ptrs[i] = st.gdn_ver_conv_in_bank[0][g];
                    h_conv1_ptrs[i] = st.gdn_ver_conv_out_bank[1][g];
                    h_convin1_ptrs[i] = st.gdn_ver_conv_in_bank[1][g];
                    h_b1_ptrs[i] = ba1_base;
                    h_a1_ptrs[i] = layer_merged_ba ? (ba1_base + gdn_vh) : (ba1_base + a_elem_off_b1);
                }
                auto* d_convin0_ptrs =
                    reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vconvin0_ptrs));
                auto* d_conv1_ptrs =
                    reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vconv1_ptrs));
                auto* d_convin1_ptrs =
                    reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vconvin1_ptrs));
                auto* d_a1_ptrs =
                    reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_va1_ptrs));
                auto* d_b1_ptrs =
                    reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vb1_ptrs));
                CUDA_CHECK(cudaMemcpyAsync(d_convin0_ptrs, h_convin0_ptrs.data(),
                                           ng * sizeof(const __nv_bfloat16*),
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_conv1_ptrs, h_conv1_ptrs.data(),
                                           ng * sizeof(const __nv_bfloat16*),
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_convin1_ptrs, h_convin1_ptrs.data(),
                                           ng * sizeof(const __nv_bfloat16*),
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_a1_ptrs, h_a1_ptrs.data(),
                                           ng * sizeof(const __nv_bfloat16*),
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_b1_ptrs, h_b1_ptrs.data(),
                                           ng * sizeof(const __nv_bfloat16*),
                                           cudaMemcpyHostToDevice, s));
                std::vector<float*> h_sl_rec(ng), h_sl_conv(ng);
                for (std::size_t sl = 0; sl < n_live; ++sl) {
                    const StageSlotState& ss = st.slots[sl];
                    for (std::size_t i = 0; i < ng; ++i) {
                        const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
                        h_sl_rec[i] = ss.gdn_rec[g];
                        h_sl_conv[i] = ss.gdn_conv[g];
                    }
                    st.d_slot_gdn_rec_ptrs[sl] =
                        reinterpret_cast<float**>(st.snap_arena.at(o_slot_rec_ptrs[sl]));
                    st.d_slot_gdn_conv_ptrs[sl] =
                        reinterpret_cast<float**>(st.snap_arena.at(o_slot_conv_ptrs[sl]));
                    CUDA_CHECK(cudaMemcpyAsync(st.d_slot_gdn_rec_ptrs[sl], h_sl_rec.data(),
                                               ng * sizeof(float*), cudaMemcpyHostToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(st.d_slot_gdn_conv_ptrs[sl], h_sl_conv.data(),
                                               ng * sizeof(float*), cudaMemcpyHostToDevice, s));
                }
                st.gdn_tree_replay_params[0] = kernels::gdn::TreeReplayCommitParams{
                    .shape = gshape,
                    .num_layers = static_cast<int>(ng),
                    .max_nodes = k_max_solo_tree_nodes,
                    .ba_stride = gdn_vh,
                    .a_is_neg_exp = a_is_neg_exp,
                    .commit_conv = true,
                    .rec_states_dev = st.d_slot_gdn_rec_ptrs[0],
                    .conv_states_dev = st.d_slot_gdn_conv_ptrs[0],
                    .conv_snapshots_dev = nullptr,
                    .conv_in_dev = d_convin0_ptrs,
                    .conv_out_dev = d_conv_ptrs,
                    .a_dev = d_a_ptrs,
                    .b_dev = d_b_ptrs,
                    .a_log_dev = d_alog_ptrs,
                    .dt_bias_dev = d_dt_ptrs,
                    .ba_stride_dev = d_ba_strides,
                    .path_nodes_dev = nullptr,
                    .path_len_dev = nullptr,
                    .path_len = 0,
                };
                st.gdn_tree_replay_params[1] = kernels::gdn::TreeReplayCommitParams{
                    .shape = gshape,
                    .num_layers = static_cast<int>(ng),
                    .max_nodes = k_max_solo_tree_nodes,
                    .ba_stride = gdn_vh,
                    .a_is_neg_exp = a_is_neg_exp,
                    .commit_conv = true,
                    .rec_states_dev = st.d_slot_gdn_rec_ptrs[0],
                    .conv_states_dev = st.d_slot_gdn_conv_ptrs[0],
                    .conv_snapshots_dev = nullptr,
                    .conv_in_dev = d_convin1_ptrs,
                    .conv_out_dev = d_conv1_ptrs,
                    .a_dev = d_a1_ptrs,
                    .b_dev = d_b1_ptrs,
                    .a_log_dev = d_alog_ptrs,
                    .dt_bias_dev = d_dt_ptrs,
                    .ba_stride_dev = d_ba_strides,
                    .path_nodes_dev = nullptr,
                    .path_len_dev = nullptr,
                    .path_len = 0,
                };
                st.gdn_batch_tree_replay_params = kernels::gdn::BatchTreeReplayCommitParams{
                    .shape = gshape,
                    .num_layers = static_cast<int>(ng),
                    .b_bucket = 0,
                    .m_stride = k_max_decode_m,
                    .path_stride = k_max_decode_m,
                    .ba_stride = gdn_vh,
                    .a_is_neg_exp = a_is_neg_exp,
                    .commit_conv = true,
                    .slots_dev = nullptr,
                    .lanes_dev = nullptr,
                    .path_nodes_dev = nullptr,
                    .path_lens_dev = nullptr,
                    .conv_in_dev = d_convin0_ptrs,
                    .conv_out_dev = d_conv_ptrs,
                    .a_dev = d_a_ptrs,
                    .b_dev = d_b_ptrs,
                    .a_log_dev = d_alog_ptrs,
                    .dt_bias_dev = d_dt_ptrs,
                    .ba_stride_dev = d_ba_strides,
                };
            }
        }

        std::vector<kernels_q4::SnapCopyDesc> h_batch_descs;
        if (snap_copy_n > 0) {
            h_batch_descs.reserve(n_phys * snap_copy_n);
            const auto conv_elems = static_cast<uint32_t>(gdn_conv_layer_elems(local_model_));
            const auto qsa_tail_elems = static_cast<uint32_t>(
                static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd));
            const auto ple_elems =
                has_ple_stage ? static_cast<uint32_t>(ple_conv_state_elems(model_)) : 0u;
            for (std::size_t sl = 0; sl < n_phys; ++sl) {
                const StageSlotState& ss = st.slots[sl];
                for (const int layer : st.gdn_layers) {
                    const auto g = static_cast<std::size_t>(gdn_index(layer, iv));
                    h_batch_descs.push_back(
                        kernels_q4::SnapCopyDesc{ss.gdn_conv_snap[g], ss.gdn_conv[g], conv_elems});
                }
                for (const int layer : st.full_layers) {
                    const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
                    h_batch_descs.push_back(kernels_q4::SnapCopyDesc{
                        ss.qsa_k_tail_snap[f], ss.qsa_k_tail[f], qsa_tail_elems});
                }
                if (has_ple_stage) {
                    h_batch_descs.push_back(
                        kernels_q4::SnapCopyDesc{ss.ple_conv_snap, ss.ple_conv, ple_elems});
                }
            }
            st.d_batch_snap_descs =
                reinterpret_cast<kernels_q4::SnapCopyDesc*>(st.snap_arena.at(o_batch_descs));
            st.d_snap_copy_descs = st.d_batch_snap_descs;
            st.snap_copy_count = static_cast<int>(snap_copy_n);
            CUDA_CHECK(cudaMemcpyAsync(st.d_batch_snap_descs, h_batch_descs.data(),
                                       h_batch_descs.size() * sizeof(kernels_q4::SnapCopyDesc),
                                       cudaMemcpyHostToDevice, s));
        }
        if (ng > 0 || !h_batch_descs.empty()) cuda::sync_setup(s);
    }

    {
        ArenaPack tb;
        std::vector<std::size_t> o_attn(nf), o_gdn(ng), o_gconv(ng), o_gsnap(ng, 0);
        for (std::size_t i = 0; i < nf; ++i) {
            o_attn[i] =
                tb.add("attn_slots", n_phys * sizeof(kernels::attn::AttnSlotPointers), k_align);
        }
        for (std::size_t i = 0; i < ng; ++i) {
            o_gdn[i] =
                tb.add("gdn_slots", n_phys * sizeof(kernels::gdn::BatchSlotPointers), k_align);
            o_gconv[i] = tb.add("gdn_conv_ptrs", n_phys * sizeof(float*), k_align);
            if (spec_enabled) {
                o_gsnap[i] = tb.add("gdn_snap_ptrs", n_phys * sizeof(float*), k_align);
            }
        }
        const std::size_t o_gdn_tbl =
            ng > 0
                ? tb.add("gdn_slots_tbl",
                         ng * sizeof(const kernels::gdn::BatchSlotPointers*), k_align)
                : 0;
        const std::size_t o_ple_states =
            has_ple_stage ? tb.add("ple_conv_ptrs", n_phys * sizeof(float*), k_align) : 0;
        const std::size_t o_ple_snaps =
            (spec_enabled && has_ple_stage)
                ? tb.add("ple_snap_ptrs", n_phys * sizeof(float*), k_align)
                : 0;
        const std::size_t tb_bytes = tb.finish();
        if (tb_bytes > 0) {
            st.slot_tables_arena.resize(tb_bytes);
            std::vector<std::byte> h_tables(tb_bytes, std::byte{0});

            for (std::size_t i = 0; i < nf; ++i) {
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                st.d_attn_slots[f] =
                    reinterpret_cast<kernels::attn::AttnSlotPointers*>(st.slot_tables_arena.at(o_attn[i]));
                auto* dst = reinterpret_cast<kernels::attn::AttnSlotPointers*>(h_tables.data() + o_attn[i]);
                for (std::size_t sl = 0; sl < n_phys; ++sl) {
                    const StageSlotState& ss = st.slots[sl];
                    dst[sl] = kernels::attn::AttnSlotPointers{
                        .k_cache = ss.kv_k[f],
                        .v_cache = ss.kv_v[f],
                        .aux_cache = ss.kv_aux[f],
                        .k_sink = ss.kv_k_sink[f],
                        .v_sink = ss.kv_v_sink[f],
                        .k_win = ss.kv_k_win[f],
                        .v_win = ss.kv_v_win[f],
                        .qsa_pool_fp8 = ss.qsa_k_pool[f],
                        .qsa_k_tail = ss.qsa_k_tail[f],
                        .qsa_k_tail_snap = spec_enabled ? ss.qsa_k_tail_snap[f] : nullptr,
                    };
                }
            }

            if (ng > 0) {
                st.d_gdn_slots_table =
                    reinterpret_cast<const kernels::gdn::BatchSlotPointers* const*>(
                        st.slot_tables_arena.at(o_gdn_tbl));
                auto* dst_tbl = reinterpret_cast<const kernels::gdn::BatchSlotPointers**>(
                    h_tables.data() + o_gdn_tbl);
                for (std::size_t i = 0; i < ng; ++i) {
                    const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
                    st.d_gdn_slots[g] = reinterpret_cast<kernels::gdn::BatchSlotPointers*>(
                        st.slot_tables_arena.at(o_gdn[i]));
                    dst_tbl[i] = st.d_gdn_slots[g];
                    st.d_gdn_conv_states[g] =
                        reinterpret_cast<float**>(st.slot_tables_arena.at(o_gconv[i]));
                    auto* dst_slots = reinterpret_cast<kernels::gdn::BatchSlotPointers*>(
                        h_tables.data() + o_gdn[i]);
                    auto* dst_conv = reinterpret_cast<float**>(h_tables.data() + o_gconv[i]);
                    float** dst_snap = nullptr;
                    if (spec_enabled) {
                        st.d_gdn_conv_snaps[g] =
                            reinterpret_cast<float**>(st.slot_tables_arena.at(o_gsnap[i]));
                        dst_snap = reinterpret_cast<float**>(h_tables.data() + o_gsnap[i]);
                    }
                    for (std::size_t sl = 0; sl < n_phys; ++sl) {
                        const StageSlotState& ss = st.slots[sl];
                        dst_slots[sl] = kernels::gdn::BatchSlotPointers{
                            .conv_state = ss.gdn_conv[g],
                            .rec_state = ss.gdn_rec[g],
                            .conv_snap = spec_enabled ? ss.gdn_conv_snap[g] : nullptr,
                        };
                        dst_conv[sl] = ss.gdn_conv[g];
                        if (dst_snap != nullptr) dst_snap[sl] = ss.gdn_conv_snap[g];
                    }
                }
                if (spec_enabled) {
                    st.gdn_batch_replay_params.slots_dev = st.d_gdn_slots_table;
                    if (tree_enabled) {
                        st.gdn_batch_tree_replay_params.slots_dev = st.d_gdn_slots_table;
                    }
                }
            }

            if (has_ple_stage) {
                st.d_ple_conv_states =
                    reinterpret_cast<float**>(st.slot_tables_arena.at(o_ple_states));
                auto* dst_ple = reinterpret_cast<float**>(h_tables.data() + o_ple_states);
                float** dst_ple_snap = nullptr;
                if (spec_enabled) {
                    st.d_ple_conv_snaps =
                        reinterpret_cast<float**>(st.slot_tables_arena.at(o_ple_snaps));
                    dst_ple_snap = reinterpret_cast<float**>(h_tables.data() + o_ple_snaps);
                }
                for (std::size_t sl = 0; sl < n_phys; ++sl) {
                    dst_ple[sl] = st.slots[sl].ple_conv;
                    if (dst_ple_snap != nullptr) dst_ple_snap[sl] = st.slots[sl].ple_conv_snap;
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(st.slot_tables_arena.data(), h_tables.data(), tb_bytes,
                                       cudaMemcpyHostToDevice, s));
            cuda::sync_setup(s);
        } else {
            st.slot_tables_arena = cuda::Arena{};
        }
    }

    {
        ArenaPack b;
        const std::size_t o_gdn =
            gdn_slot_bytes > 0 ? b.add("ckpt_gdn", gdn_slot_bytes, k_align) : 0;
        const std::size_t o_ple =
            has_ple_stage ? b.add("ckpt_ple", ple_slot_bytes, k_align) : 0;
        const std::size_t o_qsa = nf > 0 ? b.add("ckpt_qsa_tail", nf * tail_b, k_align) : 0;
        const std::size_t o_log =
            st.head ? b.add("ckpt_logits",
                            static_cast<std::size_t>(model_.vocab_size) * sizeof(float), k_align)
                    : 0;
        const std::size_t o_meta =
            st.head ? b.add("ckpt_meta", sizeof(CheckpointMeta), k_align) : 0;
        std::vector<std::size_t> cks_off, cvs_off, ckw_off, cvw_off;
        if (sealed) {
            cks_off.resize(nf);
            cvs_off.resize(nf);
            ckw_off.resize(nf);
            cvw_off.resize(nf);
            for (std::size_t i = 0; i < nf; ++i) {
                cks_off[i] = b.add("ckpt_ksink", sb, k_align);
                cvs_off[i] = b.add("ckpt_vsink", sb, k_align);
                ckw_off[i] = b.add("ckpt_kwin", wb, k_align);
                cvw_off[i] = b.add("ckpt_vwin", wb, k_align);
            }
        }
        const std::size_t slot_ckpt_bytes = b.finish();
        st.ckpt_bytes = slot_ckpt_bytes;
        if (slot_ckpt_bytes > 0) {
            st.checkpoint_arena.resize(slot_ckpt_bytes * n_live);
            for (std::size_t sl = 0; sl < n_live; ++sl) {
                StageSlotState& ss = st.slots[sl];
                std::byte* const base = st.checkpoint_arena.at(sl * slot_ckpt_bytes);
                ss.ckpt_base = base;
                ss.ckpt_gdn = gdn_slot_bytes > 0 ? (base + o_gdn) : nullptr;
                ss.ckpt_ple = has_ple_stage ? (base + o_ple) : nullptr;
                ss.ckpt_qsa_tail = nf > 0 ? (base + o_qsa) : nullptr;
                if (st.head) {
                    state_->slots[sl].ckpt_logits = reinterpret_cast<float*>(base + o_log);
                    state_->slots[sl].ckpt_meta = reinterpret_cast<CheckpointMeta*>(base + o_meta);
                    CUDA_CHECK(cudaMemsetAsync(state_->slots[sl].ckpt_meta, 0,
                                               sizeof(CheckpointMeta), s));
                }
                if (sealed) {
                    ss.ckpt_k_sink.assign(num_full, nullptr);
                    ss.ckpt_v_sink.assign(num_full, nullptr);
                    ss.ckpt_k_win.assign(num_full, nullptr);
                    ss.ckpt_v_win.assign(num_full, nullptr);
                    for (std::size_t i = 0; i < nf; ++i) {
                        const auto f =
                            static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                        ss.ckpt_k_sink[f] = base + cks_off[i];
                        ss.ckpt_v_sink[f] = base + cvs_off[i];
                        ss.ckpt_k_win[f] = base + ckw_off[i];
                        ss.ckpt_v_win[f] = base + cvw_off[i];
                    }
                } else {
                    ss.ckpt_k_sink.clear();
                    ss.ckpt_v_sink.clear();
                    ss.ckpt_k_win.clear();
                    ss.ckpt_v_win.clear();
                }
            }
        } else {
            st.checkpoint_arena = cuda::Arena{};
        }
    }

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape loc_mshape = kernels::moe::Shape::from(local_model_);
        kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m,
            m_max > k_max_decode_m ? m_max : 0, loc_mshape);
        if (st.head && is_tp()) {
            const kernels::moe::WorkspaceBytes full_mwb = kernels::moe::workspace_bytes(
                cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, 0,
                kernels::moe::Shape::from(model_));
            mwb.scratch_bytes = std::max(mwb.scratch_bytes, full_mwb.scratch_bytes);
            mwb.counter_bytes = std::max(mwb.counter_bytes, full_mwb.counter_bytes);
        }
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, m_max, loc_mshape.experts);
        const std::size_t taps_b =
            (st.head && num_taps_ > 0)
                ? static_cast<std::size_t>(m_max) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;
        const std::size_t first_log_stride =
            math::align_up(static_cast<std::size_t>(model_.vocab_size) * sizeof(float), k_align);
        constexpr int hc_rows = kernels_q4::k_hc_int8_max_m;
        constexpr std::size_t hc_split_partial_b = kernels_q4::hc_split_partial_bytes(hc_rows);
        constexpr std::size_t hc_split_done_b = kernels_q4::hc_split_done_bytes(hc_rows);
        static_assert(hc_rows >= kernels_q4::k_max_batch * k_max_decode_m);
        static_assert(hc_split_done_b >= 32 * sizeof(uint32_t));
        const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
        const int top_blocks = std::max(k_idx_top_blocks, idx_budget / ratio);
        const std::size_t qsa_union_b = std::max({
            std::size_t{32} << 10,
            kernels::attn::gqa_batch_sparse_union_scratch_bytes(b_bucket_max, k_max_decode_m,
                                                                top_blocks),
            kernels::attn::gqa_sparse_union_scratch_bytes(k_max_solo_tree_nodes, top_blocks),
        });

        ArenaPack b;
        const std::size_t o_bin = b.add("batch_in", sizeof(BatchInputStageSlot), k_align);
        const std::size_t o_bcm = b.add("batch_cm", sizeof(BatchCommitStageSlot), k_align);
        const std::size_t o_stree = b.add("solo_tree", sizeof(SoloTreeStageSlot), k_align);
        const std::size_t o_btree = b.add("batch_tree", sizeof(BatchTreeStageSlot), k_align);
        const std::size_t o_btcm = b.add("batch_tree_cm", sizeof(BatchTreeCommitSlot), k_align);
        const std::size_t o_tver =
            st.head ? b.add("tree_verify",
                            static_cast<std::size_t>(kernels_q4::k_max_batch) *
                                sizeof(kernels::head::TreeVerifyResult),
                            k_align)
                    : 0;
        const std::size_t o_fpath =
            b.add("flush_path", static_cast<std::size_t>(k_max_solo_tree_nodes) * sizeof(int32_t),
                  k_align);
        const std::size_t o_tok =
            (st.front || st.head)
                ? b.add("tok", static_cast<std::size_t>(m_max) * sizeof(int32_t), k_align)
                : 0;
        const std::size_t o_pos = b.add("pos", 2 * sizeof(int64_t), k_align);
        const std::size_t o_ple_prev =
            st.front ? b.add("ple_prev", static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                             k_align)
                     : 0;
        const std::size_t gdn_hcnt_b =
            ng > 0
                ? static_cast<std::size_t>(
                      std::max(local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads
                                                            : k_gdn_v_heads,
                               64)) *
                      sizeof(int32_t)
                : 0;
        const std::size_t o_gdn_hcnt = gdn_hcnt_b > 0 ? b.add("gdn_hcnt", gdn_hcnt_b, k_align) : 0;
        const std::size_t o_emb =
            st.front ? b.add("emb_stage",
                             static_cast<std::size_t>(m_max) *
                                 static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16),
                             k_align)
                     : 0;
        const std::size_t o_hc =
            b.add("hc_mid",
                  static_cast<std::size_t>(m_max) * static_cast<std::size_t>(hc_dim) *
                      sizeof(__nv_bfloat16),
                  k_align);
        const std::size_t o_log =
            st.head ? b.add("logits",
                            static_cast<std::size_t>(m_max) *
                                static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                            k_align)
                    : 0;
        const std::size_t o_pre_log =
            st.head ? b.add("pre_logits",
                            static_cast<std::size_t>(model_.vocab_size) * sizeof(float), k_align)
                    : 0;
        const std::size_t o_first_log =
            st.head ? b.add("first_logits", n_live * first_log_stride, k_align) : 0;
        const int out_tok_cap = std::max(m_max, k_wide_verify_max_m);
        const std::size_t o_arg =
            st.head ? b.add("argmax", static_cast<std::size_t>(out_tok_cap) * sizeof(int32_t),
                            k_align)
                    : 0;
        const std::size_t topk_elems =
            static_cast<std::size_t>(out_tok_cap) *
            static_cast<std::size_t>(kernels::head::pruned::k_max_top_k);
        const std::size_t o_ptk_ids =
            st.head ? b.add("pruned_tk_ids", topk_elems * sizeof(int32_t), k_align) : 0;
        const std::size_t o_ptk_vals =
            st.head ? b.add("pruned_tk_vals", topk_elems * sizeof(float), k_align) : 0;
        const std::size_t o_acc =
            st.head
                ? b.add("accept",
                        static_cast<std::size_t>(std::max(num_slots_, kernels_q4::k_max_batch)) *
                            sizeof(kernels::head::AcceptResult),
                        k_align)
                : 0;
        const std::size_t o_hws = st.head ? b.add("head_ws", hwb.scratch_bytes, k_align) : 0;
        const std::size_t o_hct = st.head ? b.add("head_cnt", hwb.counter_bytes, k_align) : 0;
        const std::size_t o_vp =
            (st.head && spec_enabled)
                ? b.add("v_probs",
                        kernels::head::verify_probs_bytes(m_max, model_.vocab_size), k_align)
                : 0;
        const std::size_t o_vr =
            (st.head && spec_enabled)
                ? b.add("v_resid", n_live * kernels::head::verify_resid_bytes(model_.vocab_size),
                        k_align)
                : 0;
        const std::size_t o_ptok =
            st.head ? b.add("prop_tok", static_cast<std::size_t>(m_max) * sizeof(int32_t), k_align)
                    : 0;
        const std::size_t pen_state_bytes =
            n_live * static_cast<std::size_t>(model_.vocab_size) * sizeof(uint32_t);
        const std::size_t o_pstate =
            st.head ? b.add("pen_state", pen_state_bytes, k_align) : 0;
        const std::size_t o_ptok_buf =
            st.head
                ? b.add("pen_tok",
                        static_cast<std::size_t>(std::max<int>(State::k_penalty_chunk, m_max)) *
                            sizeof(int32_t),
                        k_align)
                : 0;
        const std::size_t o_taps = taps_b > 0 ? b.add("taps", taps_b, k_align) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? b.add("moe_ws", mwb.scratch_bytes, k_align) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? b.add("moe_cnt", mwb.counter_bytes, k_align) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? b.add("rtr_ws", rwb.scratch_bytes, k_align) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? b.add("rtr_cnt", rwb.counter_bytes, k_align) : 0;
        const std::size_t o_hcp = b.add("hc_sp", hc_split_partial_b, k_align);
        const std::size_t o_hcd = b.add("hc_sd", hc_split_done_b, k_align);
        const std::size_t o_qsa_u = b.add("qsa_union", qsa_union_b, k_align);

        const bool shard_head = is_sharded_head();
        const int v_loc = head_vocab_loc();
        const std::size_t n_peers =
            shard_head ? static_cast<std::size_t>(tp_size() - 1) : std::size_t{0};
        const std::size_t shard_logits_b =
            shard_head
                ? static_cast<std::size_t>(m_max) * static_cast<std::size_t>(v_loc) * sizeof(float)
                : 0;
        const std::size_t o_log_shard =
            shard_head ? b.add("logits_shard", shard_logits_b, k_align) : 0;
        const std::size_t o_log_peer =
            (shard_head && st.head) ? b.add("logits_peer", n_peers * shard_logits_b, k_align) : 0;
        const std::size_t o_hbest =
            shard_head
                ? b.add("head_best", static_cast<std::size_t>(k_max_decode_m) *
                                         sizeof(kernels_q4::ValId),
                        k_align)
                : 0;
        const std::size_t o_pbest =
            (shard_head && st.head)
                ? b.add("peer_best", n_peers * static_cast<std::size_t>(k_max_decode_m) *
                                         sizeof(kernels_q4::ValId),
                        k_align)
                : 0;
        const std::size_t topk_local_elems =
            static_cast<std::size_t>(k_max_decode_m) *
            static_cast<std::size_t>(kernels_q4::k_sharded_topk_max);
        const std::size_t o_topk_local =
            shard_head ? b.add("topk_local", topk_local_elems * sizeof(kernels_q4::ValId), k_align)
                       : 0;
        const std::size_t o_topk_peers =
            (shard_head && st.head)
                ? b.add("topk_peers", n_peers * topk_local_elems * sizeof(kernels_q4::ValId),
                        k_align)
                : 0;
        const std::size_t o_vstats =
            shard_head ? b.add("vstats", sizeof(kernels_q4::ShardedVerifyStats), k_align) : 0;
        const std::size_t o_pvstats =
            (shard_head && st.head)
                ? b.add("pvstats", n_peers * sizeof(kernels_q4::ShardedVerifyStats), k_align)
                : 0;
        const std::size_t o_rinfo =
            shard_head ? b.add("rinfo", sizeof(kernels_q4::ShardedRejectInfo), k_align) : 0;
        const std::size_t o_pcfg =
            (shard_head || st.head) ? b.add("pen_cfg", 4u * sizeof(float), k_align) : 0;
        const std::size_t shard_pstate_b =
            (shard_head && !st.head) ? static_cast<std::size_t>(v_loc) * sizeof(uint32_t) : 0;
        const std::size_t o_spstate =
            (shard_head && !st.head) ? b.add("shard_pstate", shard_pstate_b, k_align) : 0;
        const std::size_t o_sptok =
            (shard_head && !st.head)
                ? b.add("shard_ptok",
                        static_cast<std::size_t>(std::max<int>(State::k_penalty_chunk, m_max)) *
                            sizeof(int32_t),
                        k_align)
                : 0;

        st.fixed_io_arena.resize(b.finish());
        st.dev_batch_input = reinterpret_cast<BatchInputStageSlot*>(st.fixed_io_arena.at(o_bin));
        st.dev_batch_commit = reinterpret_cast<BatchCommitStageSlot*>(st.fixed_io_arena.at(o_bcm));
        st.dev_solo_tree = reinterpret_cast<SoloTreeStageSlot*>(st.fixed_io_arena.at(o_stree));
        st.dev_batch_tree = reinterpret_cast<BatchTreeStageSlot*>(st.fixed_io_arena.at(o_btree));
        st.dev_batch_tree_commit =
            reinterpret_cast<BatchTreeCommitSlot*>(st.fixed_io_arena.at(o_btcm));
        st.dev_tree_verify =
            st.head ? reinterpret_cast<kernels::head::TreeVerifyResult*>(st.fixed_io_arena.at(o_tver))
                    : nullptr;
        st.dev_flush_path_nodes = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_fpath));
        if (spec_enabled && ng > 0) {
            st.gdn_batch_replay_params.lanes_dev = st.dev_batch_commit->gdn_lanes;
            if (tree_enabled) {
                st.gdn_batch_tree_replay_params.lanes_dev = st.dev_batch_tree_commit->gdn_lanes;
                st.gdn_batch_tree_replay_params.path_nodes_dev = st.dev_batch_tree_commit->path_nodes;
                st.gdn_batch_tree_replay_params.path_lens_dev = st.dev_batch_tree_commit->path_lens;
            }
        }
        if (st.front || st.head) {
            st.dev_tokens = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_tok));
        }
        if (st.front) {
            st.dev_ple_prev = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ple_prev));
            CUDA_CHECK(cudaMemsetAsync(st.dev_ple_prev, 0xFF,
                                       static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                                       s));
            st.dev_embed_stage = reinterpret_cast<__nv_bfloat16*>(st.fixed_io_arena.at(o_emb));
        }
        st.dev_pos = reinterpret_cast<int64_t*>(st.fixed_io_arena.at(o_pos));
        st.gdn_head_counters = gdn_hcnt_b > 0
                                   ? reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_gdn_hcnt))
                                   : nullptr;
        st.gdn_head_counter_bytes = gdn_hcnt_b;
        if (st.gdn_head_counters != nullptr && st.gdn_head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.gdn_head_counters, 0, st.gdn_head_counter_bytes, s));
        }
        st.dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(st.fixed_io_arena.at(o_hc));
        st.moe_scratch = mwb.scratch_bytes > 0 ? st.fixed_io_arena.at(o_mws) : nullptr;
        st.moe_scratch_bytes = mwb.scratch_bytes;
        st.moe_counters = mwb.counter_bytes > 0
                              ? reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_mct))
                              : nullptr;
        st.moe_counter_bytes = mwb.counter_bytes;
        if (st.moe_counters != nullptr && st.moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.moe_counters, 0, st.moe_counter_bytes, s));
        }
        st.router_scratch = rwb.scratch_bytes > 0 ? st.fixed_io_arena.at(o_rws) : nullptr;
        st.router_scratch_bytes = rwb.scratch_bytes;
        st.router_counters = rwb.counter_bytes > 0
                                 ? reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_rct))
                                 : nullptr;
        st.router_counter_bytes = rwb.counter_bytes;
        if (st.router_counters != nullptr && st.router_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.router_counters, 0, st.router_counter_bytes, s));
        }
        st.hc_split_partial = reinterpret_cast<float*>(st.fixed_io_arena.at(o_hcp));
        st.hc_split_done = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_hcd));
        st.hc_split_done_bytes = hc_split_done_b;
        CUDA_CHECK(cudaMemsetAsync(st.hc_split_done, 0, st.hc_split_done_bytes, s));
        st.qsa_union_scratch = st.fixed_io_arena.at(o_qsa_u);
        st.qsa_union_scratch_bytes = qsa_union_b;
        if (st.head) {
            state_->dev_hc_mid = st.dev_hc_mid;
            state_->dev_logits = reinterpret_cast<float*>(st.fixed_io_arena.at(o_log));
            state_->prefill_dev_logits = reinterpret_cast<float*>(st.fixed_io_arena.at(o_pre_log));
            for (std::size_t sl = 0; sl < n_live; ++sl) {
                state_->slots[sl].first_logits_dev =
                    reinterpret_cast<float*>(st.fixed_io_arena.at(o_first_log + sl * first_log_stride));
            }
            state_->dev_argmax = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_arg));
            state_->dev_topk_ids = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ptk_ids));
            state_->dev_topk_vals = reinterpret_cast<float*>(st.fixed_io_arena.at(o_ptk_vals));
            state_->dev_accept =
                reinterpret_cast<kernels::head::AcceptResult*>(st.fixed_io_arena.at(o_acc));
            state_->head_scratch = st.fixed_io_arena.at(o_hws);
            state_->head_scratch_bytes = hwb.scratch_bytes;
            state_->head_counters = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_hct));
            state_->head_counter_bytes = hwb.counter_bytes;
            if (state_->head_counters != nullptr && state_->head_counter_bytes > 0) {
                CUDA_CHECK(cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, s));
            }
            state_->verify_probs =
                spec_enabled ? reinterpret_cast<float*>(st.fixed_io_arena.at(o_vp)) : nullptr;
            state_->verify_resid =
                spec_enabled ? reinterpret_cast<float*>(st.fixed_io_arena.at(o_vr)) : nullptr;
            state_->dev_prop_tokens = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ptok));
            state_->dev_penalty_state = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_pstate));
            CUDA_CHECK(cudaMemsetAsync(state_->dev_penalty_state, 0, pen_state_bytes, s));
            for (std::size_t sl = 0; sl < n_live; ++sl) {
                state_->slots[sl].dev_penalty_state =
                    state_->dev_penalty_state + sl * static_cast<std::size_t>(model_.vocab_size);
            }
            state_->dev_penalty_tokens =
                reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ptok_buf));
            st.dev_penalty_state = state_->dev_penalty_state;
            st.dev_penalty_tokens = state_->dev_penalty_tokens;
            state_->dev_taps =
                taps_b > 0 ? reinterpret_cast<uint16_t*>(st.fixed_io_arena.at(o_taps)) : nullptr;
        }
        if (shard_head || st.head) {
            st.dev_pen_cfg = reinterpret_cast<float*>(st.fixed_io_arena.at(o_pcfg));
            CUDA_CHECK(cudaMemsetAsync(st.dev_pen_cfg, 0, 4u * sizeof(float), s));
        }
        if (shard_head) {
            st.dev_logits_shard = reinterpret_cast<float*>(st.fixed_io_arena.at(o_log_shard));
            st.dev_head_best =
                reinterpret_cast<kernels_q4::ValId*>(st.fixed_io_arena.at(o_hbest));
            st.dev_topk_local =
                reinterpret_cast<kernels_q4::ValId*>(st.fixed_io_arena.at(o_topk_local));
            st.dev_verify_stats =
                reinterpret_cast<kernels_q4::ShardedVerifyStats*>(st.fixed_io_arena.at(o_vstats));
            st.dev_reject_info =
                reinterpret_cast<kernels_q4::ShardedRejectInfo*>(st.fixed_io_arena.at(o_rinfo));
            if (st.head) {
                state_->dev_logits_peer =
                    reinterpret_cast<float*>(st.fixed_io_arena.at(o_log_peer));
                st.dev_peer_best =
                    reinterpret_cast<kernels_q4::ValId*>(st.fixed_io_arena.at(o_pbest));
                st.dev_topk_peers =
                    reinterpret_cast<kernels_q4::ValId*>(st.fixed_io_arena.at(o_topk_peers));
                st.dev_peer_verify_stats = reinterpret_cast<kernels_q4::ShardedVerifyStats*>(
                    st.fixed_io_arena.at(o_pvstats));
            } else {
                st.dev_penalty_state =
                    reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_spstate));
                st.dev_penalty_tokens =
                    reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_sptok));
                CUDA_CHECK(cudaMemsetAsync(st.dev_penalty_state, 0, shard_pstate_b, s));
            }
        }
    }

    const StageSlotState& ss0 = st.slots[0];
    std::copy(std::begin(ss0.kv_k), std::end(ss0.kv_k), std::begin(st.kv_k));
    std::copy(std::begin(ss0.kv_v), std::end(ss0.kv_v), std::begin(st.kv_v));
    std::copy(std::begin(ss0.kv_aux), std::end(ss0.kv_aux), std::begin(st.kv_aux));
    std::copy(std::begin(ss0.kv_k_sink), std::end(ss0.kv_k_sink), std::begin(st.kv_k_sink));
    std::copy(std::begin(ss0.kv_v_sink), std::end(ss0.kv_v_sink), std::begin(st.kv_v_sink));
    std::copy(std::begin(ss0.kv_k_win), std::end(ss0.kv_k_win), std::begin(st.kv_k_win));
    std::copy(std::begin(ss0.kv_v_win), std::end(ss0.kv_v_win), std::begin(st.kv_v_win));
    std::copy(std::begin(ss0.qsa_k_tail), std::end(ss0.qsa_k_tail), std::begin(st.qsa_k_tail));
    std::copy(std::begin(ss0.qsa_k_tail_snap), std::end(ss0.qsa_k_tail_snap),
              std::begin(st.qsa_k_tail_snap));
    std::copy(std::begin(ss0.qsa_k_pool), std::end(ss0.qsa_k_pool), std::begin(st.qsa_k_pool));
    st.gdn_conv = ss0.gdn_conv;
    st.gdn_rec = ss0.gdn_rec;
    st.gdn_conv_snap = ss0.gdn_conv_snap;
    st.ple_conv = ss0.ple_conv;
    st.ple_conv_snap = ss0.ple_conv_snap;
    st.ckpt_gdn = ss0.ckpt_gdn;
    st.ckpt_ple = ss0.ckpt_ple;
    st.ckpt_qsa_tail = ss0.ckpt_qsa_tail;
    st.ckpt_k_sink = ss0.ckpt_k_sink;
    st.ckpt_v_sink = ss0.ckpt_v_sink;
    st.ckpt_k_win = ss0.ckpt_k_win;
    st.ckpt_v_win = ss0.ckpt_v_win;
    if (st.head) {
        state_->ckpt_logits = state_->slots[0].ckpt_logits;
        state_->ckpt_meta = state_->slots[0].ckpt_meta;
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->ple_prefetch.cancel_noexcept();
    if (!state_->stages.empty()) {
        const cuda::ScopedDevice guard(state_->head().spec.device);
        state_->pruned_head.reset();
        state_->pruned_head_max_rows = 0;
    }
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);
    state_->num_slots = num_slots_;
    state_->dummy_slot = num_slots_;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    state_->slots.resize(static_cast<std::size_t>(num_slots_));
    for (std::size_t sl_idx = 0; sl_idx < state_->slots.size(); ++sl_idx) {
        SlotState& sl = state_->slots[sl_idx];
        sl = SlotState{};
        const int suf_cap = (sl_idx == 0) ? std::max(ctx_tokens, draft::k_slot_suffix_hist_tokens)
                                          : draft::k_slot_suffix_hist_tokens;
        sl.suffix = draft::ConsensusSuffix(suf_cap, img_pad_id);
        sl.suffix_aimd.reset();
        sl.draft_policy.configure(false);
    }
    state_->pending_gdn_fold = PendingSoloGdnFold{};
    batch_draft_policy_.reset();

    for (StageState& st : state_->stages) allocate_stage_state(st, ctx_tokens);

    {
        const cuda::ScopedDevice guard(state_->head().spec.device);
        const int host_out_cap = std::max(kernels_q4::k_hc_int8_max_m, k_wide_verify_max_m);
        const std::size_t host_tk_elems =
            static_cast<std::size_t>(host_out_cap) *
            static_cast<std::size_t>(kernels::head::pruned::k_max_top_k);
        ArenaPack pb;
        const std::size_t o_out_tok =
            pb.add("out_tok", static_cast<std::size_t>(host_out_cap) * sizeof(int32_t), k_align);
        const std::size_t o_tk_ids =
            pb.add("tk_ids", host_tk_elems * sizeof(int32_t), k_align);
        const std::size_t o_tk_vals =
            pb.add("tk_vals", host_tk_elems * sizeof(float), k_align);
        const std::size_t o_acc =
            pb.add("accept",
                   static_cast<std::size_t>(kernels_q4::k_max_batch) *
                       sizeof(kernels::head::AcceptResult),
                   k_align);
        const std::size_t o_dcnt =
            pb.add("draft_cnt",
                   static_cast<std::size_t>(kernels_q4::k_max_batch) * sizeof(int32_t), k_align);
        const std::size_t o_dtok =
            pb.add("draft_tok",
                   static_cast<std::size_t>(kernels_q4::k_hc_int8_max_m) * sizeof(int32_t),
                   k_align);
        const std::size_t o_cmeta =
            pb.add("ckpt_meta",
                   static_cast<std::size_t>(kernels_q4::k_max_batch) * sizeof(CheckpointMeta),
                   k_align);
        const std::size_t o_in_ring =
            pb.add("in_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(InputStageSlot),
                   k_align);
        const std::size_t o_bin_ring =
            pb.add("bin_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(BatchInputStageSlot),
                   k_align);
        const std::size_t o_bcm_ring =
            pb.add("bcm_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(BatchCommitStageSlot),
                   k_align);
        const std::size_t o_stree_ring =
            pb.add("stree_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(SoloTreeStageSlot),
                   k_align);
        const std::size_t o_btree_ring =
            pb.add("btree_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(BatchTreeStageSlot),
                   k_align);
        const std::size_t o_btcm_ring =
            pb.add("btcm_ring",
                   static_cast<std::size_t>(k_input_stage_slots) * sizeof(BatchTreeCommitSlot),
                   k_align);
        const std::size_t o_tver =
            pb.add("tree_verify",
                   static_cast<std::size_t>(kernels_q4::k_max_batch) *
                       sizeof(kernels::head::TreeVerifyResult),
                   k_align);
        const std::size_t o_tspec =
            pb.add("tree_spec",
                   static_cast<std::size_t>(kernels_q4::k_max_batch) * sizeof(dflash2::TreeSpec),
                   k_align);
        const std::size_t o_tevict = pb.add("tree_evict", sizeof(dflash2::TreeSpec), k_align);
        const std::size_t o_tmeta = pb.add("tree_meta", sizeof(dflash2::TreeDraftMeta), k_align);
        const std::size_t o_fpath =
            pb.add("flush_path", static_cast<std::size_t>(k_max_solo_tree_nodes) * sizeof(int32_t),
                   k_align);
        const std::size_t o_pen_tok =
            pb.add("pen_tok",
                   static_cast<std::size_t>(State::k_penalty_chunk) * sizeof(int32_t), k_align);
        const std::size_t o_pen_cfg = pb.add("pen_cfg", 4u * sizeof(float), k_align);
        const std::size_t io_pinned_bytes = pb.finish();

        auto pinned = cuda::try_pin(io_pinned_bytes);
        if (!pinned) {
            perf::state().note("pageable_h2d",
                               "qwen4: io_pinned fallback to pageable host memory");
        }
        state_->io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_pinned_bytes);
        std::byte* const p = state_->io_pinned.data();
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + o_out_tok);
        state_->host_topk_ids_pinned = reinterpret_cast<int32_t*>(p + o_tk_ids);
        state_->host_topk_vals_pinned = reinterpret_cast<float*>(p + o_tk_vals);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + o_acc);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + o_dcnt);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + o_dtok);
        state_->host_ckpt_meta_pinned = reinterpret_cast<CheckpointMeta*>(p + o_cmeta);
        state_->host_input_ring_pinned = reinterpret_cast<InputStageSlot*>(p + o_in_ring);
        state_->input_ring_slot = 0;
        state_->host_batch_input_ring_pinned =
            reinterpret_cast<BatchInputStageSlot*>(p + o_bin_ring);
        state_->batch_input_ring_slot = 0;
        state_->host_batch_commit_ring_pinned =
            reinterpret_cast<BatchCommitStageSlot*>(p + o_bcm_ring);
        state_->batch_commit_ring_slot = 0;
        state_->host_solo_tree_ring_pinned = reinterpret_cast<SoloTreeStageSlot*>(p + o_stree_ring);
        state_->solo_tree_ring_slot = 0;
        state_->host_batch_tree_ring_pinned = reinterpret_cast<BatchTreeStageSlot*>(p + o_btree_ring);
        state_->batch_tree_ring_slot = 0;
        state_->host_batch_tree_commit_ring_pinned =
            reinterpret_cast<BatchTreeCommitSlot*>(p + o_btcm_ring);
        state_->batch_tree_commit_ring_slot = 0;
        state_->host_tree_verify_pinned =
            reinterpret_cast<kernels::head::TreeVerifyResult*>(p + o_tver);
        state_->host_tree_spec_pinned = reinterpret_cast<dflash2::TreeSpec*>(p + o_tspec);
        state_->host_tree_evict_pinned = reinterpret_cast<dflash2::TreeSpec*>(p + o_tevict);
        state_->host_tree_meta_pinned = reinterpret_cast<dflash2::TreeDraftMeta*>(p + o_tmeta);
        state_->host_flush_path_pinned = reinterpret_cast<int32_t*>(p + o_fpath);
        state_->host_penalty_tokens_pinned = reinterpret_cast<int32_t*>(p + o_pen_tok);
        state_->host_pen_cfg_pinned = reinterpret_cast<float*>(p + o_pen_cfg);
        if (state_->ckpt_meta_h2d_pending && state_->ckpt_meta_h2d_done) {
            state_->ckpt_meta_h2d_done.sync();
        }
        state_->ckpt_meta_h2d_done = cuda::Event::create();
        state_->ckpt_meta_h2d_pending = false;
    }

    if (state_->has_ple) {
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int m_max = state_->max_decode_rows;
        const int chunk_cap =
            std::max(m_max, std::min(cfg_.profile.prefill_chunk_tokens, k_max_prefill_chunk));
        const std::size_t per_tok_bytes =
            static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        const std::size_t want_bytes =
            std::min(k_max_ple_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes = math::align_up(
            std::max(want_bytes, static_cast<std::size_t>(m_max) * per_tok_bytes), k_align);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        state_->ple_ring_slot = 0;
        state_->prefill_ple_max_stage_tokens = state_->ple_max_stage_tokens;
        for (StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            for (std::size_t i = 0; i < 2; ++i) {
                if (st.ple_host_in_flight[i] && st.ple_host_done[i]) {
                    st.ple_host_done[i].sync();
                }
                if (st.prefill_ple_host_in_flight[i] && st.prefill_ple_host_done[i]) {
                    st.prefill_ple_host_done[i].sync();
                }
            }
            if (st.ple_copy_stream) cuda::drain_teardown(st.ple_copy_stream.get());
        }
        {
            const cuda::ScopedDevice guard(state_->front().spec.device);
            for (std::size_t s = 0; s < 2; ++s) {
                auto pinned = cuda::try_pin(stage_bytes);
                if (!pinned) {
                    perf::state().note("pageable_h2d",
                                       "qwen4: ple_host_ring fallback to pageable host memory");
                }
                state_->ple_host_ring[s] =
                    pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);

                auto pre_pinned = cuda::try_pin(stage_bytes);
                if (!pre_pinned) {
                    perf::state().note("pageable_h2d",
                                       "qwen4: prefill_ple_ring fallback to pageable host memory");
                }
                state_->prefill_ple_ring[s] =
                    pre_pinned ? std::move(*pre_pinned) : cuda::PinnedHost::unpinned(stage_bytes);
            }
        }
        for (StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            st.ple_copy_stream = cuda::OwnedStream::create(false);
            st.ple_ready_event = cuda::Event::create();
            st.ple_consumed_event = cuda::Event::create();
            st.ple_host_done[0] = cuda::Event::create();
            st.ple_host_done[1] = cuda::Event::create();
            st.ple_host_in_flight = {false, false};
            st.ple_dev_in_use = false;
            st.ple_dev_raw = cuda::DeviceBuffer(stage_bytes);

            for (std::size_t slot_i = 0; slot_i < 2; ++slot_i) {
                st.prefill_ple_ready_event[slot_i] = cuda::Event::create();
                st.prefill_ple_consumed_event[slot_i] = cuda::Event::create();
                st.prefill_ple_host_done[slot_i] = cuda::Event::create();
                st.prefill_ple_host_in_flight[slot_i] = false;
                st.prefill_ple_dev_in_use[slot_i] = false;
                st.prefill_ple_dev_raw[slot_i] = cuda::DeviceBuffer(stage_bytes);
            }
        }
    }
}

std::size_t Qwen4Runtime::measure_stage_prefill_scratch(const StageState& st,
                                                        int chunk_cap) const {
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    auto hc_norm = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    if (st.head && num_taps_ > 0) (void)mp.alloc<uint16_t>(chunk_cap, num_taps_ * model_.hidden);
    (void)mp.alloc<int32_t>(chunk_cap, 3);
    if (st.front && has_ple_uva()) {
        (void)mp.alloc<int32_t>(chunk_cap, 1);
        (void)mp.alloc<int32_t>(k_max_ple_ngram, 1);
    }
    if (st.front) {
        auto sc = mp.scope();
        if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(chunk_cap, 1);
        (void)mp.alloc<__nv_bfloat16>(chunk_cap, model_.hidden);
    }
    HcPrefillCache hc_cache = alloc_hc_prefill_cache(mp, chunk_cap, hc_norm);
    HcPrefillCache* const hc_cache_ptr = hc_cache.active ? &hc_cache : nullptr;
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
        run_layer(mp, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(st, il, st.spec.layer_end, false), false, 0, nullptr, nullptr,
                  true, false, false, nullptr, 0, 1, 1, 0, -1, nullptr, nullptr, nullptr,
                  hc_cache_ptr, next_layer_hc(st, il, st.spec.layer_end, false));
    }
    if (st.head || is_sharded_head()) {
        const HcWeights& stage_hc_head =
            weights_->stages[static_cast<std::size_t>(st.stage_idx)].hc_head;
        if (st.head && tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)] >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(mp, stage_hc_head, hc_state, {}, nullptr, false, false, nullptr, 0, -1,
                             dummy_q8, nullptr, hc_cache_ptr);
        }
        auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mp, stage_hc_head, last_hc, {}, nullptr, false, false, nullptr, 0,
                                  -1, dummy_q8);
        make_stage_lm_head(st.stage_idx).forward(mp, final_h, {nullptr, 1, head_vocab_loc()});
    }
    return mp.total_bytes();
}

std::size_t Qwen4Runtime::measure_stage_prefill_peak(const StageState& st,
                                                     int chunk_cap) const {
    std::size_t peak = measure_stage_prefill_scratch(st, chunk_cap);
    if (chunk_cap >= kernels::attn::k_qsa_u16_min_m) {
        peak = std::max(
            peak, measure_stage_prefill_scratch(st, kernels::attn::k_qsa_u16_min_m - 1));
    }
    if (chunk_cap >= k_hc_prefill_min_tokens) {
        peak = std::max(peak, measure_stage_prefill_scratch(st, k_hc_prefill_min_tokens - 1));
    }
    return peak;
}

std::size_t Qwen4Runtime::measure_stage_wide_verify_scratch(const StageState& st) const {
    if (is_tp() || state_->stages.size() != 1) return 0;
    const int m_max = std::min(wide_verify_max_draft() + 1, state_->max_ctx);
    if (m_max <= wide_verify_min_draft()) return 0;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int nf = st.num_full();
    const int ng = st.num_gdn();
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_kv =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
    const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = 2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd;

    auto measure_wide = [&](int m) -> std::size_t {
        nn::Ctx mw = nn::Ctx::measure();
        if (kv::is_sealed(state_->kv_fmt) && nf > 0 && st.kv_win_bytes > 0) {
            (void)mw.alloc_ws(static_cast<std::size_t>(nf) * 2u * st.kv_win_bytes);
        }
        if (nf > 0) {
            (void)mw.alloc<float>(nf, ratio * idx_hd);
            (void)mw.alloc<__nv_bfloat16>(nf * m, idx_kv * idx_hd);
        }
        if (state_->has_ple) {
            (void)mw.alloc<__nv_bfloat16>(m, hc_dim);
        }
        if (ng > 0) {
            (void)mw.alloc<__nv_bfloat16>(ng * m, qkv_dim);
            (void)mw.alloc<__nv_bfloat16>(ng * m, 2 * gdn_vh);
        }
        auto hc_state = mw.alloc<__nv_bfloat16>(m, hc_dim);
        auto hc_norm = mw.alloc<__nv_bfloat16>(m, hc_dim);
        if (num_taps_ > 0) (void)mw.alloc<uint16_t>(m, num_taps_ * hidden);
        if (has_ple_uva()) {
            (void)mw.alloc<int32_t>(m, 1);
            (void)mw.alloc<int32_t>(k_max_ple_ngram, 1);
        }
        {
            auto sc = mw.scope();
            if (!weights_->embed_on_host) (void)mw.alloc<int32_t>(m, 1);
            (void)mw.alloc<__nv_bfloat16>(m, hidden);
        }
        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        WideVerifyState dummy_ws{};
        for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
            run_layer(mw, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(st, il, st.spec.layer_end, false), false, 0, nullptr,
                      nullptr, true, false, false, nullptr, 0, 1, 1, 0, -1, nullptr, nullptr,
                      &dummy_ws);
        }
        {
            auto sc = mw.scope();
            const HcWeights& stage_hc_head = weights_->stages[0].hc_head;
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(mw, stage_hc_head, hc_state, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            const int dense_tile = std::min(m, k_max_decode_m);
            make_stage_lm_head(0).forward(mw, final_h.slice(0, dense_tile),
                                          {nullptr, dense_tile, model_.vocab_size});
        }
        {
            auto sc = mw.scope();
            if (ng > 0) {
                const kernels::gdn::Shape gshape{
                    .k_heads = gdn_kh,
                    .v_heads = gdn_vh,
                    .head_dim = gdn_hd,
                    .conv_k = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k,
                    .rms_eps = model_.rms_norm_eps,
                    .head_map = kernels::gdn::HeadMap::grouped,
                };
                (void)mw.alloc<__nv_bfloat16>(m, gdn_vh * gdn_hd);
                (void)mw.alloc_ws(std::max(kernels::gdn::prefill_conv_workspace_bytes(gshape, m),
                                           static_cast<std::size_t>(m) *
                                               static_cast<std::size_t>(qkv_dim) *
                                               sizeof(__nv_bfloat16)));
            }
            if (state_->has_ple) {
                (void)mw.alloc<__nv_bfloat16>(m, hc_dim);
            }
        }
        return mw.total_bytes();
    };

    std::size_t peak = measure_wide(m_max);
    if (m_max >= kernels::attn::k_qsa_u16_min_m) {
        peak = std::max(peak, measure_wide(kernels::attn::k_qsa_u16_min_m - 1));
    }
    return peak;
}

void Qwen4Runtime::allocate_stage_scratch(StageState& st, int chunk_cap) {
    const cuda::ScopedDevice guard(st.spec.device);
    const bool spec_enabled = (drafter_ != nullptr || cfg_.enable_spec);
    const bool tree_enabled = spec_enabled && !is_tp() && state_->stages.size() == 1;
    const int b_bucket_max = max_batch_bucket(num_slots_);
    TreeRunCtx dummy_solo_tree{};
    dummy_solo_tree.active = true;
    dummy_solo_tree.batched = false;
    TreeRunCtx dummy_bat_tree{};
    dummy_bat_tree.active = true;
    dummy_bat_tree.batched = true;
    std::size_t decode_bytes = 0;
    for (std::size_t i = 0; i < segments_.size(); ++i) {
        if (!is_tp() && segments_[i].stage != st.stage_idx) continue;
        auto measure_case = [&](int m_tokens, int b_bucket, bool record_snaps, bool sparse_qsa,
                                const TreeRunCtx* tree_ctx = nullptr) {
            if (is_sharded_head() && b_bucket == 0) {
                for (const HeadMode hm : {HeadMode::sharded_logits, HeadMode::sharded_argmax}) {
                    nn::Ctx m = nn::Ctx::measure();
                    emit_decode_segment(m, st, segments_[i], m_tokens, record_snaps, sparse_qsa,
                                        sparse_qsa ? state_->max_qsa_blocks : 0, b_bucket, hm,
                                        false, 0, tree_ctx);
                    decode_bytes = std::max(decode_bytes, m.total_bytes());
                }
                return;
            }
            if (!is_sharded_head()) {
                nn::Ctx m_full = nn::Ctx::measure();
                emit_decode_segment(m_full, st, segments_[i], m_tokens, record_snaps, sparse_qsa,
                                    sparse_qsa ? state_->max_qsa_blocks : 0, b_bucket,
                                    HeadMode::full_logits, false, 0, tree_ctx);
                decode_bytes = std::max(decode_bytes, m_full.total_bytes());
                if (can_fuse_unsharded_argmax(m_tokens)) {
                    nn::Ctx m_fused = nn::Ctx::measure();
                    emit_decode_segment(m_fused, st, segments_[i], m_tokens, record_snaps,
                                        sparse_qsa, sparse_qsa ? state_->max_qsa_blocks : 0,
                                        b_bucket, HeadMode::fused_argmax, false, 0, tree_ctx);
                    decode_bytes = std::max(decode_bytes, m_fused.total_bytes());
                }
                return;
            }
            nn::Ctx m = nn::Ctx::measure();
            emit_decode_segment(m, st, segments_[i], m_tokens, record_snaps, sparse_qsa,
                                sparse_qsa ? state_->max_qsa_blocks : 0, b_bucket,
                                HeadMode::full_logits, false, 0, tree_ctx);
            decode_bytes = std::max(decode_bytes, m.total_bytes());
        };
        for (const bool sparse_qsa : {false, true}) {
            measure_case(1, 0, false, sparse_qsa);
            measure_case(k_max_decode_m, 0, false, sparse_qsa);
            if (spec_enabled) {
                measure_case(k_max_decode_m, 0, true, sparse_qsa);
            }
            if (tree_enabled) {
                measure_case(k_max_solo_tree_nodes, 0, true, sparse_qsa, &dummy_solo_tree);
            }
            for (const int b : {1, 2, 3, 4, 8}) {
                if (b > b_bucket_max) break;
                for (const int ms : {1, 2, 4, 5, 6, 8}) {
                    if (ms > k_max_decode_m) break;
                    measure_case(b * ms, b, false, sparse_qsa);
                    if (spec_enabled) {
                        measure_case(b * ms, b, true, sparse_qsa);
                    }
                    if (tree_enabled && b >= 2 && b <= 4 && ms >= 4 && b * ms <= 32) {
                        measure_case(b * ms, b, true, sparse_qsa, &dummy_bat_tree);
                    }
                }
            }
        }
    }
    st.decode_scratch.resize(std::max(decode_bytes, std::size_t{4096}));

    const std::size_t prefill_b = measure_stage_prefill_peak(st, chunk_cap);
    const std::size_t wide_b = measure_stage_wide_verify_scratch(st);
    st.prefill_scratch.resize(std::max({prefill_b, wide_b, std::size_t{4096}}));
}

void Qwen4Runtime::allocate_scratch() {
    int cap = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, k_max_prefill_chunk));
    if (state_->max_ctx > 0) cap = std::min(cap, state_->max_ctx);
    if (state_->has_ple) {
        const int ple_cap = state_->prefill_ple_max_stage_tokens > 0
                                ? state_->prefill_ple_max_stage_tokens
                                : state_->ple_max_stage_tokens;
        if (ple_cap > 0) cap = std::min(cap, ple_cap);
    }
    if (cap > 2048) {
        for (const StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t need =
                std::max(measure_stage_prefill_peak(st, cap),
                         measure_stage_wide_verify_scratch(st));
            if (free_bytes < need || (free_bytes - need) < k_4k_chunk_vram_headroom_bytes) {
                cap = 2048;
                break;
            }
        }
    }
    state_->prefill_chunk_cap = cap;
    for (StageState& st : state_->stages) allocate_stage_scratch(st, cap);
}

void Qwen4Runtime::init_pruned_head() {
    if (is_sharded_head() || !cfg_.use_pruned_unembed || weights_ == nullptr ||
        !model::PrunedHead::supports(weights_->lm_head)) {
        return;
    }
    StageState& head = state_->head();
    const cuda::ScopedDevice guard(head.spec.device);
    const int vocab_rows = std::min(weights_->lm_head.rows, model_.vocab_size);
    const int hi_rows = kernels::head::pruned::k_max_batch_rows;
    const int lo_rows = kernels::head::pruned::k_max_rows;
    int max_ws_rows = lo_rows;
    if (vocab_rows > 0) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t usable = free_bytes > k_pruned_head_vram_headroom_bytes
                                       ? (free_bytes - k_pruned_head_vram_headroom_bytes)
                                       : 0;
        const std::size_t idx_b =
            kernels::head::pruned::index_bytes(vocab_rows, weights_->lm_head.cols).total_bytes;
        if (model::PrunedHead::fits_usable_vram(
                usable, idx_b, kernels::head::pruned::workspace_bytes(hi_rows, vocab_rows))) {
            max_ws_rows = hi_rows;
        }
    }
    if (state_->pruned_head.init(
            weights_->lm_head, model_.vocab_size, cfg_.facts, head.stream.get(),
            k_pruned_head_vram_headroom_bytes,
            "qwen4: insufficient VRAM headroom for pruned unembed; using dense head", 0,
            max_ws_rows)) {
        state_->pruned_head_max_rows = max_ws_rows;
        cuda::sync_setup(head.stream.get());
    } else {
        state_->pruned_head_max_rows = 0;
    }
}

HeadMode Qwen4Runtime::select_unsharded_head_mode(int m, bool greedy, int top_k,
                                                  bool with_penalty) const noexcept {
    if (is_sharded_head()) return HeadMode::sharded_logits;
    if (with_penalty) {
        return (greedy && can_fuse_unsharded_argmax(m)) ? HeadMode::fused_argmax
                                                        : HeadMode::full_logits;
    }
    const int eff_k = greedy ? 1 : top_k;
    const models::HeadPath hp = models::select_head_path(models::HeadQuery{
        .m = m,
        .top_k = eff_k,
        .pruned_max_m = state_->pruned_head_max_rows,
        .pruned_max_k = kernels::head::pruned::k_max_top_k,
        .has_pruned = state_->pruned_head.ready,
        .has_s8tc_q6k = false,
        .dense_head_fast_multi_row =
            weights_ != nullptr &&
            models::prefer_dense_multi_row_topk(weights_->lm_head.format, cfg_.facts.cc_major),
    });
    if (hp == models::HeadPath::pruned_argmax) return HeadMode::pruned_argmax;
    if (hp == models::HeadPath::pruned_topk) return HeadMode::pruned_topk;
    if (greedy && can_fuse_unsharded_argmax(m)) return HeadMode::fused_argmax;
    return HeadMode::full_logits;
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    clear_graphs();
    allocate_state(fitted_ctx_tokens);
    allocate_scratch();
    init_pruned_head();
    const kernels::attn::GqaShape gqa_shape{
        .q_heads = local_model_.q_heads > 0 ? local_model_.q_heads : k_q_heads,
        .kv_heads = local_model_.kv_heads > 0 ? local_model_.kv_heads : k_kv_heads,
        .head_dim = local_model_.head_dim > 0 ? local_model_.head_dim : k_head_dim,
    };
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        kernels::dense::ensure_q8_scratch(st.stream.get());
        if (st.aux_stream) kernels::dense::ensure_q8_scratch(st.aux_stream.get());
        kernels::attn::gqa_warmup_smem_attributes(state_->kv_fmt, gqa_shape);
    }
    {
        const cuda::ScopedDevice guard(state_->head().spec.device);
        if (drafter_ != nullptr && num_slots_ > 1 && drafter_->num_slots() != num_slots_) {
            drafter_->configure_slots(num_slots_, stream());
        }
        resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    }
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::reset_state() {
    state_->ple_prefetch.cancel_noexcept();
    state_->pending_gdn_fold = PendingSoloGdnFold{};
    batch_draft_policy_.reset_request();
    if (ar_ && !ar_.poll().ok()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            if (st.aux_stream) cuda::drain_teardown(st.aux_stream.get());
            cuda::drain_teardown(st.stream.get());
        }
        ar_.recover();
    }
    const int iv = full_interval(model_);
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pool_b =
        static_cast<std::size_t>(state_->max_qsa_blocks) * static_cast<std::size_t>(idx_hd);
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss0 = st.slots[0];
        if (ss0.gdn_base != nullptr && ss0.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(ss0.gdn_base, 0, ss0.gdn_bytes, s));
        }
        if (st.front && ss0.ple_conv != nullptr && ss0.ple_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(ss0.ple_conv, 0, ss0.ple_bytes, s));
        }
        if (!st.full_layers.empty() && st.qsa_arena) {
            const auto last_f =
                static_cast<std::size_t>(full_attn_index(st.full_layers.back(), iv));
            const auto* const end_ptr =
                reinterpret_cast<const std::byte*>(ss0.qsa_k_pool[last_f]) + pool_b;
            const auto slot0_qsa_bytes =
                static_cast<std::size_t>(end_ptr - static_cast<const std::byte*>(st.qsa_arena.data()));
            CUDA_CHECK(cudaMemsetAsync(st.qsa_arena.data(), 0, slot0_qsa_bytes, s));
        }
        if (st.head && state_->head_counters && state_->head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, s));
        }
        if (st.moe_counters && st.moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.moe_counters, 0, st.moe_counter_bytes, s));
        }
        if (st.router_counters && st.router_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.router_counters, 0, st.router_counter_bytes, s));
        }
        if (st.hc_split_done && st.hc_split_done_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.hc_split_done, 0, st.hc_split_done_bytes, s));
        }
        if (st.gdn_head_counters && st.gdn_head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.gdn_head_counters, 0, st.gdn_head_counter_bytes, s));
        }
        if (st.head && state_->slots[0].ckpt_meta != nullptr) {
            CUDA_CHECK(
                cudaMemsetAsync(state_->slots[0].ckpt_meta, 0, sizeof(CheckpointMeta), s));
        }
    }
    state_->token_history.clear();
    state_->cur_pos = 0;
    state_->sealed_blocks = kv::k_seal_sink_tokens / kv::k_seal_block_tokens;
    state_->rope_pos_delta = 0;
    state_->ckpt_meta_dirty = false;
    if (!state_->slots.empty()) {
        state_->slots[0].has_first_logits = false;
        state_->slots[0].suffix.reset();
        state_->slots[0].suffix_aimd.reset();
        state_->slots[0].draft_policy.reset_request();
        state_->slots[0].prefill.clear();
        state_->slots[0].decode.clear();
    }
    sync_legacy_to_slot0();
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    if (is_tp()) {
        return state_->stages.size() *
               (kv::total_bytes(state_->kv_fmt, tokens, local_model_) + qsa_pool);
    }
    return kv::total_bytes(state_->kv_fmt, tokens, model_) + qsa_pool;
}

void Qwen4Runtime::save_device_checkpoint() {
    flush_pending_solo_gdn_fold();
    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss0 = st.slots[0];
        if (ss0.gdn_base != nullptr && ss0.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_gdn, ss0.gdn_base, ss0.gdn_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (st.front && state_->has_ple && ss0.ple_conv != nullptr && ss0.ple_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_ple, ss0.ple_conv, ss0.ple_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(ss0.ckpt_qsa_tail) + i * tail_b,
                                       ss0.qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_k_sink[f], ss0.kv_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_v_sink[f], ss0.kv_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_k_win[f], ss0.kv_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.ckpt_v_win[f], ss0.kv_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
        if (st.head) {
            CUDA_CHECK(cudaMemcpyAsync(state_->slots[0].ckpt_logits, state_->dev_logits,
                                       static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
            CheckpointMeta meta{};
            meta.rope_pos_delta = state_->rope_pos_delta;
            meta.pos = state_->cur_pos;
            const int hist_len = static_cast<int>(state_->token_history.size());
            const int keep = std::min(hist_len, k_max_ple_ngram);
            meta.tail_len = keep;
            for (int k = 0; k < keep; ++k) {
                meta.tail_tokens[k] =
                    state_->token_history[static_cast<std::size_t>(hist_len - keep + k)];
            }
            if (state_->ckpt_meta_h2d_pending) {
                state_->ckpt_meta_h2d_done.sync();
                state_->ckpt_meta_h2d_pending = false;
            }
            *state_->host_ckpt_meta_pinned = meta;
            CUDA_CHECK(cudaMemcpyAsync(state_->slots[0].ckpt_meta, state_->host_ckpt_meta_pinned,
                                       sizeof(CheckpointMeta), cudaMemcpyHostToDevice, s));
            state_->ckpt_meta_h2d_done.record(s);
            state_->ckpt_meta_h2d_pending = true;
        }
    }
    state_->ckpt_token_history = state_->token_history;
    state_->ckpt_pos = state_->cur_pos;
    state_->ckpt_rope_pos_delta = state_->rope_pos_delta;
    state_->ckpt_meta_dirty = false;
    if (!state_->slots.empty()) {
        state_->slots[0].suffix.save_checkpoint();
    }
    sync_legacy_to_slot0();
}

void Qwen4Runtime::restore_device_checkpoint() {
    if (state_->pending_gdn_fold.active) {
        if (state_->pending_gdn_fold.slot == 0) {
            state_->pending_gdn_fold = PendingSoloGdnFold{};
        } else {
            flush_pending_solo_gdn_fold();
        }
    }
    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss0 = st.slots[0];
        if (ss0.gdn_base != nullptr && ss0.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss0.gdn_base, ss0.ckpt_gdn, ss0.gdn_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (st.front && state_->has_ple && ss0.ple_conv != nullptr && ss0.ple_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss0.ple_conv, ss0.ckpt_ple, ss0.ple_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(ss0.qsa_k_tail[f],
                                       static_cast<const std::byte*>(ss0.ckpt_qsa_tail) +
                                           i * tail_b,
                                       tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(ss0.kv_k_sink[f], ss0.ckpt_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.kv_v_sink[f], ss0.ckpt_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.kv_k_win[f], ss0.ckpt_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss0.kv_v_win[f], ss0.ckpt_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }
    const bool meta_dirty =
        state_->ckpt_meta_dirty || (!state_->slots.empty() && state_->slots[0].ckpt_meta_dirty);
    if (meta_dirty && state_->slots[0].ckpt_meta != nullptr) {
        const StageState& head = state_->head();
        const cuda::ScopedDevice guard(head.spec.device);
        const Stream hs = head.stream.get();
        CUDA_CHECK(cudaMemcpyAsync(state_->host_ckpt_meta_pinned, state_->slots[0].ckpt_meta,
                                   sizeof(CheckpointMeta), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        state_->ckpt_meta_h2d_pending = false;
        const CheckpointMeta meta = *state_->host_ckpt_meta_pinned;
        const int pos = std::clamp(meta.pos, 0, state_->max_ctx);
        const int tail = std::clamp(meta.tail_len, 0, std::min(pos, k_max_ple_ngram));
        state_->ckpt_token_history.assign(static_cast<std::size_t>(pos), 0);
        for (int k = 0; k < tail; ++k) {
            state_->ckpt_token_history[static_cast<std::size_t>(pos - tail + k)] =
                meta.tail_tokens[k];
        }
        state_->ckpt_pos = pos;
        state_->ckpt_rope_pos_delta = meta.rope_pos_delta;
        state_->ckpt_meta_dirty = false;
        if (!state_->slots.empty()) {
            state_->slots[0].suffix.reset();
            state_->slots[0].suffix.save_checkpoint();
        }
    }
    state_->token_history = state_->ckpt_token_history;
    state_->cur_pos = state_->ckpt_pos;
    state_->sealed_blocks = sealed_blocks_at(state_->cur_pos);
    state_->rope_pos_delta = state_->ckpt_rope_pos_delta;
    if (!state_->slots.empty()) {
        SlotState& s0 = state_->slots[0];
        s0.suffix.restore_checkpoint();
        s0.suffix_aimd.reset();
        s0.draft_policy.reset_request();
        s0.decode.has_pending_tree = false;
        s0.decode.has_pending_tree_evict = false;
        s0.decode.has_pending_tree_meta = false;
        s0.decode.pending_tree_on_device = false;
    }
    sync_legacy_to_slot0();
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    const int iv = full_interval(model_);
    const kv::Format fmt = state_->kv_fmt;
    const std::size_t kb = kv::k_bytes(fmt, tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, tokens, local_model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pb =
        static_cast<std::size_t>(math::ceil_div(tokens, ratio)) * static_cast<std::size_t>(idx_hd);

    for (const StageState& st : state_->stages) {
        const StageSlotState& ss0 = st.slots[0];
        if (ss0.ckpt_base != nullptr && st.ckpt_bytes > 0) {
            out.push_back(ConstDeviceSpan{ss0.ckpt_base, st.ckpt_bytes, 0, 1});
        }
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            out.push_back(ConstDeviceSpan{ss0.kv_k[f], kb, 0, 1});
            out.push_back(ConstDeviceSpan{ss0.kv_v[f], vb, 0, 1});
            if (ab > 0 && ss0.kv_aux[f]) {
                out.push_back(ConstDeviceSpan{ss0.kv_aux[f], ab, 0, 1});
            }
            out.push_back(ConstDeviceSpan{ss0.qsa_k_pool[f], pb, 0, 1});
        }
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    state_->ckpt_meta_dirty = true;
    if (!state_->slots.empty()) state_->slots[0].ckpt_meta_dirty = true;
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    const cuda::ScopedDevice guard(state_->head().spec.device);
    const Stream s = state_->head().stream.get();
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    check_allreduce();
}

}
