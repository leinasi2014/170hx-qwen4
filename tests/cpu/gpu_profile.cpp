#include "core/host/perf.h"
#include "kernels/common/tree_spec.h"
#include "models/common/spec_policy.h"
#include "seppia/draft.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
    f.persisting_l2_max_bytes = 3ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_4090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.l2_bytes = 72ULL << 20;
    f.persisting_l2_max_bytes = 48ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_5090(bool sm120a) {
    seppia::gpu::Facts f{};
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.l2_bytes = 96ULL << 20;
    f.persisting_l2_max_bytes = 60ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 32ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = sm120a;
    return f;
}

seppia::gpu::Facts make_cmp170hx() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 0;
    f.sms = 70;
    f.l2_bytes = 40ULL << 20;
    f.persisting_l2_max_bytes = 30ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 64ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    return f;
}

void test_prefill_chunk_large_vram() {
    using namespace seppia;
    using namespace seppia::gpu;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts fcmp = make_cmp170hx();
    const ModelConfig ink = ModelConfig::inkling2_mini();
    const ModelConfig q4 = ModelConfig::qwen4_35b_a3b();

    SEPPIA_TEST_EQ(pick(f3090, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(f3090, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(f4090, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(f4090, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(f5090, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 3072);
    SEPPIA_TEST_EQ(pick(f5090, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 3072);

    SEPPIA_TEST_EQ(pick(fcmp, Preset::auto_pick).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(fcmp, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(fcmp, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 4096);
    SEPPIA_TEST_EQ(pick(fcmp, Preset::none, {}, q4).prefill_chunk_tokens, 2048);

    ModelConfig hc_swa = q4;
    hc_swa.sliding_window = 1024;
    SEPPIA_TEST_EQ(pick(fcmp, Preset::auto_pick, {}, hc_swa).prefill_chunk_tokens, 2048);

    Facts sm80_48g = fcmp;
    sm80_48g.vram_bytes = 48ULL << 30;
    SEPPIA_TEST_EQ(pick(sm80_48g, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(sm80_48g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 4096);

    Facts sm80_40g = fcmp;
    sm80_40g.vram_bytes = 40ULL << 30;
    SEPPIA_TEST_EQ(pick(sm80_40g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 2048);

    Facts a100_80g = fcmp;
    a100_80g.sms = 108;
    a100_80g.vram_bytes = 80ULL << 30;
    SEPPIA_TEST_EQ(pick(a100_80g, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(a100_80g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 4096);

    Facts h100_80g = fcmp;
    h100_80g.cc_major = 9;
    h100_80g.cc_minor = 0;
    h100_80g.sms = 132;
    h100_80g.vram_bytes = 80ULL << 30;
    h100_80g.has_fp8 = true;
    SEPPIA_TEST_EQ(pick(h100_80g, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(h100_80g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 4096);

    Facts generic_24g = f4090;
    generic_24g.sms = 96;
    SEPPIA_TEST_EQ(pick(generic_24g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 2048);

    Facts generic_32g = generic_24g;
    generic_32g.vram_bytes = 32ULL << 30;
    SEPPIA_TEST_EQ(pick(generic_32g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 2048);

    Facts generic_48g = generic_24g;
    generic_48g.vram_bytes = 48ULL << 30;
    SEPPIA_TEST_EQ(pick(generic_48g, Preset::auto_pick, {}, ink).prefill_chunk_tokens, 2048);
    SEPPIA_TEST_EQ(pick(generic_48g, Preset::auto_pick, {}, q4).prefill_chunk_tokens, 4096);

    Overrides ov{};
    ov.prefill_chunk_tokens = 2048;
    SEPPIA_TEST_EQ(pick(fcmp, Preset::auto_pick, ov, q4).prefill_chunk_tokens, 2048);

    Overrides bad_ov{};
    bad_ov.prefill_chunk_tokens = 0;
    SEPPIA_TEST_THROWS((void)pick(fcmp, Preset::auto_pick, bad_ov, q4);, std::invalid_argument);
}

void test_tree_spec_invariants_and_builders() {
    using namespace seppia::kernels;

    static_assert(sizeof(TreeSpec) == 912);
    static_assert(sizeof(TreeSpec) <= 1024);
    static_assert(alignof(TreeSpec) == 16);
    static_assert(sizeof(SlotTreeCommit) == 68);
    static_assert(k_max_tree_nodes == seppia::draft::k_max_tree_nodes);
    static_assert(seppia::draft::parse_tree_mode("auto") == seppia::draft::TreeMode::auto_pick);
    static_assert(seppia::draft::parse_tree_mode("off") == seppia::draft::TreeMode::off);
    static_assert(seppia::draft::parse_tree_mode("fixed") == seppia::draft::TreeMode::fixed);
    static_assert(!seppia::draft::parse_tree_mode("bogus").has_value());
    static_assert(seppia::draft::name_of(seppia::draft::TreeMode::fixed) == "fixed");

    constexpr TreeSpec k_ce_lin = make_linear_tree_spec(8);
    static_assert(k_ce_lin.validate() && k_ce_lin.is_linear() && k_ce_lin.count == 8);
    constexpr TreeSpec k_ce_evict5 = make_evict_tree_spec(5);
    static_assert(k_ce_evict5.validate() && !k_ce_evict5.is_linear() && k_ce_evict5.count == 5);
    constexpr TreeSpec k_ce_evict8 = make_evict_tree_spec(8);
    static_assert(k_ce_evict8.validate() && !k_ce_evict8.is_linear() && k_ce_evict8.count == 8);
    constexpr TreeSpec k_ce_lat6 = make_lattice_tree_spec(6);
    static_assert(k_ce_lat6.validate() && !k_ce_lat6.is_linear() && k_ce_lat6.count == 6);

    SEPPIA_TEST_EQ(prefix_bitmask_u64(-1), uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(0), uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(1), uint64_t{1ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(31), (uint64_t{1} << 31) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(32), (uint64_t{1} << 32) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(63), (uint64_t{1} << 63) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(64), ~uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(128), ~uint64_t{0ULL});

    std::array<int32_t, k_max_tree_nodes> toks{};
    for (int i = 0; i < k_max_tree_nodes; ++i) toks[static_cast<std::size_t>(i)] = 1000 + i;

    for (int n : {1, 2, 4, 5, 8, 16, 32, 64}) {
        const TreeSpec lin = make_linear_tree_spec(n, toks.data());
        SEPPIA_TEST_CHECK(lin.validate());
        SEPPIA_TEST_CHECK(lin.is_linear());
        SEPPIA_TEST_CHECK(lin.is_dfs_ordered());
        SEPPIA_TEST_EQ(lin.dfs_stack_depth(), 0);
        SEPPIA_TEST_EQ(lin.count, n);
        SEPPIA_TEST_EQ(lin.max_depth, n - 1);
        SEPPIA_TEST_EQ(lin.attn_mask[n - 1], prefix_bitmask_u64(n));
        SEPPIA_TEST_EQ(lin.tokens[n - 1], 1000 + n - 1);
        SEPPIA_TEST_CHECK(lin.is_ancestor(0, n - 1));
        SEPPIA_TEST_CHECK(!lin.is_ancestor(n - 1, 0) || n == 1);
    }
    SEPPIA_TEST_EQ(make_linear_tree_spec(0).count, 1);
    SEPPIA_TEST_EQ(make_linear_tree_spec(99).count, k_max_tree_nodes);

    for (int n : {1, 3, 4, 5, 6, 7, 8, 12, 16, 32, 64}) {
        const TreeSpec ev = make_evict_tree_spec(n, toks.data());
        SEPPIA_TEST_CHECK(ev.validate());
        SEPPIA_TEST_CHECK(ev.is_dfs_ordered());
        SEPPIA_TEST_CHECK(ev.dfs_stack_depth() >= 0 && ev.dfs_stack_depth() <= 3);
        SEPPIA_TEST_EQ(ev.count, n);
        SEPPIA_TEST_EQ(ev.is_linear(), n <= 3);
    }

    const TreeSpec ev5 = make_evict_tree_spec(5, toks.data());
    SEPPIA_TEST_EQ(ev5.max_depth, 3);
    SEPPIA_TEST_EQ(ev5.child_mask(0), (uint64_t{1} << 1) | (uint64_t{1} << 4));
    SEPPIA_TEST_EQ(ev5.attn_mask[4], (uint64_t{1} << 0) | (uint64_t{1} << 4));
    SEPPIA_TEST_CHECK(!ev5.is_ancestor(1, 4));
    SEPPIA_TEST_CHECK(ev5.is_ancestor(1, 3));
    SEPPIA_TEST_EQ(ev5.dfs_stack_depth(), 1);

    const TreeSpec ev8 = make_evict_tree_spec(8, toks.data());
    SEPPIA_TEST_EQ(ev8.max_depth, 5);
    SEPPIA_TEST_EQ(ev8.child_mask(0), (uint64_t{1} << 1) | (uint64_t{1} << 7));
    SEPPIA_TEST_EQ(ev8.child_mask(1), (uint64_t{1} << 2) | (uint64_t{1} << 6));
    SEPPIA_TEST_EQ(ev8.attn_mask[6], (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 6));
    SEPPIA_TEST_EQ(ev8.attn_mask[7], (uint64_t{1} << 0) | (uint64_t{1} << 7));
    SEPPIA_TEST_EQ(ev8.dfs_stack_depth(), 2);

    for (int n : {1, 3, 4, 5, 6, 7, 8, 12, 16}) {
        const TreeSpec lat = make_lattice_tree_spec(n, toks.data());
        SEPPIA_TEST_CHECK(lat.validate());
        SEPPIA_TEST_CHECK(lat.is_dfs_ordered());
        SEPPIA_TEST_CHECK(lat.dfs_stack_depth() >= 0 && lat.dfs_stack_depth() <= 3);
        SEPPIA_TEST_EQ(lat.count, n);
        SEPPIA_TEST_EQ(lat.is_linear(), n <= 3);
    }

    const TreeSpec lat5 = make_lattice_tree_spec(5);
    SEPPIA_TEST_EQ(lat5.max_depth, 2);
    SEPPIA_TEST_EQ(lat5.child_mask(0), (uint64_t{1} << 1) | (uint64_t{1} << 3));
    SEPPIA_TEST_EQ(lat5.attn_mask[4], (uint64_t{1} << 0) | (uint64_t{1} << 3) | (uint64_t{1} << 4));

    const std::array<int8_t, 4> bad_root = {0, 0, 1, 2};
    SEPPIA_TEST_CHECK(!make_tree_spec_from_parents(bad_root.data(), 4).validate());

    const std::array<int8_t, 4> bad_cycle = {-1, 2, 1, 0};
    SEPPIA_TEST_CHECK(!make_tree_spec_from_parents(bad_cycle.data(), 4).validate());

    const std::array<int8_t, 4> bfs_order = {-1, 0, 0, 1};
    const TreeSpec bfs_ts = make_tree_spec_from_parents(bfs_order.data(), 4);
    SEPPIA_TEST_CHECK(bfs_ts.validate());
    SEPPIA_TEST_CHECK(!bfs_ts.is_dfs_ordered());
    SEPPIA_TEST_EQ(bfs_ts.dfs_stack_depth(), -1);

    TreeSpec corrupt = ev8;
    corrupt.attn_mask[6] |= (uint64_t{1} << 2);
    SEPPIA_TEST_CHECK(!corrupt.validate());

    corrupt = ev8;
    corrupt.depth[5] = 4;
    SEPPIA_TEST_CHECK(!corrupt.validate());

    corrupt = ev8;
    corrupt.max_depth = 4;
    SEPPIA_TEST_CHECK(!corrupt.validate());
    SEPPIA_TEST_CHECK(!ev8.validate(7));
}

void test_draft_policy_solo_tree_and_horizon() {
    using namespace seppia::draft;

    HorizonBudget hb{};
    hb.remaining_gen_tokens = 100;
    hb.remaining_ctx_tokens = 4096;
    hb.remaining_before_forced_close = -1;
    hb.max_draft_tokens = 7;
    hb.max_verify_nodes = 16;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 7);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 8);
    SEPPIA_TEST_EQ(horizon_remaining_nodes(hb), 16);

    hb.remaining_before_forced_close = 0;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 0);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 1);

    hb.remaining_before_forced_close = 1;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 0);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 1);

    hb.remaining_before_forced_close = 4;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 3);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 4);

    hb.remaining_before_forced_close = 6;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 5);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 6);

    hb.remaining_before_forced_close = -1;
    hb.remaining_gen_tokens = 3;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 2);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 3);

    hb.remaining_gen_tokens = 100;
    hb.remaining_ctx_tokens = 2;
    SEPPIA_TEST_EQ(clamp_draft_horizon(hb), 1);
    SEPPIA_TEST_EQ(clamp_verify_nodes(hb), 2);

    DraftPolicy pol(false);
    for (int warm = 0; warm < 2; ++warm) {
        pol.observe_cost(5, 50.0);
        pol.observe_cost(8, 50.0);
        pol.observe_cost(16, 50.0);
    }
    for (int r = 0; r < 12; ++r) {
        pol.observe_cost(5, 1.0);
        pol.observe_cost(8, 1.60);
        pol.observe_cost(16, 2.20);
    }

    SoloTreeRequest req{};
    req.horizon = HorizonBudget{100, 4096, -1, 7, 16};
    req.tree_mode = TreeMode::auto_pick;
    req.exp_tokens_5 = 3.0f;
    req.exp_tokens_8 = 3.2f;
    req.depth7_prob = 0.20f;
    req.deterministic = false;

    const SoloTreeDecision d_steep = pol.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_steep.kind == SoloPlanKind::evict_5);
    SEPPIA_TEST_EQ(d_steep.verify_nodes, 5);
    SEPPIA_TEST_CHECK(d_steep.use_tree);
    SEPPIA_TEST_CHECK(!d_steep.try_cascade);

    req.deterministic = true;
    const SoloTreeDecision d_det = pol.choose_solo_tree(req);
    for (int r = 0; r < 8; ++r) pol.observe_cost(8, 100.0);
    const SoloTreeDecision d_det_after = pol.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_det.kind == d_det_after.kind);
    SEPPIA_TEST_EQ(d_det.verify_nodes, d_det_after.verify_nodes);

    DraftPolicy flat(false);
    for (int r = 0; r < 14; ++r) {
        flat.observe_cost(5, 1.0);
        flat.observe_cost(8, 1.05);
        flat.observe_cost(16, 1.20);
    }
    req.deterministic = false;
    req.exp_tokens_5 = 3.0f;
    req.exp_tokens_8 = 4.4f;
    req.depth7_prob = 0.20f;
    const SoloTreeDecision d_ev8 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_ev8.kind == SoloPlanKind::evict_8);
    SEPPIA_TEST_EQ(d_ev8.verify_nodes, 8);
    SEPPIA_TEST_CHECK(!d_ev8.try_cascade);

    req.depth7_prob = 0.75f;
    const SoloTreeDecision d_casc = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_casc.kind == SoloPlanKind::cascade);
    SEPPIA_TEST_EQ(d_casc.verify_nodes, 8);
    SEPPIA_TEST_CHECK(d_casc.try_cascade);
    SEPPIA_TEST_EQ(d_casc.cascade_cap_nodes, 16);
    SEPPIA_TEST_CHECK(flat.should_commit_solo_cascade(4.4f, 7.2f, 16, false));
    SEPPIA_TEST_CHECK(!flat.should_commit_solo_cascade(4.4f, 4.7f, 16, false));

    req.horizon.remaining_before_forced_close = 12;
    const SoloTreeDecision d_casc_tb = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_casc_tb.kind == SoloPlanKind::cascade);
    SEPPIA_TEST_EQ(d_casc_tb.cascade_cap_nodes, 12);

    req.horizon.remaining_before_forced_close = 6;
    const SoloTreeDecision d_tb6 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_tb6.kind == SoloPlanKind::evict_5);
    SEPPIA_TEST_EQ(d_tb6.verify_nodes, 5);
    SEPPIA_TEST_CHECK(!d_tb6.try_cascade);

    req.horizon.remaining_before_forced_close = 4;
    const SoloTreeDecision d_tb4 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_tb4.kind == SoloPlanKind::linear);
    SEPPIA_TEST_EQ(d_tb4.verify_nodes, 4);
    SEPPIA_TEST_EQ(d_tb4.max_draft_tokens, 3);
    SEPPIA_TEST_CHECK(!d_tb4.use_tree);

    req.horizon.remaining_before_forced_close = 1;
    const SoloTreeDecision d_tb1 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_tb1.kind == SoloPlanKind::plain);
    SEPPIA_TEST_EQ(d_tb1.verify_nodes, 1);
    SEPPIA_TEST_EQ(d_tb1.max_draft_tokens, 0);

    req.horizon.remaining_before_forced_close = -1;
    req.tree_mode = TreeMode::off;
    const SoloTreeDecision d_off = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_off.kind == SoloPlanKind::linear);
    SEPPIA_TEST_EQ(d_off.verify_nodes, 8);
    SEPPIA_TEST_CHECK(!d_off.use_tree);

    req.tree_mode = TreeMode::fixed;
    req.fixed_tree_nodes = 1;
    const SoloTreeDecision d_fix1 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_fix1.kind == SoloPlanKind::plain);
    SEPPIA_TEST_EQ(d_fix1.verify_nodes, 1);
    SEPPIA_TEST_EQ(d_fix1.max_draft_tokens, 0);
    SEPPIA_TEST_CHECK(!d_fix1.use_tree);

    req.fixed_tree_nodes = 3;
    const SoloTreeDecision d_fix3 = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_fix3.kind == SoloPlanKind::linear);
    SEPPIA_TEST_EQ(d_fix3.verify_nodes, 3);
    SEPPIA_TEST_EQ(d_fix3.max_draft_tokens, 2);
    SEPPIA_TEST_CHECK(!d_fix3.use_tree);

    req.fixed_tree_nodes = 5;
    const SoloTreeDecision d_fix = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_fix.kind == SoloPlanKind::evict_5);
    SEPPIA_TEST_EQ(d_fix.verify_nodes, 5);
    SEPPIA_TEST_CHECK(d_fix.use_tree);

    req.spec_paused = true;
    const SoloTreeDecision d_paused = flat.choose_solo_tree(req);
    SEPPIA_TEST_CHECK(d_paused.kind == SoloPlanKind::plain);
    SEPPIA_TEST_EQ(d_paused.verify_nodes, 1);

    const std::array<float, 15> low_probs{
        0.35f, 0.20f, 0.15f, 0.10f, 0.10f, 0.05f, 0.05f, 0.05f,
        0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int w_low = flat.choose_solo_verify_width(131072, 16, low_probs);
    SEPPIA_TEST_CHECK(w_low == 2 || w_low == 4);

    flat.observe_solo_accept(7, 5);
    flat.observe_solo_accept(7, 7);
    SEPPIA_TEST_EQ(flat.solo_rounds(), 2);
    SEPPIA_TEST_CHECK(flat.solo_accept_ema() > 5.0);
    flat.on_loop_recovery();
    SEPPIA_TEST_EQ(flat.solo_rounds(), 0);
}

void test_draft_policy_batch_tree_and_window() {
    using namespace seppia::draft;

    SEPPIA_TEST_EQ(pick_slot_bucket(3, 3), 3);
    SEPPIA_TEST_EQ(pick_slot_bucket(3, 8), 3);
    SEPPIA_TEST_EQ(batch_tree_nodes(1, 32, 7), 0);
    SEPPIA_TEST_EQ(batch_tree_nodes(2, 32, 7), 8);
    SEPPIA_TEST_EQ(batch_tree_nodes(3, 32, 7), 8);
    SEPPIA_TEST_EQ(batch_tree_nodes(3, 32, 2), 0);

    DraftPolicy bp(false);
    SEPPIA_TEST_EQ(bp.choose_batch_tree_nodes(1, 8, false), 0);
    SEPPIA_TEST_EQ(bp.choose_batch_tree_nodes(1, 8, true), 0);
    SEPPIA_TEST_EQ(bp.choose_batch_tree_nodes(3, 3, false), 0);

    const int det_b2 = bp.choose_batch_tree_nodes(2, 8, true);
    const int det_b3 = bp.choose_batch_tree_nodes(3, 8, true);
    SEPPIA_TEST_CHECK(det_b2 >= 4 && det_b2 <= 8);
    SEPPIA_TEST_CHECK(det_b3 >= 4 && det_b3 <= 8);

    for (int r = 0; r < 10; ++r) {
        bp.observe_cost(3, 1.0);
        bp.observe_cost(12, 1.20);
        bp.observe_cost(16, 1.35);
        bp.observe_cost(20, 1.50);
        bp.observe_cost(24, 2.50);
    }
    for (int s = 0; s < 4; ++s) {
        bp.observe_batch_tree_accept(4, 1.6);
        bp.observe_batch_tree_accept(5, 2.4);
        bp.observe_batch_tree_accept(6, 2.5);
        bp.observe_batch_tree_accept(8, 2.6);
    }
    const int chosen_b3 = bp.choose_batch_tree_nodes(3, 8, false);
    SEPPIA_TEST_CHECK(chosen_b3 == 5 || chosen_b3 == 6);

    for (int r = 0; r < DraftPolicy::k_batch_breakeven_streak; ++r) {
        bp.observe_batch_spec_round(3, 3, 2.0);
    }
    SEPPIA_TEST_CHECK(bp.is_batch_spec_paused());
    SEPPIA_TEST_EQ(bp.batch_plain_cooldown_rounds(), DraftPolicy::k_batch_breakeven_cooldown);
    SEPPIA_TEST_EQ(bp.choose_batch_tree_nodes(3, 8, false), 0);

    bp.on_loop_recovery();
    SEPPIA_TEST_CHECK(!bp.is_batch_spec_paused());
    SEPPIA_TEST_EQ(bp.batch_plain_cooldown_rounds(), 0);
    SEPPIA_TEST_CHECK(bp.choose_batch_tree_nodes(3, 8, false) >= 4);

    for (int r = 0; r < DraftPolicy::k_batch_breakeven_streak; ++r) {
        bp.observe_batch_spec_round(3, 3, 2.0);
    }
    for (int r = 0; r < DraftPolicy::k_batch_breakeven_cooldown; ++r) {
        bp.observe_batch_plain_round(3, 1.0);
    }
    SEPPIA_TEST_CHECK(!bp.is_batch_spec_paused());

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    const std::array<float, 6> wild_probs = {nan_f, inf_f, -inf_f, 0.5f, -1.0f, 99.0f};
    const std::array<SlotDraftCandidate, 3> wild_slots = {{
        {0, 6, 6, wild_probs.data()},
        {1, 6, 6, nullptr},
        {2, -3, 6, wild_probs.data()},
    }};
    const BatchWindowPlan wp = plan_batch_window(wild_slots, 32, false, 0.15f, 3, &bp);
    SEPPIA_TEST_CHECK(wp.total_rows >= 0 && wp.total_rows <= 32);
    SEPPIA_TEST_CHECK(!wp.use_spec);
}

void test_spec_policy_hysteresis_reset_and_loop_recovery() {
    using namespace seppia::draft;

    SpecPolicyConfig cfg{};
    cfg.min_warm_rounds = 8;
    cfg.plain_probe_rounds = 4;
    cfg.confirm_spec_rounds = 4;
    cfg.paused_retry_rounds = 64;
    cfg.min_low_accept_streak = 4;
    cfg.min_accept_tokens = 0.15;
    cfg.plain_lead_margin = 1.05;
    cfg.plain_far_margin = 1.20;
    cfg.adaptive_depth_enabled = true;

    SpecPolicy sp(cfg);
    SEPPIA_TEST_CHECK(sp.is_warming());
    SEPPIA_TEST_CHECK(sp.should_speculate());

    for (int r = 0; r < 7; ++r) {
        sp.observe_spec_round(7, 0, 5.0);
        SEPPIA_TEST_CHECK(sp.is_warming());
        SEPPIA_TEST_CHECK(sp.should_speculate());
        SEPPIA_TEST_CHECK(!sp.is_paused());
    }
    sp.observe_spec_round(7, 0, 5.0);
    SEPPIA_TEST_CHECK(sp.is_paused());
    SEPPIA_TEST_CHECK(!sp.should_speculate());
    SEPPIA_TEST_EQ(sp.choose_draft_depth(7), 0);

    sp.reset_request();
    SEPPIA_TEST_CHECK(sp.is_warming());
    SEPPIA_TEST_CHECK(sp.should_speculate());
    SEPPIA_TEST_EQ(sp.spec_rounds(), 0);
    SEPPIA_TEST_EQ(sp.low_accept_streak(), 0);
    SEPPIA_TEST_EQ(sp.plain_tok_s(), 0.0);

    for (int r = 0; r < 8; ++r) {
        sp.observe_spec_round(7, 1, 10.0);
    }
    SEPPIA_TEST_CHECK(sp.is_probing_plain());
    SEPPIA_TEST_CHECK(!sp.should_speculate());
    for (int r = 0; r < 4; ++r) {
        sp.observe_plain_round(1, 4.5);
    }
    SEPPIA_TEST_CHECK(sp.is_confirming());
    SEPPIA_TEST_CHECK(sp.should_speculate());
    for (int r = 0; r < 4; ++r) {
        sp.observe_spec_round(7, 1, 10.0);
    }
    SEPPIA_TEST_CHECK(sp.is_paused());
    const double saved_plain = sp.plain_tok_s();
    SEPPIA_TEST_CHECK(saved_plain > 200.0);

    sp.on_loop_recovery();
    SEPPIA_TEST_CHECK(sp.is_warming());
    SEPPIA_TEST_CHECK(sp.should_speculate());
    SEPPIA_TEST_CHECK(std::fabs(sp.plain_tok_s() - saved_plain) < 1e-6);

    for (int r = 0; r < 8; ++r) {
        sp.observe_spec_round(7, 0, 10.0);
    }
    SEPPIA_TEST_CHECK(sp.is_paused());
    for (int r = 0; r < 63; ++r) {
        sp.observe_plain_round(1, 4.5);
        SEPPIA_TEST_CHECK(sp.is_paused());
    }
    sp.observe_plain_round(1, 4.5);
    SEPPIA_TEST_CHECK(!sp.is_paused());
    SEPPIA_TEST_CHECK(sp.is_warming());

    BatchSpecGate gate(cfg);
    SpecPolicy& s0 = gate.slot(0, 101);
    SpecPolicy& s1 = gate.slot(1, 102);
    SpecPolicy& s2 = gate.slot(2, 103);
    for (int r = 0; r < 8; ++r) s0.observe_spec_round(7, 0, 5.0);
    SEPPIA_TEST_CHECK(s0.is_paused());
    SEPPIA_TEST_CHECK(s1.should_speculate());
    SEPPIA_TEST_CHECK(s2.should_speculate());

    gate.on_loop_recovery(0);
    SEPPIA_TEST_CHECK(gate.slot_policy(0).should_speculate());

    gate.bind_slot(0, 201);
    SEPPIA_TEST_CHECK(gate.slot_policy(0).is_warming());

    SpecPolicy& l1 = gate.lone(0, 301);
    for (int r = 0; r < 8; ++r) l1.observe_spec_round(7, 2, 10.0);
    for (int r = 0; r < 4; ++r) l1.observe_plain_round(1, 5.0);
    const double anchor = l1.plain_tok_s();
    SEPPIA_TEST_CHECK(anchor > 190.0);

    SpecPolicy& l2 = gate.lone(0, 302);
    SEPPIA_TEST_CHECK(l2.is_warming());
    SEPPIA_TEST_CHECK(std::fabs(l2.plain_tok_s() - anchor) < 1e-6);
    SEPPIA_TEST_EQ(gate.lone_request_id(), uint64_t{302});

    SpecPolicyConfig conf_cfg{};
    conf_cfg.min_confidence = 0.5f;
    conf_cfg.min_cum_confidence = 0.25f;
    SpecPolicy csp(conf_cfg);
    const std::array<float, 5> probs = {0.8f, 0.7f, 0.6f, 0.4f, 0.9f};
    SEPPIA_TEST_EQ(csp.trim_draft_by_confidence(probs, 5), 3);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_profile", [] {
    using namespace seppia;
    using namespace seppia::gpu;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts f5090_no120a = make_5090(false);

    SEPPIA_TEST_CHECK(is_supported(kv::Format::fp8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::DenseFormat::fp8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::ExpertFormat::nvfp4, f3090));

    {
        const Profile p = pick(f3090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(!p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::off);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f3090));
    }

    {
        const Profile p = pick(f4090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(!p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f4090));
    }

    {
        const Facts fcmp = make_cmp170hx();
        const Profile p = pick(fcmp, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 131072}));
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, fcmp));

        Overrides ov{};
        ov.kv = kv::Format::k8v4;
        SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, ov).precision.kv == kv::Format::k8v4);
    }

    {
        const Profile p = pick(f5090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::fixed, 262144}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 3072);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl == PdlMode::on);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f5090));

        const Profile p_no120a = pick(f5090_no120a, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.moe_mma == MoeMmaPath::bf16_dequant);
    }

    {
        const Profile p3090_none = pick(f3090, Preset::none);
        SEPPIA_TEST_CHECK(p3090_none.precision.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p3090_none.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p3090_none.ctx == (CtxLimit{CtxMode::fixed, 65536}));
        SEPPIA_TEST_CHECK(p3090_none.has_vision);

        const Profile p4090_none = pick(f4090, Preset::none);
        SEPPIA_TEST_CHECK(p4090_none.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p4090_none.has_vision);
    }

    {
        const ModelConfig q4 = ModelConfig::qwen4_35b_a3b();
        const Facts fcmp = make_cmp170hx();
        SEPPIA_TEST_CHECK(pick(f3090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f5090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f3090, Preset::none, {}, q4).precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::none, {}, q4).precision.kv == kv::Format::fp8);

        for (kv::Format explicit_kv : {kv::Format::fp8, kv::Format::bf16, kv::Format::seal42}) {
            Overrides ov{};
            ov.kv = explicit_kv;
            SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, ov, q4).precision.kv == explicit_kv);
        }
    }

    {
        Facts h100{};
        h100.cc_major = 9;
        h100.cc_minor = 0;
        h100.sms = 132;
        h100.vram_bytes = 80ULL << 30;
        h100.has_fp8 = true;
        h100.has_clusters = true;
        h100.has_pdl = true;
        h100.has_l2_evict_first = true;
        h100.has_coop_launch = true;
        const Profile p = pick(h100, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, h100));
    }

    {
        Overrides bad_pdl{};
        bad_pdl.paths.pdl = PdlMode::on;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_pdl);, std::invalid_argument);

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(f5090, Preset::rtx_5090, bad_cluster);, std::invalid_argument);

        Overrides bad_mma{};
        bad_mma.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_mma);, std::invalid_argument);

        Paths bad_l2_persist = pick(f3090, Preset::rtx_3090).precision.paths;
        bad_l2_persist.l2_persist = L2PersistMode::active_state;
        SEPPIA_TEST_CHECK(!is_supported(bad_l2_persist, f3090));
    }

    {
        constexpr std::array<std::pair<int, int>, 6> k_sms = {{
            {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0},
        }};
        constexpr std::array<int, 4> k_cudas = {12000, 12040, 12080, 13040};
        for (const auto& [cc_maj, cc_min] : k_sms) {
            for (const int rt : k_cudas) {
                for (const int drv : k_cudas) {
                    Facts cf{};
                    compute_facts_flags(
                        cf, FactsFlagInput{
                                .cc_major = cc_maj,
                                .cc_minor = cc_min,
                                .cuda_runtime_version = rt,
                                .cuda_driver_version = drv,
                                .has_coop_launch = true,
                                .has_cluster_attr = (cc_maj >= 9),
                                .has_graph_conditionals_compiled = true,
                                .has_sm120a_image = (cc_maj == 12),
                            });
                    const int cc = cc_maj * 10 + cc_min;
                    SEPPIA_TEST_EQ(cf.has_fp8, cc >= 89);
                    SEPPIA_TEST_EQ(cf.has_pdl, cc >= 90);
                    SEPPIA_TEST_EQ(cf.has_clusters, cc >= 90);
                    SEPPIA_TEST_EQ(cf.has_l2_evict_first, cc >= 80 && rt >= 12040 && drv >= 12040);
                    SEPPIA_TEST_EQ(cf.has_graph_conditionals, rt >= 12080 && drv >= 12080);
                    SEPPIA_TEST_EQ(cf.has_block_scaled_mma, cc_maj == 12);
                }
            }
        }
    }

    {
        const Facts fcmp = make_cmp170hx();
        const Profile p_cmp = pick(fcmp, Preset::auto_pick, {}, ModelConfig::qwen4_35b_a3b());
        SEPPIA_TEST_CHECK(p_cmp.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p_cmp.precision.paths.l2_persist == L2PersistMode::active_state);

        Facts min_ok = fcmp;
        min_ok.l2_bytes = 32ULL << 20;
        min_ok.persisting_l2_max_bytes = 16ULL << 20;
        SEPPIA_TEST_CHECK(supports_l2_persist(min_ok));
        SEPPIA_TEST_CHECK(pick(min_ok, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::active_state);

        Facts low_l2 = min_ok;
        low_l2.l2_bytes = 31ULL << 20;
        SEPPIA_TEST_CHECK(!supports_l2_persist(low_l2));
        SEPPIA_TEST_CHECK(pick(low_l2, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::off);

        Facts low_persist = min_ok;
        low_persist.persisting_l2_max_bytes = 15ULL << 20;
        SEPPIA_TEST_CHECK(!supports_l2_persist(low_persist));
        SEPPIA_TEST_CHECK(pick(low_persist, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::off);

        SEPPIA_TEST_CHECK(pick(fcmp, Preset::none).precision.paths.l2_persist ==
                          L2PersistMode::off);

        SEPPIA_TEST_EQ(max_l2_persist_budget(fcmp), fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_EQ(max_l2_persist_budget(f3090), std::size_t{0});

        const L2PersistPlan small_plan = plan_l2_persist(fcmp, p_cmp.precision.paths, 16ULL << 20);
        SEPPIA_TEST_CHECK(small_plan.enabled());
        SEPPIA_TEST_EQ(small_plan.partition_bytes, std::size_t{16} << 20);
        SEPPIA_TEST_EQ(small_plan.window_bytes, std::size_t{16} << 20);
        SEPPIA_TEST_CHECK(std::fabs(small_plan.hit_ratio - 1.0f) < 1e-6f);

        const L2PersistPlan exact_plan =
            plan_l2_persist(fcmp, p_cmp.precision.paths, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_CHECK(exact_plan.enabled());
        SEPPIA_TEST_EQ(exact_plan.partition_bytes, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_EQ(exact_plan.window_bytes, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_CHECK(std::fabs(exact_plan.hit_ratio - 1.0f) < 1e-6f);

        SEPPIA_TEST_CHECK(
            !plan_l2_persist(fcmp, p_cmp.precision.paths, fcmp.persisting_l2_max_bytes + 1u)
                 .enabled());

        const std::size_t q4_slot_bytes = 63ULL << 20;
        SEPPIA_TEST_CHECK(!plan_l2_persist(fcmp, p_cmp.precision.paths, q4_slot_bytes).enabled());
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(fcmp, p_cmp.precision.paths, q4_slot_bytes * 3u).enabled());

        Facts full_persist_l2 = min_ok;
        full_persist_l2.persisting_l2_max_bytes = full_persist_l2.l2_bytes;
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(full_persist_l2, p_cmp.precision.paths, 30ULL << 20).enabled());
        SEPPIA_TEST_CHECK(
            plan_l2_persist(full_persist_l2, p_cmp.precision.paths, 28ULL << 20).enabled());

        Facts narrow_win = fcmp;
        narrow_win.access_policy_max_window_bytes = 20ULL << 20;
        SEPPIA_TEST_EQ(max_l2_persist_budget(narrow_win), std::size_t{20} << 20);
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(narrow_win, p_cmp.precision.paths, 24ULL << 20).enabled());
        SEPPIA_TEST_CHECK(
            plan_l2_persist(narrow_win, p_cmp.precision.paths, 20ULL << 20).enabled());

        SEPPIA_TEST_CHECK(!plan_l2_persist(fcmp, p_cmp.precision.paths, 0).enabled());
        SEPPIA_TEST_CHECK(!plan_l2_persist(f3090, p_cmp.precision.paths, 16ULL << 20).enabled());

        perf::State ps{};
        ps.l2_hints.hit(true);
        ps.l2_persist.hit(true);
        const perf::EmitLines lines = ps.take_emit(perf::Summary{});
        SEPPIA_TEST_CHECK(lines.summary.find("l2_hints=ON") != std::string::npos);
        SEPPIA_TEST_CHECK(lines.summary.find("l2_persist=ON") != std::string::npos);
        SEPPIA_TEST_CHECK(lines.warning.empty());
        ps.reset();
        SEPPIA_TEST_CHECK(!ps.l2_persist.seen);

        ps.l2_hints.hit(true);
        ps.l2_persist.hit(false, "working set exceeds persist limit", false);
        const perf::EmitLines off_lines = ps.take_emit(perf::Summary{});
        SEPPIA_TEST_CHECK(off_lines.summary.find("l2_persist=OFF(working set exceeds persist limit)") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(off_lines.warning.empty());
        ps.reset();
    }

    {
        const std::size_t one_block = kv::total_bytes(kv::Format::k8v4, 16);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 512000) == 160);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 159) == 159);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 161) == 160);
        SEPPIA_TEST_CHECK(fit_ctx(1024, 2048, kv::Format::k8v4, 512000) == 0);
        const int fitted = fit_ctx(6ULL << 30, 512ULL << 20, kv::Format::k8v4, 512000);
        SEPPIA_TEST_CHECK(fitted > 0 && fitted <= 512000);
        SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, fitted) <= (6ULL << 30) - (512ULL << 20));

        ModelConfig llama32{};
        llama32.num_layers = 32;
        llama32.q_heads = 32;
        llama32.kv_heads = 8;
        llama32.head_dim = 128;
        const std::size_t llama_block = kv::total_bytes(kv::Format::k8v4, 16, llama32);
        SEPPIA_TEST_CHECK(llama_block == one_block * 4);
        SEPPIA_TEST_CHECK(fit_ctx(llama_block * 5 + 1024, 1024, kv::Format::k8v4, 512000, llama32) == 80);
    }

    {
        Precision pr{};
        pr.dense = weights::DenseFormat::q4_k;
        pr.w13_expert = weights::ExpertFormat::q4_k;
        pr.w2_expert = weights::ExpertFormat::q6_k;
        pr.kv = kv::Format::k8v4;
        const std::string desc = describe(pr);
        SEPPIA_TEST_CHECK(desc.find("q4_k/q6_k") != std::string::npos);
        SEPPIA_TEST_CHECK(desc.find("k8v4") != std::string::npos);
    }

    test_prefill_chunk_large_vram();
    test_tree_spec_invariants_and_builders();
    test_draft_policy_solo_tree_and_horizon();
    test_draft_policy_batch_tree_and_window();
    test_spec_policy_hysteresis_reset_and_loop_recovery();

    });
}
