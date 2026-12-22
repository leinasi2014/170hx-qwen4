#pragma once

#include "core/host/math.h"
#include "seppia/draft.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head {

inline constexpr int k_fast_parts = 256;
inline constexpr int k_fast_max_rows = 8;
inline constexpr int k_residual_span = 1024;
inline constexpr int k_max_residual_blocks = 512;
inline constexpr std::size_t k_workspace_align_bytes = 256;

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

struct SamplerRng {
    uint64_t seed = 0;
    uint64_t counter = 0;
};

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float softcap = 0.0f;
    float min_p = 0.0f;
};

struct PenaltyParams {
    float presence = 0.0f;
    float frequency = 0.0f;
    float repetition = 1.0f;

    constexpr bool active() const noexcept {
        return presence != 0.0f || frequency != 0.0f || repetition != 1.0f;
    }
};

struct AcceptResult {
    int32_t accepted = 0;
    int32_t next = 0;
};

struct VerifyScratch {
    float* probs_f32 = nullptr;
    float* resid_f32 = nullptr;
    const float* draft_qstats_f32 = nullptr;
    const int32_t* forced_target_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<WorkspaceBytes>);
static_assert(std::is_trivially_copyable_v<Workspace>);
static_assert(std::is_trivially_copyable_v<SamplerRng>);
static_assert(std::is_trivially_copyable_v<SamplingParams>);
static_assert(std::is_trivially_copyable_v<PenaltyParams>);
static_assert(std::is_trivially_copyable_v<AcceptResult>);
static_assert(std::is_trivially_copyable_v<VerifyScratch>);

struct alignas(256) SelectPartials {
    float v[k_fast_max_rows][k_fast_parts];
    int32_t i[k_fast_max_rows][k_fast_parts];
};

struct alignas(256) SoftmaxPartials {
    float m[k_fast_max_rows][k_fast_parts];
    float s[k_fast_max_rows][k_fast_parts];
    float zmax[k_fast_max_rows];
    float sum[k_fast_max_rows];
};

struct alignas(256) TruncState {
    uint32_t hist[k_fast_max_rows][256];
    unsigned long long mass[k_fast_max_rows][256];
    uint32_t prefix[k_fast_max_rows];
    int32_t remaining[k_fast_max_rows];
    unsigned long long above[k_fast_max_rows];
    uint32_t kth[k_fast_max_rows];
    uint32_t thr[k_fast_max_rows];
    int32_t nocut[k_fast_max_rows];
    float zmax[k_fast_max_rows];
    float sum[k_fast_max_rows];
    float kept[k_fast_max_rows];
    float m[k_fast_max_rows][k_fast_parts];
    float s[k_fast_max_rows][k_fast_parts];
};

struct alignas(256) VerifyInternal {
    int32_t target_argmax[k_fast_max_rows];
    float uniforms[k_fast_max_rows];
    float qstats[k_fast_max_rows * 2];
    float residual_ws[k_max_residual_blocks];
};

constexpr WorkspaceBytes workspace_bytes(int max_m) noexcept {
    if (max_m <= 0) return WorkspaceBytes{0, 0};
    const std::size_t scratch =
        math::align_up(sizeof(SelectPartials), k_workspace_align_bytes) +
        math::align_up(sizeof(SoftmaxPartials), k_workspace_align_bytes) +
        math::align_up(sizeof(TruncState), k_workspace_align_bytes) +
        math::align_up(sizeof(VerifyInternal), k_workspace_align_bytes);
    const std::size_t counters =
        math::align_up(static_cast<std::size_t>(3 * k_fast_max_rows) * sizeof(uint32_t),
                       k_workspace_align_bytes);
    return WorkspaceBytes{scratch, counters};
}

constexpr std::size_t verify_probs_bytes(int max_m, int vocab) noexcept {
    if (max_m <= 0 || vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(max_m) * static_cast<std::size_t>(vocab) *
                              sizeof(float),
                          k_workspace_align_bytes);
}

constexpr std::size_t verify_resid_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(float), k_workspace_align_bytes);
}

void argmax(const float* logits, int rows, int vocab, int64_t logits_stride_elems, int32_t* out,
            const Workspace& ws, Stream stream);

void sampling_probs(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
                    const SamplingParams& params, float* probs, const Workspace& ws, Stream stream);

void sample(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
            const SamplingParams& params, SamplerRng& rng, int32_t* out, const Workspace& ws,
            Stream stream);

void uniform(int n, SamplerRng& rng, float* out, Stream stream);

void verify_accept(const float* target_logits, int m, int vocab, int64_t target_stride_elems,
                   const draft::Proposal& proposal, const SamplingParams& params, SamplerRng& rng,
                   const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                   Stream stream);

void verify_accept_greedy(const int32_t* target_argmax, int m, const draft::Proposal& proposal,
                          AcceptResult* out, Stream stream);

void mark_prompt_tokens(uint32_t* penalty_state, int vocab, const int32_t* tokens_dev, int count,
                        Stream stream);

void add_generated_tokens(uint32_t* penalty_state, int vocab, const int32_t* tokens_dev, int count,
                          Stream stream);

void apply_penalties(float* logits, int rows, int vocab, int64_t logits_stride_elems,
                     const uint32_t* penalty_state, const int32_t* draft_tokens,
                     const PenaltyParams& params, Stream stream);

inline constexpr int k_max_tree_verify_nodes = 64;
inline constexpr int k_max_tree_topk = 64;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(16) TreeVerifyResult {
    int32_t accepted_count = 0;
    int32_t path_len = 1;
    int32_t bonus_token = 0;
    int32_t reserved = 0;
    int32_t accepted_path_nodes[k_max_tree_verify_nodes]{};
    int32_t accepted_tokens[k_max_tree_verify_nodes]{};
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

static_assert(std::is_trivially_copyable_v<TreeVerifyResult>);
static_assert(!std::is_polymorphic_v<TreeVerifyResult>);

struct VerifyTreeGreedyArgs {
    const int32_t* target_argmax_dev = nullptr;
    const float* target_logits_dev = nullptr;
    int vocab = 0;
    int64_t logits_stride_elems = 0;
    const int32_t* tree_tokens_dev = nullptr;
    const int32_t* tree_parents_dev = nullptr;
    int num_nodes = 0;
    const int32_t* num_nodes_dev = nullptr;
    TreeVerifyResult* out = nullptr;
};

struct VerifyTreeStochasticTopkArgs {
    const int32_t* target_topk_ids_dev = nullptr;
    const float* target_topk_probs_dev = nullptr;
    int top_k = 0;
    int topk_stride = 0;
    const int32_t* tree_tokens_dev = nullptr;
    const int32_t* tree_parents_dev = nullptr;
    const float* draft_probs_dev = nullptr;
    const int32_t* draft_topk_ids_dev = nullptr;
    int draft_top_k = 0;
    int draft_topk_stride = 0;
    bool draft_probs_indexed_by_parent = false;
    int num_nodes = 0;
    const int32_t* num_nodes_dev = nullptr;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    const uint64_t* rng_counter_dev = nullptr;
    TreeVerifyResult* out = nullptr;
    const uint64_t* rng_seed_dev = nullptr;
    bool input_is_logits = false;
    SamplingParams params{};
};

struct VerifyTreeStochasticArgs {
    const float* target_logits_dev = nullptr;
    int vocab = 0;
    int64_t target_stride_elems = 0;
    SamplingParams params{};
    const int32_t* tree_tokens_dev = nullptr;
    const int32_t* tree_parents_dev = nullptr;
    const float* draft_probs_dev = nullptr;
    int64_t draft_stride_elems = 0;
    bool draft_probs_indexed_by_parent = false;
    int num_nodes = 0;
    const int32_t* num_nodes_dev = nullptr;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    const uint64_t* rng_counter_dev = nullptr;
    float* scratch_probs_f32 = nullptr;
    float* scratch_resid_f32 = nullptr;
    TreeVerifyResult* out = nullptr;
    Workspace ws{};
    const uint64_t* rng_seed_dev = nullptr;
};

struct VerifyTreeGreedyBatchedArgs {
    const int32_t* target_argmax_dev = nullptr;
    const int32_t* tree_tokens_dev = nullptr;
    const int32_t* tree_parents_dev = nullptr;
    const int32_t* num_nodes_dev = nullptr;
    const int32_t* active_dev = nullptr;
    int b_bucket = 0;
    int m_stride = 0;
    TreeVerifyResult* out = nullptr;
};

struct VerifyTreeStochasticBatchedArgs {
    const int32_t* target_topk_ids_dev = nullptr;
    const float* target_topk_probs_dev = nullptr;
    int top_k = 0;
    int topk_stride = 0;
    const int32_t* tree_tokens_dev = nullptr;
    const int32_t* tree_parents_dev = nullptr;
    const float* draft_probs_dev = nullptr;
    const int32_t* draft_topk_ids_dev = nullptr;
    int draft_top_k = 0;
    int draft_topk_stride = 0;
    bool draft_probs_indexed_by_parent = false;
    const int32_t* num_nodes_dev = nullptr;
    const int32_t* active_dev = nullptr;
    const float* temperatures_dev = nullptr;
    const uint64_t* rng_seeds_dev = nullptr;
    const uint64_t* rng_counters_dev = nullptr;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    int b_bucket = 0;
    int m_stride = 0;
    TreeVerifyResult* out = nullptr;
    const uint64_t* rng_seed_dev = nullptr;
    bool input_is_logits = false;
    SamplingParams params{};
};

static_assert(std::is_trivially_copyable_v<VerifyTreeGreedyArgs>);
static_assert(std::is_trivially_copyable_v<VerifyTreeStochasticTopkArgs>);
static_assert(std::is_trivially_copyable_v<VerifyTreeStochasticArgs>);
static_assert(std::is_trivially_copyable_v<VerifyTreeGreedyBatchedArgs>);
static_assert(std::is_trivially_copyable_v<VerifyTreeStochasticBatchedArgs>);

void verify_tree_greedy(const VerifyTreeGreedyArgs& args, Stream stream);
void verify_tree_stochastic_topk(const VerifyTreeStochasticTopkArgs& args, Stream stream);
void verify_tree_stochastic(const VerifyTreeStochasticArgs& args, Stream stream);
void verify_tree_greedy_batched(const VerifyTreeGreedyBatchedArgs& args, Stream stream);
void verify_tree_stochastic_batched(const VerifyTreeStochasticBatchedArgs& args, Stream stream);

}  // namespace seppia::kernels::head
