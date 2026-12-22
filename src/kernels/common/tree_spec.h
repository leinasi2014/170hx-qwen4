#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia::kernels {

inline constexpr int k_max_tree_nodes = 64;
inline constexpr int k_max_commit_tokens = 128;
inline constexpr int k_max_batch_tree_slots = 16;

static_assert(k_max_tree_nodes == 64);

#ifdef __CUDACC__
#define SEPPIA_TREE_HD __host__ __device__
#else
#define SEPPIA_TREE_HD
#endif

SEPPIA_TREE_HD inline constexpr uint64_t prefix_bitmask_u64(int count) noexcept {
    if (count <= 0) return 0ULL;
    if (count >= 64) return ~uint64_t{0};
    return (uint64_t{1} << count) - 1ULL;
}

SEPPIA_TREE_HD inline constexpr int tree_popcount_u64(uint64_t v) noexcept {
    int c = 0;
    while (v != 0ULL) {
        v &= (v - 1ULL);
        ++c;
    }
    return c;
}

SEPPIA_TREE_HD inline constexpr int tree_highest_bit_u64(uint64_t v) noexcept {
    if (v == 0ULL) return -1;
    int bit = 0;
    while ((v >>= 1u) != 0ULL) ++bit;
    return bit;
}

struct alignas(16) TreeSpec {
    uint64_t attn_mask[k_max_tree_nodes];
    int32_t tokens[k_max_tree_nodes];
    int8_t parent[k_max_tree_nodes];
    int8_t depth[k_max_tree_nodes];
    int32_t count;
    int32_t max_depth;
    uint32_t pad[2];

    SEPPIA_TREE_HD constexpr bool is_ancestor(int anc, int node) const noexcept {
        if (anc < 0 || node < 0 || count <= 0 || count > k_max_tree_nodes) return false;
        if (anc >= count || node >= count) return false;
        return ((attn_mask[node] >> anc) & uint64_t{1}) != 0ULL;
    }

    SEPPIA_TREE_HD constexpr uint64_t child_mask(int node) const noexcept {
        if (node < 0 || count <= 0 || count > k_max_tree_nodes || node >= count) return 0ULL;
        uint64_t mask = 0ULL;
        for (int j = node + 1; j < count; ++j) {
            if (static_cast<int>(parent[j]) == node) mask |= (uint64_t{1} << j);
        }
        return mask;
    }

    SEPPIA_TREE_HD constexpr bool is_linear() const noexcept {
        if (count < 1 || count > k_max_tree_nodes || max_depth != count - 1) return false;
        for (int i = 0; i < count; ++i) {
            if (static_cast<int>(parent[i]) != i - 1) return false;
            if (static_cast<int>(depth[i]) != i) return false;
            if (attn_mask[i] != prefix_bitmask_u64(i + 1)) return false;
        }
        return true;
    }

    SEPPIA_TREE_HD constexpr bool validate(int max_nodes = k_max_tree_nodes) const noexcept {
        if (max_nodes < 1 || max_nodes > k_max_tree_nodes) return false;
        if (count < 1 || count > max_nodes) return false;
        if (parent[0] != -1 || depth[0] != 0 || attn_mask[0] != uint64_t{1}) return false;
        int computed_max_depth = 0;
        for (int i = 1; i < count; ++i) {
            const int p = static_cast<int>(parent[i]);
            if (p < 0 || p >= i) return false;
            const int expected_depth = static_cast<int>(depth[p]) + 1;
            if (static_cast<int>(depth[i]) != expected_depth) return false;
            if (attn_mask[i] != (attn_mask[p] | (uint64_t{1} << i))) return false;
            if (expected_depth > computed_max_depth) computed_max_depth = expected_depth;
        }
        return max_depth == computed_max_depth;
    }

    SEPPIA_TREE_HD constexpr bool is_dfs_ordered() const noexcept {
        if (!validate()) return false;
        int sub_sz[k_max_tree_nodes]{};
        for (int i = 0; i < count; ++i) sub_sz[i] = 1;
        for (int i = count - 1; i >= 1; --i) {
            sub_sz[static_cast<int>(parent[i])] += sub_sz[i];
        }
        if (sub_sz[0] != count) return false;

        int open_node[k_max_tree_nodes]{};
        int open_end[k_max_tree_nodes]{};
        int top = 0;
        open_node[0] = 0;
        open_end[0] = sub_sz[0];
        for (int i = 1; i < count; ++i) {
            while (top >= 0 && open_end[top] == i) --top;
            if (top < 0 || static_cast<int>(parent[i]) != open_node[top]) return false;
            const int end_i = i + sub_sz[i];
            if (end_i > open_end[top]) return false;
            ++top;
            open_node[top] = i;
            open_end[top] = end_i;
        }
        return true;
    }

    SEPPIA_TREE_HD constexpr int dfs_stack_depth() const noexcept {
        if (!is_dfs_ordered()) return -1;
        int last_child[k_max_tree_nodes]{};
        int n_children[k_max_tree_nodes]{};
        for (int i = 0; i < count; ++i) {
            const uint64_t cm = child_mask(i);
            last_child[i] = tree_highest_bit_u64(cm);
            n_children[i] = tree_popcount_u64(cm);
        }
        int sp = 0;
        int peak = 0;
        for (int t = 0; t < count; ++t) {
            const int p = (t > 0) ? static_cast<int>(parent[t]) : -1;
            if (t > 0 && p >= 0 && p != t - 1 && t == last_child[p]) {
                if (sp == 0) return -1;
                --sp;
            }
            if (n_children[t] >= 2) {
                ++sp;
                if (sp > peak) peak = sp;
            }
        }
        return peak;
    }
};

static_assert(std::is_trivially_copyable_v<TreeSpec>);
static_assert(!std::is_polymorphic_v<TreeSpec>);
static_assert(sizeof(TreeSpec) == 912);
static_assert(sizeof(TreeSpec) <= 1024);
static_assert(alignof(TreeSpec) == 16);
static_assert((sizeof(TreeSpec) % 16) == 0);

struct TreeCommit {
    int32_t count;
    int16_t path[k_max_commit_tokens];
};

static_assert(std::is_trivially_copyable_v<TreeCommit>);
static_assert(!std::is_polymorphic_v<TreeCommit>);

struct alignas(4) SlotTreeCommit {
    int8_t count = 0;
    int8_t path[k_max_tree_nodes]{};
    int8_t pad[3]{};
};

static_assert(std::is_trivially_copyable_v<SlotTreeCommit>);
static_assert(!std::is_polymorphic_v<SlotTreeCommit>);
static_assert(sizeof(SlotTreeCommit) == 68);

SEPPIA_TREE_HD inline constexpr TreeSpec make_tree_spec_from_parents(
    const int8_t* parents, int num_nodes, const int32_t* tokens = nullptr) noexcept {
    TreeSpec ts{};
    for (int i = 0; i < k_max_tree_nodes; ++i) ts.parent[i] = -1;
    if (parents == nullptr || num_nodes < 1 || num_nodes > k_max_tree_nodes) return ts;
    if (parents[0] != -1) return ts;

    ts.count = num_nodes;
    ts.parent[0] = -1;
    ts.depth[0] = 0;
    ts.attn_mask[0] = uint64_t{1};
    ts.tokens[0] = tokens != nullptr ? tokens[0] : 0;

    int max_dep = 0;
    for (int i = 1; i < num_nodes; ++i) {
        const int p = static_cast<int>(parents[i]);
        if (p < 0 || p >= i) {
            TreeSpec invalid{};
            for (int j = 0; j < k_max_tree_nodes; ++j) invalid.parent[j] = -1;
            return invalid;
        }
        ts.parent[i] = static_cast<int8_t>(p);
        const int dep = static_cast<int>(ts.depth[p]) + 1;
        ts.depth[i] = static_cast<int8_t>(dep);
        ts.attn_mask[i] = ts.attn_mask[p] | (uint64_t{1} << i);
        ts.tokens[i] = tokens != nullptr ? tokens[i] : 0;
        if (dep > max_dep) max_dep = dep;
    }
    ts.max_depth = max_dep;
    return ts;
}

SEPPIA_TREE_HD inline constexpr TreeSpec make_linear_tree_spec(
    int num_nodes, const int32_t* tokens = nullptr) noexcept {
    TreeSpec ts{};
    const int n =
        (num_nodes < 1) ? 1 : (num_nodes > k_max_tree_nodes ? k_max_tree_nodes : num_nodes);
    ts.count = n;
    ts.max_depth = n - 1;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        if (i < n) {
            ts.parent[i] = static_cast<int8_t>(i - 1);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = prefix_bitmask_u64(i + 1);
            ts.tokens[i] = tokens != nullptr ? tokens[i] : 0;
        } else {
            ts.parent[i] = -1;
        }
    }
    return ts;
}

SEPPIA_TREE_HD inline constexpr TreeSpec make_evict_tree_spec(
    int num_nodes, const int32_t* tokens = nullptr) noexcept {
    const int n =
        (num_nodes < 1) ? 1 : (num_nodes > k_max_tree_nodes ? k_max_tree_nodes : num_nodes);
    if (n <= 3) return make_linear_tree_spec(n, tokens);

    int8_t parents[k_max_tree_nodes]{};
    parents[0] = -1;
    if (n == 4 || n == 5) {
        for (int i = 1; i < n - 1; ++i) parents[i] = static_cast<int8_t>(i - 1);
        parents[n - 1] = 0;
    } else if (n <= 8) {
        for (int i = 1; i < n - 2; ++i) parents[i] = static_cast<int8_t>(i - 1);
        parents[n - 2] = 1;
        parents[n - 1] = 0;
    } else {
        for (int i = 1; i < n - 3; ++i) parents[i] = static_cast<int8_t>(i - 1);
        parents[n - 3] = 2;
        parents[n - 2] = 1;
        parents[n - 1] = 0;
    }
    return make_tree_spec_from_parents(parents, n, tokens);
}

SEPPIA_TREE_HD inline constexpr TreeSpec make_lattice_tree_spec(
    int num_nodes, const int32_t* tokens = nullptr) noexcept {
    const int n =
        (num_nodes < 1) ? 1 : (num_nodes > k_max_tree_nodes ? k_max_tree_nodes : num_nodes);
    if (n <= 3) return make_linear_tree_spec(n, tokens);

    int8_t parents[k_max_tree_nodes]{};
    parents[0] = -1;
    if (n == 4) {
        parents[1] = 0;
        parents[2] = 1;
        parents[3] = 0;
    } else if (n == 5) {
        parents[1] = 0;
        parents[2] = 1;
        parents[3] = 0;
        parents[4] = 3;
    } else if (n == 6) {
        parents[1] = 0;
        parents[2] = 1;
        parents[3] = 2;
        parents[4] = 0;
        parents[5] = 4;
    } else if (n == 7) {
        parents[1] = 0;
        parents[2] = 1;
        parents[3] = 2;
        parents[4] = 1;
        parents[5] = 0;
        parents[6] = 5;
    } else if (n == 8) {
        parents[1] = 0;
        parents[2] = 1;
        parents[3] = 2;
        parents[4] = 3;
        parents[5] = 1;
        parents[6] = 0;
        parents[7] = 6;
    } else {
        const int secondary_len = (n >= 12) ? 3 : 2;
        const int primary_end = n - secondary_len - 1;
        for (int i = 1; i < primary_end; ++i) parents[i] = static_cast<int8_t>(i - 1);
        parents[primary_end] = 1;
        const int sec_root = primary_end + 1;
        parents[sec_root] = 0;
        for (int i = sec_root + 1; i < n; ++i) parents[i] = static_cast<int8_t>(i - 1);
    }
    return make_tree_spec_from_parents(parents, n, tokens);
}

#undef SEPPIA_TREE_HD

}  // namespace seppia::kernels
