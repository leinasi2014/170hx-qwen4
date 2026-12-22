#pragma once

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/perf.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/gpu_facts.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace seppia::model {

struct PrunedHead {
    cuda::DeviceBuffer index_buf;
    cuda::DeviceBuffer ws_buf;
    kernels::head::pruned::Index index{};
    kernels::head::pruned::Workspace ws{};
    weights::Dense weights{};
    bool ready = false;

    PrunedHead() = default;
    PrunedHead(const PrunedHead&) = delete;
    PrunedHead& operator=(const PrunedHead&) = delete;
    PrunedHead(PrunedHead&&) = delete;
    PrunedHead& operator=(PrunedHead&&) = delete;

    void reset() noexcept {
        ready = false;
        index = {};
        ws = {};
        weights = {};
        index_buf.reset();
        ws_buf.reset();
    }

    kernels::head::pruned::Handle handle() const noexcept {
        return kernels::head::pruned::Handle{index, ws, weights, ready};
    }

    static constexpr bool supports(const weights::Dense& w) noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    static constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
        return (a > std::numeric_limits<std::size_t>::max() - b)
                   ? std::numeric_limits<std::size_t>::max()
                   : (a + b);
    }

    static constexpr std::size_t guard_floor_bytes(std::size_t vram_floor_bytes,
                                                   std::size_t headroom_bytes) noexcept {
        return std::max(vram_floor_bytes, headroom_bytes);
    }

    static constexpr bool fits_usable_vram(std::size_t usable_vram_bytes, std::size_t idx_bytes,
                                           std::size_t ws_bytes) noexcept {
        return idx_bytes > 0 && ws_bytes > 0 &&
               usable_vram_bytes >= sat_add(idx_bytes, ws_bytes);
    }

    std::size_t reserve_bytes(const weights::Dense& w, int vocab_rows,
                              int max_ws_rows = kernels::head::pruned::k_max_rows) const noexcept {
        if (ready || !supports(w)) return 0;
        return kernels::head::pruned::reserve_bytes(std::min(w.rows, vocab_rows), w.cols,
                                                    max_ws_rows);
    }

    bool init(const weights::Dense& w, int vocab_rows, const gpu::Facts& facts, Stream stream,
              std::size_t headroom_bytes, const char* oom_msg, std::size_t vram_floor_bytes = 0,
              int max_ws_rows = kernels::head::pruned::k_max_rows) {
        if (ready || !supports(w)) return ready;
        const int rows = std::min(w.rows, vocab_rows);
        if (rows <= 0) return false;
        const std::size_t idx_bytes =
            kernels::head::pruned::index_bytes(rows, w.cols).total_bytes;
        const std::size_t ws_bytes =
            kernels::head::pruned::workspace_bytes(max_ws_rows, rows);
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t floor_bytes = guard_floor_bytes(vram_floor_bytes, headroom_bytes);
        const std::size_t usable_vram =
            (free_bytes > floor_bytes) ? (free_bytes - floor_bytes) : 0;
        if (!fits_usable_vram(usable_vram, idx_bytes, ws_bytes)) {
            perf::state().note("pruned_unembed_oom", oom_msg);
            return false;
        }
        cuda::DeviceBuffer next_idx(idx_bytes);
        cuda::DeviceBuffer next_ws(ws_bytes);
        const kernels::head::pruned::Index next_index = kernels::head::pruned::bind_index(
            next_idx.data(), idx_bytes, rows, w.cols, facts.sms,
            kernels::head::pruned::default_mma_mode(facts.cc_major));
        const kernels::head::pruned::Workspace next_workspace{next_ws.data(), ws_bytes};
        weights::Dense sliced = w;
        sliced.rows = rows;
        kernels::head::pruned::build(sliced, next_index, stream);
        index_buf = std::move(next_idx);
        ws_buf = std::move(next_ws);
        index = next_index;
        ws = next_workspace;
        weights = sliced;
        ready = true;
        return true;
    }

    void argmax(const void* x_bf16, int m, int32_t* out, Stream stream, float softcap = 0.0f,
                const kernels::head::pruned::Workspace* ws_override = nullptr,
                kernels::head::pruned::Stats* stats_dev = nullptr) const {
        const kernels::head::pruned::Workspace& active_ws = ws_override ? *ws_override : ws;
        kernels::head::pruned::argmax(x_bf16, m, weights, index, out, active_ws, stream,
                                      stats_dev, softcap);
    }

    void topk(const void* x_bf16, int m, int top_k, int32_t* ids_out, float* vals_out,
              Stream stream, bool round_bf16_out = false,
              const kernels::head::pruned::Workspace* ws_override = nullptr,
              kernels::head::pruned::Stats* stats_dev = nullptr) const {
        const kernels::head::pruned::Workspace& active_ws = ws_override ? *ws_override : ws;
        kernels::head::pruned::topk(x_bf16, m, top_k, weights, index, ids_out, vals_out,
                                    active_ws, stream, stats_dev, round_bf16_out);
    }
};

}  // namespace seppia::model
