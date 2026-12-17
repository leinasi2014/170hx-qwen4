#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::cuda {

inline constexpr int k_max_tp_ranks = 4;
inline constexpr int k_max_tp_peers = k_max_tp_ranks - 1;

enum class AllReduceBackend : uint8_t {
    direct_p2p,
    host_bounce,
};

enum class AllReduceFault : uint32_t {
    none = 0,
    timeout = 1,
    peer_abort = 2,
    shape_mismatch = 3,
    desync = 4,
};

inline constexpr uint64_t k_allreduce_timeout_ns = 4'000'000'000ull;
inline constexpr std::size_t k_allreduce_small_max_bytes = 65536;

struct AllReduceOptions {
    int max_rows = 0;
    int hidden = 2048;
    AllReduceBackend backend = AllReduceBackend::direct_p2p;
    bool allow_fallback = true;
    uint64_t timeout_ns = k_allreduce_timeout_ns;
};

struct AllReduceReport {
    AllReduceFault code = AllReduceFault::none;
    int rank = -1;
    int block = -1;
    uint32_t want_seq = 0;
    uint32_t seen_seq = 0;
    uint32_t rows = 0;

    bool ok() const noexcept { return code == AllReduceFault::none; }
};

struct AllReduceRankView {
    uint64_t* flags_me[k_max_tp_peers]{};
    uint64_t* flags_peer[k_max_tp_peers]{};
    void* data_me[k_max_tp_peers]{};
    void* data_peer[k_max_tp_peers]{};
    uint32_t* abort_me = nullptr;
    uint32_t* abort_peer[k_max_tp_peers]{};
    uint64_t* small_flags_me[k_max_tp_peers]{};
    uint64_t* small_flags_peer[k_max_tp_peers]{};
    void* small_data_me[k_max_tp_peers]{};
    void* small_data_peer[k_max_tp_peers]{};
    uint32_t* small_ack_me[k_max_tp_peers]{};
    uint32_t* small_ack_peer[k_max_tp_peers]{};
    void* local = nullptr;
    void* host = nullptr;
    uint64_t timeout_ns = 0;
    uint32_t slot_u4 = 0;
    uint32_t rank = 0;
    uint32_t num_ranks = 0;
    bool is_p2p = false;
};

static_assert(std::is_trivially_copyable_v<AllReduceRankView>);
static_assert(!std::is_polymorphic_v<AllReduceRankView>);

const char* name(AllReduceFault fault) noexcept;
const char* name(AllReduceBackend backend) noexcept;

class AllReduce {
  public:
    AllReduce() noexcept;
    ~AllReduce() noexcept;

    AllReduce(const AllReduce&) = delete;
    AllReduce& operator=(const AllReduce&) = delete;
    AllReduce(AllReduce&&) noexcept;
    AllReduce& operator=(AllReduce&&) noexcept;

    static AllReduce create(std::span<const int> devices, const AllReduceOptions& options);

    void enqueue(int rank, const uint16_t* in_bf16, uint16_t* out_bf16, int rows,
                 Stream stream) const;
    void broadcast_from_rank0(int rank, const void* src_rank0, void* dst_peer, std::size_t bytes,
                              Stream stream) const;
    void gather_to_rank0(int rank, const void* src_peer, void* dst_rank0,
                         std::size_t bytes_per_rank, Stream stream) const;

    AllReduceReport poll() const noexcept;
    void check() const;
    void recover();

    explicit operator bool() const noexcept { return impl_ != nullptr; }
    bool is_p2p() const noexcept {
        return impl_ != nullptr && backend() == AllReduceBackend::direct_p2p;
    }
    AllReduceRankView rank_view(int rank) const;
    int num_ranks() const noexcept;
    int device(int rank) const;
    int max_rows() const noexcept;
    int hidden() const noexcept;
    AllReduceBackend backend() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::cuda
