#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace seppia::cuda {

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

struct AllReduce2RankView {
    uint64_t* flags_me = nullptr;
    uint64_t* flags_peer = nullptr;
    void* data_me = nullptr;
    void* data_peer = nullptr;
    uint32_t* abort_me = nullptr;
    uint32_t* abort_peer = nullptr;
    uint64_t* small_flags_me = nullptr;
    uint64_t* small_flags_peer = nullptr;
    void* small_data_me = nullptr;
    void* small_data_peer = nullptr;
    uint32_t* small_ack_me = nullptr;
    uint32_t* small_ack_peer = nullptr;
    void* local = nullptr;
    void* host = nullptr;
    uint64_t timeout_ns = 0;
    uint32_t slot_u4 = 0;
    uint32_t rank = 0;
};

static_assert(std::is_trivially_copyable_v<AllReduce2RankView>);
static_assert(!std::is_polymorphic_v<AllReduce2RankView>);

const char* name(AllReduceFault fault) noexcept;
const char* name(AllReduceBackend backend) noexcept;

class AllReduce2 {
  public:
    AllReduce2() noexcept;
    ~AllReduce2() noexcept;

    AllReduce2(const AllReduce2&) = delete;
    AllReduce2& operator=(const AllReduce2&) = delete;
    AllReduce2(AllReduce2&&) noexcept;
    AllReduce2& operator=(AllReduce2&&) noexcept;

    static AllReduce2 create(int dev_a, int dev_b, const AllReduceOptions& options);

    void enqueue(int rank, const uint16_t* in_bf16, uint16_t* out_bf16, int rows,
                 Stream stream) const;
    void broadcast_from_rank0(int rank, const void* src_rank0, void* dst_rank1, std::size_t bytes,
                              Stream stream) const;
    void gather_to_rank0(int rank, const void* src_rank1, void* dst_rank0, std::size_t bytes,
                         Stream stream) const;

    AllReduceReport poll() const noexcept;
    void check() const;
    void recover();

    explicit operator bool() const noexcept { return impl_ != nullptr; }
    bool is_p2p() const noexcept {
        return impl_ != nullptr && backend() == AllReduceBackend::direct_p2p;
    }
    AllReduce2RankView rank_view(int rank) const;
    int device(int rank) const;
    int max_rows() const noexcept;
    int hidden() const noexcept;
    AllReduceBackend backend() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::cuda
