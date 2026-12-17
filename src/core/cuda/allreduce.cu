#include "core/cuda/allreduce.h"

#include "core/cuda/allreduce_device.cuh"
#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/perf.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_max_slot_bytes = std::size_t{1} << 30;
constexpr std::size_t k_host_headroom_bytes = std::size_t{256} << 20;
constexpr uint32_t k_chunk_u4 = k_allreduce_threads;
constexpr uint32_t k_stride_u4 = k_allreduce_max_blocks * k_allreduce_threads;

constexpr int peer_rank_of(int rank, int peer_idx) noexcept {
    return peer_idx < rank ? peer_idx : (peer_idx + 1);
}

constexpr int peer_slot_of(int owner, int sender) noexcept {
    return sender < owner ? sender : (sender - 1);
}

template <int Ranks, bool k_volatile_recv>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce_kernel(const AllReduceRankView v, const uint4* __restrict__ in, uint4* out,
                 uint32_t n_u4, uint32_t rows) {
    __shared__ uint32_t s_code;
    const uint32_t block = blockIdx.x;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->ctr[block][0] + 1u;
    const uint32_t slot = seq & 1u;

    const uint32_t i0 = block * k_chunk_u4 + t;
    const bool has0 = i0 < n_u4;
    uint4 me0 = make_uint4(0u, 0u, 0u, 0u);
    if (has0) {
        me0 = in[i0];
        allreduce_push_u4<Ranks>(v, slot, i0, me0);
        for (uint32_t i = i0 + k_stride_u4; i < n_u4; i += k_stride_u4) {
            allreduce_push_u4<Ranks>(v, slot, i, in[i]);
        }
    }
    __syncthreads();
    if (t == 0) s_code = allreduce_signal_and_wait<Ranks>(v, block, slot, seq, rows);
    __syncthreads();
    if (s_code != 0u) return;

    if (has0) {
        out[i0] = allreduce_pull_and_sum_u4<Ranks, k_volatile_recv>(v, slot, i0, me0);
        for (uint32_t i = i0 + k_stride_u4; i < n_u4; i += k_stride_u4) {
            out[i] = allreduce_pull_and_sum_u4<Ranks, k_volatile_recv>(v, slot, i, in[i]);
        }
    }
    if (t == 0) local->ctr[block][0] = seq;
}

__device__ __forceinline__ uint32_t allreduce_wait_small_credit(const AllReduceRankView& v,
                                                                const uint32_t* ack_ptr,
                                                                uint32_t seq, uint64_t& t0,
                                                                uint32_t& seen) {
    const auto* local = allreduce_local(v);
    const uint32_t need = seq - 2u;
    uint32_t spins = 0;
    for (;;) {
        const uint32_t ack = ar_ld_acquire_u32(ack_ptr);
        seen = ack;
        if (static_cast<int32_t>(ack - need) >= 0) return 0u;
        if ((++spins & 63u) == 0u) {
            const uint64_t now = ar_gtimer();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > v.timeout_ns) {
                return allreduce_code_of(AllReduceFault::timeout);
            }
            if (ar_ld_volatile_u32(v.abort_me) != 0u || ar_ld_volatile_u32(&local->status) != 0u) {
                return allreduce_code_of(AllReduceFault::peer_abort);
            }
        }
    }
}

__device__ __forceinline__ uint32_t allreduce_wait_small_flag(const AllReduceRankView& v,
                                                              const uint64_t* flag, uint32_t seq,
                                                              uint32_t bytes, uint64_t& t0,
                                                              uint32_t& seen) {
    const auto* local = allreduce_local(v);
    uint32_t spins = 0;
    for (;;) {
        const uint64_t word = ar_ld_acquire_u64(flag);
        const uint32_t lo = static_cast<uint32_t>(word);
        seen = lo;
        if (static_cast<int32_t>(lo - seq) >= 0) {
            if (lo != seq) return allreduce_code_of(AllReduceFault::desync);
            const uint32_t peer_bytes = static_cast<uint32_t>(word >> 32);
            if (peer_bytes == bytes) return 0u;
            seen = peer_bytes;
            return allreduce_code_of(AllReduceFault::shape_mismatch);
        }
        if ((++spins & 63u) == 0u) {
            const uint64_t now = ar_gtimer();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > v.timeout_ns) {
                return allreduce_code_of(AllReduceFault::timeout);
            }
            if (ar_ld_volatile_u32(v.abort_me) != 0u || ar_ld_volatile_u32(&local->status) != 0u) {
                return allreduce_code_of(AllReduceFault::peer_abort);
            }
        }
    }
}

template <int Ranks, bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce_small_broadcast_send_kernel(const AllReduceRankView v, const void* __restrict__ src,
                                      uint32_t bytes) {
    static_assert(Ranks == 2 || Ranks == 4);
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_send_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        uint64_t t0 = 0;
        uint32_t seen = 0;
        uint32_t code = 0u;
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            if (code == 0u) {
                code = allreduce_wait_small_credit(v, v.small_ack_me[p], seq, t0, seen);
            }
        }
        if (code != 0u) {
            allreduce_raise_fault<Ranks>(v, static_cast<uint32_t>(k_allreduce_max_blocks), code,
                                         seq, seen, bytes);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    const std::size_t slot_off = static_cast<std::size_t>(slot) * k_allreduce_small_max_bytes;
    if constexpr (k_vec16) {
        const uint32_t n = bytes >> 4;
        const auto* s4 = static_cast<const uint4*>(src);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) {
            const uint4 val = s4[i];
#pragma unroll
            for (int p = 0; p < Ranks - 1; ++p) {
                reinterpret_cast<uint4*>(static_cast<std::byte*>(v.small_data_peer[p]) +
                                         slot_off)[i] = val;
            }
        }
    } else {
        const uint32_t n = bytes >> 2;
        const auto* s1 = static_cast<const uint32_t*>(src);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) {
            const uint32_t val = s1[i];
#pragma unroll
            for (int p = 0; p < Ranks - 1; ++p) {
                reinterpret_cast<uint32_t*>(static_cast<std::byte*>(v.small_data_peer[p]) +
                                            slot_off)[i] = val;
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        const std::size_t foff = static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
        const uint64_t word = (static_cast<uint64_t>(bytes) << 32) | seq;
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            ar_st_release_u64(v.small_flags_peer[p] + foff, word);
        }
        local->small_send_ctr[0] = seq;
    }
}

template <int Ranks, bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce_small_send_one_kernel(const AllReduceRankView v, const void* __restrict__ src,
                                uint32_t bytes) {
    static_assert(Ranks == 2 || Ranks == 4);
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_send_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        uint64_t t0 = 0;
        uint32_t seen = 0;
        const uint32_t code = allreduce_wait_small_credit(v, v.small_ack_me[0], seq, t0, seen);
        if (code != 0u) {
            allreduce_raise_fault<Ranks>(v, static_cast<uint32_t>(k_allreduce_max_blocks), code,
                                         seq, seen, bytes);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    auto* dst_base = static_cast<std::byte*>(v.small_data_peer[0]) +
                     static_cast<std::size_t>(slot) * k_allreduce_small_max_bytes;
    if constexpr (k_vec16) {
        const uint32_t n = bytes >> 4;
        const auto* s4 = static_cast<const uint4*>(src);
        auto* d4 = reinterpret_cast<uint4*>(dst_base);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) d4[i] = s4[i];
    } else {
        const uint32_t n = bytes >> 2;
        const auto* s1 = static_cast<const uint32_t*>(src);
        auto* d1 = reinterpret_cast<uint32_t*>(dst_base);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) d1[i] = s1[i];
    }
    __syncthreads();
    if (t == 0) {
        uint64_t* flag =
            v.small_flags_peer[0] + static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
        ar_st_release_u64(flag, (static_cast<uint64_t>(bytes) << 32) | seq);
        local->small_send_ctr[0] = seq;
    }
}

template <int Ranks, bool k_volatile_recv, bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce_small_recv_one_kernel(const AllReduceRankView v, void* __restrict__ dst, uint32_t bytes) {
    static_assert(Ranks == 2 || Ranks == 4);
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_recv_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        uint64_t t0 = 0;
        uint32_t seen = 0;
        const uint64_t* flag =
            v.small_flags_me[0] + static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
        const uint32_t code = allreduce_wait_small_flag(v, flag, seq, bytes, t0, seen);
        if (code != 0u) {
            allreduce_raise_fault<Ranks>(v, static_cast<uint32_t>(k_allreduce_max_blocks + 1), code,
                                         seq, seen, bytes);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    const auto* src_base = static_cast<const std::byte*>(v.small_data_me[0]) +
                           static_cast<std::size_t>(slot) * k_allreduce_small_max_bytes;
    if constexpr (k_vec16) {
        const uint32_t n = bytes >> 4;
        const auto* s4 = reinterpret_cast<const uint4*>(src_base);
        auto* d4 = static_cast<uint4*>(dst);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) {
            d4[i] = k_volatile_recv ? ar_ld_volatile_u4(s4 + i) : __ldcg(s4 + i);
        }
    } else {
        const uint32_t n = bytes >> 2;
        const auto* s1 = reinterpret_cast<const uint32_t*>(src_base);
        auto* d1 = static_cast<uint32_t*>(dst);
        for (uint32_t i = t; i < n; i += k_allreduce_threads) {
            d1[i] = k_volatile_recv ? ar_ld_volatile_u32(s1 + i) : __ldcg(s1 + i);
        }
    }
    __syncthreads();
    if (t == 0) {
        ar_st_release_u32(v.small_ack_peer[0], seq);
        local->small_recv_ctr[0] = seq;
    }
}

template <int Ranks, bool k_volatile_recv, bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce_small_gather_recv_kernel(const AllReduceRankView v, void* __restrict__ dst,
                                   uint32_t bytes_per_rank) {
    static_assert(Ranks == 2 || Ranks == 4);
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_recv_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        const std::size_t foff = static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
        uint64_t t0 = 0;
        uint32_t seen = 0;
        uint32_t code = 0u;
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            if (code == 0u) {
                code = allreduce_wait_small_flag(v, v.small_flags_me[p] + foff, seq, bytes_per_rank,
                                                 t0, seen);
            }
        }
        if (code != 0u) {
            allreduce_raise_fault<Ranks>(v, static_cast<uint32_t>(k_allreduce_max_blocks + 1), code,
                                         seq, seen, bytes_per_rank);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    const std::size_t slot_off = static_cast<std::size_t>(slot) * k_allreduce_small_max_bytes;
    auto* dst_bytes = static_cast<std::byte*>(dst);
    if constexpr (k_vec16) {
        const uint32_t n = bytes_per_rank >> 4;
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            const auto* s4 = reinterpret_cast<const uint4*>(
                static_cast<const std::byte*>(v.small_data_me[p]) + slot_off);
            auto* d4 = reinterpret_cast<uint4*>(
                dst_bytes + static_cast<std::size_t>(p) * bytes_per_rank);
            for (uint32_t i = t; i < n; i += k_allreduce_threads) {
                d4[i] = k_volatile_recv ? ar_ld_volatile_u4(s4 + i) : __ldcg(s4 + i);
            }
        }
    } else {
        const uint32_t n = bytes_per_rank >> 2;
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            const auto* s1 = reinterpret_cast<const uint32_t*>(
                static_cast<const std::byte*>(v.small_data_me[p]) + slot_off);
            auto* d1 = reinterpret_cast<uint32_t*>(
                dst_bytes + static_cast<std::size_t>(p) * bytes_per_rank);
            for (uint32_t i = t; i < n; i += k_allreduce_threads) {
                d1[i] = k_volatile_recv ? ar_ld_volatile_u32(s1 + i) : __ldcg(s1 + i);
            }
        }
    }
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            ar_st_release_u32(v.small_ack_peer[p], seq);
        }
        local->small_recv_ctr[0] = seq;
    }
}

template <int Ranks>
void launch_allreduce(const AllReduceRankView& view, const uint4* in, uint4* out, uint32_t n_u4,
                      uint32_t rows, uint32_t blocks, bool bounce, Stream stream) {
    if (bounce) {
        allreduce_kernel<Ranks, true><<<blocks, k_allreduce_threads, 0, stream>>>(view, in, out,
                                                                                  n_u4, rows);
    } else {
        allreduce_kernel<Ranks, false><<<blocks, k_allreduce_threads, 0, stream>>>(view, in, out,
                                                                                   n_u4, rows);
    }
}

template <int Ranks>
void launch_small_broadcast_send(const AllReduceRankView& view, const void* src, uint32_t bytes,
                                 bool vec16, Stream stream) {
    if (vec16) {
        allreduce_small_broadcast_send_kernel<Ranks, true>
            <<<1, k_allreduce_threads, 0, stream>>>(view, src, bytes);
    } else {
        allreduce_small_broadcast_send_kernel<Ranks, false>
            <<<1, k_allreduce_threads, 0, stream>>>(view, src, bytes);
    }
}

template <int Ranks>
void launch_small_recv_one(const AllReduceRankView& view, void* dst, uint32_t bytes, bool bounce,
                           bool vec16, Stream stream) {
    if (bounce) {
        if (vec16) {
            allreduce_small_recv_one_kernel<Ranks, true, true>
                <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes);
        } else {
            allreduce_small_recv_one_kernel<Ranks, true, false>
                <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes);
        }
    } else if (vec16) {
        allreduce_small_recv_one_kernel<Ranks, false, true>
            <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes);
    } else {
        allreduce_small_recv_one_kernel<Ranks, false, false>
            <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes);
    }
}

template <int Ranks>
void launch_small_send_one(const AllReduceRankView& view, const void* src, uint32_t bytes,
                           bool vec16, Stream stream) {
    if (vec16) {
        allreduce_small_send_one_kernel<Ranks, true>
            <<<1, k_allreduce_threads, 0, stream>>>(view, src, bytes);
    } else {
        allreduce_small_send_one_kernel<Ranks, false>
            <<<1, k_allreduce_threads, 0, stream>>>(view, src, bytes);
    }
}

template <int Ranks>
void launch_small_gather_recv(const AllReduceRankView& view, void* dst, uint32_t bytes_per_rank,
                              bool bounce, bool vec16, Stream stream) {
    if (bounce) {
        if (vec16) {
            allreduce_small_gather_recv_kernel<Ranks, true, true>
                <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes_per_rank);
        } else {
            allreduce_small_gather_recv_kernel<Ranks, true, false>
                <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes_per_rank);
        }
    } else if (vec16) {
        allreduce_small_gather_recv_kernel<Ranks, false, true>
            <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes_per_rank);
    } else {
        allreduce_small_gather_recv_kernel<Ranks, false, false>
            <<<1, k_allreduce_threads, 0, stream>>>(view, dst, bytes_per_rank);
    }
}

class DeviceGuard {
  public:
    explicit DeviceGuard(int device) {
        CUDA_CHECK(cudaGetDevice(&prev_));
        if (prev_ != device) CUDA_CHECK(cudaSetDevice(device));
    }
    ~DeviceGuard() noexcept { (void)cudaSetDevice(prev_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_ = 0;
};

void require_device(int device, int idx) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        throw std::invalid_argument("cuda::AllReduce::create: devices[" + std::to_string(idx) +
                                    "] out of range");
    }
}

bool peer_reachable(int a, int b) {
    int ab = 0;
    int ba = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, a, b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, b, a));
    return ab != 0 && ba != 0;
}

void enable_peer(int from, int to) {
    DeviceGuard guard(from);
    const cudaError_t err = cudaDeviceEnablePeerAccess(to, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return;
    }
    CUDA_CHECK(err);
}

}  // namespace

const char* name(AllReduceFault fault) noexcept {
    switch (fault) {
        case AllReduceFault::none: return "none";
        case AllReduceFault::timeout: return "timeout";
        case AllReduceFault::peer_abort: return "peer_abort";
        case AllReduceFault::shape_mismatch: return "shape_mismatch";
        case AllReduceFault::desync: return "desync";
    }
    return "unknown";
}

const char* name(AllReduceBackend backend) noexcept {
    return backend == AllReduceBackend::direct_p2p ? "direct_p2p" : "host_bounce";
}

struct AllReduce::Impl {
    AllReduceBackend backend = AllReduceBackend::direct_p2p;
    int num_ranks = 0;
    int dev[k_max_tp_ranks]{};
    int max_rows = 0;
    int hidden = 0;
    std::size_t slot_bytes = 0;
    std::size_t data_offset = 0;
    std::size_t inbox_bytes = 0;
    DeviceBuffer inbox_dev[k_max_tp_ranks];
    std::optional<MappedHost> inbox_host[k_max_tp_ranks];
    DeviceBuffer local[k_max_tp_ranks];
    std::optional<MappedHost> host_fault;
    AllReduceRankView view[k_max_tp_ranks]{};

    AllReduceHostFault* faults() const noexcept {
        return static_cast<AllReduceHostFault*>(host_fault->data());
    }
    std::byte* inbox_base(int r) const noexcept {
        return backend == AllReduceBackend::direct_p2p
                   ? static_cast<std::byte*>(inbox_dev[r].data())
                   : static_cast<std::byte*>(inbox_host[r]->device_ptr());
    }
    void allocate();
    void bind(uint64_t timeout_ns);
    void zero();
};

void AllReduce::Impl::allocate() {
    for (int r = 0; r < num_ranks; ++r) {
        DeviceGuard guard(dev[r]);
        local[r] = DeviceBuffer(sizeof(AllReduceLocal));
        if (backend == AllReduceBackend::direct_p2p) inbox_dev[r] = DeviceBuffer(inbox_bytes);
    }
    if (backend == AllReduceBackend::host_bounce) {
        for (int r = 0; r < num_ranks; ++r) {
            inbox_host[r] = try_map(inbox_bytes, k_host_headroom_bytes);
            if (!inbox_host[r]) {
                throw std::runtime_error(
                    "cuda::AllReduce::create: host bounce buffer exceeds pin budget");
            }
        }
    }
    host_fault =
        try_map(sizeof(AllReduceHostFault) * static_cast<std::size_t>(num_ranks),
                k_host_headroom_bytes);
    if (!host_fault) {
        throw std::runtime_error("cuda::AllReduce::create: fault page exceeds pin budget");
    }
    if (backend == AllReduceBackend::direct_p2p) {
        for (int i = 0; i < num_ranks; ++i) {
            for (int j = 0; j < num_ranks; ++j) {
                if (i != j) enable_peer(dev[i], dev[j]);
            }
        }
    }
    zero();
}

void AllReduce::Impl::zero() {
    for (int r = 0; r < num_ranks; ++r) {
        DeviceGuard guard(dev[r]);
        CUDA_CHECK(cudaMemset(local[r].data(), 0, sizeof(AllReduceLocal)));
        if (backend == AllReduceBackend::direct_p2p) {
            CUDA_CHECK(cudaMemset(inbox_dev[r].data(), 0, k_allreduce_small_data_offset_bytes));
        } else {
            std::memset(inbox_host[r]->data(), 0, k_allreduce_small_data_offset_bytes);
        }
    }
    std::memset(host_fault->data(), 0, host_fault->bytes());
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int r = 0; r < num_ranks; ++r) {
        DeviceGuard guard(dev[r]);
        sync_setup(nullptr);
    }
}

void AllReduce::Impl::bind(uint64_t timeout_ns) {
    const uint32_t slot_u4 = static_cast<uint32_t>(slot_bytes / sizeof(uint4));
    const int n_peers = num_ranks - 1;
    const std::size_t peer_data_stride = 2u * slot_bytes;
    const std::size_t peer_small_stride = 2u * k_allreduce_small_max_bytes;

    for (int r = 0; r < num_ranks; ++r) {
        std::byte* me = inbox_base(r);
        AllReduceRankView v{};
        v.abort_me = reinterpret_cast<uint32_t*>(me + k_allreduce_abort_offset_bytes);
        for (int p = 0; p < n_peers; ++p) {
            const int q = peer_rank_of(r, p);
            const int dst_slot = peer_slot_of(q, r);
            std::byte* peer = inbox_base(q);
            const auto pu = static_cast<std::size_t>(p);
            const auto du = static_cast<std::size_t>(dst_slot);
            v.flags_me[p] = reinterpret_cast<uint64_t*>(me + k_allreduce_flags_offset_bytes +
                                                        pu * k_allreduce_peer_flags_bytes);
            v.flags_peer[p] = reinterpret_cast<uint64_t*>(peer + k_allreduce_flags_offset_bytes +
                                                          du * k_allreduce_peer_flags_bytes);
            v.data_me[p] = me + data_offset + pu * peer_data_stride;
            v.data_peer[p] = peer + data_offset + du * peer_data_stride;
            v.abort_peer[p] = reinterpret_cast<uint32_t*>(peer + k_allreduce_abort_offset_bytes);
            v.small_flags_me[p] = reinterpret_cast<uint64_t*>(
                me + k_allreduce_small_flags_offset_bytes +
                pu * k_allreduce_peer_small_flags_bytes);
            v.small_flags_peer[p] = reinterpret_cast<uint64_t*>(
                peer + k_allreduce_small_flags_offset_bytes +
                du * k_allreduce_peer_small_flags_bytes);
            v.small_data_me[p] = me + k_allreduce_small_data_offset_bytes + pu * peer_small_stride;
            v.small_data_peer[p] =
                peer + k_allreduce_small_data_offset_bytes + du * peer_small_stride;
            v.small_ack_me[p] = reinterpret_cast<uint32_t*>(
                me + k_allreduce_small_ack_offset_bytes + pu * k_allreduce_ack_stride_bytes);
            v.small_ack_peer[p] = reinterpret_cast<uint32_t*>(
                peer + k_allreduce_small_ack_offset_bytes + du * k_allreduce_ack_stride_bytes);
        }
        v.local = local[r].data();
        v.host = host_fault->device_ptr();
        v.timeout_ns = timeout_ns;
        v.slot_u4 = slot_u4;
        v.rank = static_cast<uint32_t>(r);
        v.num_ranks = static_cast<uint32_t>(num_ranks);
        view[r] = v;
    }
}

AllReduce::AllReduce() noexcept = default;
AllReduce::~AllReduce() noexcept = default;
AllReduce::AllReduce(AllReduce&&) noexcept = default;
AllReduce& AllReduce::operator=(AllReduce&&) noexcept = default;

AllReduce AllReduce::create(std::span<const int> devices, const AllReduceOptions& options) {
    if (devices.size() != 2 && devices.size() != 4) {
        throw std::invalid_argument("cuda::AllReduce::create: requires 2 or 4 devices");
    }
    const int n_ranks = static_cast<int>(devices.size());
    for (int i = 0; i < n_ranks; ++i) {
        require_device(devices[static_cast<std::size_t>(i)], i);
        for (int j = i + 1; j < n_ranks; ++j) {
            if (devices[static_cast<std::size_t>(i)] == devices[static_cast<std::size_t>(j)]) {
                throw std::invalid_argument("cuda::AllReduce::create: devices must differ");
            }
        }
    }
    if (options.max_rows <= 0) {
        throw std::invalid_argument("cuda::AllReduce::create: max_rows must be positive");
    }
    if (options.hidden <= 0 || options.hidden % 8 != 0) {
        throw std::invalid_argument(
            "cuda::AllReduce::create: hidden must be a positive multiple of 8");
    }
    if (options.timeout_ns == 0) {
        throw std::invalid_argument("cuda::AllReduce::create: timeout_ns must be positive");
    }
    const std::size_t slot_bytes =
        static_cast<std::size_t>(options.max_rows) * static_cast<std::size_t>(options.hidden) * 2;
    if (slot_bytes > k_max_slot_bytes) {
        throw std::invalid_argument("cuda::AllReduce::create: max_rows * hidden exceeds 1 GiB slot");
    }

    AllReduceBackend backend = options.backend;
    if (backend == AllReduceBackend::direct_p2p) {
        bool all_p2p = true;
        for (int i = 0; i < n_ranks && all_p2p; ++i) {
            for (int j = i + 1; j < n_ranks; ++j) {
                if (!peer_reachable(devices[static_cast<std::size_t>(i)],
                                    devices[static_cast<std::size_t>(j)])) {
                    all_p2p = false;
                    break;
                }
            }
        }
        if (!all_p2p) {
            if (!options.allow_fallback) {
                throw std::runtime_error(
                    "cuda::AllReduce::create: peer access unavailable between devices");
            }
            backend = AllReduceBackend::host_bounce;
            perf::state().note(
                "allreduce_host_bounce",
                "peer access unavailable; all-reduce runs through pinned host memory");
        }
    } else {
        perf::state().note(
            "allreduce_host_bounce",
            "host-bounce backend requested; all-reduce runs through pinned host memory");
    }

    const std::size_t n_peers = static_cast<std::size_t>(n_ranks - 1);
    const std::size_t data_offset =
        k_allreduce_small_data_offset_bytes + n_peers * 2u * k_allreduce_small_max_bytes;

    AllReduce out;
    out.impl_ = std::make_unique<Impl>();
    Impl& impl = *out.impl_;
    impl.backend = backend;
    impl.num_ranks = n_ranks;
    for (int i = 0; i < n_ranks; ++i) impl.dev[i] = devices[static_cast<std::size_t>(i)];
    impl.max_rows = options.max_rows;
    impl.hidden = options.hidden;
    impl.slot_bytes = slot_bytes;
    impl.data_offset = data_offset;
    impl.inbox_bytes = data_offset + n_peers * 2u * slot_bytes;
    impl.allocate();
    impl.bind(options.timeout_ns);
    return out;
}

void AllReduce::enqueue(int rank, const uint16_t* in_bf16, uint16_t* out_bf16, int rows,
                        Stream stream) const {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce::enqueue: empty instance");
    const Impl& impl = *impl_;
    if (rank < 0 || rank >= impl.num_ranks) {
        throw std::out_of_range("cuda::AllReduce::enqueue: rank out of range");
    }
    if (rows < 1 || rows > impl.max_rows) {
        throw std::invalid_argument("cuda::AllReduce::enqueue: rows outside 1..max_rows");
    }
    if (in_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("cuda::AllReduce::enqueue: null buffer");
    }
    if ((reinterpret_cast<std::uintptr_t>(in_bf16) | reinterpret_cast<std::uintptr_t>(out_bf16)) &
        15u) {
        throw std::invalid_argument("cuda::AllReduce::enqueue: buffers must be 16-byte aligned");
    }
    const uint32_t n_u4 = static_cast<uint32_t>(
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(impl.hidden) * 2 / sizeof(uint4));
    const uint32_t blocks =
        std::min<uint32_t>(k_allreduce_max_blocks, (n_u4 + k_chunk_u4 - 1) / k_chunk_u4);
    DeviceGuard guard(impl.dev[rank]);
    const auto* in = reinterpret_cast<const uint4*>(in_bf16);
    auto* out = reinterpret_cast<uint4*>(out_bf16);
    const bool bounce = impl.backend != AllReduceBackend::direct_p2p;
    if (impl.num_ranks == 4) {
        launch_allreduce<4>(impl.view[rank], in, out, n_u4, static_cast<uint32_t>(rows), blocks,
                            bounce, stream);
    } else {
        launch_allreduce<2>(impl.view[rank], in, out, n_u4, static_cast<uint32_t>(rows), blocks,
                            bounce, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void AllReduce::broadcast_from_rank0(int rank, const void* src_rank0, void* dst_peer,
                                     std::size_t bytes, Stream stream) const {
    if (impl_ == nullptr) {
        throw std::logic_error("cuda::AllReduce::broadcast_from_rank0: empty instance");
    }
    const Impl& impl = *impl_;
    if (rank < 0 || rank >= impl.num_ranks) {
        throw std::out_of_range("cuda::AllReduce::broadcast_from_rank0: rank out of range");
    }
    if (bytes < 4 || bytes > k_allreduce_small_max_bytes || (bytes & 3u) != 0u) {
        throw std::invalid_argument(
            "cuda::AllReduce::broadcast_from_rank0: bytes must be a 4-byte multiple in 4..65536");
    }
    DeviceGuard guard(impl.dev[rank]);
    const uint32_t bytes_u32 = static_cast<uint32_t>(bytes);
    const bool bounce = impl.backend != AllReduceBackend::direct_p2p;
    if (rank == 0) {
        if (src_rank0 == nullptr || (reinterpret_cast<std::uintptr_t>(src_rank0) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce::broadcast_from_rank0: null or unaligned src_rank0");
        }
        const bool vec16 = ((reinterpret_cast<std::uintptr_t>(src_rank0) | bytes) & 15u) == 0u;
        if (impl.num_ranks == 4) {
            launch_small_broadcast_send<4>(impl.view[0], src_rank0, bytes_u32, vec16, stream);
        } else {
            launch_small_broadcast_send<2>(impl.view[0], src_rank0, bytes_u32, vec16, stream);
        }
    } else {
        if (dst_peer == nullptr || (reinterpret_cast<std::uintptr_t>(dst_peer) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce::broadcast_from_rank0: null or unaligned dst_peer");
        }
        const bool vec16 = ((reinterpret_cast<std::uintptr_t>(dst_peer) | bytes) & 15u) == 0u;
        if (impl.num_ranks == 4) {
            launch_small_recv_one<4>(impl.view[rank], dst_peer, bytes_u32, bounce, vec16, stream);
        } else {
            launch_small_recv_one<2>(impl.view[rank], dst_peer, bytes_u32, bounce, vec16, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void AllReduce::gather_to_rank0(int rank, const void* src_peer, void* dst_rank0,
                                std::size_t bytes_per_rank, Stream stream) const {
    if (impl_ == nullptr) {
        throw std::logic_error("cuda::AllReduce::gather_to_rank0: empty instance");
    }
    const Impl& impl = *impl_;
    if (rank < 0 || rank >= impl.num_ranks) {
        throw std::out_of_range("cuda::AllReduce::gather_to_rank0: rank out of range");
    }
    if (bytes_per_rank < 4 || bytes_per_rank > k_allreduce_small_max_bytes ||
        (bytes_per_rank & 3u) != 0u) {
        throw std::invalid_argument(
            "cuda::AllReduce::gather_to_rank0: bytes_per_rank must be a 4-byte multiple in 4..65536");
    }
    DeviceGuard guard(impl.dev[rank]);
    const uint32_t bytes_u32 = static_cast<uint32_t>(bytes_per_rank);
    const bool bounce = impl.backend != AllReduceBackend::direct_p2p;
    if (rank > 0) {
        if (src_peer == nullptr || (reinterpret_cast<std::uintptr_t>(src_peer) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce::gather_to_rank0: null or unaligned src_peer");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(src_peer) | bytes_per_rank) & 15u) == 0u;
        if (impl.num_ranks == 4) {
            launch_small_send_one<4>(impl.view[rank], src_peer, bytes_u32, vec16, stream);
        } else {
            launch_small_send_one<2>(impl.view[rank], src_peer, bytes_u32, vec16, stream);
        }
    } else {
        if (dst_rank0 == nullptr || (reinterpret_cast<std::uintptr_t>(dst_rank0) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce::gather_to_rank0: null or unaligned dst_rank0");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(dst_rank0) | bytes_per_rank) & 15u) == 0u;
        if (impl.num_ranks == 4) {
            launch_small_gather_recv<4>(impl.view[0], dst_rank0, bytes_u32, bounce, vec16, stream);
        } else {
            launch_small_gather_recv<2>(impl.view[0], dst_rank0, bytes_u32, bounce, vec16, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

AllReduceReport AllReduce::poll() const noexcept {
    AllReduceReport report;
    if (impl_ == nullptr) return report;
    const AllReduceHostFault* faults = impl_->faults();
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < impl_->num_ranks; ++r) {
            const volatile uint32_t* code_ptr = &faults[r].code;
            const uint32_t code = *code_ptr;
            if (code == 0u) continue;
            const bool is_abort = code == allreduce_code_of(AllReduceFault::peer_abort);
            if (pass == 0 && is_abort) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            report.code = static_cast<AllReduceFault>(code);
            report.rank = r;
            report.block = static_cast<int>(faults[r].block);
            report.want_seq = faults[r].want;
            report.seen_seq = faults[r].seen;
            report.rows = faults[r].rows;
            return report;
        }
    }
    return report;
}

void AllReduce::check() const {
    const AllReduceReport r = poll();
    if (r.ok()) return;
    throw std::runtime_error(std::string("cuda::AllReduce: ") + name(r.code) + " on rank " +
                             std::to_string(r.rank) + " block " + std::to_string(r.block) +
                             " want_seq " + std::to_string(r.want_seq) + " seen " +
                             std::to_string(r.seen_seq) + " rows " + std::to_string(r.rows));
}

void AllReduce::recover() {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce::recover: empty instance");
    impl_->zero();
}

AllReduceRankView AllReduce::rank_view(int rank) const {
    if (impl_ == nullptr || rank < 0 || rank >= impl_->num_ranks) {
        throw std::out_of_range("cuda::AllReduce::rank_view");
    }
    return impl_->view[rank];
}

int AllReduce::num_ranks() const noexcept { return impl_ ? impl_->num_ranks : 0; }

int AllReduce::device(int rank) const {
    if (impl_ == nullptr || rank < 0 || rank >= impl_->num_ranks) {
        throw std::out_of_range("cuda::AllReduce::device");
    }
    return impl_->dev[rank];
}

int AllReduce::max_rows() const noexcept { return impl_ ? impl_->max_rows : 0; }
int AllReduce::hidden() const noexcept { return impl_ ? impl_->hidden : 0; }
AllReduceBackend AllReduce::backend() const noexcept {
    return impl_ ? impl_->backend : AllReduceBackend::direct_p2p;
}

}  // namespace seppia::cuda
