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

template <bool k_volatile_recv>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce2_kernel(const AllReduce2RankView v, const uint4* __restrict__ in, uint4* out,
                  uint32_t n_u4, uint32_t rows) {
    __shared__ uint32_t s_code;
    const uint32_t block = blockIdx.x;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce2_local(v);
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
        allreduce2_push_u4(v, slot, i0, me0);
        for (uint32_t i = i0 + k_stride_u4; i < n_u4; i += k_stride_u4) {
            allreduce2_push_u4(v, slot, i, in[i]);
        }
    }
    __syncthreads();
    if (t == 0) s_code = allreduce2_signal_and_wait(v, block, slot, seq, rows);
    __syncthreads();
    if (s_code != 0u) return;

    if (has0) {
        const uint4 peer0 = allreduce2_pull_u4<k_volatile_recv>(v, slot, i0);
        out[i0] = ar_add_bf16x8(me0, peer0);
        for (uint32_t i = i0 + k_stride_u4; i < n_u4; i += k_stride_u4) {
            const uint4 peer = allreduce2_pull_u4<k_volatile_recv>(v, slot, i);
            out[i] = ar_add_bf16x8(in[i], peer);
        }
    }
    if (t == 0) local->ctr[block][0] = seq;
}

__device__ __forceinline__ uint32_t allreduce2_wait_small_credit(const AllReduce2RankView& v,
                                                                 uint32_t seq, uint32_t& seen) {
    const auto* local = allreduce2_local(v);
    const uint32_t need = seq - 2u;
    uint64_t t0 = 0;
    uint32_t spins = 0;
    for (;;) {
        const uint32_t ack = ar_ld_acquire_u32(v.small_ack_me);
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

__device__ __forceinline__ uint32_t allreduce2_wait_small_flag(const AllReduce2RankView& v,
                                                               uint32_t slot, uint32_t seq,
                                                               uint32_t bytes, uint32_t& seen) {
    const uint64_t* flag =
        v.small_flags_me + static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
    const auto* local = allreduce2_local(v);
    uint64_t t0 = 0;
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

template <bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce2_small_send_kernel(const AllReduce2RankView v, const void* __restrict__ src,
                             uint32_t bytes) {
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce2_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_send_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        uint32_t seen = 0;
        const uint32_t code = allreduce2_wait_small_credit(v, seq, seen);
        if (code != 0u) {
            allreduce2_raise_fault(v, static_cast<uint32_t>(k_allreduce_max_blocks), code, seq,
                                   seen, bytes);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    auto* dst_base = static_cast<std::byte*>(v.small_data_peer) +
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
            v.small_flags_peer + static_cast<std::size_t>(slot) * k_allreduce_flag_stride_u64;
        ar_st_release_u64(flag, (static_cast<uint64_t>(bytes) << 32) | seq);
        local->small_send_ctr[0] = seq;
    }
}

template <bool k_volatile_recv, bool k_vec16>
__global__ void __launch_bounds__(k_allreduce_threads, 1)
allreduce2_small_recv_kernel(const AllReduce2RankView v, void* __restrict__ dst, uint32_t bytes) {
    __shared__ uint32_t s_code;
    const uint32_t t = threadIdx.x;
    auto* local = allreduce2_local(v);
    if (t == 0) s_code = ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->small_recv_ctr[0] + 1u;
    const uint32_t slot = seq & 1u;
    if (t == 0) {
        uint32_t seen = 0;
        const uint32_t code = allreduce2_wait_small_flag(v, slot, seq, bytes, seen);
        if (code != 0u) {
            allreduce2_raise_fault(v, static_cast<uint32_t>(k_allreduce_max_blocks + 1), code, seq,
                                   seen, bytes);
        }
        s_code = code;
    }
    __syncthreads();
    if (s_code != 0u) return;

    const auto* src_base = static_cast<const std::byte*>(v.small_data_me) +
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
        ar_st_release_u32(v.small_ack_peer, seq);
        local->small_recv_ctr[0] = seq;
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

void require_device(int device, const char* what) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        throw std::invalid_argument(std::string("cuda::AllReduce2::create: ") + what +
                                    " out of range");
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

struct AllReduce2::Impl {
    AllReduceBackend backend = AllReduceBackend::direct_p2p;
    int dev[2] = {0, 0};
    int max_rows = 0;
    int hidden = 0;
    std::size_t inbox_bytes = 0;
    DeviceBuffer inbox_dev[2];
    std::optional<MappedHost> inbox_host[2];
    DeviceBuffer local[2];
    std::optional<MappedHost> host_fault;
    AllReduce2RankView view[2]{};

    AllReduce2HostFault* faults() const noexcept {
        return static_cast<AllReduce2HostFault*>(host_fault->data());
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

void AllReduce2::Impl::allocate() {
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        local[r] = DeviceBuffer(sizeof(AllReduce2Local));
        if (backend == AllReduceBackend::direct_p2p) inbox_dev[r] = DeviceBuffer(inbox_bytes);
    }
    if (backend == AllReduceBackend::host_bounce) {
        for (int r = 0; r < 2; ++r) {
            inbox_host[r] = try_map(inbox_bytes, k_host_headroom_bytes);
            if (!inbox_host[r]) {
                throw std::runtime_error("cuda::AllReduce2::create: host bounce buffer exceeds pin budget");
            }
        }
    }
    host_fault = try_map(sizeof(AllReduce2HostFault) * 2, k_host_headroom_bytes);
    if (!host_fault) throw std::runtime_error("cuda::AllReduce2::create: fault page exceeds pin budget");
    if (backend == AllReduceBackend::direct_p2p) {
        enable_peer(dev[0], dev[1]);
        enable_peer(dev[1], dev[0]);
    }
    zero();
}

void AllReduce2::Impl::zero() {
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        CUDA_CHECK(cudaMemset(local[r].data(), 0, sizeof(AllReduce2Local)));
        if (backend == AllReduceBackend::direct_p2p) {
            CUDA_CHECK(cudaMemset(inbox_dev[r].data(), 0, k_allreduce_small_data_offset_bytes));
        } else {
            std::memset(inbox_host[r]->data(), 0, k_allreduce_small_data_offset_bytes);
        }
    }
    std::memset(host_fault->data(), 0, host_fault->bytes());
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        sync_setup(nullptr);
    }
}

void AllReduce2::Impl::bind(uint64_t timeout_ns) {
    const uint32_t slot_u4 = static_cast<uint32_t>(
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(hidden) * 2 / sizeof(uint4));
    for (int r = 0; r < 2; ++r) {
        std::byte* me = inbox_base(r);
        std::byte* peer = inbox_base(1 - r);
        view[r] = AllReduce2RankView{
            .flags_me = reinterpret_cast<uint64_t*>(me),
            .flags_peer = reinterpret_cast<uint64_t*>(peer),
            .data_me = me + k_allreduce_data_offset_bytes,
            .data_peer = peer + k_allreduce_data_offset_bytes,
            .abort_me = reinterpret_cast<uint32_t*>(me + k_allreduce_abort_offset_bytes),
            .abort_peer = reinterpret_cast<uint32_t*>(peer + k_allreduce_abort_offset_bytes),
            .small_flags_me =
                reinterpret_cast<uint64_t*>(me + k_allreduce_small_flags_offset_bytes),
            .small_flags_peer =
                reinterpret_cast<uint64_t*>(peer + k_allreduce_small_flags_offset_bytes),
            .small_data_me = me + k_allreduce_small_data_offset_bytes,
            .small_data_peer = peer + k_allreduce_small_data_offset_bytes,
            .small_ack_me = reinterpret_cast<uint32_t*>(me + k_allreduce_small_ack_offset_bytes),
            .small_ack_peer =
                reinterpret_cast<uint32_t*>(peer + k_allreduce_small_ack_offset_bytes),
            .local = local[r].data(),
            .host = host_fault->device_ptr(),
            .timeout_ns = timeout_ns,
            .slot_u4 = slot_u4,
            .rank = static_cast<uint32_t>(r),
        };
    }
}

AllReduce2::AllReduce2() noexcept = default;
AllReduce2::~AllReduce2() noexcept = default;
AllReduce2::AllReduce2(AllReduce2&&) noexcept = default;
AllReduce2& AllReduce2::operator=(AllReduce2&&) noexcept = default;

AllReduce2 AllReduce2::create(int dev_a, int dev_b, const AllReduceOptions& options) {
    if (dev_a == dev_b) throw std::invalid_argument("cuda::AllReduce2::create: devices must differ");
    require_device(dev_a, "dev_a");
    require_device(dev_b, "dev_b");
    if (options.max_rows <= 0) throw std::invalid_argument("cuda::AllReduce2::create: max_rows must be positive");
    if (options.hidden <= 0 || options.hidden % 8 != 0) {
        throw std::invalid_argument("cuda::AllReduce2::create: hidden must be a positive multiple of 8");
    }
    if (options.timeout_ns == 0) throw std::invalid_argument("cuda::AllReduce2::create: timeout_ns must be positive");
    const std::size_t slot_bytes =
        static_cast<std::size_t>(options.max_rows) * static_cast<std::size_t>(options.hidden) * 2;
    if (slot_bytes > k_max_slot_bytes) {
        throw std::invalid_argument("cuda::AllReduce2::create: max_rows * hidden exceeds 1 GiB slot");
    }

    AllReduceBackend backend = options.backend;
    if (backend == AllReduceBackend::direct_p2p && !peer_reachable(dev_a, dev_b)) {
        if (!options.allow_fallback) {
            throw std::runtime_error("cuda::AllReduce2::create: peer access unavailable between devices");
        }
        backend = AllReduceBackend::host_bounce;
        perf::state().note("allreduce_host_bounce", "peer access unavailable; all-reduce runs through pinned host memory");
    } else if (backend == AllReduceBackend::host_bounce) {
        perf::state().note("allreduce_host_bounce", "host-bounce backend requested; all-reduce runs through pinned host memory");
    }

    AllReduce2 out;
    out.impl_ = std::make_unique<Impl>();
    Impl& impl = *out.impl_;
    impl.backend = backend;
    impl.dev[0] = dev_a;
    impl.dev[1] = dev_b;
    impl.max_rows = options.max_rows;
    impl.hidden = options.hidden;
    impl.inbox_bytes = k_allreduce_data_offset_bytes + 2 * slot_bytes;
    impl.allocate();
    impl.bind(options.timeout_ns);
    return out;
}

void AllReduce2::enqueue(int rank, const uint16_t* in_bf16, uint16_t* out_bf16, int rows,
                         Stream stream) const {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce2::enqueue: empty instance");
    const Impl& impl = *impl_;
    if (rank < 0 || rank > 1) throw std::out_of_range("cuda::AllReduce2::enqueue: rank must be 0 or 1");
    if (rows < 1 || rows > impl.max_rows) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: rows outside 1..max_rows");
    }
    if (in_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: null buffer");
    }
    if ((reinterpret_cast<std::uintptr_t>(in_bf16) | reinterpret_cast<std::uintptr_t>(out_bf16)) & 15u) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: buffers must be 16-byte aligned");
    }
    const uint32_t n_u4 = static_cast<uint32_t>(
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(impl.hidden) * 2 / sizeof(uint4));
    const uint32_t blocks =
        std::min<uint32_t>(k_allreduce_max_blocks, (n_u4 + k_chunk_u4 - 1) / k_chunk_u4);
    DeviceGuard guard(impl.dev[rank]);
    const auto* in = reinterpret_cast<const uint4*>(in_bf16);
    auto* out = reinterpret_cast<uint4*>(out_bf16);
    if (impl.backend == AllReduceBackend::direct_p2p) {
        allreduce2_kernel<false><<<blocks, k_allreduce_threads, 0, stream>>>(
            impl.view[rank], in, out, n_u4, static_cast<uint32_t>(rows));
    } else {
        allreduce2_kernel<true><<<blocks, k_allreduce_threads, 0, stream>>>(
            impl.view[rank], in, out, n_u4, static_cast<uint32_t>(rows));
    }
    CUDA_CHECK(cudaGetLastError());
}

void AllReduce2::broadcast_from_rank0(int rank, const void* src_rank0, void* dst_rank1,
                                      std::size_t bytes, Stream stream) const {
    if (impl_ == nullptr) {
        throw std::logic_error("cuda::AllReduce2::broadcast_from_rank0: empty instance");
    }
    const Impl& impl = *impl_;
    if (rank < 0 || rank > 1) {
        throw std::out_of_range("cuda::AllReduce2::broadcast_from_rank0: rank must be 0 or 1");
    }
    if (bytes < 4 || bytes > k_allreduce_small_max_bytes || (bytes & 3u) != 0u) {
        throw std::invalid_argument(
            "cuda::AllReduce2::broadcast_from_rank0: bytes must be a 4-byte multiple in 4..65536");
    }
    DeviceGuard guard(impl.dev[rank]);
    const uint32_t bytes_u32 = static_cast<uint32_t>(bytes);
    if (rank == 0) {
        if (src_rank0 == nullptr || (reinterpret_cast<std::uintptr_t>(src_rank0) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce2::broadcast_from_rank0: null or unaligned src_rank0");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(src_rank0) | bytes) & 15u) == 0u;
        if (vec16) {
            allreduce2_small_send_kernel<true><<<1, k_allreduce_threads, 0, stream>>>(
                impl.view[0], src_rank0, bytes_u32);
        } else {
            allreduce2_small_send_kernel<false><<<1, k_allreduce_threads, 0, stream>>>(
                impl.view[0], src_rank0, bytes_u32);
        }
    } else {
        if (dst_rank1 == nullptr || (reinterpret_cast<std::uintptr_t>(dst_rank1) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce2::broadcast_from_rank0: null or unaligned dst_rank1");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(dst_rank1) | bytes) & 15u) == 0u;
        if (impl.backend == AllReduceBackend::direct_p2p) {
            if (vec16) {
                allreduce2_small_recv_kernel<false, true><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[1], dst_rank1, bytes_u32);
            } else {
                allreduce2_small_recv_kernel<false, false><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[1], dst_rank1, bytes_u32);
            }
        } else {
            if (vec16) {
                allreduce2_small_recv_kernel<true, true><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[1], dst_rank1, bytes_u32);
            } else {
                allreduce2_small_recv_kernel<true, false><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[1], dst_rank1, bytes_u32);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void AllReduce2::gather_to_rank0(int rank, const void* src_rank1, void* dst_rank0,
                                 std::size_t bytes, Stream stream) const {
    if (impl_ == nullptr) {
        throw std::logic_error("cuda::AllReduce2::gather_to_rank0: empty instance");
    }
    const Impl& impl = *impl_;
    if (rank < 0 || rank > 1) {
        throw std::out_of_range("cuda::AllReduce2::gather_to_rank0: rank must be 0 or 1");
    }
    if (bytes < 4 || bytes > k_allreduce_small_max_bytes || (bytes & 3u) != 0u) {
        throw std::invalid_argument(
            "cuda::AllReduce2::gather_to_rank0: bytes must be a 4-byte multiple in 4..65536");
    }
    DeviceGuard guard(impl.dev[rank]);
    const uint32_t bytes_u32 = static_cast<uint32_t>(bytes);
    if (rank == 1) {
        if (src_rank1 == nullptr || (reinterpret_cast<std::uintptr_t>(src_rank1) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce2::gather_to_rank0: null or unaligned src_rank1");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(src_rank1) | bytes) & 15u) == 0u;
        if (vec16) {
            allreduce2_small_send_kernel<true><<<1, k_allreduce_threads, 0, stream>>>(
                impl.view[1], src_rank1, bytes_u32);
        } else {
            allreduce2_small_send_kernel<false><<<1, k_allreduce_threads, 0, stream>>>(
                impl.view[1], src_rank1, bytes_u32);
        }
    } else {
        if (dst_rank0 == nullptr || (reinterpret_cast<std::uintptr_t>(dst_rank0) & 3u) != 0u) {
            throw std::invalid_argument(
                "cuda::AllReduce2::gather_to_rank0: null or unaligned dst_rank0");
        }
        const bool vec16 =
            ((reinterpret_cast<std::uintptr_t>(dst_rank0) | bytes) & 15u) == 0u;
        if (impl.backend == AllReduceBackend::direct_p2p) {
            if (vec16) {
                allreduce2_small_recv_kernel<false, true><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[0], dst_rank0, bytes_u32);
            } else {
                allreduce2_small_recv_kernel<false, false><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[0], dst_rank0, bytes_u32);
            }
        } else {
            if (vec16) {
                allreduce2_small_recv_kernel<true, true><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[0], dst_rank0, bytes_u32);
            } else {
                allreduce2_small_recv_kernel<true, false><<<1, k_allreduce_threads, 0, stream>>>(
                    impl.view[0], dst_rank0, bytes_u32);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

AllReduceReport AllReduce2::poll() const noexcept {
    AllReduceReport report;
    if (impl_ == nullptr) return report;
    const AllReduce2HostFault* faults = impl_->faults();
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < 2; ++r) {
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

void AllReduce2::check() const {
    const AllReduceReport r = poll();
    if (r.ok()) return;
    throw std::runtime_error(std::string("cuda::AllReduce2: ") + name(r.code) + " on rank " +
                             std::to_string(r.rank) + " block " + std::to_string(r.block) +
                             " want_seq " + std::to_string(r.want_seq) + " seen " +
                             std::to_string(r.seen_seq) + " rows " + std::to_string(r.rows));
}

void AllReduce2::recover() {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce2::recover: empty instance");
    impl_->zero();
}

AllReduce2RankView AllReduce2::rank_view(int rank) const {
    if (impl_ == nullptr || rank < 0 || rank > 1) {
        throw std::out_of_range("cuda::AllReduce2::rank_view");
    }
    return impl_->view[rank];
}

int AllReduce2::device(int rank) const {
    if (impl_ == nullptr || rank < 0 || rank > 1) throw std::out_of_range("cuda::AllReduce2::device");
    return impl_->dev[rank];
}

int AllReduce2::max_rows() const noexcept { return impl_ ? impl_->max_rows : 0; }
int AllReduce2::hidden() const noexcept { return impl_ ? impl_->hidden : 0; }
AllReduceBackend AllReduce2::backend() const noexcept {
    return impl_ ? impl_->backend : AllReduceBackend::direct_p2p;
}

}  // namespace seppia::cuda
