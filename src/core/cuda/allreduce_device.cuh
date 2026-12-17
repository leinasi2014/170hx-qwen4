#pragma once

#include "core/cuda/allreduce.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::cuda {

inline constexpr int k_allreduce_threads = 256;
inline constexpr int k_allreduce_max_blocks = 32;
inline constexpr uint32_t k_allreduce_flag_stride_u64 = 16;
inline constexpr std::size_t k_allreduce_flags_bytes =
    std::size_t{2} * k_allreduce_max_blocks * k_allreduce_flag_stride_u64 * sizeof(uint64_t);
inline constexpr std::size_t k_allreduce_abort_offset_bytes = k_allreduce_flags_bytes;
inline constexpr std::size_t k_allreduce_small_flags_offset_bytes =
    k_allreduce_abort_offset_bytes + 128;
inline constexpr std::size_t k_allreduce_small_ack_offset_bytes =
    k_allreduce_small_flags_offset_bytes + 2 * k_allreduce_flag_stride_u64 * sizeof(uint64_t);
inline constexpr std::size_t k_allreduce_small_data_offset_bytes = 16384;
inline constexpr std::size_t k_allreduce_data_offset_bytes =
    k_allreduce_small_data_offset_bytes + 2 * k_allreduce_small_max_bytes;

struct alignas(128) AllReduce2Local {
    uint32_t ctr[k_allreduce_max_blocks][32];
    uint32_t small_send_ctr[32];
    uint32_t small_recv_ctr[32];
    uint32_t status;
    uint32_t pad[31];
};

struct alignas(128) AllReduce2HostFault {
    uint32_t code;
    uint32_t block;
    uint32_t want;
    uint32_t seen;
    uint32_t rows;
    uint32_t pad[27];
};

static_assert(sizeof(AllReduce2HostFault) == 128);
static_assert(sizeof(AllReduce2Local) ==
              sizeof(uint32_t) * (k_allreduce_max_blocks + 2) * 32 + 128);
static_assert(k_allreduce_small_data_offset_bytes > k_allreduce_small_ack_offset_bytes + 128);

__host__ __device__ constexpr uint32_t allreduce_code_of(AllReduceFault f) noexcept {
    return static_cast<uint32_t>(f);
}

__device__ __forceinline__ AllReduce2Local* allreduce2_local(const AllReduce2RankView& v) {
    return static_cast<AllReduce2Local*>(v.local);
}

__device__ __forceinline__ uint64_t ar_gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t ar_ld_acquire_u64(const uint64_t* p) {
    uint64_t v;
    // System-scope acquire orders peer P2P payload reads after observing peer's ready flag.
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ar_ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    // System-scope acquire orders credit consumption after receiver finishes reading slot.
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void ar_st_release_u64(uint64_t* p, uint64_t v) {
    // System-scope release flushes prior P2P inbox writes before signaling remote peer.
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void ar_st_release_u32(uint32_t* p, uint32_t v) {
    // System-scope release makes fault/abort words visible to host and peer GPU immediately.
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ar_ld_volatile_u32(const uint32_t* p) {
    return *static_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint4 ar_ld_volatile_u4(const uint4* p) {
    uint4 v;
    // Volatile bypasses L1/L2 cache for host-bounce mapped inbox reads.
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ar_add_bf16x2(uint32_t x, uint32_t y) {
    const float lo = __uint_as_float(x << 16) + __uint_as_float(y << 16);
    const float hi = __uint_as_float(x & 0xFFFF0000u) + __uint_as_float(y & 0xFFFF0000u);
    const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 ar_add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(ar_add_bf16x2(a.x, b.x), ar_add_bf16x2(a.y, b.y), ar_add_bf16x2(a.z, b.z),
                      ar_add_bf16x2(a.w, b.w));
}

__device__ __forceinline__ void allreduce2_raise_fault(const AllReduce2RankView& v, uint32_t block,
                                                       uint32_t code, uint32_t want, uint32_t seen,
                                                       uint32_t rows) {
    auto* local = allreduce2_local(v);
    if (atomicCAS(&local->status, 0u, code) != 0u) return;
    auto* h = static_cast<AllReduce2HostFault*>(v.host) + v.rank;
    h->block = block;
    h->want = want;
    h->seen = seen;
    h->rows = rows;
    __threadfence_system();
    ar_st_release_u32(&h->code, code);
    if (code != allreduce_code_of(AllReduceFault::peer_abort)) ar_st_release_u32(v.abort_peer, code);
}

__device__ __forceinline__ uint32_t allreduce2_wait_peer(const AllReduce2RankView& v,
                                                         uint32_t block, uint32_t slot,
                                                         uint32_t seq, uint32_t rows,
                                                         uint32_t& seen) {
    const uint64_t* flag = v.flags_me +
                           (static_cast<std::size_t>(slot) * k_allreduce_max_blocks + block) *
                               k_allreduce_flag_stride_u64;
    const auto* local = allreduce2_local(v);
    uint64_t t0 = 0;
    uint32_t spins = 0;
    for (;;) {
        const uint64_t word = ar_ld_acquire_u64(flag);
        const uint32_t lo = static_cast<uint32_t>(word);
        seen = lo;
        if (static_cast<int32_t>(lo - seq) >= 0) {
            if (lo != seq) return allreduce_code_of(AllReduceFault::desync);
            const uint32_t peer_rows = static_cast<uint32_t>(word >> 32);
            if (peer_rows == rows) return 0u;
            seen = peer_rows;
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

__device__ __forceinline__ void allreduce2_push_u4(const AllReduce2RankView& v, uint32_t slot,
                                                   std::size_t idx, uint4 val) {
    auto* dst = static_cast<uint4*>(v.data_peer) + static_cast<std::size_t>(slot) * v.slot_u4;
    dst[idx] = val;
}

__device__ __forceinline__ uint32_t allreduce2_signal_and_wait(const AllReduce2RankView& v,
                                                               uint32_t block, uint32_t slot,
                                                               uint32_t seq, uint32_t rows) {
    uint64_t* flag = v.flags_peer +
                     (static_cast<std::size_t>(slot) * k_allreduce_max_blocks + block) *
                         k_allreduce_flag_stride_u64;
    ar_st_release_u64(flag, (static_cast<uint64_t>(rows) << 32) | seq);
    uint32_t seen = 0;
    const uint32_t code = allreduce2_wait_peer(v, block, slot, seq, rows, seen);
    if (code != 0u) allreduce2_raise_fault(v, block, code, seq, seen, rows);
    return code;
}

template <bool k_volatile_recv>
__device__ __forceinline__ uint4 allreduce2_pull_u4(const AllReduce2RankView& v, uint32_t slot,
                                                    std::size_t idx) {
    const auto* src =
        static_cast<const uint4*>(v.data_me) + static_cast<std::size_t>(slot) * v.slot_u4;
    return k_volatile_recv ? ar_ld_volatile_u4(src + idx) : __ldcg(src + idx);
}

}  // namespace seppia::cuda
