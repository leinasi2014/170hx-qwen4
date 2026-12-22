#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// Verified clean on CUDA 12.4 and 13.4+ ptxas (13.0-13.3 left cache_hint operands uninitialized).
#ifndef SEPPIA_L2_HINTS
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ == 4) || \
     __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SEPPIA_L2_HINTS 1
#else
#define SEPPIA_L2_HINTS 0
#endif
#endif

namespace seppia::kernels::l2 {

enum class Evict : uint8_t {
    none,
    first,
    normal,
    last,
};

template <Evict E>
inline constexpr bool k_hinted = (SEPPIA_L2_HINTS != 0) && (E != Evict::none);

template <Evict E>
inline constexpr bool k_cs_fallback = (SEPPIA_L2_HINTS == 0) && (E == Evict::first);

template <class Fn>
inline void dispatch_evict(bool evict_first, Fn&& fn) {
    if (evict_first) {
        fn(std::integral_constant<Evict, Evict::first>{});
        return;
    }
    fn(std::integral_constant<Evict, Evict::none>{});
}

template <Evict E>
__device__ __forceinline__ uint64_t policy() {
    unsigned long long pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        if constexpr (E == Evict::first) {
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        } else if constexpr (E == Evict::last) {
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
        } else {
            asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
        }
    }
#endif
    return static_cast<uint64_t>(pol);
}

// Volatile asm keeps streaming weight loads ahead of pdl_wait_fenced.
template <Evict E>
__device__ __forceinline__ uint4 ld_stream(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol));
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_stream_256b(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol));
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint16_t ld_u16_hinted(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short v;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    }
    return static_cast<uint16_t>(v);
#else
    (void)pol;
    return __ldg(static_cast<const uint16_t*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint8_t ld_u8_hinted(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short v;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    } else {
        (void)pol;
        asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    }
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(static_cast<const uint8_t*>(ptr));
#endif
}

// Memory clobber preserves ordering after pdl_wait for KV lines written earlier in the step.
template <Evict E>
__device__ __forceinline__ uint4 ld_kv(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    } else {
        (void)pol;
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
#else
    (void)pol;
    return *static_cast<const uint4*>(ptr);
#endif
}

template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, uint64_t pol) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(gmem), "l"(pol)
                     : "memory");
    } else {
        (void)pol;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem) : "memory");
    }
#else
    (void)pol;
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}

template <Evict E>
__device__ __forceinline__ void st16(void* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
                     : "memory");
    } else if constexpr (k_cs_fallback<E>) {
        (void)pol;
        asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    } else {
        (void)pol;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
#else
    (void)pol;
    *static_cast<uint4*>(ptr) = v;
#endif
}

}  // namespace seppia::kernels::l2
