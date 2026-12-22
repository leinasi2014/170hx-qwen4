#include "seppia/gpu.h"

#include "core/cuda/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::gpu {

Facts read(int device_index) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::read: no CUDA devices available");
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument("gpu::read: device index " + std::to_string(device_index) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    CUDA_CHECK(cudaSetDevice(device_index));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));

    Facts f{};
    const std::size_t name_len = std::min(std::strlen(prop.name), f.name.size() - 1);
    std::memcpy(f.name.data(), prop.name, name_len);
    f.name[name_len] = '\0';
    f.cc_major = prop.major;
    f.cc_minor = prop.minor;
    f.sms = prop.multiProcessorCount;
    f.smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    f.smem_block_bytes = static_cast<int>(prop.sharedMemPerBlock);

    int optin_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                      device_index));
    f.smem_block_optin_bytes = optin_smem;

    int sm_clock_khz = 0;
    if (cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, device_index) == cudaSuccess) {
        f.sm_clock_khz = sm_clock_khz;
    }

    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_index) ==
            cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_index) ==
            cudaSuccess &&
        mem_clock_khz > 0 && bus_width_bits > 0) {
        f.mem_bw_gbps = (static_cast<std::size_t>(mem_clock_khz) * 2ULL *
                         static_cast<std::size_t>(bus_width_bits) / 8ULL) /
                        1000000ULL;
    }

    f.l2_bytes = prop.l2CacheSize > 0 ? static_cast<std::size_t>(prop.l2CacheSize) : 0;
    f.persisting_l2_max_bytes =
        prop.persistingL2CacheMaxSize > 0
            ? static_cast<std::size_t>(prop.persistingL2CacheMaxSize)
            : 0;
    f.access_policy_max_window_bytes =
        prop.accessPolicyMaxWindowSize > 0
            ? static_cast<std::size_t>(prop.accessPolicyMaxWindowSize)
            : 0;
    f.vram_bytes = prop.totalGlobalMem;

    CUDA_CHECK(cudaRuntimeGetVersion(&f.cuda_runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&f.cuda_driver_version));

    int coop = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device_index));

    int cluster_attr = 0;
#if CUDART_VERSION >= 11080
    if (cudaDeviceGetAttribute(&cluster_attr, cudaDevAttrClusterLaunch, device_index) !=
        cudaSuccess) {
        cluster_attr = 0;
    }
#endif

    compute_facts_flags(
        f, FactsFlagInput{
               .cc_major = f.cc_major,
               .cc_minor = f.cc_minor,
               .cuda_runtime_version = f.cuda_runtime_version,
               .cuda_driver_version = f.cuda_driver_version,
               .has_coop_launch = (coop != 0),
               .has_cluster_attr = (cluster_attr != 0),
               .has_graph_conditionals_compiled =
#if CUDART_VERSION >= 12080
                   true,
#else
                   false,
#endif
               .has_sm120a_image =
#ifdef SEPPIA_HAS_SM120A
                   (f.cc() == 120),
#else
                   false,
#endif
           });

    return f;
}

}  // namespace seppia::gpu
