#pragma once

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <mutex>
#include <utility>

namespace seppia::cuda {

namespace detail {

class NothrowDeviceGuard {
  public:
    explicit NothrowDeviceGuard(int device) noexcept {
        if (cudaGetDevice(&prev_) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (prev_ != device) {
            if (cudaSetDevice(device) == cudaSuccess) {
                switched_ = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    ~NothrowDeviceGuard() noexcept {
        if (switched_) {
            if (cudaSetDevice(prev_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
    NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

  private:
    int prev_ = -1;
    bool switched_ = false;
};

struct L2PersistDeviceState {
    int refcount = 0;
    std::size_t active_bytes = 0;
};

struct L2PersistRegistry {
    static constexpr int k_max_devices = 32;
    std::mutex mu;
    std::array<L2PersistDeviceState, k_max_devices> devs{};
};

inline L2PersistRegistry& l2_persist_registry() noexcept {
    static L2PersistRegistry reg{};
    return reg;
}

inline bool is_stream_capturing(Stream stream) noexcept {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return status != cudaStreamCaptureStatusNone;
}

}  // namespace detail

struct L2WindowSpec {
    void* base_ptr = nullptr;
    std::size_t num_bytes = 0;
    float hit_ratio = 0.0f;
    cudaAccessProperty hit_prop = cudaAccessPropertyPersisting;
    cudaAccessProperty miss_prop = cudaAccessPropertyNormal;
};

inline bool apply_l2_access_window(Stream stream, const L2WindowSpec& spec) noexcept {
    if (stream == nullptr || detail::is_stream_capturing(stream)) return false;
    std::size_t num_bytes = (spec.base_ptr != nullptr) ? spec.num_bytes : 0;
    if (num_bytes > 0) {
        int dev = -1;
        int max_win = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) ==
                cudaSuccess) {
            if (max_win <= 0) return false;
            num_bytes = std::min(num_bytes, static_cast<std::size_t>(max_win));
        } else {
            (void)cudaGetLastError();
        }
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = (num_bytes > 0) ? spec.base_ptr : nullptr;
    attr.accessPolicyWindow.num_bytes = num_bytes;
    attr.accessPolicyWindow.hitRatio =
        (num_bytes > 0) ? std::clamp(spec.hit_ratio, 0.0f, 1.0f) : 0.0f;
    attr.accessPolicyWindow.hitProp = spec.hit_prop;
    attr.accessPolicyWindow.missProp = spec.miss_prop;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline bool clear_l2_access_window(Stream stream) noexcept {
    return apply_l2_access_window(stream, L2WindowSpec{});
}

class L2PersistPartition {
  public:
    L2PersistPartition() noexcept = default;

    explicit L2PersistPartition(std::size_t bytes, int device = -1) {
        if (bytes == 0) return;
        int target_dev = device;
        if (target_dev < 0) {
            CUDA_CHECK(cudaGetDevice(&target_dev));
        }
        SEPPIA_CHECK(target_dev >= 0 && target_dev < detail::L2PersistRegistry::k_max_devices,
                     "cuda::L2PersistPartition: device index out of range");

        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto& st = reg.devs[static_cast<std::size_t>(target_dev)];
        if (st.refcount == 0) {
            int max_persist = 0;
            if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize,
                                       target_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            if (max_persist <= 0) return;
            const std::size_t clamped = std::min(bytes, static_cast<std::size_t>(max_persist));
            if (clamped == 0) return;
            const ScopedDevice guard(target_dev);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            st.active_bytes = clamped;
        }
        ++st.refcount;
        device_ = target_dev;
        bytes_ = st.active_bytes;
        active_ = true;
    }

    ~L2PersistPartition() noexcept { reset(); }

    L2PersistPartition(const L2PersistPartition&) = delete;
    L2PersistPartition& operator=(const L2PersistPartition&) = delete;

    L2PersistPartition(L2PersistPartition&& other) noexcept
        : device_(std::exchange(other.device_, -1)),
          bytes_(std::exchange(other.bytes_, 0)),
          active_(std::exchange(other.active_, false)) {}

    L2PersistPartition& operator=(L2PersistPartition&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = std::exchange(other.device_, -1);
            bytes_ = std::exchange(other.bytes_, 0);
            active_ = std::exchange(other.active_, false);
        }
        return *this;
    }

    void reset() noexcept {
        if (!active_) return;
        const int target_dev = device_;
        device_ = -1;
        bytes_ = 0;
        active_ = false;
        if (target_dev < 0 || target_dev >= detail::L2PersistRegistry::k_max_devices) return;
        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto& st = reg.devs[static_cast<std::size_t>(target_dev)];
        if (st.refcount <= 0) return;
        --st.refcount;
        if (st.refcount == 0) {
            detail::NothrowDeviceGuard guard(target_dev);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            st.active_bytes = 0;
        }
    }

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] int device() const noexcept { return device_; }

    [[nodiscard]] static int refcount(int device) noexcept {
        if (device < 0 || device >= detail::L2PersistRegistry::k_max_devices) return 0;
        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        return reg.devs[static_cast<std::size_t>(device)].refcount;
    }

  private:
    int device_ = -1;
    std::size_t bytes_ = 0;
    bool active_ = false;
};

}  // namespace seppia::cuda
