#include "seppia/tier.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "tier/cuda/internal.h"
#include "tier/host/slab.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace seppia::tier {
namespace {

class HostRam final : public Store {
  public:
    HostRam(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier)
        : core_(budget_bytes, std::move(spill_tier)) {
        auto pinned = cuda::try_pin(budget_bytes);
        if (!pinned) {
            throw std::runtime_error("tier::HostRam: failed to allocate " +
                                     std::to_string(budget_bytes) + " bytes within RAM budget");
        }
        pinned_ = std::move(*pinned);
    }

    ~HostRam() noexcept override {
        std::lock_guard lock(mu_);
        for (auto& [id, ev] : events_) ev.sync_noexcept();
        events_.clear();
    }

    Kind kind() const noexcept override { return core_.kind(); }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens) const override {
        std::lock_guard lock(mu_);
        return core_.find_prefix(prompt, min_tokens);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        return core_.meta(id);
    }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream) override {
        return park_protected(std::move(entry), src, stream, 0);
    }

    std::optional<uint64_t> park_protected(Entry entry, std::span<const ConstDeviceSpan> src,
                                           Stream stream, uint64_t protected_id) override {
        const std::size_t total_bytes = validate_spans(src, "HostRam", "park");
        std::lock_guard lock(mu_);

        const uint64_t disk_protected =
            is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
        auto alloc = core_.reserve_for_park(entry, total_bytes, pinned_.data(), protected_id,
                                            [this](uint64_t ev_id) { drain_event_locked(ev_id); });
        if (!alloc) {
            if (Store* spill = core_.spill_tier()) {
                if (auto disk_id = spill->park_protected(std::move(entry), src, stream,
                                                         disk_protected)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }

        copy_spans_d2h(pinned_.data() + alloc->offset_bytes, src, stream);

        cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream);
        events_[alloc->id] = std::move(ev);
        return alloc->id;
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "HostRam", "restore");
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            Store* spill = core_.spill_tier();
            if (!spill) return false;
            const uint64_t disk_id = unwrap_spill_id(id);
            const auto res = core_.promote_disk_entry(
                disk_id, dst_bytes, pinned_.data(),
                "tier::HostRam::restore: dst bytes mismatch payload_bytes",
                [this](uint64_t ev_id) { drain_event_locked(ev_id); });
            if (res.status == PromoteStatus::promoted) {
                copy_spans_h2d(pinned_.data() + res.alloc->offset_bytes, dst, stream);
                cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
                ev.record(stream);
                events_[res.alloc->id] = std::move(ev);
                return true;
            }
            if (res.status == PromoteStatus::too_large) {
                return spill->restore(disk_id, dst, stream);
            }
            return false;
        }

        const auto alloc = core_.slab().lookup(id);
        if (!alloc) return false;
        if (dst_bytes != alloc->payload_bytes) {
            throw std::invalid_argument("tier::HostRam::restore: dst bytes mismatch payload_bytes");
        }

        auto ev_it = events_.find(id);
        if (ev_it != events_.end()) {
            ev_it->second.wait(stream);
        }

        copy_spans_h2d(pinned_.data() + alloc->offset_bytes, dst, stream);

        if (ev_it == events_.end()) {
            cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
            ev.record(stream);
            events_[id] = std::move(ev);
        } else {
            ev_it->second.record(stream);
        }
        core_.slab().touch(id);
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        return park_bytes_protected(std::move(entry), blob, 0);
    }

    std::optional<uint64_t> park_bytes_protected(Entry entry, std::span<const std::byte> blob,
                                                 uint64_t protected_id) override {
        std::lock_guard lock(mu_);
        return core_.park_bytes(std::move(entry), blob, pinned_.data(), protected_id,
                                [this](uint64_t ev_id) { drain_event_locked(ev_id); });
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        return core_.restore_bytes(id, out_blob, pinned_.data(),
                                   [this](uint64_t ev_id) { drain_event_locked(ev_id); });
    }

    void note_skipped_park() noexcept override {
        std::lock_guard lock(mu_);
        core_.note_skipped_park();
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        core_.remove(id, [this](uint64_t ev_id) { drain_event_locked(ev_id); });
    }

    void clear() override {
        std::lock_guard lock(mu_);
        for (auto& [id, ev] : events_) ev.sync();
        events_.clear();
        core_.clear();
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        return core_.stats();
    }

  private:
    void drain_event_locked(uint64_t id) {
        if (auto it = events_.find(id); it != events_.end()) {
            it->second.sync();
            events_.erase(it);
        }
    }

    mutable std::mutex mu_;
    cuda::PinnedHost pinned_;
    TieredSlab core_;
    std::unordered_map<uint64_t, cuda::Event> events_;
};

}

std::unique_ptr<Store> make_host_ram(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier) {
    return std::make_unique<HostRam>(budget_bytes, std::move(spill_tier));
}

}
