#include "seppia/tier.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "tier/cuda/internal.h"
#include "tier/host/disk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace seppia::tier {
namespace {

template <class SpanT>
class SpanCursor {
  public:
    explicit SpanCursor(std::span<const SpanT> spans) noexcept : spans_(spans) {}

    void copy_d2h(std::byte* host_dst, std::size_t want_bytes, Stream stream)
        requires std::is_same_v<SpanT, ConstDeviceSpan>
    {
        transfer<true>(host_dst, want_bytes, stream,
                       "tier::CudaDisk::park: device span cursor underrun");
    }

    void copy_h2d(const std::byte* host_src, std::size_t want_bytes, Stream stream)
        requires std::is_same_v<SpanT, DeviceSpan>
    {
        transfer<false>(host_src, want_bytes, stream,
                        "tier::CudaDisk::restore: device span cursor underrun");
    }

  private:
    template <bool D2H, class HostBytePtr>
    static void copy_1d(HostBytePtr host_ptr, const SpanT& s, std::size_t dev_off,
                        std::size_t bytes, Stream stream) {
        if constexpr (D2H) {
            const auto* dev = static_cast<const std::byte*>(s.ptr) + dev_off;
            CUDA_CHECK(cudaMemcpyAsync(host_ptr, dev, bytes, cudaMemcpyDefault, stream));
        } else {
            auto* dev = static_cast<std::byte*>(s.ptr) + dev_off;
            CUDA_CHECK(cudaMemcpyAsync(dev, host_ptr, bytes, cudaMemcpyDefault, stream));
        }
    }

    template <bool D2H, class HostBytePtr>
    void transfer(HostBytePtr host_ptr, std::size_t want_bytes, Stream stream,
                  const char* err_msg) {
        while (want_bytes > 0) {
            if (!advance_to_nonempty()) throw std::logic_error(err_msg);
            const SpanT& s = spans_[span_idx_];
            const std::size_t stride = s.effective_stride_bytes();

            if (s.rows == 1 || stride == s.row_bytes) {
                const std::size_t packed = s.packed_bytes();
                const std::size_t flat_off = row_idx_ * s.row_bytes + col_off_;
                const std::size_t take = std::min(want_bytes, packed - flat_off);
                copy_1d<D2H>(host_ptr, s, flat_off, take, stream);
                host_ptr += take;
                want_bytes -= take;
                advance_flat(s, flat_off + take);
                continue;
            }

            if (col_off_ > 0 || want_bytes < s.row_bytes) {
                const std::size_t take = std::min(want_bytes, s.row_bytes - col_off_);
                copy_1d<D2H>(host_ptr, s, row_idx_ * stride + col_off_, take, stream);
                host_ptr += take;
                want_bytes -= take;
                col_off_ += take;
                if (col_off_ == s.row_bytes) {
                    col_off_ = 0;
                    if (++row_idx_ == s.rows) {
                        ++span_idx_;
                        row_idx_ = 0;
                    }
                }
                continue;
            }

            const std::size_t n_rows = std::min(want_bytes / s.row_bytes, s.rows - row_idx_);
            const std::size_t dev_off = row_idx_ * stride;
            if constexpr (D2H) {
                const auto* dev = static_cast<const std::byte*>(s.ptr) + dev_off;
                CUDA_CHECK(cudaMemcpy2DAsync(host_ptr, s.row_bytes, dev, stride, s.row_bytes,
                                             n_rows, cudaMemcpyDefault, stream));
            } else {
                auto* dev = static_cast<std::byte*>(s.ptr) + dev_off;
                CUDA_CHECK(cudaMemcpy2DAsync(dev, stride, host_ptr, s.row_bytes, s.row_bytes,
                                             n_rows, cudaMemcpyDefault, stream));
            }
            const std::size_t take = n_rows * s.row_bytes;
            host_ptr += take;
            want_bytes -= take;
            row_idx_ += n_rows;
            if (row_idx_ == s.rows) {
                ++span_idx_;
                row_idx_ = 0;
            }
        }
    }

    bool advance_to_nonempty() noexcept {
        while (span_idx_ < spans_.size()) {
            const SpanT& s = spans_[span_idx_];
            if (s.rows > 0 && s.row_bytes > 0 && row_idx_ < s.rows) return true;
            ++span_idx_;
            row_idx_ = 0;
            col_off_ = 0;
        }
        return false;
    }

    void advance_flat(const SpanT& s, std::size_t next_flat) noexcept {
        if (next_flat >= s.packed_bytes()) {
            ++span_idx_;
            row_idx_ = 0;
            col_off_ = 0;
        } else {
            row_idx_ = next_flat / s.row_bytes;
            col_off_ = next_flat % s.row_bytes;
        }
    }

    std::span<const SpanT> spans_;
    std::size_t span_idx_ = 0;
    std::size_t row_idx_ = 0;
    std::size_t col_off_ = 0;
};

class CudaDisk final : public Store {
  public:
    explicit CudaDisk(std::unique_ptr<Store> inner) : inner_(std::move(inner)) {}

    ~CudaDisk() noexcept override {
        std::lock_guard lock(mu_);
        for (StageSlot& slot : slots_) {
            if (slot.in_flight && slot.done) {
                slot.done.sync_noexcept();
                slot.in_flight = false;
            }
        }
    }

    Kind kind() const noexcept override { return inner_->kind(); }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens) const override {
        return inner_->find_prefix(prompt, min_tokens);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override { return inner_->meta(id); }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream) override {
        return park_protected(std::move(entry), src, stream, 0);
    }

    std::optional<uint64_t> park_protected(Entry entry, std::span<const ConstDeviceSpan> src,
                                           Stream stream, uint64_t protected_id) override {
        const std::size_t total_bytes = validate_spans(src, "CudaDisk", "park");
        std::lock_guard lock(mu_);
        if (total_bytes == 0) {
            return inner_->park_bytes_protected(std::move(entry), {}, protected_id);
        }
        ensure_staging_locked();

        SpanCursor<ConstDeviceSpan> cursor(src);
        const bool async_double_buf = slots_[0].is_pinned() && slots_[1].is_pinned();
        std::size_t queued_bytes = 0;
        std::array<std::size_t, k_stage_slots> slot_len{};
        int active_slot = 0;
        bool started = false;

        auto enqueue_slot = [&](int s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t chunk = std::min(k_chunk_bytes, total_bytes - queued_bytes);
            cursor.copy_d2h(slots_[su].data(), chunk, stream);
            slot_len[su] = chunk;
            queued_bytes += chunk;
            if (async_double_buf) {
                slots_[su].done.record(stream);
                slots_[su].in_flight = true;
            } else {
                cuda::sync_download(stream);
            }
        };

        try {
            const auto id = disk::put_stream(
                *inner_, std::move(entry), total_bytes, [&]() -> std::span<const std::byte> {
                    if (!async_double_buf) {
                        enqueue_slot(0);
                        return {slots_[0].data(), slot_len[0]};
                    }
                    if (!started) {
                        started = true;
                        enqueue_slot(0);
                        active_slot = 0;
                    }
                    const int cur = active_slot;
                    const auto cu = static_cast<std::size_t>(cur);
                    if (queued_bytes < total_bytes) {
                        const int next = cur ^ 1;
                        enqueue_slot(next);
                        active_slot = next;
                    }
                    if (slots_[cu].in_flight) {
                        slots_[cu].done.sync();
                        slots_[cu].in_flight = false;
                    }
                    return {slots_[cu].data(), slot_len[cu]};
                },
                protected_id);
            drain_inflight_locked(stream);
            return id;
        } catch (...) {
            drain_inflight_locked(stream);
            throw;
        }
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "CudaDisk", "restore");
        std::lock_guard lock(mu_);
        const auto m = inner_->meta(id);
        if (!m) return false;
        if (dst_bytes != m->payload_bytes) {
            throw std::invalid_argument("tier::CudaDisk::restore: dst bytes mismatch payload_bytes");
        }
        if (dst_bytes == 0) {
            return inner_->restore_bytes(id, {});
        }
        ensure_staging_locked();

        SpanCursor<DeviceSpan> cursor(dst);
        const bool async_double_buf = slots_[0].is_pinned() && slots_[1].is_pinned();
        int cur_slot = 0;
        bool any_queued = false;

        try {
            const bool ok = disk::get_stream(
                *inner_, id, dst_bytes, [&](std::span<const std::byte> chunk) {
                    for (std::size_t off = 0; off < chunk.size();) {
                        const std::size_t take = std::min(k_chunk_bytes, chunk.size() - off);
                        StageSlot& slot = slots_[static_cast<std::size_t>(cur_slot)];
                        if (slot.in_flight) {
                            slot.done.sync();
                            slot.in_flight = false;
                        }
                        os::copy_stream(slot.data(), chunk.data() + off, take);
                        cursor.copy_h2d(slot.data(), take, stream);
                        any_queued = true;
                        if (async_double_buf) {
                            slot.done.record(stream);
                            slot.in_flight = true;
                            cur_slot ^= 1;
                        } else {
                            cuda::sync_setup(stream);
                        }
                        off += take;
                    }
                });
            if (!ok) {
                drain_inflight_locked(stream);
                return false;
            }
            if (any_queued) cuda::sync_setup(stream);
            for (StageSlot& slot : slots_) slot.in_flight = false;
            return true;
        } catch (...) {
            drain_inflight_locked(stream);
            throw;
        }
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        return park_bytes_protected(std::move(entry), blob, 0);
    }

    std::optional<uint64_t> park_bytes_protected(Entry entry, std::span<const std::byte> blob,
                                                 uint64_t protected_id) override {
        return inner_->park_bytes_protected(std::move(entry), blob, protected_id);
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        return inner_->restore_bytes(id, out_blob);
    }

    void note_skipped_park() noexcept override { inner_->note_skipped_park(); }
    void remove(uint64_t id) override { inner_->remove(id); }
    void clear() override { inner_->clear(); }
    Stats stats() const override { return inner_->stats(); }

  private:
    static constexpr std::size_t k_stage_slots = 2;
    static constexpr std::size_t k_chunk_bytes = std::size_t{8} << 20;
    static constexpr std::size_t k_direct_align_bytes = 4096;
    static constexpr std::size_t k_pin_headroom_bytes = std::size_t{256} << 20;

    struct StageSlot {
        std::optional<cuda::PinnedHost> pinned;
        os::AlignedBuffer fallback;
        cuda::Event done;
        bool in_flight = false;

        std::byte* data() noexcept { return pinned ? pinned->data() : fallback.data(); }
        bool is_pinned() const noexcept { return pinned.has_value() && pinned->is_pinned(); }
    };

    void ensure_staging_locked() {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if (!staging_allocated_) {
            const std::size_t avail = os::ram_available_bytes();
            const bool has_budget =
                (avail == 0) || (avail > k_stage_slots * k_chunk_bytes + k_pin_headroom_bytes);
            bool any_unpinned = false;
            for (StageSlot& slot : slots_) {
                if (has_budget) {
                    slot.pinned = cuda::try_pin(k_chunk_bytes, k_pin_headroom_bytes);
                }
                if (!slot.is_pinned()) {
                    slot.pinned.reset();
                    slot.fallback = os::AlignedBuffer(k_chunk_bytes, k_direct_align_bytes);
                    any_unpinned = true;
                }
            }
            if (any_unpinned) {
                perf::state().note("tier_disk_unpinned",
                                   "disk KV streaming using pageable aligned bounce buffer");
            }
            staging_allocated_ = true;
        }
        if (event_device_ != dev) {
            for (StageSlot& slot : slots_) {
                if (slot.in_flight && slot.done) {
                    slot.done.sync();
                    slot.in_flight = false;
                }
                slot.done.reset();
            }
            for (StageSlot& slot : slots_) {
                if (slot.is_pinned()) {
                    slot.done = cuda::Event::create(cudaEventDisableTiming);
                }
            }
            event_device_ = dev;
        }
    }

    void drain_inflight_locked(Stream stream) noexcept {
        bool any = false;
        for (StageSlot& slot : slots_) {
            if (slot.in_flight) {
                if (slot.done) slot.done.sync_noexcept();
                slot.in_flight = false;
                any = true;
            }
        }
        if (any) cuda::drain_teardown(stream);
    }

    mutable std::mutex mu_;
    std::unique_ptr<Store> inner_;
    std::array<StageSlot, k_stage_slots> slots_;
    bool staging_allocated_ = false;
    int event_device_ = -1;
};

}  // namespace

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes) {
    const bool has_disk = settings.disk_dir.has_value() && !settings.disk_dir->empty() &&
                          settings.disk_budget_bytes.has_value() && *settings.disk_budget_bytes > 0;
    if (settings.host_mode == HostMode::disabled && !has_disk) return nullptr;

    auto make_disk_tier = [&]() -> std::unique_ptr<Store> {
        if (!has_disk) return nullptr;
        const std::size_t min_park_tokens =
            settings.min_park_tokens > 0 ? static_cast<std::size_t>(settings.min_park_tokens) : 0;
        return std::make_unique<CudaDisk>(disk::open(*settings.disk_dir, *settings.disk_budget_bytes,
                                                     fingerprint, settings.min_park_delta_tokens,
                                                     min_park_tokens));
    };

    std::size_t host_budget_bytes = 0;
    if (settings.host_mode == HostMode::fixed_bytes) {
        host_budget_bytes = settings.host_budget_bytes;
    } else if (settings.host_mode == HostMode::auto_size) {
        constexpr std::size_t k_fallback_ram_bytes = std::size_t{16} << 30;
        constexpr std::size_t k_32_gib = std::size_t{32} << 30;
        constexpr std::size_t k_auto_ram_headroom_bytes = std::size_t{2} << 30;
        const std::size_t ram =
            os::ram_total_bytes() > 0 ? os::ram_total_bytes() : k_fallback_ram_bytes;
        const std::size_t half_ram = ram / 2;
        const std::size_t quarter_cap = std::min(ram / 4, k_32_gib);
        const std::size_t two_full =
            full_snapshot_bytes > std::numeric_limits<std::size_t>::max() / 2
                ? half_ram
                : 2 * full_snapshot_bytes;
        host_budget_bytes = std::min(std::max(two_full, quarter_cap), half_ram);
        const std::size_t avail = os::ram_available_bytes();
        if (avail > 0) {
            const std::size_t avail_cap = avail > k_auto_ram_headroom_bytes
                                              ? avail - k_auto_ram_headroom_bytes
                                              : avail / 2;
            host_budget_bytes = std::min(host_budget_bytes, avail_cap);
        }
    }

    if (host_budget_bytes == 0) return make_disk_tier();

    try {
        return make_host_ram(host_budget_bytes, make_disk_tier());
    } catch (const std::exception&) {
        if (settings.host_mode == HostMode::fixed_bytes) throw;
        perf::state().note("tier_host_disabled",
                           "auto host KV parking disabled (unable to allocate RAM)");
        return make_disk_tier();
    }
}

}  // namespace seppia::tier
