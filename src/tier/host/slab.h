#pragma once

#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

inline constexpr uint64_t k_spill_id_bit = uint64_t{1} << 63;

constexpr bool is_spill_id(uint64_t id) noexcept { return (id & k_spill_id_bit) != 0; }
constexpr uint64_t wrap_spill_id(uint64_t id) noexcept { return id | k_spill_id_bit; }
constexpr uint64_t unwrap_spill_id(uint64_t id) noexcept { return id & ~k_spill_id_bit; }

struct SlabAllocation {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
};

struct SlabEvicted {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
    bool superseded = false;
};

class Slab {
  public:
    explicit Slab(std::size_t budget_bytes, std::size_t align_bytes = 256);

    std::optional<SlabAllocation> alloc(Entry& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0);
    std::optional<SlabAllocation> alloc(Entry&& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0) {
        return alloc(entry, payload_bytes, evicted_out, protected_id);
    }
    std::optional<SlabEvicted> free(uint64_t id);
    std::optional<SlabEvicted> evict_lru(uint64_t protected_id = 0);
    std::vector<SlabEvicted> clear();

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens) const;
    std::optional<SlabAllocation> lookup(uint64_t id) const;
    std::shared_ptr<const Meta> meta(uint64_t id) const;
    void touch(uint64_t id);
    void note_skipped_park() noexcept { ++skipped_parks_; }

    Usage usage() const noexcept;
    std::size_t budget_bytes() const noexcept { return budget_bytes_; }
    std::size_t align_bytes() const noexcept { return align_bytes_; }

  private:
    struct Slot {
        uint64_t id = 0;
        std::size_t offset_bytes = 0;
        std::size_t aligned_bytes = 0;
        uint64_t last_used_tick = 0;
        std::shared_ptr<const Meta> meta;
    };

    std::size_t align_size(std::size_t bytes) const noexcept;
    std::optional<std::size_t> find_gap(std::size_t need_bytes) const;
    SlabEvicted erase_at(std::size_t index, bool superseded);

    std::size_t budget_bytes_ = 0;
    std::size_t align_bytes_ = 256;
    std::size_t used_bytes_ = 0;
    uint64_t bytes_written_ = 0;
    uint64_t bytes_read_ = 0;
    uint64_t park_ops_ = 0;
    uint64_t restore_ops_ = 0;
    uint64_t skipped_parks_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
};

enum class PromoteStatus : uint8_t {
    promoted,
    too_large,
    failed,
};

struct PromoteResult {
    PromoteStatus status = PromoteStatus::failed;
    std::optional<SlabAllocation> alloc;
};

class TieredSlab {
  public:
    using DrainEventFn = std::function<void(uint64_t)>;

    TieredSlab(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier,
               std::size_t align_bytes = 256);

    Kind kind() const noexcept { return spill_tier_ ? Kind::host_and_disk : Kind::host_ram; }
    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens) const;
    std::shared_ptr<const Meta> meta(uint64_t id) const;

    std::optional<SlabAllocation> reserve_for_park(Entry& entry, std::size_t payload_bytes,
                                                   const std::byte* backing, uint64_t protected_id,
                                                   const DrainEventFn& drain_event = {});

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       std::byte* backing, uint64_t protected_id = 0,
                                       const DrainEventFn& drain_event = {});

    PromoteResult promote_disk_entry(uint64_t disk_id, std::size_t expected_bytes,
                                     std::byte* backing, const char* mismatch_msg,
                                     const DrainEventFn& drain_event = {});

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob, std::byte* backing,
                       const DrainEventFn& drain_event = {});

    void drain_and_spill(std::span<const SlabEvicted> evicted, const std::byte* backing,
                         uint64_t disk_protected = 0, const DrainEventFn& drain_event = {});

    Slab& slab() noexcept { return slab_; }
    const Slab& slab() const noexcept { return slab_; }
    Store* spill_tier() noexcept { return spill_tier_.get(); }
    const Store* spill_tier() const noexcept { return spill_tier_.get(); }

    void note_skipped_park() noexcept { slab_.note_skipped_park(); }
    void remove(uint64_t id, const DrainEventFn& drain_event = {});
    void clear();
    Stats stats() const;

  private:
    Slab slab_;
    std::unique_ptr<Store> spill_tier_;
};

}
