#include "tier/host/slab.h"

#include "core/host/math.h"
#include "core/host/perf.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace seppia::tier {

Slab::Slab(std::size_t budget_bytes, std::size_t align_bytes)
    : budget_bytes_(budget_bytes), align_bytes_(align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("tier::Slab: alignment must be a power of two");
    }
}

std::size_t Slab::align_size(std::size_t bytes) const noexcept {
    if (bytes == 0) return 0;
    const std::size_t mask = align_bytes_ - 1;
    if (bytes > std::size_t(-1) - mask) return std::size_t(-1);
    return (bytes + mask) & ~mask;
}

std::optional<std::size_t> Slab::find_gap(std::size_t need_bytes) const {
    if (need_bytes == 0) return std::size_t{0};
    if (need_bytes > budget_bytes_) return std::nullopt;

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0) spans.emplace_back(s.offset_bytes, s.aligned_bytes);
    }
    std::sort(spans.begin(), spans.end());

    std::size_t cursor = 0;
    for (const auto& [off, len] : spans) {
        if (off >= cursor && off - cursor >= need_bytes) return cursor;
        cursor = std::max(cursor, off + len);
    }
    if (budget_bytes_ >= cursor && budget_bytes_ - cursor >= need_bytes) return cursor;
    return std::nullopt;
}

SlabEvicted Slab::erase_at(std::size_t index, bool superseded) {
    Slot s = std::move(slots_[index]);
    slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(index));
    used_bytes_ -= s.aligned_bytes;
    return SlabEvicted{
        s.id,
        s.offset_bytes,
        s.meta ? s.meta->payload_bytes : 0,
        s.aligned_bytes,
        std::move(s.meta),
        superseded,
    };
}

std::optional<SlabAllocation> Slab::alloc(Entry& entry, std::size_t payload_bytes,
                                          std::vector<SlabEvicted>* evicted_out,
                                          uint64_t protected_id) {
    const std::size_t need_bytes = align_size(payload_bytes);
    if (need_bytes > budget_bytes_) return std::nullopt;
    if (protected_id != 0) {
        for (const Slot& s : slots_) {
            if (s.id == protected_id) {
                const std::size_t after = budget_bytes_ - (s.offset_bytes + s.aligned_bytes);
                if (std::max(s.offset_bytes, after) < need_bytes) return std::nullopt;
                break;
            }
        }
    }

    for (std::size_t i = slots_.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        if (slots_[idx].id == protected_id) continue;
        const auto& existing_tokens = slots_[idx].meta->entry.tokens;
        const bool is_exact = existing_tokens == entry.tokens;
        const bool is_strict_prefix =
            existing_tokens.size() < entry.tokens.size() &&
            std::equal(existing_tokens.begin(), existing_tokens.end(), entry.tokens.begin());
        if (is_exact || is_strict_prefix) {
            SlabEvicted ev = erase_at(idx, true);
            if (evicted_out) evicted_out->push_back(std::move(ev));
        }
    }

    std::optional<std::size_t> gap = find_gap(need_bytes);
    while (!gap) {
        auto ev = evict_lru(protected_id);
        if (!ev) return std::nullopt;
        if (evicted_out) evicted_out->push_back(std::move(*ev));
        gap = find_gap(need_bytes);
    }

    const uint64_t id = next_id_++;
    auto meta = std::make_shared<const Meta>(Meta{
        id,
        std::move(entry),
        payload_bytes,
        Location::host_ram,
    });
    slots_.push_back(Slot{id, *gap, need_bytes, ++clock_, meta});
    used_bytes_ += need_bytes;
    bytes_written_ += static_cast<uint64_t>(payload_bytes);
    ++park_ops_;
    return SlabAllocation{id, *gap, payload_bytes, need_bytes, std::move(meta)};
}

std::optional<SlabEvicted> Slab::free(uint64_t id) {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == id) return erase_at(i, false);
    }
    return std::nullopt;
}

std::optional<SlabEvicted> Slab::evict_lru(uint64_t protected_id) {
    std::size_t best = slots_.size();
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == protected_id) continue;
        if (best == slots_.size() || slots_[i].last_used_tick < slots_[best].last_used_tick) {
            best = i;
        }
    }
    if (best == slots_.size()) return std::nullopt;
    return erase_at(best, false);
}

std::vector<SlabEvicted> Slab::clear() {
    std::vector<SlabEvicted> out;
    out.reserve(slots_.size());
    for (Slot& s : slots_) {
        out.push_back(SlabEvicted{
            s.id,
            s.offset_bytes,
            s.meta ? s.meta->payload_bytes : 0,
            s.aligned_bytes,
            std::move(s.meta),
            false,
        });
    }
    slots_.clear();
    used_bytes_ = 0;
    return out;
}

std::optional<PrefixMatch> Slab::find_prefix(std::span<const int32_t> prompt,
                                             int min_tokens) const {
    const std::size_t min_len = min_tokens > 0 ? static_cast<std::size_t>(min_tokens) : 0;
    const Slot* best = nullptr;
    for (const Slot& s : slots_) {
        const auto& toks = s.meta->entry.tokens;
        if (toks.size() < min_len || toks.size() >= prompt.size()) continue;
        if (best && toks.size() <= best->meta->entry.tokens.size()) continue;
        if (std::equal(toks.begin(), toks.end(), prompt.begin())) {
            best = &s;
        }
    }
    if (!best) return std::nullopt;
    return PrefixMatch{
        best->id,
        static_cast<int>(best->meta->entry.tokens.size()),
        Location::host_ram,
    };
}

std::optional<SlabAllocation> Slab::lookup(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) {
            return SlabAllocation{
                s.id,
                s.offset_bytes,
                s.meta ? s.meta->payload_bytes : 0,
                s.aligned_bytes,
                s.meta,
            };
        }
    }
    return std::nullopt;
}

std::shared_ptr<const Meta> Slab::meta(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) return s.meta;
    }
    return nullptr;
}

void Slab::touch(uint64_t id) {
    for (Slot& s : slots_) {
        if (s.id == id) {
            s.last_used_tick = ++clock_;
            bytes_read_ += static_cast<uint64_t>(s.meta ? s.meta->payload_bytes : 0);
            ++restore_ops_;
            return;
        }
    }
}

Usage Slab::usage() const noexcept {
    return Usage{
        static_cast<int>(slots_.size()),
        used_bytes_,
        budget_bytes_,
        bytes_written_,
        bytes_read_,
        park_ops_,
        restore_ops_,
        skipped_parks_,
    };
}

TieredSlab::TieredSlab(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier,
                       std::size_t align_bytes)
    : slab_(budget_bytes, align_bytes), spill_tier_(std::move(spill_tier)) {}

std::optional<PrefixMatch> TieredSlab::find_prefix(std::span<const int32_t> prompt,
                                                   int min_tokens) const {
    std::optional<PrefixMatch> best = slab_.find_prefix(prompt, min_tokens);
    if (spill_tier_) {
        if (auto disk = spill_tier_->find_prefix(prompt, min_tokens)) {
            disk->id = wrap_spill_id(disk->id);
            if (!best || disk->matched_tokens > best->matched_tokens) {
                best = disk;
            }
        }
    }
    return best;
}

std::shared_ptr<const Meta> TieredSlab::meta(uint64_t id) const {
    if (is_spill_id(id)) {
        if (!spill_tier_) return nullptr;
        auto m = spill_tier_->meta(unwrap_spill_id(id));
        if (!m) return nullptr;
        auto tagged = std::make_shared<Meta>(*m);
        tagged->id = id;
        return tagged;
    }
    return slab_.meta(id);
}

std::optional<SlabAllocation> TieredSlab::reserve_for_park(Entry& entry, std::size_t payload_bytes,
                                                           const std::byte* backing,
                                                           uint64_t protected_id,
                                                           const DrainEventFn& drain_event) {
    const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
    const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
    std::vector<SlabEvicted> evicted;
    auto alloc = slab_.alloc(entry, payload_bytes, &evicted, host_protected);
    drain_and_spill(evicted, backing, disk_protected, drain_event);
    return alloc;
}

std::optional<uint64_t> TieredSlab::park_bytes(Entry entry, std::span<const std::byte> blob,
                                               std::byte* backing, uint64_t protected_id,
                                               const DrainEventFn& drain_event) {
    const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
    auto alloc = reserve_for_park(entry, blob.size(), backing, protected_id, drain_event);
    if (!alloc) {
        if (spill_tier_) {
            if (auto disk_id =
                    spill_tier_->park_bytes_protected(std::move(entry), blob, disk_protected)) {
                return wrap_spill_id(*disk_id);
            }
        }
        return std::nullopt;
    }
    if (!blob.empty()) {
        std::memcpy(backing + alloc->offset_bytes, blob.data(), blob.size());
    }
    return alloc->id;
}

PromoteResult TieredSlab::promote_disk_entry(uint64_t disk_id, std::size_t expected_bytes,
                                             std::byte* backing, const char* mismatch_msg,
                                             const DrainEventFn& drain_event) {
    if (!spill_tier_) return {PromoteStatus::failed, std::nullopt};
    const auto disk_meta = spill_tier_->meta(disk_id);
    if (!disk_meta) return {PromoteStatus::failed, std::nullopt};
    if (expected_bytes != disk_meta->payload_bytes) {
        throw std::invalid_argument(mismatch_msg);
    }

    Entry promoted = disk_meta->entry;
    std::vector<SlabEvicted> evicted;
    auto alloc = slab_.alloc(promoted, expected_bytes, &evicted, 0);
    drain_and_spill(evicted, backing, disk_id, drain_event);
    if (!alloc) {
        return {PromoteStatus::too_large, std::nullopt};
    }

    const std::span<std::byte> slot_buf(backing + alloc->offset_bytes, expected_bytes);
    if (!spill_tier_->restore_bytes(disk_id, slot_buf)) {
        (void)slab_.free(alloc->id);
        return {PromoteStatus::failed, std::nullopt};
    }
    return {PromoteStatus::promoted, std::move(alloc)};
}

bool TieredSlab::restore_bytes(uint64_t id, std::span<std::byte> out_blob, std::byte* backing,
                               const DrainEventFn& drain_event) {
    if (is_spill_id(id)) {
        const uint64_t disk_id = unwrap_spill_id(id);
        const auto res = promote_disk_entry(
            disk_id, out_blob.size(), backing,
            "tier::HostRam::restore_bytes: out_blob size mismatch payload_bytes", drain_event);
        if (res.status == PromoteStatus::promoted) {
            if (!out_blob.empty()) {
                std::memcpy(out_blob.data(), backing + res.alloc->offset_bytes, out_blob.size());
            }
            return true;
        }
        if (res.status == PromoteStatus::too_large) {
            return spill_tier_ ? spill_tier_->restore_bytes(disk_id, out_blob) : false;
        }
        return false;
    }

    const auto alloc = slab_.lookup(id);
    if (!alloc) return false;
    if (out_blob.size() != alloc->payload_bytes) {
        throw std::invalid_argument(
            "tier::HostRam::restore_bytes: out_blob size mismatch payload_bytes");
    }
    if (drain_event) drain_event(id);
    if (alloc->payload_bytes > 0) {
        std::memcpy(out_blob.data(), backing + alloc->offset_bytes, alloc->payload_bytes);
    }
    slab_.touch(id);
    return true;
}

void TieredSlab::drain_and_spill(std::span<const SlabEvicted> evicted, const std::byte* backing,
                                 uint64_t disk_protected, const DrainEventFn& drain_event) {
    for (const SlabEvicted& ev : evicted) {
        if (drain_event) drain_event(ev.id);
        if (!ev.superseded) {
            perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation");
            if (spill_tier_ && ev.meta) {
                const std::span<const std::byte> slice(backing + ev.offset_bytes, ev.payload_bytes);
                (void)spill_tier_->park_bytes_protected(ev.meta->entry, slice, disk_protected);
            }
        }
    }
}

void TieredSlab::remove(uint64_t id, const DrainEventFn& drain_event) {
    if (is_spill_id(id)) {
        if (spill_tier_) spill_tier_->remove(unwrap_spill_id(id));
        return;
    }
    if (drain_event) drain_event(id);
    (void)slab_.free(id);
}

void TieredSlab::clear() {
    (void)slab_.clear();
    if (spill_tier_) spill_tier_->clear();
}

Stats TieredSlab::stats() const {
    Stats s{};
    s.host = slab_.usage();
    if (spill_tier_) s.disk = spill_tier_->stats().disk;
    return s;
}

}
