#pragma once

#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>

namespace seppia::tier::disk {

inline constexpr std::size_t k_header_bytes = 96;
inline constexpr uint32_t k_format_version = 2;

using ProduceChunkFn = std::function<std::span<const std::byte>()>;
using ConsumeChunkFn = std::function<void(std::span<const std::byte>)>;

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint, int min_park_delta_tokens = 0,
                            std::size_t min_park_tokens = 0);

std::optional<uint64_t> put(Store& store, Entry entry, std::span<const std::byte> blob,
                            uint64_t protected_id = 0);
std::optional<uint64_t> put_spans(Store& store, Entry entry,
                                  std::span<const std::span<const std::byte>> spans,
                                  uint64_t protected_id = 0);
std::optional<uint64_t> put_stream(Store& store, Entry entry, std::size_t payload_bytes,
                                   const ProduceChunkFn& produce, uint64_t protected_id = 0);

bool get(Store& store, uint64_t id, std::span<std::byte> out_blob);
bool get_spans(Store& store, uint64_t id, std::span<const std::span<std::byte>> out_spans);
bool get_stream(Store& store, uint64_t id, std::size_t expected_bytes,
                const ConsumeChunkFn& consume);

void evict(Store& store, uint64_t id);

}
