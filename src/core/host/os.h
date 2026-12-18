#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::os {

using FileHandle = std::intptr_t;
inline constexpr FileHandle k_invalid_file = -1;

struct HostMemInfo {
    std::size_t total_bytes = 0;
    std::size_t available_bytes = 0;
    std::size_t commit_available_bytes = 0;
    std::size_t reclaimable_ws_bytes = 0;

    std::size_t effective_available_bytes() const noexcept {
        return total_bytes > 0 ? std::min(available_bytes, commit_available_bytes) : 0;
    }
};

class MappedFile {
  public:
    MappedFile() noexcept;
    explicit MappedFile(const std::filesystem::path& path, bool populate = false);
    ~MappedFile() noexcept;

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const std::byte* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    const std::filesystem::path& path() const noexcept { return path_; }

    void advise_sequential() const noexcept;
    void advise_willneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed_range(const std::byte* ptr, std::size_t bytes = 0) const noexcept;
    void evict_cache(std::size_t offset = 0, std::size_t length = 0) const noexcept;

    std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
    bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
    bool prefers_cached_read() const noexcept;
    bool prefers_cached_read_cold() const noexcept;
    std::size_t direct_align_bytes() const noexcept;
    void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                     std::size_t aligned_bytes) const;
    void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

  private:
    struct DirectState;
    void close() noexcept;

    std::filesystem::path path_;
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
    std::unique_ptr<DirectState> direct_;
};

std::vector<std::byte> read_file(const std::filesystem::path& path);
std::string read_text(const std::filesystem::path& path);

FileHandle open_readonly(const std::filesystem::path& path);
void close_file(FileHandle handle) noexcept;
void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst);

void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path,
                    bool accept_existing_on_race = false);

void* open_library(std::initializer_list<const char*> names) noexcept;
void* library_symbol(void* lib, const char* symbol) noexcept;

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes = 64);
void free_aligned(void* ptr) noexcept;

class AlignedBuffer {
  public:
    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(std::size_t bytes, std::size_t align_bytes = 4096);
    ~AlignedBuffer() noexcept;

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    std::byte* data() noexcept { return data_; }
    const std::byte* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return bytes_; }
    std::size_t bytes() const noexcept { return bytes_; }
    std::size_t align_bytes() const noexcept { return align_bytes_; }
    bool empty() const noexcept { return bytes_ == 0; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    std::span<std::byte> span() noexcept { return {data_, bytes_}; }
    std::span<const std::byte> span() const noexcept { return {data_, bytes_}; }
    void reset() noexcept;

  private:
    std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t align_bytes_ = 4096;
};

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
void free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;

void advise_willneed_range(const std::byte* ptr, std::size_t bytes) noexcept;
void prefetch_read(const void* ptr) noexcept;
std::size_t page_size_bytes() noexcept;

HostMemInfo host_mem_info() noexcept;
std::size_t host_pin_limit_bytes() noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;

bool within_pin_limit(std::size_t bytes) noexcept;
bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept;

std::size_t ram_total_bytes() noexcept;
std::size_t ram_available_bytes() noexcept;

bool is_tty(int fd) noexcept;
bool is_tty_stdout() noexcept;

std::filesystem::path home_dir();

std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);

uint64_t process_id() noexcept;
uint64_t random_seed() noexcept;
inline uint64_t resolve_seed(std::optional<uint64_t> seed) noexcept {
    return seed.has_value() ? *seed : random_seed();
}
std::string hex_u64(uint64_t value);
std::string local_time_hms_ms();
std::filesystem::path unique_temp_path(const std::filesystem::path& target);

}  // namespace seppia::os

namespace seppia::env {

inline std::string str(const char* name) { return os::env_var(name); }

inline std::optional<int> integer(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return static_cast<int>(parsed);
}

inline int integer_or(const char* name, int fallback) {
    return integer(name).value_or(fallback);
}

inline std::optional<float> floating(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const float parsed = std::strtof(v.c_str(), &end);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return parsed;
}

inline float floating_or(const char* name, float fallback) {
    return floating(name).value_or(fallback);
}

inline std::optional<bool> flag(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" || v == "yes" ||
        v == "YES") {
        return true;
    }
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" || v == "no" ||
        v == "NO") {
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end != v.c_str() && *end == 0) return parsed != 0;
    return std::nullopt;
}

}  // namespace seppia::env
