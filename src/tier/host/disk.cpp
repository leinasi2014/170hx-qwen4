#include "tier/host/disk.h"

#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace seppia::tier::disk {
namespace {

constexpr std::array<char, 4> k_magic = {'S', 'P', 'K', 'V'};
constexpr uint32_t k_version = k_format_version;
constexpr std::size_t k_header_meta_bytes = 80;
static_assert(k_header_bytes == 96);
constexpr uint64_t k_max_tokens = uint64_t{1} << 22;
constexpr uint64_t k_max_drafter_context = uint64_t{1} << 20;
constexpr std::size_t k_direct_align_bytes = 4096;
constexpr std::size_t k_io_slab_bytes = std::size_t{8} << 20;
constexpr auto k_mtime_touch_interval = std::chrono::seconds(300);
constexpr uint64_t k_checksum64_seed = 0x243f6a8885a308d3ULL;

static_assert((k_io_slab_bytes % k_direct_align_bytes) == 0);

constexpr uint64_t fmix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

class Checksum64 {
  public:
    static constexpr uint64_t k_p1 = 0x9e3779b185ebca87ULL;
    static constexpr uint64_t k_p2 = 0xc2b2ae3d27d4eb4fULL;
    static constexpr uint64_t k_p4 = 0x85ebca77c2b2ae63ULL;
    static constexpr uint64_t k_p5 = 0x27d4eb2f165667c5ULL;

    explicit constexpr Checksum64(uint64_t seed = k_checksum64_seed) noexcept
        : v1_(seed + k_p1 + k_p2), v2_(seed + k_p2), v3_(seed), v4_(seed - k_p1) {}

    void update(const void* data, std::size_t bytes) noexcept {
        if (bytes == 0 || data == nullptr) return;
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + bytes;
        total_bytes_ += bytes;
        if (tail_len_ > 0) {
            const std::size_t take = std::min(bytes, std::size_t{32} - tail_len_);
            std::memcpy(tail_.data() + tail_len_, p, take);
            p += take;
            tail_len_ += take;
            if (tail_len_ == 32) {
                consume_stripe(tail_.data());
                tail_len_ = 0;
            }
        }
        for (; p + 32 <= end; p += 32) consume_stripe(p);
        if (p < end) {
            tail_len_ = static_cast<std::size_t>(end - p);
            std::memcpy(tail_.data(), p, tail_len_);
        }
    }

    [[nodiscard]] uint64_t finish() const noexcept {
        uint64_t h = v3_ + k_p5;
        if (total_bytes_ >= 32) {
            h = std::rotl(v1_, 1) + std::rotl(v2_, 7) + std::rotl(v3_, 12) + std::rotl(v4_, 18);
            for (uint64_t v : std::array<uint64_t, 4>{v1_, v2_, v3_, v4_}) {
                h = (h ^ (std::rotl(v * k_p2, 31) * k_p1)) * k_p1 + k_p4;
            }
        }
        h += total_bytes_;
        const uint8_t* p = tail_.data();
        const uint8_t* const end = p + tail_len_;
        for (; p + 8 <= end; p += 8) {
            h = std::rotl(h ^ (std::rotl(rd64(p) * k_p2, 31) * k_p1), 27) * k_p1 + k_p4;
        }
        for (; p < end; ++p) {
            h = std::rotl(h ^ (static_cast<uint64_t>(*p) * k_p5), 11) * k_p1;
        }
        return fmix64(h);
    }

  private:
    static uint64_t rd64(const uint8_t* p) noexcept {
        uint64_t v = 0;
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(&v, p, sizeof(v));
        } else {
            for (int i = 0; i < 8; ++i) {
                v |= static_cast<uint64_t>(p[i]) << (i * 8);
            }
        }
        return v;
    }

    void consume_stripe(const uint8_t* p) noexcept {
        v1_ = std::rotl(v1_ + rd64(p + 0) * k_p2, 31) * k_p1;
        v2_ = std::rotl(v2_ + rd64(p + 8) * k_p2, 31) * k_p1;
        v3_ = std::rotl(v3_ + rd64(p + 16) * k_p2, 31) * k_p1;
        v4_ = std::rotl(v4_ + rd64(p + 24) * k_p2, 31) * k_p1;
    }

    uint64_t v1_ = 0;
    uint64_t v2_ = 0;
    uint64_t v3_ = 0;
    uint64_t v4_ = 0;
    uint64_t total_bytes_ = 0;
    std::array<uint8_t, 32> tail_{};
    std::size_t tail_len_ = 0;
};

struct FileHeader {
    Fingerprint fingerprint{};
    uint64_t token_count = 0;
    uint64_t drafter_context_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t last_used_tick = 0;
    uint64_t meta_checksum = 0;
    uint64_t payload_checksum = 0;
};

enum class HeaderStatus : uint8_t {
    ok,
    corrupt,
    newer_version,
};

struct DecodedHeader {
    HeaderStatus status = HeaderStatus::corrupt;
    FileHeader header{};
};

enum class InspectStatus : uint8_t {
    ok,
    foreign,
    corrupt,
};

enum class ReadStatus : uint8_t {
    ok,
    open_failed,
    corrupt_or_io_error,
};

template <class T>
void write_le(std::byte* dst, T v) noexcept {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        dst[i] = static_cast<std::byte>((v >> (i * 8)) & 0xFFu);
    }
}

template <class T>
T read_le(const std::byte* src) noexcept {
    T v = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        v |= static_cast<T>(std::to_integer<uint8_t>(src[i])) << (i * 8);
    }
    return v;
}

std::array<std::byte, k_header_bytes> encode_header(const FileHeader& h) noexcept {
    std::array<std::byte, k_header_bytes> buf{};
    std::memcpy(buf.data(), k_magic.data(), 4);
    write_le<uint32_t>(buf.data() + 4, k_version);
    write_le<uint64_t>(buf.data() + 8, h.fingerprint.model_hash);
    write_le<uint64_t>(buf.data() + 16, h.fingerprint.policy_hash);
    write_le<uint64_t>(buf.data() + 24, h.fingerprint.edit_hash);
    write_le<uint64_t>(buf.data() + 32, h.fingerprint.drafter_hash);
    write_le<uint32_t>(buf.data() + 40, static_cast<uint32_t>(h.fingerprint.kv_format));
    write_le<uint32_t>(buf.data() + 44, h.fingerprint.layout_version);
    write_le<uint64_t>(buf.data() + 48, h.token_count);
    write_le<uint64_t>(buf.data() + 56, h.drafter_context_count);
    write_le<uint64_t>(buf.data() + 64, h.payload_bytes);
    write_le<uint64_t>(buf.data() + 72, h.last_used_tick);
    write_le<uint64_t>(buf.data() + 80, h.meta_checksum);
    write_le<uint64_t>(buf.data() + 88, h.payload_checksum);
    return buf;
}

DecodedHeader decode_header(std::span<const std::byte, k_header_bytes> buf) noexcept {
    if (std::memcmp(buf.data(), k_magic.data(), 4) != 0) {
        return {HeaderStatus::corrupt, {}};
    }
    const uint32_t ver = read_le<uint32_t>(buf.data() + 4);
    if (ver > k_version) return {HeaderStatus::newer_version, {}};
    if (ver != k_version) return {HeaderStatus::corrupt, {}};

    FileHeader h{};
    h.fingerprint.model_hash = read_le<uint64_t>(buf.data() + 8);
    h.fingerprint.policy_hash = read_le<uint64_t>(buf.data() + 16);
    h.fingerprint.edit_hash = read_le<uint64_t>(buf.data() + 24);
    h.fingerprint.drafter_hash = read_le<uint64_t>(buf.data() + 32);
    h.fingerprint.kv_format = static_cast<kv::Format>(read_le<uint32_t>(buf.data() + 40));
    h.fingerprint.layout_version = read_le<uint32_t>(buf.data() + 44);
    h.token_count = read_le<uint64_t>(buf.data() + 48);
    h.drafter_context_count = read_le<uint64_t>(buf.data() + 56);
    h.payload_bytes = read_le<uint64_t>(buf.data() + 64);
    h.last_used_tick = read_le<uint64_t>(buf.data() + 72);
    h.meta_checksum = read_le<uint64_t>(buf.data() + 80);
    h.payload_checksum = read_le<uint64_t>(buf.data() + 88);
    return {HeaderStatus::ok, h};
}

uint64_t compute_meta_checksum(const std::byte* raw_hdr, const Entry& entry) noexcept {
    Checksum64 cs{};
    cs.update(raw_hdr, k_header_meta_bytes);
    if (!entry.tokens.empty()) {
        cs.update(entry.tokens.data(), entry.tokens.size() * sizeof(int32_t));
    }
    if (!entry.drafter_context.empty()) {
        cs.update(entry.drafter_context.data(), entry.drafter_context.size() * sizeof(int32_t));
    }
    return cs.finish();
}

uint64_t hash_tokens(std::span<const int32_t> tokens) noexcept {
    uint64_t h = math::fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
    return math::hash_combine(h, static_cast<uint64_t>(tokens.size()));
}

#ifdef _WIN32

bool sector_fits_direct_align(HANDLE h) noexcept {
    FILE_STORAGE_INFO storage{};
    if (::GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
        storage.LogicalBytesPerSector > k_direct_align_bytes) {
        return false;
    }
    return true;
}

class PlatformWriter {
  public:
    PlatformWriter() noexcept = default;
    ~PlatformWriter() noexcept { close_noexcept(); }

    PlatformWriter(const PlatformWriter&) = delete;
    PlatformWriter& operator=(const PlatformWriter&) = delete;

    bool open(const std::filesystem::path& path, uint64_t expected_bytes) noexcept {
        path_ = path;
        if (expected_bytes >= k_direct_align_bytes) {
            HANDLE dh = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
            if (dh != INVALID_HANDLE_VALUE) {
                if (sector_fits_direct_align(dh)) {
                    handle_ = dh;
                    direct_ = true;
                    return true;
                }
                (void)::CloseHandle(dh);
            }
        }
        handle_ = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
        direct_ = false;
        return handle_ != INVALID_HANDLE_VALUE;
    }

    bool disable_direct() noexcept {
        if (!direct_) return handle_ != INVALID_HANDLE_VALUE;
        close_noexcept();
        handle_ = ::CreateFileW(path_.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
        direct_ = false;
        return handle_ != INVALID_HANDLE_VALUE;
    }

    bool write_at(const std::byte* src, std::size_t len, uint64_t off) noexcept {
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        constexpr std::size_t k_max_io = std::size_t{64} << 20;
        std::size_t done = 0;
        while (done < len) {
            LARGE_INTEGER pos{};
            pos.QuadPart = static_cast<LONGLONG>(off + done);
            if (!::SetFilePointerEx(handle_, pos, nullptr, FILE_BEGIN)) return false;
            const auto req = static_cast<DWORD>(std::min(len - done, k_max_io));
            DWORD wrote = 0;
            if (!::WriteFile(handle_, src + done, req, &wrote, nullptr)) {
                const DWORD err = ::GetLastError();
                if (direct_ && err == ERROR_INVALID_PARAMETER && disable_direct()) continue;
                return false;
            }
            if (wrote == 0) return false;
            done += static_cast<std::size_t>(wrote);
            if (direct_ && done < len && (done & (k_direct_align_bytes - 1)) != 0) {
                if (!disable_direct()) return false;
            }
        }
        return true;
    }

    void advise_chunk(uint64_t, std::size_t) noexcept {}

    bool sync_and_close() noexcept {
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        const BOOL flushed = ::FlushFileBuffers(handle_);
        const BOOL closed = ::CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
        direct_ = false;
        return flushed != 0 && closed != 0;
    }

    void close_noexcept() noexcept {
        if (handle_ != INVALID_HANDLE_VALUE) {
            (void)::CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
        direct_ = false;
    }

  private:
    std::filesystem::path path_;
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    bool direct_ = false;
};

class PlatformReader {
  public:
    PlatformReader() noexcept = default;
    ~PlatformReader() noexcept {
        if (handle_ != INVALID_HANDLE_VALUE) (void)::CloseHandle(handle_);
    }

    PlatformReader(const PlatformReader&) = delete;
    PlatformReader& operator=(const PlatformReader&) = delete;

    ReadStatus open(const std::filesystem::path& path, bool want_direct,
                    uint64_t expected_bytes) noexcept {
        path_ = path;
        if (want_direct) {
            HANDLE dh = ::CreateFileW(path.c_str(), GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                      FILE_FLAG_NO_BUFFERING, nullptr);
            if (dh != INVALID_HANDLE_VALUE) {
                if (sector_fits_direct_align(dh)) {
                    handle_ = dh;
                    direct_ = true;
                } else {
                    (void)::CloseHandle(dh);
                }
            }
        }
        if (handle_ == INVALID_HANDLE_VALUE) {
            handle_ = ::CreateFileW(path.c_str(), GENERIC_READ,
                                    FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (handle_ == INVALID_HANDLE_VALUE) return ReadStatus::open_failed;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(handle_, &li) || li.QuadPart < 0 ||
            static_cast<uint64_t>(li.QuadPart) != expected_bytes) {
            return ReadStatus::corrupt_or_io_error;
        }
        return ReadStatus::ok;
    }

    bool disable_direct() noexcept {
        if (!direct_) return handle_ != INVALID_HANDLE_VALUE;
        HANDLE nh = ::CreateFileW(path_.c_str(), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (nh == INVALID_HANDLE_VALUE) return false;
        (void)::CloseHandle(handle_);
        handle_ = nh;
        direct_ = false;
        return true;
    }

    bool read_at(std::byte* dst, std::size_t len, uint64_t off) noexcept {
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        constexpr std::size_t k_max_io = std::size_t{64} << 20;
        std::size_t done = 0;
        while (done < len) {
            LARGE_INTEGER pos{};
            pos.QuadPart = static_cast<LONGLONG>(off + done);
            if (!::SetFilePointerEx(handle_, pos, nullptr, FILE_BEGIN)) return false;
            const auto req = static_cast<DWORD>(std::min(len - done, k_max_io));
            DWORD got = 0;
            if (!::ReadFile(handle_, dst + done, req, &got, nullptr)) {
                const DWORD err = ::GetLastError();
                if (direct_ && err == ERROR_INVALID_PARAMETER && disable_direct()) continue;
                return false;
            }
            if (got == 0) return false;
            done += static_cast<std::size_t>(got);
            if (direct_ && done < len && (done & (k_direct_align_bytes - 1)) != 0) {
                if (!disable_direct()) return false;
            }
        }
        return true;
    }

    void advise_chunk(uint64_t, std::size_t) noexcept {}
    void advise_done(bool) noexcept {}

  private:
    std::filesystem::path path_;
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    bool direct_ = false;
};

#else

void advise_fd_dontneed(int fd, uint64_t off, uint64_t len) noexcept {
#if defined(__linux__) || defined(POSIX_FADV_DONTNEED)
    if (fd < 0) return;
    constexpr auto k_max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (off <= k_max_off) {
        const uint64_t clamped = len > k_max_off - off ? (k_max_off - off) : len;
        (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(clamped),
                              POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
    (void)off;
    (void)len;
#endif
}

class PlatformWriter {
  public:
    PlatformWriter() noexcept = default;
    ~PlatformWriter() noexcept { close_noexcept(); }

    PlatformWriter(const PlatformWriter&) = delete;
    PlatformWriter& operator=(const PlatformWriter&) = delete;

    bool open(const std::filesystem::path& path, uint64_t expected_bytes) noexcept {
        path_ = path;
#ifdef O_DIRECT
        if (expected_bytes >= k_direct_align_bytes) {
            fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0644);
            if (fd_ >= 0) {
                direct_ = true;
                return true;
            }
            if (errno != EINVAL && errno != EOPNOTSUPP) return false;
        }
#else
        (void)expected_bytes;
#endif
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        direct_ = false;
        return fd_ >= 0;
    }

    bool disable_direct() noexcept {
#ifdef O_DIRECT
        if (!direct_) return fd_ >= 0;
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0 && ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) == 0) {
            direct_ = false;
            return true;
        }
        const int reopened = ::open(path_.c_str(), O_WRONLY | O_CLOEXEC);
        if (reopened < 0) return false;
        (void)::close(fd_);
        fd_ = reopened;
        direct_ = false;
#endif
        return fd_ >= 0;
    }

    bool write_at(const std::byte* src, std::size_t len, uint64_t off) noexcept {
        if (fd_ < 0) return false;
        constexpr std::size_t k_max_io =
            std::size_t{0x7ffff000ULL} & ~(k_direct_align_bytes - 1);
        std::size_t done = 0;
        while (done < len) {
            const std::size_t req = std::min(len - done, k_max_io);
            const ssize_t n = ::pwrite(fd_, src + done, req, static_cast<off_t>(off + done));
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                if (direct_ && done < len && (done & (k_direct_align_bytes - 1)) != 0) {
                    if (!disable_direct()) return false;
                }
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && errno == EINVAL && direct_ && disable_direct()) continue;
            return false;
        }
        return true;
    }

    void advise_chunk(uint64_t off, std::size_t aligned_len) noexcept {
        if (!direct_) advise_fd_dontneed(fd_, off, aligned_len);
    }

    bool sync_and_close() noexcept {
        if (fd_ < 0) return false;
#ifdef __APPLE__
        const int sync_rc = ::fsync(fd_);
#else
        const int sync_rc = ::fdatasync(fd_);
#endif
        advise_fd_dontneed(fd_, 0, 0);
        const int close_rc = ::close(fd_);
        fd_ = -1;
        direct_ = false;
        return sync_rc == 0 && close_rc == 0;
    }

    void close_noexcept() noexcept {
        if (fd_ >= 0) {
            (void)::close(fd_);
            fd_ = -1;
        }
        direct_ = false;
    }

  private:
    std::filesystem::path path_;
    int fd_ = -1;
    bool direct_ = false;
};

class PlatformReader {
  public:
    PlatformReader() noexcept = default;
    ~PlatformReader() noexcept {
        if (fd_ >= 0) (void)::close(fd_);
    }

    PlatformReader(const PlatformReader&) = delete;
    PlatformReader& operator=(const PlatformReader&) = delete;

    ReadStatus open(const std::filesystem::path& path, bool want_direct,
                    uint64_t expected_bytes) noexcept {
        path_ = path;
#ifdef O_DIRECT
        if (want_direct) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd_ >= 0) {
                direct_ = true;
            } else if (errno != EINVAL && errno != EOPNOTSUPP) {
                return ReadStatus::open_failed;
            }
        }
#else
        (void)want_direct;
#endif
        if (fd_ < 0) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_ < 0) return ReadStatus::open_failed;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0 ||
            static_cast<uint64_t>(st.st_size) != expected_bytes) {
            return ReadStatus::corrupt_or_io_error;
        }
        return ReadStatus::ok;
    }

    bool disable_direct() noexcept {
#ifdef O_DIRECT
        if (!direct_) return fd_ >= 0;
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0 && ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) == 0) {
            direct_ = false;
            return true;
        }
        const int reopened = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (reopened < 0) return false;
        (void)::close(fd_);
        fd_ = reopened;
        direct_ = false;
#endif
        return fd_ >= 0;
    }

    bool read_at(std::byte* dst, std::size_t len, uint64_t off) noexcept {
        if (fd_ < 0) return false;
        constexpr std::size_t k_max_io =
            std::size_t{0x7ffff000ULL} & ~(k_direct_align_bytes - 1);
        std::size_t done = 0;
        while (done < len) {
            const std::size_t req = std::min(len - done, k_max_io);
            const ssize_t n = ::pread(fd_, dst + done, req, static_cast<off_t>(off + done));
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                if (direct_ && done < len && (done & (k_direct_align_bytes - 1)) != 0) {
                    if (!disable_direct()) return false;
                }
                continue;
            }
            if (n == 0) return false;
            if (errno == EINTR) continue;
            if (errno == EINVAL && direct_ && disable_direct()) continue;
            return false;
        }
        return true;
    }

    void advise_chunk(uint64_t off, std::size_t aligned_len) noexcept {
        if (!direct_) advise_fd_dontneed(fd_, off, aligned_len);
    }

    void advise_done(bool had_tail) noexcept {
        if (!direct_ || had_tail) advise_fd_dontneed(fd_, 0, 0);
    }

  private:
    std::filesystem::path path_;
    int fd_ = -1;
    bool direct_ = false;
};

#endif

ReadStatus read_payload_stream(const std::filesystem::path& file_path, uint64_t payload_offset,
                               std::size_t payload_bytes, os::AlignedBuffer& slab,
                               const ConsumeChunkFn& consume) {
    const uint64_t end_offset = payload_offset + payload_bytes;
    const uint64_t aligned_start =
        (payload_offset / k_direct_align_bytes) * k_direct_align_bytes;
    const uint64_t aligned_end = (end_offset / k_direct_align_bytes) * k_direct_align_bytes;

    PlatformReader reader;
    const ReadStatus open_st = reader.open(file_path, aligned_end > aligned_start, end_offset);
    if (open_st != ReadStatus::ok || payload_bytes == 0) return open_st;

    for (uint64_t cur = aligned_start; cur < aligned_end;) {
        const auto req =
            static_cast<std::size_t>(std::min<uint64_t>(slab.size(), aligned_end - cur));
        if (!reader.read_at(slab.data(), req, cur)) return ReadStatus::corrupt_or_io_error;
        reader.advise_chunk(cur, req);
        const std::size_t skip =
            cur < payload_offset ? static_cast<std::size_t>(payload_offset - cur) : 0;
        consume(std::span<const std::byte>(slab.data() + skip, req - skip));
        cur += req;
    }

    const uint64_t tail_start = aligned_end > aligned_start ? aligned_end : payload_offset;
    const bool has_tail = end_offset > tail_start;
    if (has_tail) {
        const auto tail_len = static_cast<std::size_t>(end_offset - tail_start);
        if (!reader.disable_direct() || !reader.read_at(slab.data(), tail_len, tail_start)) {
            return ReadStatus::corrupt_or_io_error;
        }
        consume(std::span<const std::byte>(slab.data(), tail_len));
    }
    reader.advise_done(has_tail);
    return ReadStatus::ok;
}

bool flush_final_slab(PlatformWriter& writer, const os::AlignedBuffer& slab, std::size_t buffered,
                      uint64_t& file_off) noexcept {
    if (buffered == 0) return true;
    const std::size_t aligned_len = (buffered / k_direct_align_bytes) * k_direct_align_bytes;
    const std::size_t tail_len = buffered - aligned_len;
    if (aligned_len > 0) {
        if (!writer.write_at(slab.data(), aligned_len, file_off)) return false;
        writer.advise_chunk(file_off, aligned_len);
        file_off += aligned_len;
    }
    if (tail_len > 0) {
        if (!writer.disable_direct() ||
            !writer.write_at(slab.data() + aligned_len, tail_len, file_off)) {
            return false;
        }
        file_off += tail_len;
    }
    return true;
}

bool write_atomic_stream(const std::filesystem::path& file_path, FileHeader hdr,
                         const Entry& entry, std::size_t payload_bytes,
                         const ProduceChunkFn& produce, os::AlignedBuffer& slab,
                         uint64_t& out_payload_checksum) {
    const uint64_t payload_offset = k_header_bytes + entry.tokens.size() * sizeof(int32_t) +
                                    entry.drafter_context.size() * sizeof(int32_t);
    const uint64_t total_file_bytes = payload_offset + payload_bytes;
    const std::filesystem::path tmp_path = os::unique_temp_path(file_path);

    struct TmpGuard {
        PlatformWriter writer;
        std::filesystem::path path;
        bool committed = false;
        ~TmpGuard() noexcept {
            writer.close_noexcept();
            if (!committed && !path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } guard;
    guard.path = tmp_path;

    if (!guard.writer.open(tmp_path, total_file_bytes)) return false;

    uint64_t file_off = 0;
    std::size_t buffered = 0;
    std::vector<std::byte> first_page;

    auto append_bytes = [&](const void* src, std::size_t len) -> bool {
        const auto* p = static_cast<const std::byte*>(src);
        while (len > 0) {
            const std::size_t take = std::min(len, slab.size() - buffered);
            os::copy_stream(slab.data() + buffered, p, take);
            buffered += take;
            p += take;
            len -= take;
            if (buffered == slab.size()) {
                if (file_off == 0) {
                    first_page.assign(slab.data(), slab.data() + k_direct_align_bytes);
                }
                if (!guard.writer.write_at(slab.data(), slab.size(), file_off)) return false;
                guard.writer.advise_chunk(file_off, slab.size());
                file_off += slab.size();
                buffered = 0;
            }
        }
        return true;
    };

    auto raw_hdr = encode_header(hdr);
    hdr.meta_checksum = compute_meta_checksum(raw_hdr.data(), entry);
    write_le<uint64_t>(raw_hdr.data() + 80, hdr.meta_checksum);
    if (!append_bytes(raw_hdr.data(), raw_hdr.size())) return false;
    if (!entry.tokens.empty() &&
        !append_bytes(entry.tokens.data(), entry.tokens.size() * sizeof(int32_t))) {
        return false;
    }
    if (!entry.drafter_context.empty() &&
        !append_bytes(entry.drafter_context.data(),
                      entry.drafter_context.size() * sizeof(int32_t))) {
        return false;
    }

    Checksum64 payload_cs{};
    for (std::size_t remaining = payload_bytes; remaining > 0;) {
        const std::span<const std::byte> chunk = produce();
        if (chunk.empty()) return false;
        if (chunk.size() > remaining) {
            throw std::invalid_argument("tier::disk::put_stream: chunk exceeds payload_bytes");
        }
        payload_cs.update(chunk.data(), chunk.size());
        if (!append_bytes(chunk.data(), chunk.size())) return false;
        remaining -= chunk.size();
    }

    const uint64_t final_payload_cs = payload_cs.finish();
    if (file_off == 0) {
        write_le<uint64_t>(slab.data() + 88, final_payload_cs);
        if (!flush_final_slab(guard.writer, slab, buffered, file_off)) return false;
    } else {
        if (!flush_final_slab(guard.writer, slab, buffered, file_off)) return false;
        std::memcpy(slab.data(), first_page.data(), k_direct_align_bytes);
        write_le<uint64_t>(slab.data() + 88, final_payload_cs);
        if (!guard.writer.write_at(slab.data(), k_direct_align_bytes, 0)) return false;
        guard.writer.advise_chunk(0, k_direct_align_bytes);
    }
    if (file_off != total_file_bytes || !guard.writer.sync_and_close()) return false;

    try {
        os::atomic_replace(tmp_path, file_path, true);
    } catch (const std::exception&) {
        return false;
    }
    guard.committed = true;
    out_payload_checksum = final_payload_cs;
    return true;
}

template <class ByteT>
std::size_t sum_span_bytes(std::span<const std::span<ByteT>> spans, const char* fn) {
    std::size_t total = 0;
    for (const auto& s : spans) {
        if (s.size() > std::numeric_limits<std::size_t>::max() - total) {
            throw std::invalid_argument(std::string(fn) + ": total span bytes overflow");
        }
        total += s.size();
    }
    return total;
}

class DiskStore final : public Store {
  public:
    DiskStore(std::filesystem::path dir, std::size_t budget_bytes, Fingerprint fingerprint,
              int min_park_delta_tokens = 0, std::size_t min_park_tokens = 0)
        : dir_(std::move(dir)),
          budget_bytes_(budget_bytes),
          fingerprint_(fingerprint),
          min_park_delta_tokens_(std::max(0, min_park_delta_tokens)),
          min_park_tokens_(min_park_tokens) {
        if (dir_.empty()) {
            throw std::invalid_argument("tier::disk::open: directory path must not be empty");
        }
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            throw std::runtime_error("tier::disk::open: failed to create directory " +
                                     dir_.string() + ": " + ec.message());
        }
        scan_existing();
    }

    Kind kind() const noexcept override { return Kind::disk; }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens) const override {
        std::lock_guard lock(mu_);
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
            Location::disk,
        };
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            if (s.id == id) return s.meta;
        }
        return nullptr;
    }

    std::optional<uint64_t> park(Entry, std::span<const ConstDeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::park: CUDA device transfer requires CUDA tier wrapper");
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::restore: CUDA device transfer requires CUDA tier wrapper");
    }

    std::optional<uint64_t> park_stream(Entry entry, std::size_t payload_bytes,
                                        const ProduceChunkFn& produce, uint64_t protected_id = 0) {
        std::lock_guard lock(mu_);
        if (entry.tokens.size() > k_max_tokens ||
            entry.drafter_context.size() > k_max_drafter_context) {
            return std::nullopt;
        }
        if (payload_bytes > budget_bytes_) return std::nullopt;

        if (min_park_tokens_ > 0 && entry.tokens.size() < min_park_tokens_) {
            Slot* best_cover = nullptr;
            for (Slot& s : slots_) {
                const auto& existing_tokens = s.meta->entry.tokens;
                if (existing_tokens.size() > entry.tokens.size()) continue;
                if (!std::equal(existing_tokens.begin(), existing_tokens.end(),
                                entry.tokens.begin())) {
                    continue;
                }
                if (!best_cover ||
                    existing_tokens.size() > best_cover->meta->entry.tokens.size()) {
                    best_cover = &s;
                }
            }
            if (best_cover != nullptr) {
                best_cover->last_used_tick = ++clock_;
                skipped_parks_.fetch_add(1, std::memory_order_relaxed);
                return best_cover->id;
            }
            skipped_parks_.fetch_add(1, std::memory_order_relaxed);
            return std::nullopt;
        }

        if (min_park_delta_tokens_ > 0) {
            const auto min_delta = static_cast<std::size_t>(min_park_delta_tokens_);
            Slot* best_cover = nullptr;
            for (Slot& s : slots_) {
                const auto& existing_tokens = s.meta->entry.tokens;
                if (existing_tokens.size() > entry.tokens.size()) continue;
                if ((entry.tokens.size() - existing_tokens.size()) >= min_delta) continue;
                if (!std::equal(existing_tokens.begin(), existing_tokens.end(),
                                entry.tokens.begin())) {
                    continue;
                }
                if (!best_cover ||
                    existing_tokens.size() > best_cover->meta->entry.tokens.size()) {
                    best_cover = &s;
                }
            }
            if (best_cover != nullptr) {
                best_cover->last_used_tick = ++clock_;
                skipped_parks_.fetch_add(1, std::memory_order_relaxed);
                return best_cover->id;
            }
        }

        const std::size_t remaining_bytes = budget_bytes_ - payload_bytes;
        const std::filesystem::path target = entry_path(entry.tokens);
        if (protected_id != 0) {
            for (const Slot& s : slots_) {
                if (s.id != protected_id) continue;
                if (s.meta->entry.tokens == entry.tokens) return s.id;
                if (s.file_path == target) return std::nullopt;
                if (s.meta->payload_bytes > remaining_bytes) return std::nullopt;
                break;
            }
        }

        const auto plan = plan_admission_locked(entry, target, remaining_bytes, protected_id);
        if (!plan.has_value()) return std::nullopt;

        const uint64_t tick = ++clock_;
        FileHeader hdr{};
        hdr.fingerprint = fingerprint_;
        hdr.token_count = static_cast<uint64_t>(entry.tokens.size());
        hdr.drafter_context_count = static_cast<uint64_t>(entry.drafter_context.size());
        hdr.payload_bytes = static_cast<uint64_t>(payload_bytes);
        hdr.last_used_tick = tick;

        uint64_t payload_checksum = 0;
        if (!write_atomic_stream(target, hdr, entry, payload_bytes, produce,
                                 ensure_io_buf_locked(), payload_checksum)) {
            return std::nullopt;
        }

        commit_victims_locked(*plan);
        const uint64_t payload_offset = k_header_bytes + entry.tokens.size() * sizeof(int32_t) +
                                        entry.drafter_context.size() * sizeof(int32_t);
        const uint64_t total_file_bytes = payload_offset + payload_bytes;
        const uint64_t id = next_id_++;
        auto m = std::make_shared<const Meta>(Meta{
            id,
            std::move(entry),
            payload_bytes,
            Location::disk,
        });
        Slot next{id, target, payload_offset, payload_checksum, tick,
                  std::chrono::steady_clock::now(), std::move(m)};
        const auto replaced = std::find_if(slots_.begin(), slots_.end(),
                                           [&](const Slot& s) { return s.file_path == target; });
        if (replaced != slots_.end()) {
            used_bytes_ -= replaced->meta->payload_bytes;
            *replaced = std::move(next);
        } else {
            slots_.push_back(std::move(next));
        }
        used_bytes_ += payload_bytes;
        bytes_written_ += total_file_bytes;
        ++park_ops_;
        return id;
    }

    bool restore_stream(uint64_t id, std::size_t expected_bytes, const ConsumeChunkFn& consume) {
        std::lock_guard lock(mu_);
        const auto it = std::find_if(slots_.begin(), slots_.end(),
                                     [id](const Slot& s) { return s.id == id; });
        if (it == slots_.end()) return false;
        if (expected_bytes != it->meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::disk::restore_bytes: out_blob size mismatch payload_bytes");
        }

        std::size_t delivered = 0;
        Checksum64 payload_cs{};
        const ReadStatus st = read_payload_stream(
            it->file_path, it->payload_offset_bytes, expected_bytes, ensure_io_buf_locked(),
            [&](std::span<const std::byte> chunk) {
                if (!chunk.empty()) {
                    payload_cs.update(chunk.data(), chunk.size());
                    consume(chunk);
                    delivered += chunk.size();
                }
            });
        if (st == ReadStatus::open_failed) {
            erase_at_locked(static_cast<std::size_t>(it - slots_.begin()), false);
            return false;
        }
        if (st != ReadStatus::ok || delivered != expected_bytes ||
            payload_cs.finish() != it->payload_checksum) {
            erase_at_locked(static_cast<std::size_t>(it - slots_.begin()), true);
            return false;
        }

        it->last_used_tick = ++clock_;
        const auto now = std::chrono::steady_clock::now();
        if (now - it->last_mtime_touch >= k_mtime_touch_interval) {
            std::error_code ec;
            std::filesystem::last_write_time(
                it->file_path, std::filesystem::file_time_type::clock::now(), ec);
            it->last_mtime_touch = now;
        }
        bytes_read_ += static_cast<uint64_t>(delivered);
        ++restore_ops_;
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        return park_bytes_protected(std::move(entry), blob, 0);
    }

    std::optional<uint64_t> park_bytes_protected(Entry entry, std::span<const std::byte> blob,
                                                 uint64_t protected_id) override {
        bool sent = false;
        return park_stream(
            std::move(entry), blob.size(),
            [&]() -> std::span<const std::byte> {
                if (sent) return {};
                sent = true;
                return blob;
            },
            protected_id);
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::size_t off = 0;
        return restore_stream(id, out_blob.size(), [&](std::span<const std::byte> chunk) {
            if (chunk.size() > out_blob.size() - off) {
                throw std::logic_error("tier::disk::restore_bytes: output buffer overrun");
            }
            os::copy_stream(out_blob.data() + off, chunk.data(), chunk.size());
            off += chunk.size();
        });
    }

    void note_skipped_park() noexcept override {
        skipped_parks_.fetch_add(1, std::memory_order_relaxed);
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id == id) {
                erase_at_locked(i, true);
                return;
            }
        }
    }

    void clear() override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            std::error_code ec;
            std::filesystem::remove(s.file_path, ec);
        }
        slots_.clear();
        used_bytes_ = 0;
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        Stats s{};
        s.disk = Usage{
            static_cast<int>(slots_.size()),
            used_bytes_,
            budget_bytes_,
            bytes_written_,
            bytes_read_,
            park_ops_,
            restore_ops_,
            skipped_parks_.load(std::memory_order_relaxed),
        };
        return s;
    }

  private:
    struct Slot {
        uint64_t id = 0;
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t payload_checksum = 0;
        uint64_t last_used_tick = 0;
        std::chrono::steady_clock::time_point last_mtime_touch{};
        std::shared_ptr<const Meta> meta;
    };

    struct LoadedEntry {
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t payload_checksum = 0;
        std::size_t payload_bytes = 0;
        uint64_t header_tick = 0;
        int64_t mtime_ticks = 0;
        Entry entry;
    };

    struct AdmissionPlan {
        std::vector<uint64_t> victim_ids;
        std::size_t replaced_bytes = 0;
        bool evicted_lru = false;
    };

    os::AlignedBuffer& ensure_io_buf_locked() {
        if (!io_buf_) io_buf_ = os::AlignedBuffer(k_io_slab_bytes, k_direct_align_bytes);
        return io_buf_;
    }

    std::filesystem::path entry_path(std::span<const int32_t> tokens) const {
        return dir_ / (os::hex_u64(fingerprint_.model_hash) + "_" +
                       os::hex_u64(hash_tokens(tokens)) + ".kv");
    }

    std::optional<AdmissionPlan> plan_admission_locked(const Entry& entry,
                                                       const std::filesystem::path& target,
                                                       std::size_t remaining_bytes,
                                                       uint64_t protected_id) const {
        AdmissionPlan plan{};
        std::vector<bool> planned(slots_.size(), false);
        std::size_t freed_bytes = 0;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.id == protected_id) continue;
            if (s.file_path == target) {
                plan.replaced_bytes = s.meta->payload_bytes;
                continue;
            }
            const auto& existing_tokens = s.meta->entry.tokens;
            const bool is_exact = existing_tokens == entry.tokens;
            const bool is_strict_prefix =
                existing_tokens.size() < entry.tokens.size() &&
                std::equal(existing_tokens.begin(), existing_tokens.end(), entry.tokens.begin());
            if (is_exact || is_strict_prefix) {
                planned[i] = true;
                plan.victim_ids.push_back(s.id);
                freed_bytes += s.meta->payload_bytes;
            }
        }
        while (used_bytes_ - plan.replaced_bytes - freed_bytes > remaining_bytes) {
            std::size_t best = slots_.size();
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (planned[i] || slots_[i].id == protected_id || slots_[i].file_path == target) {
                    continue;
                }
                if (best == slots_.size() ||
                    slots_[i].last_used_tick < slots_[best].last_used_tick) {
                    best = i;
                }
            }
            if (best == slots_.size()) return std::nullopt;
            planned[best] = true;
            plan.victim_ids.push_back(slots_[best].id);
            freed_bytes += slots_[best].meta->payload_bytes;
            plan.evicted_lru = true;
        }
        return plan;
    }

    void commit_victims_locked(const AdmissionPlan& plan) {
        for (uint64_t vid : plan.victim_ids) {
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].id == vid) {
                    erase_at_locked(i, true);
                    break;
                }
            }
        }
        if (plan.evicted_lru) {
            perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation");
        }
    }

    void erase_at_locked(std::size_t idx, bool unlink_file) {
        const std::size_t bytes = slots_[idx].meta ? slots_[idx].meta->payload_bytes : 0;
        const std::filesystem::path p = std::move(slots_[idx].file_path);
        slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(idx));
        used_bytes_ -= bytes;
        if (unlink_file) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }

    bool evict_lru_locked() {
        if (slots_.empty()) return false;
        std::size_t best = 0;
        for (std::size_t i = 1; i < slots_.size(); ++i) {
            if (slots_[i].last_used_tick < slots_[best].last_used_tick) best = i;
        }
        erase_at_locked(best, true);
        perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation");
        return true;
    }

    std::pair<InspectStatus, std::optional<LoadedEntry>> inspect_file(
        const std::filesystem::path& p) const {
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(p, ec);
        if (ec) return {InspectStatus::foreign, std::nullopt};
        if (file_bytes < k_header_bytes) return {InspectStatus::corrupt, std::nullopt};

        std::ifstream in(p, std::ios::binary);
        if (!in.is_open()) return {InspectStatus::foreign, std::nullopt};

        std::array<std::byte, k_header_bytes> raw_hdr{};
        in.read(reinterpret_cast<char*>(raw_hdr.data()),
                static_cast<std::streamsize>(raw_hdr.size()));
        if (!in.good()) return {InspectStatus::corrupt, std::nullopt};

        const DecodedHeader decoded = decode_header(raw_hdr);
        if (decoded.status == HeaderStatus::newer_version) {
            return {InspectStatus::foreign, std::nullopt};
        }
        if (decoded.status != HeaderStatus::ok) {
            return {InspectStatus::corrupt, std::nullopt};
        }
        const FileHeader& hdr = decoded.header;
        if (hdr.token_count > k_max_tokens ||
            hdr.drafter_context_count > k_max_drafter_context) {
            return {InspectStatus::corrupt, std::nullopt};
        }

        const uint64_t tok_bytes = hdr.token_count * sizeof(int32_t);
        const uint64_t draft_bytes = hdr.drafter_context_count * sizeof(int32_t);
        const uint64_t payload_offset = k_header_bytes + tok_bytes + draft_bytes;
        if (payload_offset > file_bytes || hdr.payload_bytes != file_bytes - payload_offset) {
            return {InspectStatus::corrupt, std::nullopt};
        }
        if (hdr.payload_bytes >
            static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return {InspectStatus::corrupt, std::nullopt};
        }

        Entry entry{};
        entry.tokens.resize(static_cast<std::size_t>(hdr.token_count));
        if (tok_bytes > 0) {
            in.read(reinterpret_cast<char*>(entry.tokens.data()),
                    static_cast<std::streamsize>(tok_bytes));
            if (!in.good()) return {InspectStatus::corrupt, std::nullopt};
        }
        entry.drafter_context.resize(static_cast<std::size_t>(hdr.drafter_context_count));
        if (draft_bytes > 0) {
            in.read(reinterpret_cast<char*>(entry.drafter_context.data()),
                    static_cast<std::streamsize>(draft_bytes));
            if (!in.good()) return {InspectStatus::corrupt, std::nullopt};
        }
        if (compute_meta_checksum(raw_hdr.data(), entry) != hdr.meta_checksum) {
            return {InspectStatus::corrupt, std::nullopt};
        }
        if (hdr.fingerprint != fingerprint_) {
            return {InspectStatus::foreign, std::nullopt};
        }

        const auto mtime = std::filesystem::last_write_time(p, ec);
        const int64_t mtime_ticks =
            ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());

        return {
            InspectStatus::ok,
            LoadedEntry{
                p,
                payload_offset,
                hdr.payload_checksum,
                static_cast<std::size_t>(hdr.payload_bytes),
                hdr.last_used_tick,
                mtime_ticks,
                std::move(entry),
            },
        };
    }

    void scan_existing() {
        std::error_code ec;
        std::vector<LoadedEntry> found;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::filesystem::path p = entry.path();
            const std::string name = p.filename().string();
            if (name.find(".tmp.") != std::string::npos) {
                std::filesystem::remove(p, ec);
                continue;
            }
            if (p.extension() != ".kv") continue;
            auto [status, item] = inspect_file(p);
            if (status == InspectStatus::corrupt) {
                std::error_code rm_ec;
                std::filesystem::remove(p, rm_ec);
                continue;
            }
            if (status == InspectStatus::ok && item.has_value()) {
                found.push_back(std::move(*item));
            }
        }

        std::sort(found.begin(), found.end(), [](const LoadedEntry& a, const LoadedEntry& b) {
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
            if (a.header_tick != b.header_tick) return a.header_tick < b.header_tick;
            return a.file_path.filename().string() < b.file_path.filename().string();
        });

        const auto scan_now = std::chrono::steady_clock::now();
        for (LoadedEntry& item : found) {
            const uint64_t id = next_id_++;
            const uint64_t tick = ++clock_;
            auto m = std::make_shared<const Meta>(Meta{
                id,
                std::move(item.entry),
                item.payload_bytes,
                Location::disk,
            });
            used_bytes_ += item.payload_bytes;
            slots_.push_back(Slot{id, std::move(item.file_path), item.payload_offset_bytes,
                                  item.payload_checksum, tick, scan_now, std::move(m)});
        }

        while (used_bytes_ > budget_bytes_) {
            if (!evict_lru_locked()) break;
        }
    }

    mutable std::mutex mu_;
    std::filesystem::path dir_;
    std::size_t budget_bytes_ = 0;
    Fingerprint fingerprint_{};
    int min_park_delta_tokens_ = 0;
    std::size_t min_park_tokens_ = 0;
    std::size_t used_bytes_ = 0;
    uint64_t bytes_written_ = 0;
    uint64_t bytes_read_ = 0;
    uint64_t park_ops_ = 0;
    uint64_t restore_ops_ = 0;
    std::atomic<uint64_t> skipped_parks_{0};
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
    os::AlignedBuffer io_buf_;
};

DiskStore& require_disk_store(Store& store, const char* fn) {
    auto* ds = dynamic_cast<DiskStore*>(&store);
    if (!ds) {
        throw std::invalid_argument(std::string(fn) + ": target store is not tier::disk::DiskStore");
    }
    return *ds;
}

}  // namespace

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint, int min_park_delta_tokens,
                            std::size_t min_park_tokens) {
    return std::make_unique<DiskStore>(dir, budget_bytes, fingerprint, min_park_delta_tokens,
                                       min_park_tokens);
}

std::optional<uint64_t> put(Store& store, Entry entry, std::span<const std::byte> blob,
                            uint64_t protected_id) {
    if (protected_id != 0) {
        return store.park_bytes_protected(std::move(entry), blob, protected_id);
    }
    return store.park_bytes(std::move(entry), blob);
}

std::optional<uint64_t> put_spans(Store& store, Entry entry,
                                  std::span<const std::span<const std::byte>> spans,
                                  uint64_t protected_id) {
    const std::size_t total = sum_span_bytes(spans, "tier::disk::put_spans");
    std::size_t idx = 0;
    return put_stream(
        store, std::move(entry), total,
        [&]() -> std::span<const std::byte> {
            while (idx < spans.size() && spans[idx].empty()) ++idx;
            if (idx >= spans.size()) return {};
            return spans[idx++];
        },
        protected_id);
}

std::optional<uint64_t> put_stream(Store& store, Entry entry, std::size_t payload_bytes,
                                   const ProduceChunkFn& produce, uint64_t protected_id) {
    return require_disk_store(store, "tier::disk::put_stream")
        .park_stream(std::move(entry), payload_bytes, produce, protected_id);
}

bool get(Store& store, uint64_t id, std::span<std::byte> out_blob) {
    return store.restore_bytes(id, out_blob);
}

bool get_spans(Store& store, uint64_t id, std::span<const std::span<std::byte>> out_spans) {
    const std::size_t total = sum_span_bytes(out_spans, "tier::disk::get_spans");
    std::size_t span_idx = 0;
    std::size_t span_off = 0;
    return get_stream(store, id, total, [&](std::span<const std::byte> chunk) {
        const std::byte* src = chunk.data();
        std::size_t rem = chunk.size();
        while (rem > 0) {
            while (span_idx < out_spans.size() && span_off >= out_spans[span_idx].size()) {
                ++span_idx;
                span_off = 0;
            }
            if (span_idx >= out_spans.size()) {
                throw std::logic_error("tier::disk::get_spans: output span cursor overrun");
            }
            std::span<std::byte> dst = out_spans[span_idx];
            const std::size_t take = std::min(rem, dst.size() - span_off);
            os::copy_stream(dst.data() + span_off, src, take);
            src += take;
            rem -= take;
            span_off += take;
        }
    });
}

bool get_stream(Store& store, uint64_t id, std::size_t expected_bytes,
                const ConsumeChunkFn& consume) {
    return require_disk_store(store, "tier::disk::get_stream")
        .restore_stream(id, expected_bytes, consume);
}

void evict(Store& store, uint64_t id) {
    store.remove(id);
}

}  // namespace seppia::tier::disk
