#include "core/host/os.h"

#include "core/host/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <malloc.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_stream_min_bytes = std::size_t{256} << 10;
constexpr std::size_t k_direct_align_min_bytes = 4096;

#if defined(__x86_64__) || defined(_M_X64)
bool detect_avx2() noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
[[gnu::noinline, gnu::target("avx2")]]
#endif
void copy_nt_avx2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
    const std::size_t head =
        (32u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 31u)) & 31u;
    if (head > 0) {
        std::memcpy(d, s, head);
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        d += 128;
        s += 128;
        n -= 128;
    }
    while (n >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
        d += 32;
        s += 32;
        n -= 32;
    }
    if (n > 0) std::memcpy(d, s, n);
    // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
    _mm_sfence();
}

void copy_nt_sse2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
    const std::size_t head =
        (16u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 15u)) & 15u;
    if (head > 0) {
        std::memcpy(d, s, head);
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 64) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
        d += 64;
        s += 64;
        n -= 64;
    }
    while (n >= 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), v);
        d += 16;
        s += 16;
        n -= 16;
    }
    if (n > 0) std::memcpy(d, s, n);
    // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
    _mm_sfence();
}
#endif

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
    return math::align_up(bytes, page_size_bytes());
}

std::size_t round_up_page_checked(std::size_t bytes) {
    const std::size_t pg = page_size_bytes();
    if (bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
    return (bytes + pg - 1) / pg * pg;
}
#endif

std::size_t ram_override_bytes() noexcept {
    const std::string raw = env_var("SEPPIA_HOST_RAM_MB");
    if (raw.empty()) return 0;
    char* end = nullptr;
    const long long mb = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != 0 || mb <= 0) return 0;
    return static_cast<std::size_t>(mb) << 20;
}

#if !defined(_WIN32) && !defined(__APPLE__)
struct ProcMemInfo {
    std::size_t total = 0;
    std::size_t available = 0;
};

ProcMemInfo read_proc_meminfo() noexcept {
    ProcMemInfo info;
    try {
        std::ifstream in("/proc/meminfo");
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("MemTotal:", 0) == 0) {
                info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
            }
            if (info.total > 0 && info.available > 0) break;
        }
    } catch (...) {
    }
    return info;
}
#endif

#ifdef _WIN32
// NT ProcessVmCounters (3) VM_COUNTERS_EX2 ABI layout (x64 sizeof == 112).
struct VmCountersEx2 {
    SIZE_T peak_virtual_size;
    SIZE_T virtual_size;
    ULONG page_fault_count;
    SIZE_T peak_working_set_size;
    SIZE_T working_set_size;
    SIZE_T quota_peak_paged_pool_usage;
    SIZE_T quota_paged_pool_usage;
    SIZE_T quota_peak_non_paged_pool_usage;
    SIZE_T quota_non_paged_pool_usage;
    SIZE_T pagefile_usage;
    SIZE_T peak_pagefile_usage;
    SIZE_T private_usage;
    SIZE_T private_working_set_size;
    ULONGLONG shared_commit_usage;
};
#if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(VmCountersEx2) == 112);
static_assert(offsetof(VmCountersEx2, working_set_size) == 32);
static_assert(offsetof(VmCountersEx2, private_working_set_size) == 96);
#endif

struct ProcessMemoryCountersEx {
    DWORD cb;
    DWORD page_fault_count;
    SIZE_T peak_working_set_size;
    SIZE_T working_set_size;
    SIZE_T quota_peak_paged_pool_usage;
    SIZE_T quota_paged_pool_usage;
    SIZE_T quota_peak_non_paged_pool_usage;
    SIZE_T quota_non_paged_pool_usage;
    SIZE_T pagefile_usage;
    SIZE_T peak_pagefile_usage;
    SIZE_T private_usage;
};

std::size_t query_reclaimable_ws_bytes() noexcept {
    constexpr std::size_t k_dll_allowance_bytes = std::size_t{64} << 20;
    auto reclaim_above = [](std::size_t ws, std::size_t priv) noexcept -> std::size_t {
        const std::size_t shared = ws > priv ? (ws - priv) : 0;
        return shared > k_dll_allowance_bytes ? (shared - k_dll_allowance_bytes) : 0;
    };
    using NtQueryInfoProcFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    static const NtQueryInfoProcFn nt_query = []() noexcept -> NtQueryInfoProcFn {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        return ntdll ? reinterpret_cast<NtQueryInfoProcFn>(
                           GetProcAddress(ntdll, "NtQueryInformationProcess"))
                     : nullptr;
    }();
    if (nt_query) {
        VmCountersEx2 vm{};
        ULONG ret_len = 0;
        const LONG status =
            nt_query(GetCurrentProcess(), 3UL, &vm, static_cast<ULONG>(sizeof(vm)), &ret_len);
        if (status >= 0 &&
            ret_len >= offsetof(VmCountersEx2, private_working_set_size) + sizeof(SIZE_T)) {
            return reclaim_above(vm.working_set_size, vm.private_working_set_size);
        }
    }
    using K32GetMemInfoFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
    static const K32GetMemInfoFn k32_mem = []() noexcept -> K32GetMemInfoFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<K32GetMemInfoFn>(GetProcAddress(k32, "K32GetProcessMemoryInfo"))
                   : nullptr;
    }();
    if (k32_mem) {
        ProcessMemoryCountersEx pmc{};
        pmc.cb = static_cast<DWORD>(sizeof(pmc));
        if (k32_mem(GetCurrentProcess(), &pmc, pmc.cb)) {
            return reclaim_above(pmc.working_set_size, pmc.private_usage);
        }
    }
    return 0;
}

std::string win_alloc_error(const char* fn, std::size_t bytes) {
    const DWORD err = GetLastError();
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    const std::uint64_t avail_commit =
        GlobalMemoryStatusEx(&st) ? static_cast<std::uint64_t>(st.ullAvailPageFile) : 0;
    return std::string(fn) + ": VirtualAlloc of " + std::to_string(bytes) +
           " bytes failed (win32 error " + std::to_string(err) +
           ", avail_commit=" + std::to_string(avail_commit) + ")";
}

HANDLE thread_overlapped_event() {
    struct ThreadEvent {
        HANDLE handle = nullptr;
        ~ThreadEvent() noexcept {
            if (handle) CloseHandle(handle);
        }
    };
    thread_local ThreadEvent ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    if (!ev.handle) ev.handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return ev.handle;
}

std::size_t read_overlapped(HANDLE h, const std::string& label, const char* tag,
                            std::size_t offset_bytes, void* dst, std::size_t req_bytes,
                            std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out) {
    HANDLE ev = thread_overlapped_event();
    if (!ev) throw std::runtime_error(label + ": CreateEventW failed");
    constexpr std::size_t k_max_win_read_bytes = std::size_t{64} << 20;
    std::size_t done = 0;
    while (done < expected_bytes) {
        const std::size_t req = std::min(req_bytes - done, k_max_win_read_bytes);
        ResetEvent(ev);
        OVERLAPPED ov{};
        const std::uint64_t pos = static_cast<std::uint64_t>(offset_bytes + done);
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent = ev;
        DWORD got = 0;
        // Pass nullptr for lpNumberOfBytesRead with async OVERLAPPED; GetOverlappedResult fetches it.
        const BOOL ok = ReadFile(h, static_cast<std::byte*>(dst) + done, static_cast<DWORD>(req),
                                 nullptr, &ov);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        if (ok || err == ERROR_IO_PENDING) {
            err = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
        }
        if (err != ERROR_SUCCESS) {
            if (err == ERROR_HANDLE_EOF && done + got >= expected_bytes) {
                done += got;
                break;
            }
            if (err == ERROR_INVALID_PARAMETER && invalid_param_out) {
                *invalid_param_out = true;
                return done;
            }
            throw std::runtime_error(label + ": ReadFile " + tag + " failed (win32 error " +
                                     std::to_string(err) + ")");
        }
        if (got == 0) throw std::runtime_error(label + ": unexpected short read in " + tag);
        done += got;
        if (align > 0 && done < expected_bytes && (done & (align - 1)) != 0) return done;
    }
    return done;
}
#endif

}  // namespace

struct MappedFile::DirectState {
    std::once_flag open_once;
    std::atomic<std::size_t> align_bytes{0};
#ifdef _WIN32
    std::once_flag cached_open_once;
    void* direct_handle = nullptr;
    void* cached_handle = nullptr;
    std::once_flag cache_once;
    bool warm_cached = false;
#else
    int direct_fd = -1;
#ifdef __linux__
    std::once_flag cached_open_once;
    int cached_fd = -1;
    std::once_flag cache_fit_once;
    bool cold_use_cached = false;
#endif
#endif
    ~DirectState() noexcept {
#ifdef _WIN32
        if (direct_handle && direct_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(direct_handle));
        }
        if (cached_handle && cached_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(cached_handle));
        }
#else
        if (direct_fd >= 0) ::close(direct_fd);
#ifdef __linux__
        if (cached_fd >= 0) ::close(cached_fd);
#endif
#endif
    }
};

MappedFile::MappedFile() noexcept = default;

MappedFile::MappedFile(const fs::path& path, bool populate) : path_(path) {
    auto direct = std::make_unique<DirectState>();
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(path.string() + ": cannot open (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        GetFileType(file) != FILE_TYPE_DISK) {
        CloseHandle(file);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        throw std::runtime_error(path.string() + ": cannot stat (win32 error " +
                                 std::to_string(err) + ")");
    }
    size_ = static_cast<std::size_t>(li.QuadPart);
    if (size_ == 0) {
        CloseHandle(file);
        return;
    }
    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        size_ = 0;
        throw std::runtime_error(path.string() + ": CreateFileMappingW failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    if (!view) {
        size_ = 0;
        throw std::runtime_error(path.string() + ": MapViewOfFile failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    data_ = static_cast<const std::byte*>(view);
    if (populate) advise_willneed();
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd);
        return;
    }
    int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
    if (populate) flags |= MAP_POPULATE;
#else
    (void)populate;
#endif
    void* view = ::mmap(nullptr, size_, PROT_READ, flags, fd, 0);
#if defined(MAP_POPULATE)
    if (view == MAP_FAILED && (flags & MAP_POPULATE) != 0) {
        view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    }
#endif
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        size_ = 0;
        throw std::runtime_error(path.string() + ": mmap failed: " + std::strerror(err));
    }
    data_ = static_cast<const std::byte*>(view);
#endif
    direct_ = std::move(direct);
}

MappedFile::~MappedFile() noexcept { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      direct_(std::move(other.direct_)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        direct_ = std::move(other.direct_);
    }
    return *this;
}

void MappedFile::close() noexcept {
    direct_.reset();
    if (data_ != nullptr) {
#ifdef _WIN32
        (void)UnmapViewOfFile(data_);
#else
        ::munmap(const_cast<std::byte*>(data_), size_);
#endif
        data_ = nullptr;
    }
    size_ = 0;
    path_.clear();
}

void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
#else
    (void)ptr;
#endif
}

void advise_willneed_range(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<std::byte*>(ptr);
    entry.NumberOfBytes = bytes;
    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
    const std::size_t page = page_size_bytes();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t begin = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    const std::size_t len = math::align_up(static_cast<std::size_t>(addr - begin) + bytes, page);
    ::madvise(reinterpret_cast<void*>(begin), len, MADV_WILLNEED);
#endif
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
    if (data_ != nullptr && size_ > 0) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
    }
#endif
}

void MappedFile::advise_willneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
    advise_willneed_range(data_ + offset, len);
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    if (offset == 0 && bytes == 0) trim_working_set(std::size_t{256} << 20);
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t begin = round_up_page(offset);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
    }
#endif
}

void MappedFile::advise_dontneed_range(const std::byte* ptr, std::size_t bytes) const noexcept {
    if (size_ == 0) return;
    if (ptr == nullptr) {
        advise_dontneed();
        return;
    }
    if (ptr < data_ || ptr >= data_ + size_) return;
    advise_dontneed(static_cast<std::size_t>(ptr - data_), bytes);
}

void MappedFile::evict_cache(std::size_t offset, std::size_t length) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t raw_len =
        (length == 0 || length > size_ - offset) ? (size_ - offset) : length;
    const std::size_t page = page_size_bytes();
    if (page == 0 || offset > std::numeric_limits<std::size_t>::max() - (page - 1)) return;
    const std::size_t begin = math::align_up(offset, page);
    const std::size_t end = ((offset + raw_len) / page) * page;
    if (begin >= end) return;
#ifdef _WIN32
    (void)::VirtualUnlock(const_cast<std::byte*>(data_) + begin, end - begin);
#else
    (void)::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#if defined(__linux__) || defined(POSIX_FADV_DONTNEED)
    if (!path_.empty()) {
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            constexpr auto k_max_off =
                static_cast<std::size_t>(std::numeric_limits<off_t>::max());
            if (begin <= k_max_off) {
                const std::size_t len = std::min(end - begin, k_max_off - begin);
                (void)::posix_fadvise(fd, static_cast<off_t>(begin), static_cast<off_t>(len),
                                      POSIX_FADV_DONTNEED);
            }
            (void)::close(fd);
        }
    }
#endif
#endif
}

std::optional<std::size_t> MappedFile::offset_of(const void* ptr,
                                                 std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || !ptr) return std::nullopt;
    const auto base = reinterpret_cast<std::uintptr_t>(data_);
    const auto p = reinterpret_cast<std::uintptr_t>(ptr);
    if (p < base) return std::nullopt;
    const std::size_t off = static_cast<std::size_t>(p - base);
    if (off > size_ || bytes > size_ - off) return std::nullopt;
    return off;
}

bool MappedFile::is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || offset_bytes >= size_) return false;
#ifdef _WIN32
    (void)offset_bytes;
    (void)bytes;
    if (!direct_) return false;
    if (size_ < k_stream_min_bytes) return true;
    std::call_once(direct_->cache_once, [&] {
        try {
            const std::size_t probe_off = size_ / 2;
            const std::size_t probe_bytes =
                std::min<std::size_t>(std::size_t{1} << 20, size_ - probe_off);
            std::vector<std::byte> scratch(probe_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            std::memcpy(scratch.data(), data_ + probe_off, probe_bytes);
            volatile std::uint64_t sink = 0;
            std::uint64_t acc = 0;
            for (std::size_t i = 0; i < probe_bytes; i += 4096) {
                acc ^= static_cast<std::uint64_t>(scratch[i]);
            }
            sink = acc;
            (void)sink;
            const auto elapsed_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            direct_->warm_cached = elapsed_ns * (std::size_t{1} << 20) < 250000ULL * probe_bytes;
        } catch (...) {
            direct_->warm_cached = false;
        }
    });
    return direct_->warm_cached;
#elif defined(__linux__)
    const std::size_t len =
        (bytes == 0 || bytes > size_ - offset_bytes) ? (size_ - offset_bytes) : bytes;
    const std::size_t pg = page_size_bytes();
    const std::size_t first_pg = offset_bytes / pg;
    const std::size_t last_pg = (offset_bytes + len - 1) / pg;
    const std::size_t total_pgs = last_pg - first_pg + 1;
    constexpr std::size_t k_samples = 16;
    if (total_pgs <= k_samples) {
        unsigned char vec[k_samples] = {};
        if (::mincore(const_cast<std::byte*>(data_) + first_pg * pg, total_pgs * pg, vec) != 0) {
            return true;
        }
        std::size_t resident = 0;
        for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
        return resident * 2 >= total_pgs;
    }
    std::size_t resident = 0;
    for (std::size_t i = 0; i < k_samples; ++i) {
        const std::size_t p = first_pg + (i * (total_pgs - 1)) / (k_samples - 1);
        unsigned char v = 0;
        if (::mincore(const_cast<std::byte*>(data_) + p * pg, pg, &v) != 0) return true;
        resident += (v & 1u);
    }
    return resident * 2 >= k_samples;
#else
    (void)offset_bytes;
    (void)bytes;
    return true;
#endif
}

std::size_t MappedFile::direct_align_bytes() const noexcept {
    if (!direct_ || size_ == 0 || path_.empty()) return 0;
    std::call_once(direct_->open_once, [&] {
#ifdef _WIN32
        HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            std::size_t align = k_direct_align_min_bytes;
            FILE_STORAGE_INFO storage{};
            if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
                storage.LogicalBytesPerSector > align) {
                const std::size_t sector = static_cast<std::size_t>(storage.LogicalBytesPerSector);
                if ((sector & (sector - 1)) == 0) align = sector;
            }
            direct_->direct_handle = h;
            direct_->align_bytes.store(align, std::memory_order_release);
        }
#elif defined(O_DIRECT)
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) {
            direct_->direct_fd = fd;
            direct_->align_bytes.store(k_direct_align_min_bytes, std::memory_order_release);
        }
#endif
    });
    return direct_->align_bytes.load(std::memory_order_acquire);
}

void MappedFile::read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                             std::size_t aligned_bytes) const {
    if (aligned_bytes == 0) return;
    if (!aligned_dst) throw std::invalid_argument("MappedFile::read_direct: null dst");
    if (!data_ || size_ == 0 || aligned_offset_bytes >= size_) {
        throw std::out_of_range("MappedFile::read_direct: offset past end");
    }

    const std::size_t expected = std::min(aligned_bytes, size_ - aligned_offset_bytes);
    auto fallback_copy = [&](std::size_t done) {
        if (done < expected) {
            copy_stream(static_cast<std::byte*>(aligned_dst) + done,
                        data_ + aligned_offset_bytes + done, expected - done);
        }
    };

    const std::size_t align = direct_align_bytes();
    if (align == 0 || (aligned_offset_bytes & (align - 1)) != 0 ||
        (aligned_bytes & (align - 1)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(aligned_dst) & (align - 1)) != 0) {
        fallback_copy(0);
        return;
    }

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
    if (!h || h == INVALID_HANDLE_VALUE) {
        fallback_copy(0);
        return;
    }
    bool invalid_param = false;
    const std::size_t done =
        read_overlapped(h, path_.string(), "NO_BUFFERING", aligned_offset_bytes, aligned_dst,
                        aligned_bytes, expected, align, &invalid_param);
    if (invalid_param) direct_->align_bytes.store(0, std::memory_order_release);
    if (invalid_param || done < expected) fallback_copy(done);
#else
    const int fd = direct_->direct_fd;
    if (fd < 0) {
        fallback_copy(0);
        return;
    }
    const std::size_t max_req = std::size_t{0x7ffff000ULL} & ~(align - 1);
    std::size_t done = 0;
    while (done < expected) {
        const std::size_t req = std::min(aligned_bytes - done, max_req);
        const ssize_t n = ::pread(fd, static_cast<std::byte*>(aligned_dst) + done, req,
                                  static_cast<off_t>(aligned_offset_bytes + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done < expected && (done & (align - 1)) != 0) {
                fallback_copy(done);
                return;
            }
            continue;
        }
        if (n == 0) throw std::runtime_error(path_.string() + ": unexpected EOF in read_direct");
        if (errno == EINTR) continue;
        if (errno == EINVAL) {
            direct_->align_bytes.store(0, std::memory_order_release);
            fallback_copy(done);
            return;
        }
        throw std::runtime_error(path_.string() + ": pread O_DIRECT failed: " +
                                 std::strerror(errno));
    }
#endif
}

bool MappedFile::prefers_cached_read() const noexcept {
#if defined(_WIN32) || defined(__linux__)
    return direct_ && size_ > 0 && !path_.empty();
#else
    return false;
#endif
}

bool MappedFile::prefers_cached_read_cold() const noexcept {
#ifdef __linux__
    if (!direct_ || size_ == 0 || path_.empty()) return false;
    std::call_once(direct_->cache_fit_once, [&] {
        const HostMemInfo mem = host_mem_info();
        if (mem.total_bytes == 0) {
            direct_->cold_use_cached = false;
            return;
        }
        const std::size_t headroom =
            std::clamp(mem.total_bytes / 8, std::size_t{2} << 30, std::size_t{8} << 30);
        const std::size_t avail = mem.effective_available_bytes();
        direct_->cold_use_cached = avail > headroom && size_ <= (avail - headroom);
    });
    return direct_->cold_use_cached;
#else
    return false;
#endif
}

void MappedFile::read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const {
    if (bytes == 0) return;
    if (!dst) throw std::invalid_argument("MappedFile::read_cached: null dst");
    if (!data_ || size_ == 0 || offset_bytes > size_ || bytes > size_ - offset_bytes) {
        throw std::out_of_range("MappedFile::read_cached: range past end");
    }
#ifdef _WIN32
    if (direct_ && !path_.empty()) {
        std::call_once(direct_->cached_open_once, [&] {
            HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (h != INVALID_HANDLE_VALUE) direct_->cached_handle = h;
        });
        HANDLE h = static_cast<HANDLE>(direct_->cached_handle);
        if (h && h != INVALID_HANDLE_VALUE) {
            (void)read_overlapped(h, path_.string(), "SEQUENTIAL_SCAN", offset_bytes, dst, bytes,
                                  bytes, 0, nullptr);
            return;
        }
    }
#elif defined(__linux__)
    if (direct_ && !path_.empty()) {
        std::call_once(direct_->cached_open_once, [&] {
            const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                direct_->cached_fd = fd;
            }
        });
        const int fd = direct_->cached_fd;
        if (fd >= 0) {
            auto* out = static_cast<std::byte*>(dst);
            std::size_t rem = bytes;
            std::size_t off = offset_bytes;
            while (rem > 0) {
                const std::size_t want = std::min<std::size_t>(rem, std::size_t{1} << 30);
                const ssize_t got = ::pread(fd, out, want, static_cast<off_t>(off));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error(path_.string() + ": pread cached failed: " +
                                             std::strerror(errno));
                }
                if (got == 0) {
                    throw std::runtime_error(path_.string() + ": unexpected EOF in read_cached");
                }
                out += got;
                off += static_cast<std::size_t>(got);
                rem -= static_cast<std::size_t>(got);
            }
            return;
        }
    }
#endif
    copy_stream(dst, data_ + offset_bytes, bytes);
}

template <class Out>
Out read_stream(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path.string() + ": cannot open");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error(path.string() + ": cannot determine size");
    Out out(static_cast<std::size_t>(sz), typename Out::value_type{});
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(path.string() + ": read failed");
    }
    return out;
}

std::vector<std::byte> read_file(const fs::path& path) {
    return read_stream<std::vector<std::byte>>(path);
}

std::string read_text(const fs::path& path) { return read_stream<std::string>(path); }

FileHandle open_readonly(const fs::path& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("os::open_readonly: cannot open " + path.string() +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    return reinterpret_cast<FileHandle>(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("os::open_readonly: cannot open " + path.string() + ": " +
                                 std::strerror(errno));
    }
    return static_cast<FileHandle>(fd);
#endif
}

void close_file(FileHandle handle) noexcept {
    if (handle == k_invalid_file) return;
#ifdef _WIN32
    (void)CloseHandle(reinterpret_cast<HANDLE>(handle));
#else
    (void)::close(static_cast<int>(handle));
#endif
}

void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst) {
    if (size_bytes == 0) return;
    if (handle == k_invalid_file || dst == nullptr) {
        throw std::invalid_argument("os::pread_all: invalid handle or destination");
    }
#ifdef _WIN32
    HANDLE file = reinterpret_cast<HANDLE>(handle);
    const std::size_t done =
        read_overlapped(file, "os::pread_all", "OVERLAPPED", static_cast<std::size_t>(offset_bytes),
                        dst, size_bytes, size_bytes, 0, nullptr);
    if (done < size_bytes) throw std::runtime_error("os::pread_all: unexpected EOF");
#else
    const int fd = static_cast<int>(handle);
    while (size_bytes > 0) {
        const std::size_t want = std::min<std::size_t>(size_bytes, std::size_t{1} << 30);
        const ssize_t got = ::pread(fd, dst, want, static_cast<off_t>(offset_bytes));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("os::pread_all: pread failed: ") +
                                     std::strerror(errno));
        }
        if (got == 0) throw std::runtime_error("os::pread_all: unexpected EOF");
        dst += got;
        offset_bytes += static_cast<uint64_t>(got);
        size_bytes -= static_cast<std::size_t>(got);
    }
#endif
}

void atomic_replace(const fs::path& tmp, const fs::path& final_path,
                    bool accept_existing_on_race) {
#ifdef _WIN32
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (::MoveFileExW(tmp.c_str(), final_path.c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return;
        }
        err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
        if (attempt + 1 < 4) ::Sleep(static_cast<DWORD>(25 * (attempt + 1)));
    }
    std::error_code ec;
    const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION ||
                          err == ERROR_ALREADY_EXISTS;
    if (accept_existing_on_race && race_err && fs::is_regular_file(final_path, ec) &&
        fs::file_size(final_path, ec) >= 8 && !ec) {
        fs::remove(tmp, ec);
        return;
    }
    throw std::runtime_error(tmp.string() + ": MoveFileExW failed (win32 error " +
                             std::to_string(err) + ")");
#else
    (void)accept_existing_on_race;
    std::error_code ec;
    fs::rename(tmp, final_path, ec);
    if (ec) throw std::runtime_error(tmp.string() + ": rename failed: " + ec.message());
#endif
}

void* open_library(std::initializer_list<const char*> names) noexcept {
    for (const char* name : names) {
        if (!name || !*name) continue;
#ifdef _WIN32
        if (HMODULE lib = LoadLibraryA(name)) return reinterpret_cast<void*>(lib);
#else
        if (void* lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL)) return lib;
#endif
    }
    return nullptr;
}

void* library_symbol(void* lib, const char* symbol) noexcept {
    if (!lib || !symbol || !*symbol) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), symbol));
#else
    return ::dlsym(lib, symbol);
#endif
}

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_aligned: size must be nonzero");
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("os::alloc_aligned: align_bytes must be a power of two");
    }
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, align_bytes);
    if (!ptr) throw std::bad_alloc();
    return ptr;
#else
    const std::size_t align = std::max(align_bytes, sizeof(void*));
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, align, bytes) != 0 || ptr == nullptr) throw std::bad_alloc();
    return ptr;
#endif
}

void free_aligned(void* ptr) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

AlignedBuffer::AlignedBuffer(std::size_t bytes, std::size_t align_bytes)
    : bytes_(bytes), align_bytes_(align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("os::AlignedBuffer: align_bytes must be a power of two");
    }
    if (bytes > 0) {
        data_ = static_cast<std::byte*>(alloc_aligned(bytes, align_bytes));
    }
}

AlignedBuffer::~AlignedBuffer() noexcept { reset(); }

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      align_bytes_(other.align_bytes_) {}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        align_bytes_ = other.align_bytes_;
    }
    return *this;
}

void AlignedBuffer::reset() noexcept {
    if (data_ != nullptr) {
        free_aligned(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
}

void* alloc_host(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_host: size must be nonzero");
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!ptr) throw std::runtime_error(win_alloc_error("os::alloc_host", bytes));
    return ptr;
#else
    const std::size_t mapped = round_up_page_checked(bytes);
    void* ptr = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("os::alloc_host: mmap of " + std::to_string(mapped) +
                                 " bytes failed");
    }
#ifdef MADV_NOHUGEPAGE
    // Explicit opt-out prevents Linux THP compaction stalls under [madvise] and [always].
    ::madvise(ptr, mapped, MADV_NOHUGEPAGE);
#endif
    return ptr;
#endif
}

void* alloc_host_huge(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_host_huge: size must be nonzero");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::size_t k_huge_bytes = std::size_t{2} << 20;
    const std::size_t mapped = round_up_page_checked(bytes);
    if (mapped < k_huge_bytes || mapped > std::numeric_limits<std::size_t>::max() - k_huge_bytes) {
        return alloc_host(mapped);
    }
    const std::size_t span = mapped + k_huge_bytes;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return alloc_host(mapped);
    const auto base = reinterpret_cast<std::uintptr_t>(raw);
    const auto start = (base + k_huge_bytes - 1) & ~(std::uintptr_t{k_huge_bytes} - 1);
    if (start > base) ::munmap(raw, start - base);
    if (base + span > start + mapped) {
        ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
    }
    void* ptr = reinterpret_cast<void*>(start);
    // 2 MiB THP reduces cudaHostRegister pin_user_pages + IOMMU entries 512x vs MADV_NOHUGEPAGE.
    ::madvise(ptr, mapped, MADV_HUGEPAGE);
    return ptr;
#else
    return alloc_host(bytes);
#endif
}

void free_host(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    (void)bytes;
    (void)VirtualFree(ptr, 0, MEM_RELEASE);
#else
    if (bytes == 0) return;
    ::munmap(ptr, round_up_page(bytes));
#endif
}

void* reserve_host(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::reserve_host: size must be nonzero");
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!ptr) throw std::runtime_error(win_alloc_error("os::reserve_host", bytes));
    return ptr;
#else
    return alloc_host(bytes);
#endif
}

void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes) {
    if (!base || bytes == 0) return;
#ifdef _WIN32
    const std::size_t pg = page_size_bytes();
    const std::size_t start = (offset_bytes / pg) * pg;
    if (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes) throw std::bad_alloc();
    const std::size_t raw_end = offset_bytes + bytes;
    if (raw_end > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
    const std::size_t end = ((raw_end + pg - 1) / pg) * pg;
    if (!VirtualAlloc(static_cast<std::byte*>(base) + start, end - start, MEM_COMMIT,
                      PAGE_READWRITE)) {
        throw std::runtime_error(win_alloc_error("os::commit_host", end - start));
    }
#else
    (void)base;
    (void)offset_bytes;
    (void)bytes;
#endif
}

void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept {
    if (!base || bytes == 0) return;
    const std::size_t pg = page_size_bytes();
    if (offset_bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) return;
    const std::size_t begin = ((offset_bytes + pg - 1) / pg) * pg;
    const std::size_t raw_end = (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes)
                                    ? std::numeric_limits<std::size_t>::max()
                                    : (offset_bytes + bytes);
    const std::size_t end = (raw_end / pg) * pg;
    if (begin >= end) return;
#ifdef _WIN32
    (void)VirtualFree(static_cast<std::byte*>(base) + begin, end - begin, MEM_DECOMMIT);
#else
    (void)::madvise(static_cast<std::byte*>(base) + begin, end - begin, MADV_DONTNEED);
#endif
}

void release_host(void* ptr, std::size_t bytes) noexcept { free_host(ptr, bytes); }

void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept {
    if (bytes == 0 || dst == src) return;
    if (bytes < k_stream_min_bytes) {
        std::memcpy(dst, src, bytes);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = detect_avx2();
    auto* d = static_cast<std::byte*>(dst);
    const auto* s = static_cast<const std::byte*>(src);
    if (has_avx2) copy_nt_avx2(d, s, bytes);
    else copy_nt_sse2(d, s, bytes);
#else
    std::memcpy(dst, src, bytes);
#endif
}

std::size_t page_size_bytes() noexcept {
    static const std::size_t pg = [] {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t{4096};
#else
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t{4096};
#endif
    }();
    return pg;
}

HostMemInfo host_mem_info() noexcept {
    HostMemInfo info{};
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.total_bytes = static_cast<std::size_t>(st.ullTotalPhys);
        info.commit_available_bytes = static_cast<std::size_t>(st.ullAvailPageFile);
        const std::size_t raw_avail = static_cast<std::size_t>(st.ullAvailPhys);
        const std::size_t reclaim = query_reclaimable_ws_bytes();
        const std::size_t capped_reclaim =
            info.total_bytes > raw_avail ? std::min(reclaim, info.total_bytes - raw_avail) : 0;
        info.reclaimable_ws_bytes = capped_reclaim;
        info.available_bytes = raw_avail + capped_reclaim;
    }
#elif defined(__APPLE__)
    uint64_t mem = 0;
    std::size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        info.total_bytes = static_cast<std::size_t>(mem);
    }
    vm_size_t pg = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    if (host_page_size(host, &pg) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
            KERN_SUCCESS) {
        const uint64_t pages = static_cast<uint64_t>(vm.free_count) +
                               static_cast<uint64_t>(vm.inactive_count) +
                               static_cast<uint64_t>(vm.speculative_count);
        info.available_bytes = static_cast<std::size_t>(pages * static_cast<uint64_t>(pg));
        info.commit_available_bytes = info.available_bytes;
    }
#else
    const ProcMemInfo lm = read_proc_meminfo();
    info.total_bytes = lm.total;
    info.available_bytes = lm.available;
    info.commit_available_bytes = lm.available;
    info.reclaimable_ws_bytes = 0;
#endif
    if (const std::size_t over = ram_override_bytes(); over > 0) {
        info.total_bytes = over;
        info.available_bytes = info.available_bytes > 0 ? std::min(info.available_bytes, over) : over;
        info.commit_available_bytes =
            info.commit_available_bytes > 0 ? std::min(info.commit_available_bytes, over) : over;
        info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
    }
    return info;
}

std::size_t host_pin_limit_bytes() noexcept {
    if (const std::string raw = env_var("SEPPIA_HOST_PIN_LIMIT_MB"); !raw.empty()) {
        char* end = nullptr;
        const long long mb = std::strtoll(raw.c_str(), &end, 10);
        if (end != raw.c_str() && *end == 0) {
            if (mb <= 0) return 0;
            constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
            if (static_cast<std::size_t>(mb) >= k_max_mb) {
                return std::numeric_limits<std::size_t>::max();
            }
            return static_cast<std::size_t>(mb) << 20;
        }
    }
    const std::size_t total = ram_total_bytes();
    if (total == 0) return std::numeric_limits<std::size_t>::max();
    constexpr std::size_t k_os_reserve_bytes = std::size_t{4} << 30;
#ifdef _WIN32
    // WDDM pins share the 50% physical RAM non-paged / GPU lock ceiling.
    return total > k_os_reserve_bytes ? std::min(total / 2, total - k_os_reserve_bytes) : total / 2;
#else
    return total > k_os_reserve_bytes ? std::min((total / 4) * 3, total - k_os_reserve_bytes)
                                      : total / 2;
#endif
}

std::size_t host_pin_headroom_bytes() noexcept {
    const std::size_t total = ram_total_bytes();
    if (total == 0) return 0;
    constexpr std::size_t k_small_host_bytes = std::size_t{4} << 30;
    if (total < k_small_host_bytes) return total / 4;
#ifdef _WIN32
    return std::clamp(total / 8, std::size_t{2} << 30, std::size_t{4} << 30);
#else
    return std::clamp(total / 16, std::size_t{1} << 30, std::size_t{2} << 30);
#endif
}

void trim_working_set(std::size_t min_reclaimable_bytes) noexcept {
#ifdef _WIN32
    if (min_reclaimable_bytes > 0 && query_reclaimable_ws_bytes() < min_reclaimable_bytes) return;
    (void)::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1),
                                     static_cast<SIZE_T>(-1));
#else
    (void)min_reclaimable_bytes;
#endif
}

bool within_pin_limit(std::size_t bytes) noexcept { return bytes <= host_pin_limit_bytes(); }

std::size_t ram_total_bytes() noexcept { return host_mem_info().total_bytes; }

std::size_t ram_available_bytes() noexcept { return host_mem_info().available_bytes; }

bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept {
    if (bytes == 0) return false;
    const HostMemInfo mem = host_mem_info();
    if (mem.total_bytes == 0) return true;
    const std::size_t avail = mem.effective_available_bytes();
    return bytes <= avail && (avail - bytes) >= headroom_bytes;
}

bool is_tty(int fd) noexcept {
    if (fd < 0) return false;
#ifdef _WIN32
    return ::_isatty(fd) != 0;
#else
    return ::isatty(fd) != 0;
#endif
}

bool is_tty_stdout() noexcept {
#ifdef _WIN32
    return is_tty(::_fileno(stdout));
#else
    return is_tty(STDOUT_FILENO);
#endif
}

fs::path home_dir() {
    if (const std::string home = env_var("HOME"); !home.empty()) return fs::path(home);
#ifdef _WIN32
    if (const std::string prof = env_var("USERPROFILE"); !prof.empty()) {
        return fs::path(prof);
    }
    const std::string drive = env_var("HOMEDRIVE");
    const std::string path = env_var("HOMEPATH");
    if (!drive.empty() && !path.empty()) return fs::path(drive + path);
#endif
    return {};
}

std::string env_var(const char* name) {
    if (!name || !*name) return {};
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
    if (!name || !*name) return;
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

void unset_env(const char* name) {
    if (!name || !*name) return;
#ifdef _WIN32
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

uint64_t process_id() noexcept {
#ifdef _WIN32
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

uint64_t random_seed() noexcept {
    static const uint64_t base = []() noexcept {
        uint64_t s =
            process_id() ^
            static_cast<uint64_t>(
                std::chrono::high_resolution_clock::now().time_since_epoch().count());
        try {
            std::random_device rd;
            const uint64_t hi = static_cast<uint64_t>(rd());
            const uint64_t lo = static_cast<uint64_t>(rd());
            s ^= (hi << 32) ^ lo;
        } catch (...) {
        }
        return math::splitmix64(s);
    }();
    static std::atomic<uint64_t> seq{0};
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t t =
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    return math::splitmix64(base ^ math::splitmix64(n) ^ math::splitmix64(t));
}

std::string hex_u64(uint64_t value) {
    char buf[17]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

std::string local_time_hms_ms() {
    const auto now = std::chrono::system_clock::now();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                                tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

fs::path unique_temp_path(const fs::path& target) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    return target.string() + ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag);
}

}  // namespace seppia::os
