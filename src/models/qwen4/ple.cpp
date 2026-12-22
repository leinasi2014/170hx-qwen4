#include "models/qwen4/ple.h"

#include "core/host/check.h"
#include "core/host/gguf.h"
#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/perf.h"

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#include <sys/vfs.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_splitmix_m1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t k_splitmix_m2 = 0x94D049BB133111EBULL;
constexpr uint64_t k_prime_stride = 10007ULL;
constexpr std::size_t k_table_ram_headroom_bytes = std::size_t{4} << 30;
constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;
constexpr uint64_t k_max_ple_rows =
    static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;

std::atomic<const PleUvaBackend*> g_default_uva_backend{nullptr};

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const checkpoint::Bundle& bundle, std::string_view name,
                                      bool allow_negative) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        SEPPIA_CHECK((raw.size() % sizeof(int64_t)) == 0,
                     "ple: unaligned i64 tensor " + std::string(name));
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            SEPPIA_CHECK(allow_negative || v >= 0,
                         "ple: negative integer in " + std::string(name));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        SEPPIA_CHECK((raw.size() % sizeof(int32_t)) == 0,
                     "ple: unaligned i32 tensor " + std::string(name));
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            SEPPIA_CHECK(allow_negative || v >= 0,
                         "ple: negative integer in " + std::string(name));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

std::vector<uint64_t> gguf_u64_array(const gguf::File& file, std::string_view key,
                                     bool allow_negative, bool* present = nullptr) {
    std::vector<uint64_t> out;
    const bool has_key = (file.find_kv(key) != nullptr);
    if (present != nullptr) *present = has_key;
    if (!has_key) return out;
    const gguf::Array* arr = file.kv_array(key);
    SEPPIA_CHECK(arr != nullptr, "ple: expected GGUF array for " + std::string(key));
    if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr->data)) {
        out = *v;
    } else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int64_t x : *v) {
            SEPPIA_CHECK(allow_negative || x >= 0,
                         "ple: negative integer in " + std::string(key));
            out.push_back(static_cast<uint64_t>(x));
        }
    } else if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.assign(v->begin(), v->end());
    } else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int32_t x : *v) {
            SEPPIA_CHECK(allow_negative || x >= 0,
                         "ple: negative integer in " + std::string(key));
            out.push_back(static_cast<uint64_t>(x));
        }
    } else {
        throw std::runtime_error("ple: unsupported GGUF array type for " + std::string(key));
    }
    return out;
}

void validate_ple_params(const PleParams& p) {
    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.heads_per_ngram > 0 && p.heads_per_ngram <= k_max_ple_heads,
                 "ple: invalid heads_per_ngram");
    const int64_t expected_heads =
        static_cast<int64_t>(p.ngram_size - 1) * static_cast<int64_t>(p.heads_per_ngram);
    SEPPIA_CHECK(p.n_heads > 0 && p.n_heads <= k_max_ple_heads &&
                     static_cast<int64_t>(p.n_heads) == expected_heads,
                 "ple: invalid n_heads");
    SEPPIA_CHECK(p.head_dim > 0 && p.embed_dim > 0 &&
                     static_cast<int64_t>(p.head_dim) * static_cast<int64_t>(p.n_heads) ==
                         static_cast<int64_t>(p.embed_dim),
                 "ple: invalid head_dim or embed_dim");
    for (int h = 0; h < p.n_heads; ++h) {
        const uint64_t off = p.head_offsets[static_cast<std::size_t>(h)];
        const uint64_t voc = p.head_vocab_sizes[static_cast<std::size_t>(h)];
        SEPPIA_CHECK(voc > 0, "ple: head vocab size must be positive");
        SEPPIA_CHECK(voc <= k_max_ple_rows && off <= k_max_ple_rows - voc,
                     "ple: head row interval exceeds int32 range");
    }
}

void apply_checked_head_layout(PleParams& p, std::span<const uint64_t> offs,
                               std::span<const uint64_t> vocs) {
    SEPPIA_CHECK(offs.size() >= static_cast<std::size_t>(p.n_heads) &&
                     vocs.size() >= static_cast<std::size_t>(p.n_heads),
                 "ple: head offset/vocab metadata shorter than n_heads");
    uint64_t max_end = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        const uint64_t off = offs[static_cast<std::size_t>(h)];
        const uint64_t voc = vocs[static_cast<std::size_t>(h)];
        SEPPIA_CHECK(voc > 0, "ple: head vocab size must be positive");
        SEPPIA_CHECK(voc <= k_max_ple_rows, "ple: head vocab size exceeds int32 row range");
        SEPPIA_CHECK(off <= k_max_ple_rows - voc,
                     "ple: head offset + vocab size overflows int32 row range");
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(off);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(voc);
        max_end = std::max(max_end, off + voc);
    }
    p.total_rows = max_end;
}

void advise_random_range(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#if !defined(_WIN32) && defined(MADV_RANDOM)
    const std::size_t page = os::page_size_bytes();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t begin = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    const std::size_t len = math::align_up(static_cast<std::size_t>(addr - begin) + bytes, page);
    ::madvise(reinterpret_cast<void*>(begin), len, MADV_RANDOM);
#else
    (void)ptr;
    (void)bytes;
#endif
}

void advise_table_range(const std::byte* ptr, std::size_t bytes) noexcept {
    advise_random_range(ptr, bytes);
    if (os::has_ram_headroom(bytes, k_table_ram_headroom_bytes)) {
        os::advise_willneed_range(ptr, bytes);
    }
}

inline void touch_row(const std::byte* src, std::size_t rb) noexcept {
    const auto* p = reinterpret_cast<const volatile std::byte*>(src);
    (void)p[0];
    if (rb > 1) (void)p[rb - 1];
}

void note_uva_fallback(const char* reason) noexcept {
    try {
        perf::state().note("ple_uva_fallback", reason);
        log::info(std::string("qwen4: PLE UVA fallback (") + reason + "); using host staging");
    } catch (...) {
    }
}

uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) noexcept {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&v);
    for (std::size_t i = 0; i < sizeof(v); ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

#ifdef __linux__
constexpr uint64_t k_shm_magic = 0x534550504C455348ULL;
constexpr uint64_t k_shm_version = 1ULL;
constexpr unsigned long k_tmpfs_magic = 0x01021994UL;

struct SharedPleHeader {
    uint64_t magic = 0;
    uint64_t version = 0;
    uint64_t content_key = 0;
    uint64_t payload_bytes = 0;
    std::atomic<uint32_t> ready{0};
    uint32_t reserved = 0;
};
static_assert(sizeof(SharedPleHeader) <= 4096);
#endif

void set_reason(std::string* out_reason, std::string_view msg) noexcept {
    if (out_reason == nullptr) return;
    try {
        *out_reason = std::string(msg);
    } catch (...) {
    }
}

#ifdef __linux__
int flock_retry(int fd, int op) noexcept {
    int rc = 0;
    do {
        rc = ::flock(fd, op);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

bool same_inode_as_path(int fd, const std::string& path) noexcept {
    struct stat fd_st {};
    struct stat path_st {};
    return ::fstat(fd, &fd_st) == 0 && ::lstat(path.c_str(), &path_st) == 0 &&
           fd_st.st_dev == path_st.st_dev && fd_st.st_ino == path_st.st_ino;
}

int open_owned_shm_reg(const std::string& path, int flags, mode_t mode,
                       struct stat* out_st = nullptr) noexcept {
    const int open_flags = flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
    int fd = -1;
    do {
        fd = ::open(path.c_str(), open_flags, mode);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;

    const uid_t euid = ::geteuid();
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        (void)::close(fd);
        errno = err;
        return -1;
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != euid ||
        (st.st_mode & static_cast<mode_t>(0077)) != 0) {
        (void)::close(fd);
        errno = EPERM;
        return -1;
    }
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) != 0) {
        const int err = errno;
        (void)::close(fd);
        errno = (err == ENOENT) ? ESTALE : err;
        return -1;
    }
    if (!S_ISREG(lst.st_mode) || lst.st_uid != euid ||
        (lst.st_mode & static_cast<mode_t>(0077)) != 0) {
        (void)::close(fd);
        errno = EPERM;
        return -1;
    }
    if (st.st_dev != lst.st_dev || st.st_ino != lst.st_ino) {
        (void)::close(fd);
        errno = ESTALE;
        return -1;
    }
    if (out_st != nullptr) *out_st = st;
    return fd;
}

int acquire_live_shm_lock(const std::string& lock_path) noexcept {
    for (int attempt = 0; attempt < 64; ++attempt) {
        const int lfd = open_owned_shm_reg(lock_path, O_RDWR | O_CREAT, 0600);
        if (lfd < 0) {
            if (errno == ESTALE) continue;
            return -1;
        }
        if (flock_retry(lfd, LOCK_EX) != 0) {
            (void)::close(lfd);
            return -1;
        }
        if (same_inode_as_path(lfd, lock_path)) {
            return lfd;
        }
        (void)::close(lfd);
    }
    return -1;
}

void unlink_lock_if_idle(int& lfd, const std::string& data_path,
                         const std::string& lock_path) noexcept {
    if (lfd < 0) return;
    struct stat data_st {};
    if (::lstat(data_path.c_str(), &data_st) != 0 && errno == ENOENT &&
        same_inode_as_path(lfd, lock_path)) {
        (void)::unlink(lock_path.c_str());
    }
    (void)::close(lfd);
    lfd = -1;
}

void sweep_orphan_ple_shm(uid_t uid, const std::string& current_shm_path,
                          const std::string& current_lock_path) noexcept {
    std::string prefix;
    try {
        prefix = "seppia_ple_" + std::to_string(static_cast<unsigned long>(uid)) + "_";
    } catch (...) {
        return;
    }
    DIR* dir = ::opendir("/dev/shm");
    if (dir == nullptr) return;
    constexpr std::string_view k_lock_suffix = ".lock";
    while (const struct dirent* ent = ::readdir(dir)) {
        const std::string_view name(ent->d_name);
        if (!name.starts_with(prefix) || name.size() <= prefix.size()) continue;
        try {
            if (name.ends_with(k_lock_suffix)) {
                if (name.size() <= prefix.size() + k_lock_suffix.size()) continue;
                const std::string lock_path = std::string("/dev/shm/") + std::string(name);
                const std::string data_path =
                    lock_path.substr(0, lock_path.size() - k_lock_suffix.size());
                if (lock_path == current_lock_path || data_path == current_shm_path) continue;
                struct stat dst {};
                if (::lstat(data_path.c_str(), &dst) == 0 || errno != ENOENT) continue;
                const int lfd = open_owned_shm_reg(lock_path, O_RDWR, 0);
                if (lfd < 0) continue;
                if (flock_retry(lfd, LOCK_EX | LOCK_NB) == 0 &&
                    same_inode_as_path(lfd, lock_path) &&
                    ::lstat(data_path.c_str(), &dst) != 0 && errno == ENOENT) {
                    (void)::unlink(lock_path.c_str());
                }
                (void)::close(lfd);
                continue;
            }

            const std::string data_path = std::string("/dev/shm/") + std::string(name);
            const std::string lock_path = data_path + ".lock";
            if (data_path == current_shm_path || lock_path == current_lock_path) continue;

            struct stat pre_st {};
            if (::lstat(data_path.c_str(), &pre_st) != 0 || !S_ISREG(pre_st.st_mode) ||
                pre_st.st_uid != uid || (pre_st.st_mode & static_cast<mode_t>(0077)) != 0) {
                continue;
            }

            int lfd = open_owned_shm_reg(lock_path, O_RDWR | O_CREAT, 0600);
            if (lfd < 0) continue;
            if (flock_retry(lfd, LOCK_EX | LOCK_NB) != 0 ||
                !same_inode_as_path(lfd, lock_path)) {
                (void)::close(lfd);
                continue;
            }

            const int dfd = open_owned_shm_reg(data_path, O_RDWR, 0);
            if (dfd >= 0) {
                bool unlinked_data = false;
                if (flock_retry(dfd, LOCK_EX | LOCK_NB) == 0 &&
                    same_inode_as_path(dfd, data_path)) {
                    unlinked_data = (::unlink(data_path.c_str()) == 0);
                }
                (void)::close(dfd);
                if (unlinked_data && same_inode_as_path(lfd, lock_path)) {
                    (void)::unlink(lock_path.c_str());
                }
                (void)::close(lfd);
            } else {
                unlink_lock_if_idle(lfd, data_path, lock_path);
            }
        } catch (...) {
        }
    }
    (void)::closedir(dir);
}
#endif

}  // namespace

bool register_default_ple_uva_backend(const PleUvaBackend& backend) noexcept {
    if ((backend.register_readonly == nullptr && backend.register_shared_rw == nullptr) ||
        backend.unregister == nullptr) {
        return false;
    }
    g_default_uva_backend.store(&backend, std::memory_order_release);
    return true;
}

ReadOnlyFileMap::ReadOnlyFileMap(const std::filesystem::path& path)
#ifdef _WIN32
    : file_(path, false) {
    uint64_t h = 14695981039346656037ULL;
    const std::string s = path.string();
    for (unsigned char ch : s) {
        h ^= static_cast<uint64_t>(ch);
        h *= 1099511628211ULL;
    }
    identity_hash_ = fnv1a_mix_u64(h, static_cast<uint64_t>(file_.size()));
}
#else
{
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
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_dev));
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_ino));
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_size));
#if defined(__APPLE__)
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_mtimespec.tv_sec));
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_mtimespec.tv_nsec));
#else
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_mtim.tv_sec));
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(st.st_mtim.tv_nsec));
#endif
    identity_hash_ = h;
    const auto sz = static_cast<std::size_t>(st.st_size);
    if (sz == 0) {
        ::close(fd);
        return;
    }
    // MAP_SHARED + PROT_READ shares the kernel page cache across multi-GPU processes without COW duplication.
    void* view = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        throw std::runtime_error(path.string() + ": mmap(MAP_SHARED) failed: " +
                                 std::strerror(err));
    }
    const std::size_t page = os::page_size_bytes();
    data_ = static_cast<const std::byte*>(view);
    size_ = sz;
    mapped_bytes_ = (page > 0 && sz <= std::numeric_limits<std::size_t>::max() - (page - 1))
                        ? math::align_up(sz, page)
                        : sz;
}
#endif

ReadOnlyFileMap::~ReadOnlyFileMap() noexcept { close(); }

ReadOnlyFileMap::ReadOnlyFileMap(ReadOnlyFileMap&& other) noexcept
#ifdef _WIN32
    : file_(std::move(other.file_)),
      identity_hash_(std::exchange(other.identity_hash_, 0)) {
}
#else
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      identity_hash_(std::exchange(other.identity_hash_, 0)) {
}
#endif

ReadOnlyFileMap& ReadOnlyFileMap::operator=(ReadOnlyFileMap&& other) noexcept {
    if (this != &other) {
        close();
#ifdef _WIN32
        file_ = std::move(other.file_);
        identity_hash_ = std::exchange(other.identity_hash_, 0);
#else
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        identity_hash_ = std::exchange(other.identity_hash_, 0);
#endif
    }
    return *this;
}

const std::byte* ReadOnlyFileMap::data() const noexcept {
#ifdef _WIN32
    return file_.data();
#else
    return data_;
#endif
}

std::size_t ReadOnlyFileMap::size() const noexcept {
#ifdef _WIN32
    return file_.size();
#else
    return size_;
#endif
}

std::size_t ReadOnlyFileMap::mapped_bytes() const noexcept {
#ifdef _WIN32
    const std::size_t sz = file_.size();
    const std::size_t page = os::page_size_bytes();
    if (sz == 0) return 0;
    return (page > 0 && sz <= std::numeric_limits<std::size_t>::max() - (page - 1))
               ? math::align_up(sz, page)
               : sz;
#else
    return mapped_bytes_;
#endif
}

uint64_t ReadOnlyFileMap::identity_hash() const noexcept { return identity_hash_; }

void ReadOnlyFileMap::close() noexcept {
#ifdef _WIN32
    file_ = {};
#else
    if (data_ != nullptr) {
        (void)::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
    }
    size_ = 0;
    mapped_bytes_ = 0;
#endif
    identity_hash_ = 0;
}

SharedPleShm::~SharedPleShm() noexcept { reset(); }

SharedPleShm::SharedPleShm(SharedPleShm&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      reg_lock_fd_(std::exchange(other.reg_lock_fd_, -1)),
      map_base_(std::exchange(other.map_base_, nullptr)),
      map_bytes_(std::exchange(other.map_bytes_, 0)),
      payload_base_(std::exchange(other.payload_base_, nullptr)),
      payload_aligned_bytes_(std::exchange(other.payload_aligned_bytes_, 0)),
      path_(std::move(other.path_)),
      lock_path_(std::move(other.lock_path_)) {}

SharedPleShm& SharedPleShm::operator=(SharedPleShm&& other) noexcept {
    if (this != &other) {
        reset();
        fd_ = std::exchange(other.fd_, -1);
        reg_lock_fd_ = std::exchange(other.reg_lock_fd_, -1);
        map_base_ = std::exchange(other.map_base_, nullptr);
        map_bytes_ = std::exchange(other.map_bytes_, 0);
        payload_base_ = std::exchange(other.payload_base_, nullptr);
        payload_aligned_bytes_ = std::exchange(other.payload_aligned_bytes_, 0);
        path_ = std::move(other.path_);
        lock_path_ = std::move(other.lock_path_);
    }
    return *this;
}

void SharedPleShm::acquire_registration_lock() noexcept {
#ifdef __linux__
    if (reg_lock_fd_ < 0 && !lock_path_.empty()) {
        reg_lock_fd_ = acquire_live_shm_lock(lock_path_);
    }
#endif
}

void SharedPleShm::release_registration_lock() noexcept {
#ifdef __linux__
    if (reg_lock_fd_ >= 0) {
        (void)::close(reg_lock_fd_);
        reg_lock_fd_ = -1;
    }
#else
    reg_lock_fd_ = -1;
#endif
}

void SharedPleShm::reset() noexcept {
#ifdef __linux__
    int lfd = std::exchange(reg_lock_fd_, -1);
    if (lfd < 0 && fd_ >= 0 && !lock_path_.empty()) {
        lfd = acquire_live_shm_lock(lock_path_);
    }
    if (map_base_ != nullptr) {
        (void)::munmap(map_base_, map_bytes_);
        map_base_ = nullptr;
    }
    if (fd_ >= 0) {
        bool unlinked_data = false;
        // Non-blocking LOCK_EX upgrade succeeds iff this process is the sole remaining holder.
        if (lfd >= 0 && !path_.empty() && flock_retry(fd_, LOCK_EX | LOCK_NB) == 0 &&
            same_inode_as_path(fd_, path_)) {
            unlinked_data = (::unlink(path_.c_str()) == 0);
        }
        (void)::close(fd_);
        fd_ = -1;
        if (lfd >= 0 && unlinked_data && !lock_path_.empty() &&
            same_inode_as_path(lfd, lock_path_)) {
            (void)::unlink(lock_path_.c_str());
        }
    }
    if (lfd >= 0) {
        (void)::close(lfd);
    }
#else
    fd_ = -1;
    reg_lock_fd_ = -1;
    map_base_ = nullptr;
#endif
    map_bytes_ = 0;
    payload_base_ = nullptr;
    payload_aligned_bytes_ = 0;
    path_.clear();
    lock_path_.clear();
}

bool SharedPleShm::open_or_create(uint64_t content_key, const std::byte* src_data,
                                  std::size_t payload_bytes, std::size_t headroom_bytes,
                                  bool& out_already_resident, std::string* out_reason) noexcept {
    reset();
    out_already_resident = false;
#ifndef __linux__
    (void)content_key;
    (void)src_data;
    (void)payload_bytes;
    (void)headroom_bytes;
    set_reason(out_reason, "POSIX /dev/shm shared UVA requires Linux");
    return false;
#else
    if (src_data == nullptr || payload_bytes == 0) {
        set_reason(out_reason, "invalid PLE payload");
        return false;
    }
    const std::size_t page = os::page_size_bytes();
    if (page < sizeof(SharedPleHeader) || (page & (page - 1)) != 0) {
        set_reason(out_reason, "unsupported host page size");
        return false;
    }
    if (payload_bytes > std::numeric_limits<std::size_t>::max() - page - (page - 1)) {
        set_reason(out_reason, "PLE payload size overflow");
        return false;
    }
    const std::size_t aligned_payload = math::align_up(payload_bytes, page);
    const std::size_t total_bytes = page + aligned_payload;
    if (total_bytes > static_cast<std::size_t>(std::numeric_limits<off_t>::max())) {
        set_reason(out_reason, "PLE payload exceeds off_t limit");
        return false;
    }

    struct statfs sfs {};
    if (::statfs("/dev/shm", &sfs) != 0 ||
        static_cast<unsigned long>(sfs.f_type) != k_tmpfs_magic) {
        set_reason(out_reason, "/dev/shm tmpfs unavailable");
        return false;
    }

    const uid_t uid = ::geteuid();
    std::string shm_path;
    std::string lock_path;
    try {
        shm_path = "/dev/shm/seppia_ple_" + std::to_string(static_cast<unsigned long>(uid)) +
                   "_" + os::hex_u64(content_key);
        lock_path = shm_path + ".lock";
    } catch (...) {
        set_reason(out_reason, "out of memory building shm path");
        return false;
    }

    // Companion .lock serializes populate and cudaHostRegister without blocking on live LOCK_SH holders.
    int lfd = acquire_live_shm_lock(lock_path);
    if (lfd < 0) {
        set_reason(out_reason, "cannot acquire /dev/shm PLE registration lock");
        return false;
    }

    struct stat fd_st {};
    const int fd = open_owned_shm_reg(shm_path, O_RDWR | O_CREAT, 0600, &fd_st);
    if (fd < 0) {
        unlink_lock_if_idle(lfd, shm_path, lock_path);
        set_reason(out_reason, "cannot open /dev/shm PLE segment");
        return false;
    }

    bool ready = false;
    void* view = nullptr;
    if (fd_st.st_size >= 0 && static_cast<std::size_t>(fd_st.st_size) == total_bytes) {
        view = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (view != MAP_FAILED) {
            const auto* hdr = static_cast<const SharedPleHeader*>(view);
            if (hdr->magic == k_shm_magic && hdr->version == k_shm_version &&
                hdr->content_key == content_key && hdr->payload_bytes == payload_bytes &&
                hdr->ready.load(std::memory_order_acquire) == 1u) {
                ready = true;
            }
        } else {
            view = nullptr;
        }
    }

    if (!ready) {
        if (view != nullptr) {
            (void)::munmap(view, total_bytes);
            view = nullptr;
        }
        if (flock_retry(fd, LOCK_EX | LOCK_NB) != 0) {
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "unready /dev/shm PLE segment busy");
            return false;
        }
        if (::ftruncate(fd, 0) != 0) {
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "ftruncate(/dev/shm) failed");
            return false;
        }

        sweep_orphan_ple_shm(uid, shm_path, lock_path);

        struct statvfs vfs {};
        if (::statvfs("/dev/shm", &vfs) != 0) {
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "statvfs(/dev/shm) failed");
            return false;
        }
        const std::size_t shm_avail =
            static_cast<std::size_t>(vfs.f_bavail) * static_cast<std::size_t>(vfs.f_frsize);
        if (total_bytes > shm_avail || headroom_bytes > shm_avail - total_bytes) {
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "insufficient /dev/shm free space for shared PLE table");
            return false;
        }
        const std::size_t total_ram = os::ram_total_bytes();
        const std::size_t avail_ram = os::ram_available_bytes();
        if (total_ram > 0 &&
            (total_bytes > avail_ram || headroom_bytes > avail_ram - total_bytes)) {
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "insufficient available host RAM headroom for /dev/shm PLE");
            return false;
        }

        int alloc_rc = 0;
        do {
            alloc_rc = ::posix_fallocate(fd, 0, static_cast<off_t>(total_bytes));
        } while (alloc_rc == EINTR);
        if (alloc_rc != 0) {
            if (::ftruncate(fd, 0) != 0) {}
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "posix_fallocate(/dev/shm) failed");
            return false;
        }

        view = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (view == MAP_FAILED) {
            if (::ftruncate(fd, 0) != 0) {}
            (void)::unlink(shm_path.c_str());
            (void)::close(fd);
            unlink_lock_if_idle(lfd, shm_path, lock_path);
            set_reason(out_reason, "mmap(/dev/shm) failed");
            return false;
        }

        auto* hdr = static_cast<SharedPleHeader*>(view);
        hdr->magic = k_shm_magic;
        hdr->version = k_shm_version;
        hdr->content_key = content_key;
        hdr->payload_bytes = payload_bytes;
        hdr->ready.store(0u, std::memory_order_relaxed);
        hdr->reserved = 0u;

        auto* dst = static_cast<std::byte*>(view) + page;
        constexpr std::size_t k_copy_chunk = std::size_t{64} << 20;
        for (std::size_t off = 0; off < payload_bytes; off += k_copy_chunk) {
            const std::size_t n = std::min(k_copy_chunk, payload_bytes - off);
            std::memcpy(dst + off, src_data + off, n);
        }
        if (aligned_payload > payload_bytes) {
            std::memset(dst + payload_bytes, 0, aligned_payload - payload_bytes);
        }
        hdr->ready.store(1u, std::memory_order_release);
    }

    if (flock_retry(fd, LOCK_SH) != 0) {
        (void)::munmap(view, total_bytes);
        if (!ready) {
            (void)::unlink(shm_path.c_str());
        }
        (void)::close(fd);
        unlink_lock_if_idle(lfd, shm_path, lock_path);
        set_reason(out_reason, "flock(LOCK_SH) on /dev/shm PLE segment failed");
        return false;
    }

    fd_ = fd;
    reg_lock_fd_ = lfd;
    map_base_ = view;
    map_bytes_ = total_bytes;
    payload_base_ = static_cast<std::byte*>(view) + page;
    payload_aligned_bytes_ = aligned_payload;
    path_ = std::move(shm_path);
    lock_path_ = std::move(lock_path);
    out_already_resident = ready;
    return true;
#endif
}

uint64_t splitmix64(uint64_t value) noexcept {
    value += k_splitmix_gamma;
    value = (value ^ (value >> 30)) * k_splitmix_m1;
    value = (value ^ (value >> 27)) * k_splitmix_m2;
    return value ^ (value >> 31);
}

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    SEPPIA_CHECK(ple_index >= 0, "ple: negative ple_index");
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.heads_per_ngram > 0 && p.heads_per_ngram <= k_max_ple_heads,
                 "ple: invalid heads_per_ngram");
    const int64_t n_heads_i64 =
        static_cast<int64_t>(p.ngram_size - 1) * static_cast<int64_t>(p.heads_per_ngram);
    SEPPIA_CHECK(n_heads_i64 > 0 && n_heads_i64 <= k_max_ple_heads, "ple: invalid n_heads");
    p.n_heads = static_cast<int>(n_heads_i64);
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.embed_dim / p.n_heads;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;
    SEPPIA_CHECK(p.head_dim > 0 &&
                     static_cast<int64_t>(p.head_dim) * static_cast<int64_t>(p.n_heads) ==
                         static_cast<int64_t>(p.embed_dim),
                 "ple: invalid head_dim or embed_dim");

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    SEPPIA_CHECK(base_vocab >= 2 && base_vocab <= k_max_ple_rows, "ple: invalid ple_vocab_base");
    uint64_t prime = base_vocab - 1;
    const int64_t skip_count = static_cast<int64_t>(ple_index) * static_cast<int64_t>(p.n_heads);
    for (int64_t skip = 0; skip < skip_count; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        SEPPIA_CHECK(prime > 0 && prime <= k_max_ple_rows && offset <= k_max_ple_rows - prime,
                     "ple: generated head table exceeds int32 row range");
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    SEPPIA_CHECK(offset <= std::numeric_limits<uint64_t>::max() - (div - 1),
                 "ple: total_rows alignment overflow");
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    if (bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr) {
        const gguf::File& f = *bundle.gguf();
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        bool has_mults = false;
        bool has_offs = false;
        bool has_vocs = false;
        const auto mults = gguf_u64_array(f, pfx + "ple.layer_multipliers", true, &has_mults);
        const auto offs = gguf_u64_array(f, pfx + "ple.head_offsets", false, &has_offs);
        const auto vocs = gguf_u64_array(f, pfx + "ple.head_vocab_sizes", false, &has_vocs);
        if (has_mults) {
            SEPPIA_CHECK(mults.size() >= static_cast<std::size_t>(p.ngram_size),
                         "ple: layer_multipliers shorter than ngram_size");
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (has_offs || has_vocs) {
            SEPPIA_CHECK(has_offs && has_vocs,
                         "ple: partial GGUF head_offsets / head_vocab_sizes metadata");
            apply_checked_head_layout(p, offs, vocs);
        }
        validate_ple_params(p);
        return p;
    }

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        const bool has_m = bundle.contains(base + "layer_multipliers");
        const bool has_o = bundle.contains(base + "ngram_heads_offsets");
        const bool has_v = bundle.contains(base + "ngram_heads_vocab_sizes");
        if (!has_m && !has_o && !has_v) continue;
        if (has_m) {
            const auto mults = read_u64_tensor(bundle, base + "layer_multipliers", true);
            SEPPIA_CHECK(mults.size() >= static_cast<std::size_t>(p.ngram_size),
                         "ple: layer_multipliers shorter than ngram_size");
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (has_o || has_v) {
            SEPPIA_CHECK(has_o && has_v,
                         "ple: partial safetensors head offset/vocab metadata");
            const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets", false);
            const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes", false);
            apply_checked_head_layout(p, offs, vocs);
        }
        break;
    }
    validate_ple_params(p);
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows,
                 std::span<const int8_t> tree_parents) {
    validate_ple_params(params);
    const std::size_t need_rows = tokens.size() * static_cast<std::size_t>(params.n_heads);
    SEPPIA_CHECK(out_rows.size() >= need_rows, "ple: hash_tokens output span too small");
    SEPPIA_CHECK(tree_parents.empty() || tree_parents.size() >= tokens.size(),
                 "ple: hash_tokens tree_parents span too small");
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());
    const bool has_tree = !tree_parents.empty();

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        int node = i;
        int prev_back = 0;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (node >= 0) {
                    if (has_tree) {
                        const int parent =
                            static_cast<int>(tree_parents[static_cast<std::size_t>(node)]);
                        node = (parent >= 0 && parent < node) ? parent : -1;
                    } else {
                        --node;
                    }
                }
                if (node >= 0) {
                    t = tokens[static_cast<std::size_t>(node)];
                } else {
                    ++prev_back;
                    const int prev_idx = n_prev - prev_back;
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                const uint64_t row =
                    (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                    params.head_offsets[static_cast<std::size_t>(h)];
                out_rows[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_heads) +
                         static_cast<std::size_t>(h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    const auto rb = weights::storage_bytes(storage, static_cast<std::size_t>(cols));
    SEPPIA_CHECK(rb.has_value() && *rb > 0, "ple: row cols incompatible with PLE table storage");
    return *rb;
}

PleHostTable::~PleHostTable() noexcept { disable_uva(); }

PleHostTable::PleHostTable(PleHostTable&& other) noexcept
    : params_(other.params_),
      storage_(other.storage_),
      fp8_scale_(other.fp8_scale_),
      row_bytes_(std::exchange(other.row_bytes_, 0)),
      total_rows_(std::exchange(other.total_rows_, 0)),
      owned_files_(std::move(other.owned_files_)),
      shards_(std::move(other.shards_)),
      uva_shm_(std::move(other.uva_shm_)),
      uva_reg_base_(std::exchange(other.uva_reg_base_, nullptr)),
      uva_reg_bytes_(std::exchange(other.uva_reg_bytes_, 0)),
      uva_dev_ptr_(std::exchange(other.uva_dev_ptr_, nullptr)),
      uva_unregister_(std::exchange(other.uva_unregister_, nullptr)) {
    other.params_ = {};
    other.storage_ = weights::Storage::bf16;
    other.fp8_scale_ = 1.0f;
}

PleHostTable& PleHostTable::operator=(PleHostTable&& other) noexcept {
    if (this != &other) {
        disable_uva();
        params_ = other.params_;
        storage_ = other.storage_;
        fp8_scale_ = other.fp8_scale_;
        row_bytes_ = std::exchange(other.row_bytes_, 0);
        total_rows_ = std::exchange(other.total_rows_, 0);
        owned_files_ = std::move(other.owned_files_);
        shards_ = std::move(other.shards_);
        uva_shm_ = std::move(other.uva_shm_);
        uva_reg_base_ = std::exchange(other.uva_reg_base_, nullptr);
        uva_reg_bytes_ = std::exchange(other.uva_reg_bytes_, 0);
        uva_dev_ptr_ = std::exchange(other.uva_dev_ptr_, nullptr);
        uva_unregister_ = std::exchange(other.uva_unregister_, nullptr);
        other.params_ = {};
        other.storage_ = weights::Storage::bf16;
        other.fp8_scale_ = 1.0f;
    }
    return *this;
}

std::size_t PleHostTable::total_bytes() const noexcept {
    if (row_bytes_ == 0 || total_rows_ == 0) return 0;
    if (total_rows_ > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / row_bytes_)) {
        return 0;
    }
    return static_cast<std::size_t>(total_rows_) * row_bytes_;
}

std::optional<PleUvaRegion> PleHostTable::uva_region() const noexcept {
    if (shards_.size() != 1) return std::nullopt;
    const Shard& sh = shards_[0];
    if (sh.data == nullptr || sh.file_index >= owned_files_.size() || row_bytes_ == 0 ||
        sh.row_count == 0) {
        return std::nullopt;
    }
    if (sh.row_count > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / row_bytes_)) {
        return std::nullopt;
    }
    const std::size_t shard_bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
    const ReadOnlyFileMap& mf = owned_files_[sh.file_index];
    if (mf.data() == nullptr || sh.file_offset > mf.size() || shard_bytes > mf.size() - sh.file_offset) {
        return std::nullopt;
    }
    const std::size_t page = os::page_size_bytes();
    if (page == 0 || (page & (page - 1)) != 0) return std::nullopt;
    const std::size_t aligned_off = (sh.file_offset / page) * page;
    const std::size_t page_off = sh.file_offset - aligned_off;
    if (page_off > std::numeric_limits<std::size_t>::max() - shard_bytes) return std::nullopt;
    const std::size_t raw_span = page_off + shard_bytes;
    if (raw_span > std::numeric_limits<std::size_t>::max() - (page - 1)) return std::nullopt;
    const std::size_t aligned_bytes = math::align_up(raw_span, page);
    if (aligned_off > mf.mapped_bytes() || aligned_bytes > mf.mapped_bytes() - aligned_off) {
        return std::nullopt;
    }
    return PleUvaRegion{
        sh.data,
        shard_bytes,
        const_cast<std::byte*>(mf.data() + aligned_off),
        aligned_bytes,
        page_off,
    };
}

void PleHostTable::disable_uva() noexcept {
    if (uva_reg_base_ != nullptr && uva_unregister_ != nullptr) {
        if (uva_shm_) {
            uva_shm_.acquire_registration_lock();
        }
        uva_unregister_(uva_reg_base_);
    }
    uva_reg_base_ = nullptr;
    uva_reg_bytes_ = 0;
    uva_dev_ptr_ = nullptr;
    uva_unregister_ = nullptr;
    uva_shm_.reset();
}

bool PleHostTable::enable_uva(bool allow, std::size_t headroom_bytes,
                              const PleUvaBackend* backend) noexcept {
    if (!allow) {
        disable_uva();
        return false;
    }
    if (uva_dev_ptr_ != nullptr) return true;
    if (!loaded()) return false;

    if (!supports_ple_uva_storage(storage_) || (params_.head_dim % 32) != 0) {
        note_uva_fallback("PLE storage incompatible with UVA");
        return false;
    }
    if (storage_ == weights::Storage::fp8_e4m3 &&
        (!std::isfinite(fp8_scale_) || fp8_scale_ <= 0.0f)) {
        note_uva_fallback("PLE FP8 scale invalid for UVA");
        return false;
    }

    const std::optional<PleUvaRegion> reg = uva_region();
    if (!reg.has_value()) {
        note_uva_fallback("multi-shard PLE table incompatible with shared-mmap UVA");
        return false;
    }

    const std::size_t eff_headroom =
        headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes();
    const std::size_t pin_budget = os::host_pin_limit_bytes();
    const std::size_t total_ram = os::ram_total_bytes();
    const std::size_t avail_ram = os::ram_available_bytes();
    if (reg->aligned_bytes > pin_budget) {
        note_uva_fallback("PLE UVA registration exceeds host pin limit");
        return false;
    }

    const PleUvaBackend* const active =
        backend != nullptr ? backend : g_default_uva_backend.load(std::memory_order_acquire);
    if (active == nullptr ||
        (active->register_readonly == nullptr && active->register_shared_rw == nullptr) ||
        active->unregister == nullptr) {
        note_uva_fallback("CUDA UVA backend unavailable");
        return false;
    }

    std::string reason;
    if (active->register_readonly != nullptr) {
        const bool has_ram =
            (total_ram == 0) ||
            (reg->aligned_bytes <= avail_ram && eff_headroom <= avail_ram - reg->aligned_bytes);
        if (!has_ram) {
            set_reason(&reason, "insufficient available host RAM headroom");
        } else {
            void* dev_base = nullptr;
            if (active->register_readonly(reg->aligned_base, reg->aligned_bytes, eff_headroom,
                                          &dev_base, &reason) &&
                dev_base != nullptr) {
                uva_reg_base_ = reg->aligned_base;
                uva_reg_bytes_ = reg->aligned_bytes;
                uva_dev_ptr_ = static_cast<const std::byte*>(dev_base) + reg->page_offset;
                uva_unregister_ = active->unregister;
                try {
                    char msg[192];
                    std::snprintf(
                        msg, sizeof(msg),
                        "qwen4: PLE io=uva-shared-mmap (%.2f GiB read-only shared page cache, "
                        "zero-copy GPU gather)",
                        static_cast<double>(reg->bytes) / k_gib_bytes);
                    log::info(msg);
                } catch (...) {
                }
                return true;
            }
        }
    }

    if (active->register_shared_rw != nullptr) {
        const Shard& sh = shards_[0];
        uint64_t key = owned_files_[sh.file_index].identity_hash();
        key = fnv1a_mix_u64(key, static_cast<uint64_t>(sh.file_offset));
        key = fnv1a_mix_u64(key, static_cast<uint64_t>(reg->bytes));
        key = fnv1a_mix_u64(key, static_cast<uint64_t>(storage_));
        key = fnv1a_mix_u64(key, total_rows_);

        SharedPleShm shm;
        bool already_resident = false;
        std::string shm_reason;
        if (shm.open_or_create(key, reg->data, reg->bytes, eff_headroom, already_resident,
                               &shm_reason)) {
            void* dev_base = nullptr;
            std::string reg_reason;
            if (active->register_shared_rw(shm.payload_base(), shm.payload_aligned_bytes(),
                                           eff_headroom, already_resident, &dev_base,
                                           &reg_reason) &&
                dev_base != nullptr) {
                shm.release_registration_lock();
#if !defined(_WIN32) && defined(MADV_DONTNEED)
                (void)::madvise(reg->aligned_base, reg->aligned_bytes, MADV_DONTNEED);
#endif
                uva_reg_base_ = shm.payload_base();
                uva_reg_bytes_ = shm.payload_aligned_bytes();
                uva_dev_ptr_ = dev_base;
                uva_unregister_ = active->unregister;
                uva_shm_ = std::move(shm);
                try {
                    char msg[224];
                    std::snprintf(
                        msg, sizeof(msg),
                        "qwen4: PLE io=uva-shared-shm (%.2f GiB %s /dev/shm, zero-copy GPU gather)",
                        static_cast<double>(reg->bytes) / k_gib_bytes,
                        already_resident ? "attached shared" : "populated shared");
                    log::info(msg);
                } catch (...) {
                }
                return true;
            }
            reason = reg_reason.empty() ? "cudaHostRegister(Mapped) on /dev/shm failed" : reg_reason;
            shm.reset();
        } else if (!shm_reason.empty()) {
            reason = reason.empty() ? shm_reason : (reason + "; " + shm_reason);
        }
    }

    note_uva_fallback(reason.empty() ? "cudaHostRegister(ReadOnly|Mapped) failed" : reason.c_str());
    return false;
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle) {
    disable_uva();
    owned_files_.clear();
    shards_.clear();
    params_ = {};
    fp8_scale_ = 1.0f;
    row_bytes_ = 0;
    total_rows_ = 0;

    validate_ple_params(params);

    std::vector<ReadOnlyFileMap> files;
    std::vector<Shard> shards;
    weights::Storage storage = weights::Storage::bf16;
    float fp8_scale = 1.0f;
    std::size_t row_bytes = 0;
    uint64_t total_rows = 0;

    std::unordered_map<std::string, std::size_t> file_idx;
    auto map_file = [&](const std::filesystem::path& path) -> std::size_t {
        const std::string key = path.string();
        if (auto it = file_idx.find(key); it != file_idx.end()) {
            return it->second;
        }
        files.emplace_back(path);
        const std::size_t idx = files.size() - 1;
        file_idx.emplace(key, idx);
        return idx;
    };

    auto validate_and_commit = [&]() -> bool {
        SEPPIA_CHECK(total_rows > 0 && !shards.empty(), "ple: empty PLE table");
        for (int h = 0; h < params.n_heads; ++h) {
            const uint64_t end =
                static_cast<uint64_t>(params.head_offsets[static_cast<std::size_t>(h)]) +
                static_cast<uint64_t>(params.head_vocab_sizes[static_cast<std::size_t>(h)]);
            SEPPIA_CHECK(end <= total_rows, "ple: head row interval exceeds table row count");
        }
        params_ = params;
        storage_ = storage;
        fp8_scale_ = fp8_scale;
        row_bytes_ = row_bytes;
        total_rows_ = total_rows;
        owned_files_ = std::move(files);
        shards_ = std::move(shards);
        return true;
    };

    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        storage = gg->storage;
        row_bytes = storage_row_bytes(storage, params.head_dim);
        SEPPIA_CHECK(row_bytes > 0 && (gg->bytes % row_bytes) == 0,
                     "ple: GGUF table byte size mismatch");
        total_rows = gg->bytes / row_bytes;
        const std::size_t fidx = map_file(gg->file_path);
        const ReadOnlyFileMap& mf = files[fidx];
        SEPPIA_CHECK(gg->file_offset <= mf.size() && gg->bytes <= mf.size() - gg->file_offset,
                     "ple: GGUF table out of bounds");
        advise_table_range(mf.data() + gg->file_offset, gg->bytes);
        shards.push_back(Shard{mf.data() + gg->file_offset, fidx,
                               static_cast<std::size_t>(gg->file_offset), 0, total_rows});
        if (bundle.contains("per_layer_token_embd.scale")) {
            const std::vector<float> sc = bundle.read_f32("per_layer_token_embd.scale");
            if (!sc.empty()) fp8_scale = sc[0];
        }
        return validate_and_commit();
    }

    const int lyr = params.layer_idx >= 0 ? params.layer_idx : k_ple_layer;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };

    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight"); single != nullptr) {
            storage = single->storage;
            row_bytes = storage_row_bytes(storage, params.head_dim);
            SEPPIA_CHECK(row_bytes > 0 && (single->bytes % row_bytes) == 0,
                         "ple: safetensors table byte size mismatch");
            total_rows = single->bytes / row_bytes;
            const std::size_t fidx = map_file(single->file_path);
            const ReadOnlyFileMap& mf = files[fidx];
            SEPPIA_CHECK(single->file_offset <= mf.size() &&
                             single->bytes <= mf.size() - single->file_offset,
                         "ple: safetensors table out of bounds");
            advise_table_range(mf.data() + single->file_offset, single->bytes);
            shards.push_back(Shard{mf.data() + single->file_offset, fidx,
                                   static_cast<std::size_t>(single->file_offset), 0, total_rows});
            if (bundle.contains(pfx + "weight_scale")) {
                const std::vector<float> sc = bundle.read_f32(pfx + "weight_scale");
                SEPPIA_CHECK(!sc.empty() && std::isfinite(sc[0]) && sc[0] > 0.0f,
                             "ple: invalid safetensors weight_scale");
                fp8_scale = sc[0];
            } else if (storage == weights::Storage::fp8_e4m3) {
                SEPPIA_CHECK(false, "ple: FP8 safetensors PLE table missing weight_scale");
            }
            return validate_and_commit();
        }
        if (!bundle.contains(pfx + "shard_0.weight")) continue;

        uint64_t row_cursor = 0;
        for (int s = 0;; ++s) {
            const checkpoint::TensorInfo* ti =
                bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
            if (ti == nullptr) break;
            if (s == 0) {
                storage = ti->storage;
                row_bytes = storage_row_bytes(storage, params.head_dim);
            } else {
                SEPPIA_CHECK(ti->storage == storage, "ple: mixed shard storage");
            }
            SEPPIA_CHECK(row_bytes > 0 && (ti->bytes % row_bytes) == 0,
                         "ple: shard byte size mismatch");
            const uint64_t rows = ti->bytes / row_bytes;
            SEPPIA_CHECK(row_cursor <= std::numeric_limits<uint64_t>::max() - rows,
                         "ple: shard row count overflow");
            const std::size_t fidx = map_file(ti->file_path);
            const ReadOnlyFileMap& mf = files[fidx];
            SEPPIA_CHECK(ti->file_offset <= mf.size() && ti->bytes <= mf.size() - ti->file_offset,
                         "ple: shard out of bounds");
            advise_table_range(mf.data() + ti->file_offset, ti->bytes);
            shards.push_back(Shard{mf.data() + ti->file_offset, fidx,
                                   static_cast<std::size_t>(ti->file_offset), row_cursor, rows});
            row_cursor += rows;
        }
        total_rows = row_cursor;
        if (bundle.contains(pfx + "weight_scale")) {
            const std::vector<float> sc = bundle.read_f32(pfx + "weight_scale");
            SEPPIA_CHECK(!sc.empty() && std::isfinite(sc[0]) && sc[0] > 0.0f,
                         "ple: invalid safetensors weight_scale");
            fp8_scale = sc[0];
        } else if (storage == weights::Storage::fp8_e4m3) {
            SEPPIA_CHECK(false, "ple: FP8 safetensors PLE table missing weight_scale");
        }
        return validate_and_commit();
    }

    return false;
}

void PleHostTable::gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    constexpr std::size_t k_prefetch_dist = 8;

    auto find_shard_row = [&](uint64_t r) -> const std::byte* {
        auto it = std::upper_bound(
            shards_.begin(), shards_.end(), r,
            [](uint64_t row, const Shard& sh) { return row < sh.row_begin + sh.row_count; });
        if (it == shards_.end() || r < it->row_begin || r >= it->row_begin + it->row_count) {
            return nullptr;
        }
        return it->data + (r - it->row_begin) * rb;
    };

    auto gather_range = [&](std::size_t begin, std::size_t end) {
        if (shards_.size() == 1) {
            const Shard& sh = shards_[0];
            for (std::size_t i = begin; i < end; ++i) {
                if (i + k_prefetch_dist < end) {
                    const int32_t pid = row_ids[i + k_prefetch_dist];
                    if (pid >= 0 && static_cast<uint64_t>(pid) < sh.row_count) {
                        os::prefetch_read(sh.data + static_cast<uint64_t>(pid) * rb);
                    }
                }
                const int32_t id = row_ids[i];
                SEPPIA_CHECK(id >= 0 && static_cast<uint64_t>(id) < sh.row_count,
                             "ple: row index out of range");
                const std::byte* src = sh.data + static_cast<uint64_t>(id) * rb;
                if (dst != nullptr) {
                    std::memcpy(dst + i * rb, src, rb);
                } else {
                    touch_row(src, rb);
                }
            }
            return;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + k_prefetch_dist < end) {
                const int32_t pid = row_ids[i + k_prefetch_dist];
                if (pid >= 0 && static_cast<uint64_t>(pid) < total_rows_) {
                    if (const std::byte* psrc = find_shard_row(static_cast<uint64_t>(pid));
                        psrc != nullptr) {
                        os::prefetch_read(psrc);
                    }
                }
            }
            const int32_t id = row_ids[i];
            SEPPIA_CHECK(id >= 0 && static_cast<uint64_t>(id) < total_rows_,
                         "ple: sharded row index out of range");
            const std::byte* src = find_shard_row(static_cast<uint64_t>(id));
            SEPPIA_CHECK(src != nullptr, "ple: shard lookup failed");
            if (dst != nullptr) {
                std::memcpy(dst + i * rb, src, rb);
            } else {
                touch_row(src, rb);
            }
        }
    };

    if (n < 1024) {
        gather_range(0, n);
        return;
    }

    const std::size_t threads = std::min<std::size_t>(
        4, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        gather_range(0, n);
        return;
    }
    const std::size_t chunk = (n + threads - 1) / threads;
    const std::size_t n_workers = threads - 1;
    std::vector<std::exception_ptr> worker_errors(n_workers);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    struct JoinGuard {
        std::vector<std::thread>& ws;
        ~JoinGuard() noexcept {
            for (auto& w : ws) {
                if (w.joinable()) {
                    try {
                        w.join();
                    } catch (...) {
                    }
                }
            }
        }
    } join_guard{workers};

    std::exception_ptr main_err;
    try {
        for (std::size_t t = 1; t < threads; ++t) {
            const std::size_t b = t * chunk;
            const std::size_t e = std::min(n, b + chunk);
            if (b < e) {
                const std::size_t wi = t - 1;
                workers.emplace_back([&gather_range, &worker_errors, b, e, wi] {
                    try {
                        gather_range(b, e);
                    } catch (...) {
                        worker_errors[wi] = std::current_exception();
                    }
                });
            }
        }
        gather_range(0, std::min(n, chunk));
    } catch (...) {
        main_err = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (main_err) std::rethrow_exception(main_err);
    for (const std::exception_ptr& err : worker_errors) {
        if (err) std::rethrow_exception(err);
    }
}

void PlePrefetchWorker::run_loop() noexcept {
    for (;;) {
        QueueItem item{};
        bool skip_for_err = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            item = std::move(queue_.front());
            queue_.pop_front();
            skip_for_err = (err_ != nullptr);
        }

        const auto slot = static_cast<std::size_t>(item.job.slot);
        std::exception_ptr step_err;
        if (!skip_for_err) {
            try {
                if (item.job.before_gather) item.job.before_gather();
                if (item.job.table != nullptr && !item.job.row_ids.empty()) {
                    item.job.table->gather_rows_raw(item.job.row_ids, item.job.host_dst);
                }
                if (item.job.after_gather) item.job.after_gather();
            } catch (...) {
                step_err = std::current_exception();
            }
        }
        item.job = {};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (step_err && !err_) err_ = step_err;
            completed_seq_[slot] = item.seq;
        }
        done_cv_.notify_all();
    }
}

void PlePrefetchWorker::drop_pending_unlocked() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    done_cv_.notify_all();
    dropped.clear();
}

void PlePrefetchWorker::submit(PlePrefetchJob job) {
    SEPPIA_CHECK(job.slot == 0 || job.slot == 1, "ple_prefetch: slot must be 0 or 1");
    const auto slot = static_cast<std::size_t>(job.slot);
    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return stop_ || completed_seq_[slot] == submitted_seq_[slot]; });
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
        if (stop_) return;
        if (!thread_.joinable()) {
            thread_ = std::thread(&PlePrefetchWorker::run_loop, this);
        }
        const uint64_t seq = next_seq_ + 1;
        queue_.push_back(QueueItem{seq, std::move(job)});
        next_seq_ = seq;
        submitted_seq_[slot] = seq;
    }
    work_cv_.notify_one();
}

void PlePrefetchWorker::wait_slot(int slot) {
    SEPPIA_CHECK(slot == 0 || slot == 1, "ple_prefetch: slot must be 0 or 1");
    const auto idx = static_cast<std::size_t>(slot);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return stop_ || completed_seq_[idx] == submitted_seq_[idx]; });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void PlePrefetchWorker::cancel_pending() {
    drop_pending_unlocked();
    drain();
}

void PlePrefetchWorker::drain() {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void PlePrefetchWorker::cancel_noexcept() noexcept {
    drop_pending_unlocked();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    err_ = nullptr;
}

void PlePrefetchWorker::shutdown() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    work_cv_.notify_all();
    done_cv_.notify_all();
    dropped.clear();
    if (thread_.joinable()) thread_.join();
    err_ = nullptr;
}

}  // namespace seppia::models::qwen4
