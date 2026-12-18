#include "core/host/os.h"
#include "core/host/perf.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

class PageableFallbackGuard {
  public:
    PageableFallbackGuard() noexcept = default;

    PageableFallbackGuard(std::size_t bytes, bool simulate_pin_oom) {
        if (bytes == 0) throw std::invalid_argument("bytes must be nonzero");
        const std::size_t pg = os::page_size_bytes();
        const std::size_t aligned = ((bytes + pg - 1) / pg) * pg;
        data_ = static_cast<std::byte*>(os::alloc_host(aligned));
        bytes_ = bytes;
        mapped_bytes_ = aligned;
        if (simulate_pin_oom || !os::within_pin_limit(bytes)) {
            perf::state().note("pinned_host_pageable", "simulated pin quota fallback");
        }
    }

    ~PageableFallbackGuard() noexcept { reset(); }

    PageableFallbackGuard(const PageableFallbackGuard&) = delete;
    PageableFallbackGuard& operator=(const PageableFallbackGuard&) = delete;

    PageableFallbackGuard(PageableFallbackGuard&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)),
          mapped_bytes_(std::exchange(other.mapped_bytes_, 0)) {}

    PageableFallbackGuard& operator=(PageableFallbackGuard&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
            mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        }
        return *this;
    }

    std::byte* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }

    void reset() noexcept {
        if (data_ != nullptr) {
            os::free_host(data_, mapped_bytes_);
            data_ = nullptr;
        }
        bytes_ = 0;
        mapped_bytes_ = 0;
    }

  private:
    std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
};

void test_aligned_alloc() {
    void* p64 = os::alloc_aligned(1024, 64);
    SEPPIA_TEST_CHECK(p64 != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p64) % 64, std::uintptr_t{0});
    std::memset(p64, 0x5A, 1024);
    SEPPIA_TEST_EQ(static_cast<unsigned char*>(p64)[1023], static_cast<unsigned char>(0x5A));
    os::free_aligned(p64);

    void* p4096 = os::alloc_aligned(137, 4096);
    SEPPIA_TEST_CHECK(p4096 != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p4096) % 4096, std::uintptr_t{0});
    os::free_aligned(p4096);
    os::free_aligned(nullptr);

    SEPPIA_TEST_THROWS(os::alloc_aligned(0, 64), std::invalid_argument);
    SEPPIA_TEST_THROWS(os::alloc_aligned(64, 48), std::invalid_argument);
}

void test_host_alloc_and_reserve() {
    const std::size_t pg = os::page_size_bytes();
    constexpr std::size_t k_2m = std::size_t{2} << 20;
    void* p = os::alloc_host(k_2m);
    SEPPIA_TEST_CHECK(p != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p) % pg, std::uintptr_t{0});
    auto* bytes = static_cast<unsigned char*>(p);
    bytes[0] = 0xAB;
    bytes[k_2m - 1] = 0xCD;
    SEPPIA_TEST_EQ(bytes[0], static_cast<unsigned char>(0xAB));
    SEPPIA_TEST_EQ(bytes[k_2m - 1], static_cast<unsigned char>(0xCD));
    os::free_host(p, k_2m);
    os::free_host(nullptr, k_2m);
    SEPPIA_TEST_THROWS(os::alloc_host(0), std::invalid_argument);

    void* hp = os::alloc_host_huge(k_2m + pg);
    SEPPIA_TEST_CHECK(hp != nullptr);
#if defined(__linux__)
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(hp) % k_2m, std::uintptr_t{0});
#else
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(hp) % pg, std::uintptr_t{0});
#endif
    auto* hbytes = static_cast<unsigned char*>(hp);
    hbytes[0] = 0x55;
    hbytes[k_2m + pg - 1] = 0xAA;
    SEPPIA_TEST_EQ(hbytes[0], static_cast<unsigned char>(0x55));
    SEPPIA_TEST_EQ(hbytes[k_2m + pg - 1], static_cast<unsigned char>(0xAA));
    os::free_host(hp, k_2m + pg);
    SEPPIA_TEST_THROWS(os::alloc_host_huge(0), std::invalid_argument);

    void* r = os::reserve_host(4 * pg);
    SEPPIA_TEST_CHECK(r != nullptr);
    os::commit_host(r, pg, 2 * pg);
    auto* rb = static_cast<unsigned char*>(r);
    rb[pg] = 0x42;
    rb[3 * pg - 1] = 0x99;
    SEPPIA_TEST_EQ(rb[pg], static_cast<unsigned char>(0x42));
    SEPPIA_TEST_EQ(rb[3 * pg - 1], static_cast<unsigned char>(0x99));
    os::decommit_host(r, pg, 2 * pg);
    os::release_host(r, 4 * pg);
    os::release_host(nullptr, 4 * pg);
    SEPPIA_TEST_THROWS(os::reserve_host(0), std::invalid_argument);
}

void test_copy_stream() {
    auto run_case = [](std::size_t n, std::size_t dst_misalign, std::size_t src_misalign) {
        std::vector<uint8_t> src(n + src_misalign + 64, 0xCC);
        std::vector<uint8_t> dst(n + dst_misalign + 64, 0xEE);
        for (std::size_t i = 0; i < n; ++i) {
            src[src_misalign + i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        os::copy_stream(dst.data() + dst_misalign, src.data() + src_misalign, n);
        for (std::size_t i = 0; i < dst_misalign; ++i) {
            SEPPIA_TEST_EQ(dst[i], uint8_t{0xEE});
        }
        SEPPIA_TEST_CHECK(std::memcmp(dst.data() + dst_misalign, src.data() + src_misalign, n) == 0);
        for (std::size_t i = dst_misalign + n; i < dst.size(); ++i) {
            SEPPIA_TEST_EQ(dst[i], uint8_t{0xEE});
        }
    };
    run_case(0, 0, 0);
    run_case(17, 3, 5);
    run_case(4096, 0, 0);
    run_case((std::size_t{256} << 10) + 193, 0, 0);
    run_case((std::size_t{512} << 10) + 77, 7, 13);
    run_case((std::size_t{512} << 10) + 1, 31, 1);
}

void test_pin_limit_policy() {
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        const std::size_t lim = os::host_pin_limit_bytes();
        SEPPIA_TEST_CHECK(lim > 0);
        SEPPIA_TEST_CHECK(os::within_pin_limit(lim));
        if (lim < std::numeric_limits<std::size_t>::max()) {
            SEPPIA_TEST_CHECK(!os::within_pin_limit(lim + 1));
        }
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        SEPPIA_TEST_EQ(os::host_pin_limit_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(!os::within_pin_limit(1));
        SEPPIA_TEST_CHECK(!os::within_pin_limit(std::size_t{4} << 20));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "16");
        SEPPIA_TEST_EQ(os::host_pin_limit_bytes(), std::size_t{16} << 20);
        SEPPIA_TEST_CHECK(os::within_pin_limit(std::size_t{16} << 20));
        SEPPIA_TEST_CHECK(!os::within_pin_limit((std::size_t{16} << 20) + 1));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "not-a-number");
        SEPPIA_TEST_CHECK(os::host_pin_limit_bytes() > 0);
    }
}

void test_pageable_fallback_lifecycle() {
    perf::state().reset();
    test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");

    PageableFallbackGuard small(8192, true);
    SEPPIA_TEST_CHECK(small.data() != nullptr);
    std::memset(small.data(), 0x3C, small.bytes());

    PageableFallbackGuard moved_small(std::move(small));
    SEPPIA_TEST_CHECK(small.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[8191]),
                   static_cast<unsigned char>(0x3C));

    PageableFallbackGuard large(std::size_t{3} << 20, true);
    SEPPIA_TEST_CHECK(large.data() != nullptr);
    large.data()[0] = std::byte{0x11};
    large.data()[large.bytes() - 1] = std::byte{0x22};

    moved_small = std::move(large);
    SEPPIA_TEST_CHECK(large.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[0]),
                   static_cast<unsigned char>(0x11));
    moved_small.reset();
    moved_small.reset();
    SEPPIA_TEST_CHECK(moved_small.data() == nullptr);

    std::lock_guard lock(perf::state().notes_mu);
    const auto it = perf::state().notes.find("pinned_host_pageable");
    SEPPIA_TEST_CHECK(it != perf::state().notes.end());
    SEPPIA_TEST_CHECK(it->second.first >= 2);
}

void test_mapped_file_direct_and_cached() {
    test::TempDir tmp("os_mmap");
    const auto p = tmp.child("sample.bin");
    constexpr std::size_t k_size = 64 * 1024 + 317;
    std::vector<uint8_t> payload(k_size);
    for (std::size_t i = 0; i < k_size; ++i) {
        payload[i] = static_cast<uint8_t>((i * 251u + 3u) & 0xFFu);
    }
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    os::MappedFile mf(p);
    SEPPIA_TEST_EQ(mf.size(), k_size);
    SEPPIA_TEST_CHECK(std::memcmp(mf.data(), payload.data(), k_size) == 0);
    mf.advise_sequential();
    mf.advise_dontneed();

    const auto off_ok = mf.offset_of(mf.data() + 100, 200);
    SEPPIA_TEST_CHECK(off_ok.has_value());
    SEPPIA_TEST_EQ(*off_ok, std::size_t{100});
    SEPPIA_TEST_CHECK(!mf.offset_of(mf.data() + k_size, 1).has_value());
    SEPPIA_TEST_CHECK(!mf.offset_of(nullptr, 1).has_value());

    (void)mf.is_cached(0, k_size);
    const std::size_t align = mf.direct_align_bytes();
    SEPPIA_TEST_CHECK(align == 0 || (align >= 4096 && (align & (align - 1)) == 0));

    constexpr std::size_t k_aligned_buf = 68 * 1024;
    void* direct_buf = os::alloc_host(k_aligned_buf);
    std::memset(direct_buf, 0, k_aligned_buf);
    mf.read_direct(0, direct_buf, k_aligned_buf);
    SEPPIA_TEST_CHECK(std::memcmp(direct_buf, payload.data(), k_size) == 0);
    std::memset(direct_buf, 0, k_aligned_buf);
    mf.read_direct(4096, direct_buf, 16384);
    SEPPIA_TEST_CHECK(std::memcmp(direct_buf, payload.data() + 4096, 16384) == 0);
    os::free_host(direct_buf, k_aligned_buf);

    std::vector<uint8_t> cached_buf(12345, 0);
    mf.read_cached(1024, cached_buf.data(), cached_buf.size());
    SEPPIA_TEST_CHECK(std::memcmp(cached_buf.data(), payload.data() + 1024, cached_buf.size()) ==
                      0);
#ifdef __linux__
    if (os::host_mem_info().effective_available_bytes() > (std::size_t{8} << 30) + k_size) {
        SEPPIA_TEST_CHECK(mf.prefers_cached_read_cold());
    }
    {
        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
        os::MappedFile mf_low(p);
        SEPPIA_TEST_CHECK(!mf_low.prefers_cached_read_cold());
    }
#endif
    SEPPIA_TEST_THROWS(mf.read_direct(k_size, cached_buf.data(), 4096), std::out_of_range);
    SEPPIA_TEST_THROWS(mf.read_cached(k_size - 10, cached_buf.data(), 20), std::out_of_range);

    os::MappedFile moved(std::move(mf));
    SEPPIA_TEST_CHECK(mf.data() == nullptr);
    SEPPIA_TEST_EQ(moved.size(), k_size);

    const auto empty_p = tmp.child("empty.bin");
    {
        std::ofstream out(empty_p, std::ios::binary | std::ios::trunc);
    }
    os::MappedFile empty_mf(empty_p);
    SEPPIA_TEST_CHECK(empty_mf.empty());
    SEPPIA_TEST_THROWS(os::MappedFile(tmp.path()), std::runtime_error);

    test::ScopedEnv e_home("HOME", "/tmp/seppia-os-home");
    SEPPIA_TEST_EQ(os::home_dir(), std::filesystem::path("/tmp/seppia-os-home"));
}

void test_atomic_replace() {
    test::TempDir tmp("os_replace");
    const auto dst = tmp.child("target.bin");
    const auto t1 = tmp.child("stage1.tmp");
    const auto t2 = tmp.child("stage2.tmp");
    {
        std::ofstream out(t1, std::ios::binary | std::ios::trunc);
        out << "first-payload";
    }
    os::atomic_replace(t1, dst);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(t1));
    SEPPIA_TEST_EQ(os::read_text(dst), std::string("first-payload"));

    {
        std::ofstream out(t2, std::ios::binary | std::ios::trunc);
        out << "second-payload-replaced";
    }
    os::atomic_replace(t2, dst, true);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(t2));
    SEPPIA_TEST_EQ(os::read_text(dst), std::string("second-payload-replaced"));
}

void test_page_size_and_ram_budget() {
    const std::size_t pg = os::page_size_bytes();
    SEPPIA_TEST_CHECK(pg >= 4096 && (pg & (pg - 1)) == 0);

    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", nullptr);
    const os::HostMemInfo info = os::host_mem_info();
    SEPPIA_TEST_CHECK(info.total_bytes > 0 && info.available_bytes > 0 &&
                      info.available_bytes <= info.total_bytes);
    SEPPIA_TEST_CHECK(info.effective_available_bytes() > 0);
    SEPPIA_TEST_CHECK(os::host_pin_headroom_bytes() > 0);

    os::set_env("SEPPIA_HOST_RAM_MB", "10");
    SEPPIA_TEST_EQ(os::ram_total_bytes(), std::size_t{10} << 20);
    const os::HostMemInfo capped = os::host_mem_info();
    const std::size_t capped_avail = capped.effective_available_bytes();
    SEPPIA_TEST_CHECK(capped_avail <= (std::size_t{10} << 20));
    SEPPIA_TEST_CHECK(capped_avail > 0);
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(0, 0));
    SEPPIA_TEST_CHECK(os::has_ram_headroom(4096, 0));
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(capped_avail + 1, 0));
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(4096, capped_avail));
    if (capped_avail > 4096) {
        SEPPIA_TEST_CHECK(os::has_ram_headroom(4096, capped_avail - 4096));
        SEPPIA_TEST_CHECK(!os::has_ram_headroom(4096, capped_avail - 4095));
    }
    test::ScopedEnv pin_zero("SEPPIA_HOST_PIN_LIMIT_MB", "0");
    SEPPIA_TEST_CHECK(!os::within_pin_limit(4096));
}

void test_readonly_file_and_library() {
    test::TempDir tmp("os_pread");
    const auto p = tmp.child("data.bin");
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << "0123456789abcdef";
    }
    const os::FileHandle fh = os::open_readonly(p);
    SEPPIA_TEST_CHECK(fh != os::k_invalid_file);
    std::byte buf[6]{};
    os::pread_all(fh, 4, sizeof(buf), buf);
    SEPPIA_TEST_CHECK(std::memcmp(buf, "456789", 6) == 0);
    SEPPIA_TEST_THROWS(os::pread_all(fh, 14, 4, buf), std::runtime_error);
    os::close_file(fh);
    os::close_file(os::k_invalid_file);

    SEPPIA_TEST_THROWS((void)os::open_readonly(tmp.child("missing.bin")), std::runtime_error);
    SEPPIA_TEST_CHECK(os::open_library({"nonexistent_seppia_lib_xyz.so"}) == nullptr);
    SEPPIA_TEST_CHECK(os::library_symbol(nullptr, "sym") == nullptr);
}

void test_random_and_resolve_seed() {
    SEPPIA_TEST_EQ(os::resolve_seed(std::optional<uint64_t>{0ULL}), uint64_t{0ULL});
    SEPPIA_TEST_EQ(os::resolve_seed(std::optional<uint64_t>{1337ULL}), uint64_t{1337ULL});
    SEPPIA_TEST_EQ(os::resolve_seed(std::optional<uint64_t>{0x123456789abcdef0ULL}),
                   uint64_t{0x123456789abcdef0ULL});

    constexpr std::size_t k_draws = 1024;
    std::unordered_set<uint64_t> seen;
    seen.reserve(k_draws * 2);
    for (std::size_t i = 0; i < k_draws; ++i) {
        const uint64_t a = os::random_seed();
        const uint64_t b = os::resolve_seed(std::nullopt);
        SEPPIA_TEST_CHECK(seen.insert(a).second);
        SEPPIA_TEST_CHECK(seen.insert(b).second);
    }
    SEPPIA_TEST_EQ(seen.size(), k_draws * 2);
}

}  // namespace

int main() {
    return seppia::test::run("core_os_memory", [] {
        test_aligned_alloc();
        test_host_alloc_and_reserve();
        test_copy_stream();
        test_page_size_and_ram_budget();
        test_pin_limit_policy();
        test_pageable_fallback_lifecycle();
        test_mapped_file_direct_and_cached();
        test_atomic_replace();
        test_readonly_file_and_library();
        test_random_and_resolve_seed();
    });
}
