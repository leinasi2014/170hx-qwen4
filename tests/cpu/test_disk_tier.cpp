#include "tier/host/disk.h"
#include "test_support.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::tier;

Fingerprint make_fp(uint64_t model_hash = 0x1122334455667788ULL) {
    Fingerprint fp{};
    fp.model_hash = model_hash;
    fp.policy_hash = 0xaabbccddeeff0011ULL;
    fp.edit_hash = 0x42;
    fp.drafter_hash = 0x99;
    fp.kv_format = kv::Format::int8;
    fp.layout_version = 1;
    return fp;
}

Entry make_entry(std::initializer_list<int32_t> tokens, std::initializer_list<int32_t> draft = {}) {
    return Entry{std::vector<int32_t>(tokens), std::vector<int32_t>(draft)};
}

std::vector<std::byte> make_blob(std::size_t n, uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>((seed + i * 17u) & 0xFFu);
    }
    return out;
}

std::size_t count_kv_files(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") ++n;
    }
    return n;
}

std::filesystem::path first_kv_file(const std::filesystem::path& dir) {
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") return entry.path();
    }
    return {};
}

void test_round_trip_and_prefix() {
    test::TempDir tmp("disk_rt");
    auto store = disk::open(tmp.path(), 4096, make_fp());
    SEPPIA_TEST_CHECK(store->kind() == Kind::disk);

    const auto blob_a = make_blob(256, 5);
    const auto id_a = disk::put(*store, make_entry({10, 20, 30}, {7, 8}), blob_a);
    SEPPIA_TEST_CHECK(id_a.has_value());
    SEPPIA_TEST_CHECK((*id_a & (uint64_t{1} << 63)) == 0);

    const auto m = store->meta(*id_a);
    SEPPIA_TEST_CHECK(m != nullptr);
    SEPPIA_TEST_CHECK(m->resident == Location::disk);
    SEPPIA_TEST_EQ(m->payload_bytes, blob_a.size());
    SEPPIA_TEST_EQ(m->entry.drafter_context.size(), std::size_t{2});

    std::vector<std::byte> out(blob_a.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id_a, out));
    SEPPIA_TEST_CHECK(std::memcmp(out.data(), blob_a.data(), blob_a.size()) == 0);

    std::vector<std::byte> wrong_sz(128);
    SEPPIA_TEST_THROWS(disk::get(*store, *id_a, wrong_sz), std::invalid_argument);

    const std::vector<int32_t> exact = {10, 20, 30};
    SEPPIA_TEST_CHECK(!store->find_prefix(exact, 2).has_value());

    const std::vector<int32_t> ext = {10, 20, 30, 40};
    const auto hit = store->find_prefix(ext, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *id_a);
    SEPPIA_TEST_EQ(hit->matched_tokens, 3);
    SEPPIA_TEST_CHECK(hit->resident == Location::disk);
    SEPPIA_TEST_CHECK(!store->find_prefix(ext, 4).has_value());

    const auto st = store->stats();
    SEPPIA_TEST_CHECK(!st.host.has_value());
    SEPPIA_TEST_CHECK(st.disk.has_value());
    SEPPIA_TEST_EQ(st.disk->slots_used, 1);
    SEPPIA_TEST_EQ(st.disk->used_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(st.disk->budget_bytes, std::size_t{4096});

    disk::evict(*store, *id_a);
    SEPPIA_TEST_CHECK(store->meta(*id_a) == nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
}

void test_lru_eviction_and_supersede() {
    test::TempDir tmp("disk_lru");
    auto store = disk::open(tmp.path(), 512, make_fp());

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);

    const auto id1 = disk::put(*store, make_entry({1, 2, 3}), b1);
    const auto id2 = disk::put(*store, make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    std::vector<std::byte> read_buf(200);
    SEPPIA_TEST_CHECK(disk::get(*store, *id1, read_buf));

    const auto id3 = disk::put(*store, make_entry({7, 8, 9}), b3);
    SEPPIA_TEST_CHECK(id3.has_value());

    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{400});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    const auto oversized = make_blob(1024, 9);
    SEPPIA_TEST_CHECK(!disk::put(*store, make_entry({99, 100}), oversized).has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);

    const auto b1_ext = make_blob(250, 11);
    const auto id1_ext = disk::put(*store, make_entry({1, 2, 3, 4, 5}), b1_ext);
    SEPPIA_TEST_CHECK(id1_ext.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id1_ext) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{450});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
}

void test_persistence_across_reopen() {
    test::TempDir tmp("disk_reopen");
    const Fingerprint fp = make_fp(0xdeadbeefcafe0001ULL);
    const auto b1 = make_blob(300, 21);
    const auto b2 = make_blob(300, 42);

    {
        auto store = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_CHECK(disk::put(*store, make_entry({11, 22, 33}, {99}), b1).has_value());
        SEPPIA_TEST_CHECK(disk::put(*store, make_entry({44, 55, 66}, {88}), b2).has_value());
    }

    {
        std::ofstream stale(tmp.child("stale.kv.tmp.123.0"), std::ios::binary);
        stale << "partial";
    }

    {
        auto other = disk::open(tmp.path(), 1024, make_fp(0x9999999999999999ULL));
        SEPPIA_TEST_EQ(other->stats().disk->slots_used, 0);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(tmp.child("stale.kv.tmp.123.0")));
    }

    {
        auto reopened = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, std::size_t{600});

        const std::vector<int32_t> p1 = {11, 22, 33, 77};
        const auto m1 = reopened->find_prefix(p1, 2);
        SEPPIA_TEST_CHECK(m1.has_value());
        std::vector<std::byte> out1(b1.size());
        SEPPIA_TEST_CHECK(disk::get(*reopened, m1->id, out1));
        SEPPIA_TEST_CHECK(std::memcmp(out1.data(), b1.data(), b1.size()) == 0);
        const auto meta1 = reopened->meta(m1->id);
        SEPPIA_TEST_CHECK(meta1 != nullptr && meta1->entry.drafter_context == std::vector<int32_t>{99});

        const std::vector<int32_t> p2 = {44, 55, 66, 77};
        const auto m2 = reopened->find_prefix(p2, 2);
        SEPPIA_TEST_CHECK(m2.has_value());
        std::vector<std::byte> out2(b2.size());
        SEPPIA_TEST_CHECK(disk::get(*reopened, m2->id, out2));
        SEPPIA_TEST_CHECK(std::memcmp(out2.data(), b2.data(), b2.size()) == 0);
    }

    {
        auto tight = disk::open(tmp.path(), 350, fp);
        SEPPIA_TEST_EQ(tight->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(tight->stats().disk->used_bytes, std::size_t{300});
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
        tight->clear();
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
    }
}

void test_layout_version_rejection() {
    const seppia::test::TempDir tmp("seppia_disk_tier_ver");
    Fingerprint fp_v1 = make_fp();
    fp_v1.kv_format = kv::Format::seal42;
    fp_v1.layout_version = 1;

    Fingerprint fp_v2 = fp_v1;
    fp_v2.layout_version = 2;

    const auto b1 = make_blob(256, 0x31);
    const auto b2 = make_blob(256, 0x62);

    {
        auto s1 = disk::open(tmp.path(), 4096, fp_v1);
        SEPPIA_TEST_CHECK(disk::put(*s1, make_entry({10, 20, 30}, {5}), b1).has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
    }

    {
        auto s2 = disk::open(tmp.path(), 4096, fp_v2);
        SEPPIA_TEST_EQ(s2->stats().disk->slots_used, 0);
        const std::vector<int32_t> q = {10, 20, 30, 40};
        SEPPIA_TEST_CHECK(!s2->find_prefix(q, 2).has_value());
        SEPPIA_TEST_CHECK(disk::put(*s2, make_entry({10, 20, 30}, {7}), b2).has_value());
    }

    {
        auto s2_reopen = disk::open(tmp.path(), 4096, fp_v2);
        SEPPIA_TEST_EQ(s2_reopen->stats().disk->slots_used, 1);
        const std::vector<int32_t> q = {10, 20, 30, 40};
        const auto m = s2_reopen->find_prefix(q, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        std::vector<std::byte> out(b2.size());
        SEPPIA_TEST_CHECK(disk::get(*s2_reopen, m->id, out));
        SEPPIA_TEST_CHECK(std::memcmp(out.data(), b2.data(), b2.size()) == 0);
    }
}

void test_endurance_delta_skip_and_mtime_throttle() {
    test::TempDir tmp("disk_endurance");
    auto store = disk::open(tmp.path(), 16384, make_fp(), 4);

    const auto blob_base = make_blob(256, 0x11);
    const auto id_base = disk::put(*store, make_entry({10, 20, 30, 40}, {1}), blob_base);
    SEPPIA_TEST_CHECK(id_base.has_value());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    const auto st0 = store->stats().disk;
    SEPPIA_TEST_CHECK(st0.has_value());
    SEPPIA_TEST_EQ(st0->park_ops, uint64_t{1});
    SEPPIA_TEST_CHECK(st0->bytes_written >= blob_base.size());
    SEPPIA_TEST_EQ(st0->skipped_parks, uint64_t{0});
    SEPPIA_TEST_EQ(st0->restore_ops, uint64_t{0});
    SEPPIA_TEST_EQ(st0->bytes_read, uint64_t{0});

    const auto blob_short = make_blob(320, 0x22);
    const auto id_skip1 =
        disk::put(*store, make_entry({10, 20, 30, 40, 50, 60}, {2}), blob_short);
    SEPPIA_TEST_CHECK(id_skip1.has_value());
    SEPPIA_TEST_EQ(*id_skip1, *id_base);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    const auto st1 = store->stats().disk;
    SEPPIA_TEST_CHECK(st1.has_value());
    SEPPIA_TEST_EQ(st1->bytes_written, st0->bytes_written);
    SEPPIA_TEST_EQ(st1->park_ops, uint64_t{1});
    SEPPIA_TEST_EQ(st1->skipped_parks, uint64_t{1});

    bool producer_called = false;
    const auto id_skip2 = disk::put_stream(
        *store, make_entry({10, 20, 30, 40, 50, 60, 70}, {3}), 384,
        [&]() -> std::span<const std::byte> {
            producer_called = true;
            return blob_short;
        });
    SEPPIA_TEST_CHECK(!producer_called);
    SEPPIA_TEST_CHECK(id_skip2.has_value());
    SEPPIA_TEST_EQ(*id_skip2, *id_base);
    SEPPIA_TEST_EQ(store->stats().disk->bytes_written, st0->bytes_written);
    SEPPIA_TEST_EQ(store->stats().disk->skipped_parks, uint64_t{2});

    const std::vector<int32_t> query = {10, 20, 30, 40, 50, 60, 70};
    const auto hit = store->find_prefix(query, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *id_base);
    SEPPIA_TEST_EQ(hit->matched_tokens, 4);

    const std::filesystem::path kv_file = first_kv_file(tmp.path());
    SEPPIA_TEST_CHECK(!kv_file.empty());
    const auto rewound = std::filesystem::last_write_time(kv_file) - std::chrono::hours(1);
    std::filesystem::last_write_time(kv_file, rewound);
    const auto expected_mtime = std::filesystem::last_write_time(kv_file);

    std::vector<std::byte> restored1(blob_base.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id_base, restored1));
    SEPPIA_TEST_CHECK(std::memcmp(restored1.data(), blob_base.data(), blob_base.size()) == 0);
    SEPPIA_TEST_CHECK(std::filesystem::last_write_time(kv_file) == expected_mtime);

    std::vector<std::byte> restored2(blob_base.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id_base, restored2));
    SEPPIA_TEST_CHECK(std::memcmp(restored2.data(), blob_base.data(), blob_base.size()) == 0);
    SEPPIA_TEST_CHECK(std::filesystem::last_write_time(kv_file) == expected_mtime);

    const auto st_read = store->stats().disk;
    SEPPIA_TEST_CHECK(st_read.has_value());
    SEPPIA_TEST_EQ(st_read->restore_ops, uint64_t{2});
    SEPPIA_TEST_EQ(st_read->bytes_read, static_cast<uint64_t>(2 * blob_base.size()));

    store->note_skipped_park();
    SEPPIA_TEST_EQ(store->stats().disk->skipped_parks, uint64_t{3});

    const auto blob_full = make_blob(512, 0x33);
    const auto id_ext =
        disk::put(*store, make_entry({10, 20, 30, 40, 50, 60, 70, 80}, {9}), blob_full);
    SEPPIA_TEST_CHECK(id_ext.has_value());
    SEPPIA_TEST_CHECK(*id_ext != *id_base);
    SEPPIA_TEST_CHECK(store->meta(*id_base) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id_ext) != nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    const auto st_ext = store->stats().disk;
    SEPPIA_TEST_CHECK(st_ext.has_value());
    SEPPIA_TEST_EQ(st_ext->park_ops, uint64_t{2});
    SEPPIA_TEST_CHECK(st_ext->bytes_written >= st0->bytes_written + blob_full.size());
    SEPPIA_TEST_EQ(st_ext->skipped_parks, uint64_t{3});

    std::vector<std::byte> restored_ext(blob_full.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id_ext, restored_ext));
    SEPPIA_TEST_CHECK(std::memcmp(restored_ext.data(), blob_full.data(), blob_full.size()) == 0);
    SEPPIA_TEST_EQ(store->stats().disk->restore_ops, uint64_t{3});
    SEPPIA_TEST_EQ(store->stats().disk->bytes_read,
                   static_cast<uint64_t>(2 * blob_base.size() + blob_full.size()));
}

void test_delta_skip_updates_lru() {
    test::TempDir tmp("disk_delta_lru");
    auto store = disk::open(tmp.path(), 512, make_fp(), 4);

    const auto b1 = make_blob(200, 0x41);
    const auto b2 = make_blob(200, 0x42);
    const auto b3 = make_blob(200, 0x43);

    const auto id1 = disk::put(*store, make_entry({1, 2, 3, 4}), b1);
    const auto id2 = disk::put(*store, make_entry({10, 20, 30, 40}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());

    const auto skipped = disk::put(*store, make_entry({1, 2, 3, 4, 5}), b1);
    SEPPIA_TEST_CHECK(skipped.has_value() && *skipped == *id1);

    const auto id3 = disk::put(*store, make_entry({100, 200, 300, 400}), b3);
    SEPPIA_TEST_CHECK(id3.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);
}

Entry make_seq_entry(std::size_t count, int32_t base = 1000) {
    Entry e;
    e.tokens.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        e.tokens[i] = base + static_cast<int32_t>(i);
    }
    return e;
}

void test_min_park_tokens_threshold() {
    {
        test::TempDir tmp("disk_min_park");
        auto store = disk::open(tmp.path(), 1 << 20, make_fp(), 0, 4096);
        const auto blob = make_blob(4096, 0x5A);

        int produce_calls = 0;
        const auto s1 = disk::put_stream(*store, make_seq_entry(64), blob.size(),
                                         [&]() -> std::span<const std::byte> {
                                             ++produce_calls;
                                             return blob;
                                         });
        SEPPIA_TEST_CHECK(!s1.has_value());
        const auto s2 = disk::put_stream(*store, make_seq_entry(4095), blob.size(),
                                         [&]() -> std::span<const std::byte> {
                                             ++produce_calls;
                                             return blob;
                                         });
        SEPPIA_TEST_CHECK(!s2.has_value());
        SEPPIA_TEST_EQ(produce_calls, 0);
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});

        const auto st_skip = store->stats().disk;
        SEPPIA_TEST_CHECK(st_skip.has_value());
        SEPPIA_TEST_EQ(st_skip->park_ops, uint64_t{0});
        SEPPIA_TEST_EQ(st_skip->bytes_written, uint64_t{0});
        SEPPIA_TEST_EQ(st_skip->used_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(st_skip->skipped_parks, uint64_t{2});

        const auto id_ok = disk::put(*store, make_seq_entry(4096), blob);
        SEPPIA_TEST_CHECK(id_ok.has_value());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

        const auto st_ok = store->stats().disk;
        SEPPIA_TEST_CHECK(st_ok.has_value());
        SEPPIA_TEST_EQ(st_ok->park_ops, uint64_t{1});
        SEPPIA_TEST_CHECK(st_ok->bytes_written >= blob.size());
        SEPPIA_TEST_EQ(st_ok->skipped_parks, uint64_t{2});

        std::vector<std::byte> out(blob.size());
        SEPPIA_TEST_CHECK(disk::get(*store, *id_ok, out));
        SEPPIA_TEST_CHECK(std::memcmp(out.data(), blob.data(), blob.size()) == 0);
    }

    {
        test::TempDir tmp("disk_min_park_cover");
        const auto fp = make_fp();
        const auto b1 = make_blob(200, 0x31);
        const auto b2 = make_blob(200, 0x32);
        const auto b3 = make_blob(200, 0x33);
        {
            auto seed = disk::open(tmp.path(), 512, fp, 0, 0);
            SEPPIA_TEST_CHECK(disk::put(*seed, make_seq_entry(8, 100), b1).has_value());
            SEPPIA_TEST_CHECK(disk::put(*seed, make_seq_entry(8, 500), b2).has_value());
        }

        auto reopened = disk::open(tmp.path(), 512, fp, 0, 4096);
        const auto cover_id = disk::put(*reopened, make_seq_entry(16, 100), b1);
        SEPPIA_TEST_CHECK(cover_id.has_value());
        SEPPIA_TEST_EQ(reopened->stats().disk->skipped_parks, uint64_t{1});
        SEPPIA_TEST_EQ(reopened->stats().disk->bytes_written, uint64_t{0});
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

        const auto id_big = disk::put(*reopened, make_seq_entry(4096, 9000), b3);
        SEPPIA_TEST_CHECK(id_big.has_value());
        SEPPIA_TEST_CHECK(reopened->meta(*cover_id) != nullptr);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 2);
    }
}

void test_protected_id_prevents_self_eviction() {
    test::TempDir tmp("disk_prot");
    auto store = disk::open(tmp.path(), 512, make_fp(0x0102030405060708ULL));

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);
    const auto b4 = make_blob(400, 4);

    const auto id1 = disk::put(*store, make_entry({1, 2, 3}), b1);
    const auto id2 = disk::put(*store, make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());

    const auto id3 = disk::put(*store, make_entry({7, 8, 9}), b3, *id1);
    SEPPIA_TEST_CHECK(id3.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);

    const auto exact = disk::put(*store, make_entry({1, 2, 3}), b1, *id1);
    SEPPIA_TEST_CHECK(exact.has_value() && *exact == *id1);

    const auto no_fit = disk::put(*store, make_entry({10, 11, 12}), b4, *id1);
    SEPPIA_TEST_CHECK(!no_fit.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);

    const auto sup = disk::put(*store, make_entry({1, 2, 3, 4}), b2, *id1);
    SEPPIA_TEST_CHECK(sup.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*sup) != nullptr);
    std::vector<std::byte> out1(b1.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id1, out1));
    SEPPIA_TEST_CHECK(out1 == b1);
}

void test_checksum_corruption_stale_v1_and_atomic_write() {
    {
        const Fingerprint fp = make_fp(0x5152535455565758ULL);
        for (const std::size_t sz : {std::size_t{4096}, (std::size_t{8} << 20) + 333}) {
            test::TempDir sub("disk_payload_bitflip");
            const auto blob = make_blob(sz, 19);
            {
                auto store = disk::open(sub.path(), std::size_t{32} << 20, fp);
                SEPPIA_TEST_CHECK(
                    disk::put(*store, make_entry({10, 20, 30, 40}), blob).has_value());
            }
            const auto kv_file = first_kv_file(sub.path());
            SEPPIA_TEST_CHECK(!kv_file.empty());
            {
                std::fstream f(kv_file, std::ios::in | std::ios::out | std::ios::binary);
                const std::streamoff flip_off =
                    static_cast<std::streamoff>(disk::k_header_bytes + 4 * sizeof(int32_t) + sz / 2);
                char byte = 0;
                f.seekg(flip_off);
                f.read(&byte, 1);
                byte ^= 0x04;
                f.seekp(flip_off);
                f.write(&byte, 1);
            }
            auto reopened = disk::open(sub.path(), std::size_t{32} << 20, fp);
            const auto hit = reopened->find_prefix(std::vector<int32_t>{10, 20, 30, 40, 50}, 2);
            SEPPIA_TEST_CHECK(hit.has_value());
            std::vector<std::byte> out(sz);
            SEPPIA_TEST_CHECK(!disk::get(*reopened, hit->id, out));
            SEPPIA_TEST_CHECK(reopened->meta(hit->id) == nullptr);
            SEPPIA_TEST_CHECK(!std::filesystem::exists(kv_file));
        }
    }

    {
        test::TempDir tmp("disk_meta_and_v1_heal");
        const Fingerprint fp = make_fp(0x6162636465666768ULL);
        const Fingerprint foreign_fp = make_fp(0x9192939495969798ULL);
        const auto blob = make_blob(2048, 7);
        {
            auto s1 = disk::open(tmp.path(), 64 * 1024, fp);
            SEPPIA_TEST_CHECK(disk::put(*s1, make_entry({1, 2, 3}, {9}), blob).has_value());
            auto s2 = disk::open(tmp.path(), 64 * 1024, foreign_fp);
            SEPPIA_TEST_CHECK(disk::put(*s2, make_entry({4, 5, 6}, {8}), blob).has_value());
        }
        std::filesystem::path own_file;
        std::filesystem::path foreign_file;
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
            const auto name = entry.path().filename().string();
            if (name.starts_with("6162636465666768_")) own_file = entry.path();
            if (name.starts_with("9192939495969798_")) foreign_file = entry.path();
        }
        SEPPIA_TEST_CHECK(!own_file.empty() && !foreign_file.empty());

        {
            std::fstream f(own_file, std::ios::in | std::ios::out | std::ios::binary);
            char byte = 0;
            f.seekg(static_cast<std::streamoff>(disk::k_header_bytes));
            f.read(&byte, 1);
            byte ^= 0x01;
            f.seekp(static_cast<std::streamoff>(disk::k_header_bytes));
            f.write(&byte, 1);
        }

        const auto stale_v1 = tmp.child("stale_v1.kv");
        {
            std::vector<std::byte> v1(80 + 16, std::byte{0});
            std::memcpy(v1.data(), "SPKV", 4);
            const uint32_t ver1 = 1;
            std::memcpy(v1.data() + 4, &ver1, sizeof(ver1));
            std::ofstream out(stale_v1, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(v1.data()),
                      static_cast<std::streamsize>(v1.size()));
        }

        auto healed = disk::open(tmp.path(), 64 * 1024, fp);
        SEPPIA_TEST_EQ(healed->stats().disk->slots_used, 0);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(own_file));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(stale_v1));
        SEPPIA_TEST_CHECK(std::filesystem::exists(foreign_file));

        auto foreign_reopen = disk::open(tmp.path(), 64 * 1024, foreign_fp);
        SEPPIA_TEST_EQ(foreign_reopen->stats().disk->slots_used, 1);
    }

    {
        test::TempDir tmp("disk_atomic_fail");
        const Fingerprint fp = make_fp(0x7172737475767778ULL);
        const auto b1 = make_blob(300, 3);
        auto store = disk::open(tmp.path(), 400, fp);
        const auto id1 = disk::put(*store, make_entry({10, 20, 30}), b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        int calls = 0;
        const auto failed = disk::put_stream(
            *store, make_entry({40, 50, 60}), 300, [&]() -> std::span<const std::byte> {
                if (++calls == 1) return std::span<const std::byte>(b1.data(), 100);
                return {};
            });
        SEPPIA_TEST_CHECK(!failed.has_value());
        SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, b1.size());
        std::vector<std::byte> out(b1.size());
        SEPPIA_TEST_CHECK(disk::get(*store, *id1, out));
        SEPPIA_TEST_CHECK(out == b1);
    }
}

}

int main() {
    return seppia::test::run("test_disk_tier", [] {
        test_round_trip_and_prefix();
        test_lru_eviction_and_supersede();
        test_persistence_across_reopen();
        test_layout_version_rejection();
        test_endurance_delta_skip_and_mtime_throttle();
        test_delta_skip_updates_lru();
        test_min_park_tokens_threshold();
        test_protected_id_prevents_self_eviction();
        test_checksum_corruption_stale_v1_and_atomic_write();
    });
}
