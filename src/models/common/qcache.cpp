#include "models/common/qcache.h"

#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/parse.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

namespace seppia::qcache {
namespace {

std::mutex g_cfg_mu;
std::optional<Config> g_cfg;

constexpr uint32_t k_flag_checksum64 = 1u;
constexpr std::size_t k_footer_bytes = 16;
constexpr uint64_t k_checksum64_seed = 0x243f6a8885a308d3ULL;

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

uint64_t checksum64(const void* data, std::size_t bytes) noexcept {
    Checksum64 cs{};
    cs.update(data, bytes);
    return cs.finish();
}

void write_le64(std::byte* dst, uint64_t v) noexcept {
    for (std::size_t i = 0; i < sizeof(uint64_t); ++i) {
        dst[i] = static_cast<std::byte>((v >> (i * 8)) & 0xFFu);
    }
}

uint64_t read_le64(const std::byte* src) noexcept {
    uint64_t v = 0;
    for (std::size_t i = 0; i < sizeof(uint64_t); ++i) {
        v |= static_cast<uint64_t>(std::to_integer<uint8_t>(src[i])) << (i * 8);
    }
    return v;
}

constexpr uint64_t entry_id(uint32_t role, int32_t layer) noexcept {
    return (static_cast<uint64_t>(role) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(layer));
}

bool is_row_quant_format(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::int8 || fmt == weights::DenseFormat::fp8;
}

uint64_t hash_file_meta(uint64_t h, const std::filesystem::path& p) {
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(p, ec);
    const auto mtime = std::filesystem::last_write_time(p, ec);
    const auto ticks = static_cast<uint64_t>(mtime.time_since_epoch().count());
    h = math::hash_combine(h, math::fnv1a64(p.filename().string()));
    h = math::hash_combine(h, sz);
    h = math::hash_combine(h, ticks);
    return h;
}

bool write_zeros(std::ofstream& out, std::size_t count, Checksum64* cs = nullptr) {
    if (count == 0) return true;
    static constexpr std::array<char, 64> k_zero{};
    while (count > 0) {
        const std::size_t chunk = std::min(count, k_zero.size());
        out.write(k_zero.data(), static_cast<std::streamsize>(chunk));
        if (!out.good()) return false;
        if (cs != nullptr) cs->update(k_zero.data(), chunk);
        count -= chunk;
    }
    return true;
}

bool range_within(uint64_t offset, uint64_t len, uint64_t min_offset, uint64_t limit) noexcept {
    return offset >= min_offset && offset <= limit && len <= limit - offset;
}

}

Archive::Archive(os::MappedFile file, uint64_t cache_key, std::vector<EntryView> entries,
                 std::unordered_map<uint64_t, std::size_t> index) noexcept
    : file_(std::move(file)),
      cache_key_(cache_key),
      entries_(std::move(entries)),
      index_(std::move(index)) {}

const EntryView* Archive::find(uint32_t role, int32_t layer) const noexcept {
    const auto it = index_.find(entry_id(role, layer));
    return it == index_.end() ? nullptr : &entries_[it->second];
}

std::filesystem::path default_dir() {
    if (const std::string custom = env::str("SEPPIA_QCACHE_DIR"); !custom.empty()) {
        return std::filesystem::path(custom);
    }
    if (const std::filesystem::path home = os::home_dir(); !home.empty()) {
        return home / ".cache" / "seppia" / "qcache";
    }
    return {};
}

Config config() {
    std::lock_guard lock(g_cfg_mu);
    if (g_cfg.has_value()) return *g_cfg;
    Config cfg{};
    cfg.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    cfg.dir = default_dir();
    return cfg;
}

void configure(Config cfg) {
    std::lock_guard lock(g_cfg_mu);
    g_cfg = std::move(cfg);
}

uint64_t fingerprint(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path canonical = fs::weakly_canonical(model_path, ec);
    const fs::path& base = ec ? model_path : canonical;
    uint64_t h = math::fnv1a64(base.filename().string());

    if (fs::is_regular_file(base, ec)) {
        h = math::hash_combine(h, 1u);
        return hash_file_meta(h, base);
    }

    if (fs::is_directory(base, ec)) {
        std::vector<fs::path> shards;
        std::vector<fs::path> fallback;
        for (const auto& entry : fs::directory_iterator(base, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string ext = parse::ascii_lower(entry.path().extension().string());
            if (ext == ".safetensors") {
                shards.push_back(entry.path());
            } else if (!entry.path().filename().string().starts_with('.')) {
                fallback.push_back(entry.path());
            }
        }
        auto& files = shards.empty() ? fallback : shards;
        std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
            return a.filename().string() < b.filename().string();
        });
        h = math::hash_combine(h, static_cast<uint64_t>(files.size()));
        for (const fs::path& f : files) h = hash_file_meta(h, f);
    }
    return h;
}

uint64_t key(uint64_t model_fingerprint, weights::DenseFormat format) noexcept {
    return key(model_fingerprint, static_cast<uint64_t>(format));
}

uint64_t key(uint64_t model_fingerprint, uint64_t policy_hash) noexcept {
    uint64_t h = math::hash_combine(model_fingerprint, policy_hash);
    h = math::hash_combine(h, static_cast<uint64_t>(k_version));
    h = math::hash_combine(h, sizeof(Header));
    return math::hash_combine(h, static_cast<uint64_t>(k_flag_checksum64));
}

std::filesystem::path path(const std::filesystem::path& dir, uint64_t cache_key) {
    return dir / (os::hex_u64(cache_key) + ".qcache");
}

std::optional<Archive> load(const std::filesystem::path& file_path, uint64_t expected_key) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file_path, ec)) return std::nullopt;

    os::MappedFile mapped;
    try {
        mapped = os::MappedFile(file_path);
    } catch (const std::exception&) {
        return std::nullopt;
    }

    const std::size_t file_bytes = mapped.size();
    if (file_bytes < sizeof(Header) + k_footer_bytes) return std::nullopt;

    Header hdr{};
    std::memcpy(&hdr, mapped.data(), sizeof(Header));
    if (hdr.magic != k_magic || hdr.version != k_version || hdr.header_bytes != sizeof(Header) ||
        hdr.entry_bytes != sizeof(EntryRecord) || hdr.cache_key != expected_key ||
        hdr.total_file_bytes != file_bytes || hdr.entry_count > k_max_entries ||
        hdr.flags != k_flag_checksum64) {
        return std::nullopt;
    }

    const uint64_t payload_end = file_bytes - k_footer_bytes;
    const std::byte* footer = mapped.data() + payload_end;
    const uint64_t want_hdr_cs = read_le64(footer);
    const uint64_t want_payload_cs = read_le64(footer + 8);
    if (checksum64(mapped.data(), sizeof(Header)) != want_hdr_cs) return std::nullopt;
    if (checksum64(mapped.data() + sizeof(Header),
                   static_cast<std::size_t>(payload_end - sizeof(Header))) != want_payload_cs) {
        return std::nullopt;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(hdr.entry_count) * sizeof(EntryRecord);
    const uint64_t table_end = sizeof(Header) + table_bytes;
    const uint64_t data_start = math::align_up(table_end, k_blob_align_bytes);
    if (table_end > payload_end || data_start > payload_end) return std::nullopt;

    std::vector<EntryView> entries;
    entries.reserve(hdr.entry_count);
    std::unordered_map<uint64_t, std::size_t> index;
    index.reserve(hdr.entry_count);

    for (uint32_t i = 0; i < hdr.entry_count; ++i) {
        EntryRecord rec{};
        std::memcpy(&rec, mapped.data() + sizeof(Header) + static_cast<std::size_t>(i) * sizeof(EntryRecord),
                    sizeof(EntryRecord));

        const auto fmt = static_cast<weights::DenseFormat>(rec.format);
        if (!is_row_quant_format(fmt) || rec.rows <= 0 || rec.cols <= 0) return std::nullopt;

        const uint64_t expect_data = static_cast<uint64_t>(rec.rows) * static_cast<uint64_t>(rec.cols);
        const uint64_t expect_scales = static_cast<uint64_t>(rec.rows) * sizeof(float);
        if (rec.data_bytes != expect_data || rec.scales_bytes != expect_scales) return std::nullopt;
        if (!range_within(rec.data_offset_bytes, rec.data_bytes, data_start, payload_end)) {
            return std::nullopt;
        }
        if (!range_within(rec.scales_offset_bytes, rec.scales_bytes, data_start, payload_end)) {
            return std::nullopt;
        }

        const uint64_t id = entry_id(rec.role, rec.layer);
        if (index.contains(id)) return std::nullopt;

        EntryView view{};
        view.role = rec.role;
        view.layer = rec.layer;
        view.format = fmt;
        view.rows = rec.rows;
        view.cols = rec.cols;
        view.data = mapped.data() + rec.data_offset_bytes;
        view.data_offset_bytes = rec.data_offset_bytes;
        view.data_bytes = static_cast<std::size_t>(rec.data_bytes);
        view.scales = mapped.data() + rec.scales_offset_bytes;
        view.scales_offset_bytes = rec.scales_offset_bytes;
        view.scales_bytes = static_cast<std::size_t>(rec.scales_bytes);

        index.emplace(id, entries.size());
        entries.push_back(view);
    }

    return Archive(std::move(mapped), hdr.cache_key, std::move(entries), std::move(index));
}

bool save(const std::filesystem::path& file_path, uint64_t cache_key,
          std::span<const TensorBlob> blobs) {
    if (file_path.empty() || blobs.size() > k_max_entries) return false;

    const std::filesystem::path parent = file_path.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            log::warn("qcache: unable to create directory " + parent.string() + ": " + ec.message());
            return false;
        }
    }

    std::vector<EntryRecord> records;
    records.reserve(blobs.size());
    std::unordered_map<uint64_t, std::size_t> seen;
    seen.reserve(blobs.size());
    uint64_t cursor = math::align_up(
        static_cast<uint64_t>(sizeof(Header)) + static_cast<uint64_t>(blobs.size()) * sizeof(EntryRecord),
        static_cast<uint64_t>(k_blob_align_bytes));

    for (const TensorBlob& b : blobs) {
        if (!is_row_quant_format(b.format) || b.rows <= 0 || b.cols <= 0) return false;
        if (!seen.emplace(entry_id(b.role, b.layer), records.size()).second) return false;
        const uint64_t expect_data = static_cast<uint64_t>(b.rows) * static_cast<uint64_t>(b.cols);
        const uint64_t expect_scales = static_cast<uint64_t>(b.rows) * sizeof(float);
        if (b.data.size() != expect_data || b.scales.size() != expect_scales) return false;

        EntryRecord rec{};
        rec.role = b.role;
        rec.layer = b.layer;
        rec.format = static_cast<uint32_t>(b.format);
        rec.rows = b.rows;
        rec.cols = b.cols;
        rec.data_offset_bytes = cursor;
        rec.data_bytes = expect_data;
        cursor = math::align_up(cursor + expect_data, static_cast<uint64_t>(k_blob_align_bytes));
        rec.scales_offset_bytes = cursor;
        rec.scales_bytes = expect_scales;
        cursor = math::align_up(cursor + expect_scales, static_cast<uint64_t>(k_blob_align_bytes));
        records.push_back(rec);
    }

    Header hdr{};
    hdr.magic = k_magic;
    hdr.version = k_version;
    hdr.header_bytes = sizeof(Header);
    hdr.entry_bytes = sizeof(EntryRecord);
    hdr.cache_key = cache_key;
    hdr.total_file_bytes = cursor + k_footer_bytes;
    hdr.entry_count = static_cast<uint32_t>(records.size());
    hdr.flags = k_flag_checksum64;

    const std::filesystem::path tmp_path = os::unique_temp_path(file_path);

    auto fail_write = [&](std::string_view detail) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        log::warn("qcache: " + std::string(detail) + " " + file_path.string());
        return false;
    };

    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        log::warn("qcache: unable to write " + file_path.string());
        return false;
    }

    const uint64_t hdr_cs = checksum64(&hdr, sizeof(Header));
    Checksum64 payload_cs{};
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(Header));
    if (!records.empty()) {
        out.write(reinterpret_cast<const char*>(records.data()),
                  static_cast<std::streamsize>(records.size() * sizeof(EntryRecord)));
        payload_cs.update(records.data(), records.size() * sizeof(EntryRecord));
    }
    uint64_t written = sizeof(Header) + static_cast<uint64_t>(records.size()) * sizeof(EntryRecord);

    for (std::size_t i = 0; i < blobs.size(); ++i) {
        if (!write_zeros(out, static_cast<std::size_t>(records[i].data_offset_bytes - written),
                         &payload_cs)) {
            return fail_write("write failed for");
        }
        out.write(reinterpret_cast<const char*>(blobs[i].data.data()),
                  static_cast<std::streamsize>(blobs[i].data.size()));
        payload_cs.update(blobs[i].data.data(), blobs[i].data.size());
        written = records[i].data_offset_bytes + blobs[i].data.size();

        if (!write_zeros(out, static_cast<std::size_t>(records[i].scales_offset_bytes - written),
                         &payload_cs)) {
            return fail_write("write failed for");
        }
        out.write(reinterpret_cast<const char*>(blobs[i].scales.data()),
                  static_cast<std::streamsize>(blobs[i].scales.size()));
        payload_cs.update(blobs[i].scales.data(), blobs[i].scales.size());
        written = records[i].scales_offset_bytes + blobs[i].scales.size();
    }

    if (!write_zeros(out, static_cast<std::size_t>(cursor - written), &payload_cs)) {
        return fail_write("write failed for");
    }

    std::array<std::byte, k_footer_bytes> footer{};
    write_le64(footer.data(), hdr_cs);
    write_le64(footer.data() + 8, payload_cs.finish());
    out.write(reinterpret_cast<const char*>(footer.data()),
              static_cast<std::streamsize>(footer.size()));
    if (!out.good()) {
        return fail_write("write failed for");
    }

    out.flush();
    out.close();
    if (!out.good()) return fail_write("flush failed for");

    try {
        os::atomic_replace(tmp_path, file_path, true);
    } catch (const std::exception& ex) {
        return fail_write(std::string("rename failed (") + ex.what() + ") for");
    }
    return true;
}

}
