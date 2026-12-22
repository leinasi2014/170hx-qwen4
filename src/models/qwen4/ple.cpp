#include "models/qwen4/ple.h"

#include "core/host/check.h"
#include "core/host/gguf.h"
#include "core/host/math.h"

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_splitmix_m1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t k_splitmix_m2 = 0x94D049BB133111EBULL;
constexpr uint64_t k_prime_stride = 10007ULL;
constexpr std::size_t k_table_ram_headroom_bytes = std::size_t{4} << 30;
constexpr uint64_t k_max_ple_rows =
    static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;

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

}  // namespace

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
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) {
    validate_ple_params(params);
    const std::size_t need_rows = tokens.size() * static_cast<std::size_t>(params.n_heads);
    SEPPIA_CHECK(out_rows.size() >= need_rows, "ple: hash_tokens output span too small");
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[static_cast<std::size_t>(i - s)];
                } else {
                    const int prev_idx = n_prev - (s - i);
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
                out_rows[static_cast<std::size_t>(i * n_heads + h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    const auto c = static_cast<std::size_t>(cols);
    switch (storage) {
        case weights::Storage::f32:      return c * 4;
        case weights::Storage::f16:
        case weights::Storage::bf16:     return c * 2;
        case weights::Storage::fp8_e4m3:
        case weights::Storage::u8:
        case weights::Storage::i8:       return c;
        case weights::Storage::q4_0:     return (c / 32) * 18;
        case weights::Storage::q5_0:     return (c / 32) * 22;
        case weights::Storage::q8_0:     return (c / 32) * 34;
        case weights::Storage::iq4_nl:   return (c / 32) * 18;
        case weights::Storage::mxfp4:    return (c / 32) * 17;
        case weights::Storage::q4_k:     return (c / 256) * 144;
        case weights::Storage::q5_k:     return (c / 256) * 176;
        case weights::Storage::q6_k:     return (c / 256) * 210;
        case weights::Storage::iq4_xs:   return (c / 256) * 136;
        default:
            throw std::runtime_error("ple: unsupported PLE table storage");
    }
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle) {
    owned_files_.clear();
    shards_.clear();
    params_ = {};
    fp8_scale_ = 1.0f;
    row_bytes_ = 0;
    total_rows_ = 0;

    validate_ple_params(params);

    std::vector<os::MappedFile> files;
    std::vector<Shard> shards;
    weights::Storage storage = weights::Storage::bf16;
    float fp8_scale = 1.0f;
    std::size_t row_bytes = 0;
    uint64_t total_rows = 0;

    std::unordered_map<std::string, std::size_t> file_idx;
    auto map_file = [&](const std::filesystem::path& path) -> const os::MappedFile& {
        const std::string key = path.string();
        if (auto it = file_idx.find(key); it != file_idx.end()) {
            return files[it->second];
        }
        files.emplace_back(path, false);
        const std::size_t idx = files.size() - 1;
        file_idx.emplace(key, idx);
        return files[idx];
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
        const os::MappedFile& mf = map_file(gg->file_path);
        SEPPIA_CHECK(gg->file_offset <= mf.size() && gg->bytes <= mf.size() - gg->file_offset,
                     "ple: GGUF table out of bounds");
        advise_table_range(mf.data() + gg->file_offset, gg->bytes);
        shards.push_back(Shard{mf.data() + gg->file_offset, 0, total_rows});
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
            const os::MappedFile& mf = map_file(single->file_path);
            SEPPIA_CHECK(single->file_offset <= mf.size() &&
                             single->bytes <= mf.size() - single->file_offset,
                         "ple: safetensors table out of bounds");
            advise_table_range(mf.data() + single->file_offset, single->bytes);
            shards.push_back(Shard{mf.data() + single->file_offset, 0, total_rows});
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
            const os::MappedFile& mf = map_file(ti->file_path);
            SEPPIA_CHECK(ti->file_offset <= mf.size() && ti->bytes <= mf.size() - ti->file_offset,
                         "ple: shard out of bounds");
            advise_table_range(mf.data() + ti->file_offset, ti->bytes);
            shards.push_back(Shard{mf.data() + ti->file_offset, row_cursor, rows});
            row_cursor += rows;
        }
        total_rows = row_cursor;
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

}  // namespace seppia::models::qwen4
