#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/peer.h"
#include "core/cuda/stream.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "engine/cuda/slot_pool.h"
#include "engine/cuda/validate.h"
#include "engine/host/options.h"
#include "kernels/dense/dense.h"
#include "l1_common.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/qwen4/qwen4_kernels.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l1;

constexpr int k_hidden = 2048;
constexpr int k_hc_count = 4;
constexpr int k_hc_lowrank = 256;
constexpr int k_hc_dim = k_hc_count * k_hidden;
constexpr int k_layers = 8;
constexpr int k_full_interval = 4;
constexpr int k_experts = 256;
constexpr int k_top_k = 8;
constexpr int k_moe_inter = 512;
constexpr int k_vocab = 16384;
constexpr int k_q_heads = 16;
constexpr int k_kv_heads = 2;
constexpr int k_head_dim = 256;
constexpr int k_idx_q_heads = 4;
constexpr int k_idx_kv_heads = 1;
constexpr int k_idx_head_dim = 128;
constexpr int k_gdn_k_heads = 16;
constexpr int k_gdn_v_heads = 32;
constexpr int k_gdn_head_dim = 128;
constexpr int k_gdn_conv_k = 4;

constexpr std::array<int, 5> k_tap_layers = {3, 4, 5, 6, 7};
constexpr int k_dflash_layers = 1;
constexpr int k_dflash_inter = 512;
constexpr int k_dflash_q_heads = 16;
constexpr int k_dflash_kv_heads = 2;
constexpr int k_dflash_head_dim = 128;
constexpr int k_dflash_block_size = 4;
constexpr int32_t k_dflash_mask_token = 16300;
constexpr int k_dflash_conv_k = 2;
constexpr int k_dflash_conv_group = 16;
constexpr int k_dflash_rank = 128;
constexpr int k_dflash_top_k = 16;

constexpr uint32_t k_gguf_type_u32 = 4;
constexpr uint32_t k_gguf_type_f32 = 6;
constexpr uint32_t k_gguf_type_str = 8;
constexpr uint32_t k_gguf_type_arr = 9;
constexpr uint32_t k_ggml_f32 = 0;
constexpr uint32_t k_ggml_q8_0 = 8;
constexpr uint32_t k_ggml_bf16 = 30;

constexpr float k_res_amp = 0.005f;

enum class Pattern : uint8_t { none, router, head, embed };

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
    float amplitude = 0.035f;
    float offset = 0.0f;
    uint64_t seed = 0;
    std::string alias_of;
    float head_ramp = 0.0f;
    Pattern pattern = Pattern::none;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafetensorsFile {
  public:
    explicit SafetensorsFile(uint64_t seed_base = 0x5eed0000ULL) : seed_base_(seed_base) {}

    void add(std::string name, std::vector<int64_t> shape, float amplitude = 0.035f,
             float offset = 0.0f, float head_ramp = 0.0f, Pattern pattern = Pattern::none) {
        TensorSpec t;
        t.name = std::move(name);
        t.shape = std::move(shape);
        t.amplitude = amplitude;
        t.offset = offset;
        t.head_ramp = head_ramp;
        t.pattern = pattern;
        t.seed = math::splitmix64(seed_base_ + specs_.size());
        specs_.push_back(std::move(t));
    }

    void add_alias(std::string name, std::vector<int64_t> shape, std::string target) {
        add(std::move(name), std::move(shape));
        specs_.back().alias_of = std::move(target);
    }

    void write(const std::filesystem::path& path) const {
        std::string header = "{";
        uint64_t offset = 0;
        std::map<std::string, uint64_t> placed;
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            const TensorSpec& t = specs_[i];
            const uint64_t bytes = static_cast<uint64_t>(t.numel()) * 2;
            const bool aliased = !t.alias_of.empty();
            const uint64_t begin = aliased ? placed.at(t.alias_of) : offset;
            placed[t.name] = begin;
            if (i > 0) header += ",";
            header += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (std::size_t d = 0; d < t.shape.size(); ++d) {
                if (d > 0) header += ",";
                header += std::to_string(t.shape[d]);
            }
            header += "],\"data_offsets\":[" + std::to_string(begin) + "," +
                      std::to_string(begin + bytes) + "]}";
            if (!aliased) offset += bytes;
        }
        header += "}";
        while (header.size() % 8 != 0) header += ' ';

        std::ofstream out(path, std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        const uint64_t header_len = header.size();
        out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));

        std::vector<uint16_t> buf;
        for (const TensorSpec& t : specs_) {
            if (!t.alias_of.empty()) continue;
            const int64_t n = t.numel();
            const int64_t cols = t.shape.back();
            constexpr int64_t k_block = int64_t{1} << 20;
            for (int64_t base = 0; base < n; base += k_block) {
                const int64_t cnt = std::min(k_block, n - base);
                buf.resize(static_cast<std::size_t>(cnt));
                for (int64_t i = 0; i < cnt; ++i) {
                    const int64_t idx = base + i;
                    const uint64_t h = math::splitmix64(t.seed + static_cast<uint64_t>(idx));
                    const float u = static_cast<float>(h >> 40) / 16777216.0f;
                    float val = t.offset + t.head_ramp * static_cast<float>(idx) +
                                t.amplitude * (2.0f * u - 1.0f);
                    if (t.pattern != Pattern::none) {
                        const int64_t row = idx / cols;
                        const int64_t col = idx - row * cols;
                        if (t.pattern == Pattern::router) {
                            if (col >= row * 8 && col < row * 8 + 4) val += 1.2f;
                        } else if (t.pattern == Pattern::head) {
                            if (row < 256 && col >= row * 8 && col < row * 8 + 8) val += 0.09f;
                        } else if (t.pattern == Pattern::embed) {
                            const int64_t cls = (row * 17 + 5) % 256;
                            if (col >= cls * 8 && col < cls * 8 + 8) val += 0.55f;
                        }
                    }
                    buf[static_cast<std::size_t>(i)] = f32_to_bf16(val);
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size() * sizeof(uint16_t)));
            }
        }
        SEPPIA_TEST_CHECK(out.good());
    }

  private:
    uint64_t seed_base_ = 0x5eed0000ULL;
    std::vector<TensorSpec> specs_;
};

class GgufWriter {
  public:
    explicit GgufWriter(uint64_t seed_base = 0x99f00000ULL) : seed_base_(seed_base) {}

    void kv_str(std::string key, std::string val) {
        kvs_.push_back({std::move(key), k_gguf_type_str, 0, 0.0f, std::move(val), {}});
    }

    void kv_u32(std::string key, uint32_t val) {
        kvs_.push_back({std::move(key), k_gguf_type_u32, val, 0.0f, {}, {}});
    }

    void kv_f32(std::string key, float val) {
        kvs_.push_back({std::move(key), k_gguf_type_f32, 0, val, {}, {}});
    }

    void kv_u32_arr(std::string key, std::vector<uint32_t> vals) {
        kvs_.push_back({std::move(key), k_gguf_type_arr, 0, 0.0f, {}, std::move(vals)});
    }

    void add(std::string name, std::vector<int64_t> ne, uint32_t ggml_type,
             float amplitude = 0.035f, float offset = 0.0f, float ramp = 0.0f,
             Pattern pattern = Pattern::none) {
        GgufTensor t;
        t.name = std::move(name);
        t.ne = std::move(ne);
        t.ggml_type = ggml_type;
        t.amplitude = amplitude;
        t.offset = offset;
        t.ramp = ramp;
        t.pattern = pattern;
        t.seed = math::splitmix64(seed_base_ + tensors_.size());
        tensors_.push_back(std::move(t));
    }

    void add_alias(std::string name, std::vector<int64_t> ne, uint32_t ggml_type,
                   std::string target) {
        add(std::move(name), std::move(ne), ggml_type);
        tensors_.back().alias_of = std::move(target);
    }

    void write(const std::filesystem::path& path) const {
        constexpr uint64_t k_align = 32;
        std::vector<uint8_t> hdr;
        auto put_pod = [&](const auto& v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            hdr.insert(hdr.end(), p, p + sizeof(v));
        };
        auto put_str = [&](std::string_view s) {
            const uint64_t len = s.size();
            put_pod(len);
            hdr.insert(hdr.end(), reinterpret_cast<const uint8_t*>(s.data()),
                       reinterpret_cast<const uint8_t*>(s.data()) + s.size());
        };

        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_pod(uint32_t{3});
        put_pod(static_cast<uint64_t>(tensors_.size()));
        put_pod(static_cast<uint64_t>(kvs_.size()));

        for (const Kv& kv : kvs_) {
            put_str(kv.key);
            put_pod(kv.type);
            if (kv.type == k_gguf_type_str) {
                put_str(kv.sval);
            } else if (kv.type == k_gguf_type_u32) {
                put_pod(kv.u32);
            } else if (kv.type == k_gguf_type_f32) {
                put_pod(kv.f32);
            } else if (kv.type == k_gguf_type_arr) {
                put_pod(k_gguf_type_u32);
                put_pod(static_cast<uint64_t>(kv.arr.size()));
                for (uint32_t v : kv.arr) put_pod(v);
            }
        }

        auto tensor_bytes = [](const GgufTensor& t) -> uint64_t {
            uint64_t rows = 1;
            for (std::size_t d = 1; d < t.ne.size(); ++d) rows *= static_cast<uint64_t>(t.ne[d]);
            const uint64_t cols = static_cast<uint64_t>(t.ne[0]);
            if (t.ggml_type == k_ggml_f32) return rows * cols * 4;
            if (t.ggml_type == k_ggml_bf16) return rows * cols * 2;
            SEPPIA_TEST_CHECK(t.ggml_type == k_ggml_q8_0 && (cols % 32) == 0);
            return rows * (cols / 32) * 34;
        };

        std::map<std::string, uint64_t> placed;
        std::vector<uint64_t> rel_offsets(tensors_.size());
        uint64_t cur_off = 0;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const GgufTensor& t = tensors_[i];
            if (!t.alias_of.empty()) {
                rel_offsets[i] = placed.at(t.alias_of);
            } else {
                cur_off = math::align_up(cur_off, k_align);
                rel_offsets[i] = cur_off;
                placed[t.name] = cur_off;
                cur_off += tensor_bytes(t);
            }
            put_str(t.name);
            put_pod(static_cast<uint32_t>(t.ne.size()));
            for (int64_t d : t.ne) put_pod(static_cast<uint64_t>(d));
            put_pod(t.ggml_type);
            put_pod(rel_offsets[i]);
        }

        const uint64_t data_base = math::align_up(static_cast<uint64_t>(hdr.size()), k_align);
        hdr.resize(static_cast<std::size_t>(data_base), 0);

        std::ofstream out(path, std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

        uint64_t written = 0;
        std::vector<uint8_t> buf;
        const std::array<char, 32> zeros{};
        for (std::size_t ti = 0; ti < tensors_.size(); ++ti) {
            const GgufTensor& t = tensors_[ti];
            if (!t.alias_of.empty()) continue;
            const uint64_t pad = rel_offsets[ti] - written;
            if (pad > 0) {
                out.write(zeros.data(), static_cast<std::streamsize>(pad));
                written += pad;
            }

            uint64_t rows = 1;
            for (std::size_t d = 1; d < t.ne.size(); ++d) rows *= static_cast<uint64_t>(t.ne[d]);
            const uint64_t cols = static_cast<uint64_t>(t.ne[0]);
            const uint64_t total_elems = rows * cols;

            if (t.ggml_type == k_ggml_f32) {
                buf.resize(static_cast<std::size_t>(total_elems * 4));
                auto* dst = reinterpret_cast<float*>(buf.data());
                for (uint64_t i = 0; i < total_elems; ++i) {
                    const uint64_t h = math::splitmix64(t.seed + i);
                    const float u = static_cast<float>(h >> 40) / 16777216.0f;
                    dst[i] = t.offset + t.ramp * static_cast<float>(i) +
                             t.amplitude * (2.0f * u - 1.0f);
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size()));
                written += buf.size();
            } else if (t.ggml_type == k_ggml_bf16) {
                constexpr uint64_t k_block = uint64_t{1} << 20;
                for (uint64_t base = 0; base < total_elems; base += k_block) {
                    const uint64_t cnt = std::min(k_block, total_elems - base);
                    buf.resize(static_cast<std::size_t>(cnt * 2));
                    auto* dst = reinterpret_cast<uint16_t*>(buf.data());
                    for (uint64_t i = 0; i < cnt; ++i) {
                        const uint64_t idx = base + i;
                        const uint64_t h = math::splitmix64(t.seed + idx);
                        const float u = static_cast<float>(h >> 40) / 16777216.0f;
                        float val = t.offset + t.amplitude * (2.0f * u - 1.0f);
                        if (t.pattern == Pattern::router) {
                            const uint64_t row = idx / cols;
                            const uint64_t col = idx - row * cols;
                            if (col >= row * 8 && col < row * 8 + 4) val += 1.2f;
                        }
                        dst[i] = f32_to_bf16(val);
                    }
                    out.write(reinterpret_cast<const char*>(buf.data()),
                              static_cast<std::streamsize>(buf.size()));
                    written += buf.size();
                }
            } else {
                const uint64_t n_blocks = total_elems / 32;
                constexpr uint64_t k_blk_chunk = uint64_t{1} << 16;
                for (uint64_t b0 = 0; b0 < n_blocks; b0 += k_blk_chunk) {
                    const uint64_t cnt = std::min(k_blk_chunk, n_blocks - b0);
                    buf.resize(static_cast<std::size_t>(cnt * 34));
                    for (uint64_t b = 0; b < cnt; ++b) {
                        const uint64_t gb = b0 + b;
                        uint8_t* dst = buf.data() + b * 34;
                        const uint64_t hs = math::splitmix64(t.seed ^ (gb * 0x9e3779b97f4a7c15ULL));
                        const float scale_u = static_cast<float>((hs >> 40) & 0xFFFFFFu) / 16777216.0f;
                        const uint64_t blk_per_row = cols / 32;
                        const uint64_t row = gb / blk_per_row;
                        const uint64_t col0 = (gb - row * blk_per_row) * 32;
                        const uint64_t emb_cls = (row * 17 + 5) % 256;
                        const bool hit_head = (t.pattern == Pattern::head) && (row < 256) &&
                                              (row * 8 >= col0) && (row * 8 < col0 + 32);
                        const bool hit_embed = (t.pattern == Pattern::embed) &&
                                               (emb_cls * 8 >= col0) && (emb_cls * 8 < col0 + 32);
                        float d = (t.amplitude / 127.0f) * (0.6f + 0.8f * scale_u);
                        if (hit_head) d = 0.10f / 127.0f;
                        if (hit_embed) d = 0.70f / 127.0f;
                        const uint16_t d16 = f32_to_f16(d);
                        std::memcpy(dst, &d16, 2);
                        auto* qs = reinterpret_cast<int8_t*>(dst + 2);
                        for (int k = 0; k < 32; k += 8) {
                            const uint64_t hq = math::splitmix64(hs + static_cast<uint64_t>(k) + 1);
                            for (int j = 0; j < 8; ++j) {
                                const int v = static_cast<int>((hq >> (j * 8)) & 0xFFu) - 128;
                                qs[k + j] = static_cast<int8_t>(std::clamp(v, -127, 127));
                            }
                        }
                        if (hit_head) {
                            for (int k = 0; k < 32; ++k) qs[k] = static_cast<int8_t>(qs[k] / 10);
                            const uint64_t off = row * 8 - col0;
                            for (uint64_t j = 0; j < 8; ++j) qs[off + j] = 114;
                        } else if (hit_embed) {
                            for (int k = 0; k < 32; ++k) qs[k] = static_cast<int8_t>(qs[k] / 2);
                            const uint64_t off = emb_cls * 8 - col0;
                            for (uint64_t j = 0; j < 8; ++j) {
                                qs[off + j] = static_cast<int8_t>(
                                    std::clamp(static_cast<int>(qs[off + j]) + 100, -127, 127));
                            }
                        }
                    }
                    out.write(reinterpret_cast<const char*>(buf.data()),
                              static_cast<std::streamsize>(buf.size()));
                    written += buf.size();
                }
            }
        }
        SEPPIA_TEST_CHECK(out.good());
    }

  private:
    struct Kv {
        std::string key;
        uint32_t type = 0;
        uint32_t u32 = 0;
        float f32 = 0.0f;
        std::string sval;
        std::vector<uint32_t> arr;
    };

    struct GgufTensor {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t ggml_type = 0;
        float amplitude = 0.035f;
        float offset = 0.0f;
        float ramp = 0.0f;
        Pattern pattern = Pattern::none;
        uint64_t seed = 0;
        std::string alias_of;
    };

    uint64_t seed_base_ = 0x99f00000ULL;
    std::vector<Kv> kvs_;
    std::vector<GgufTensor> tensors_;
};

void add_hc_st(SafetensorsFile& f, const std::string& p, bool with_inject) {
    f.add(p + "hc_norm.weight", {k_hc_dim}, 0.02f, 0.0f);
    f.add(p + "input_mix_weight_down.weight", {k_hc_lowrank, k_hc_dim}, 0.02f);
    f.add(p + "input_mix_weight_up.weight", {k_hc_dim, k_hc_lowrank}, 0.02f);
    if (with_inject) f.add(p + "block_inject_weight.weight", {k_hc_count, k_hc_dim}, 0.02f);
}

void write_synthetic_bf16(const std::filesystem::path& dir) {
    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\"model_type\":\"qwen4_moe\",\"hidden_size\":" << k_hidden
            << ",\"num_hidden_layers\":" << k_layers << ",\"num_attention_heads\":" << k_q_heads
            << ",\"num_key_value_heads\":" << k_kv_heads << ",\"head_dim\":" << k_head_dim
            << ",\"moe_intermediate_size\":" << k_moe_inter << ",\"num_experts\":" << k_experts
            << ",\"num_experts_per_tok\":" << k_top_k << ",\"vocab_size\":" << k_vocab
            << ",\"shared_expert_intermediate_size\":" << k_moe_inter
            << ",\"full_attention_interval\":" << k_full_interval
            << ",\"ple_layer_ids\":[],\"rms_norm_eps\":1e-6}";
    }
    SafetensorsFile f(0x5eed1000ULL);
    f.add("model.embed_tokens.weight", {k_vocab, k_hidden}, 0.35f, 0.0f, 0.0f, Pattern::embed);
    f.add("lm_head.weight", {k_vocab, k_hidden}, 0.010f, 0.0f, 0.0f, Pattern::head);
    add_hc_st(f, "model.hyper_connection_mixer.", false);
    const int gdn_key = k_gdn_k_heads * k_gdn_head_dim;
    const int gdn_val = k_gdn_v_heads * k_gdn_head_dim;
    const int gdn_qkv = 2 * gdn_key + gdn_val;
    for (int il = 0; il < k_layers; ++il) {
        const std::string lp = "model.layers." + std::to_string(il) + ".";
        add_hc_st(f, lp + "attn_hyper_connection.", true);
        add_hc_st(f, lp + "mlp_hyper_connection.", true);
        if ((il + 1) % k_full_interval == 0) {
            const std::string ap = lp + "self_attn.";
            f.add(ap + "q_proj.weight", {k_q_heads * k_head_dim * 2, k_hidden});
            f.add(ap + "k_proj.weight", {k_kv_heads * k_head_dim, k_hidden});
            f.add(ap + "v_proj.weight", {k_kv_heads * k_head_dim, k_hidden});
            f.add(ap + "o_proj.weight", {k_hidden, k_q_heads * k_head_dim}, k_res_amp);
            f.add(ap + "q_norm.weight", {k_head_dim}, 0.02f);
            f.add(ap + "k_norm.weight", {k_head_dim}, 0.02f);
            f.add(ap + "indexer.index_qk_proj.weight",
                  {(k_idx_q_heads + k_idx_kv_heads) * k_idx_head_dim, k_hidden});
            f.add(ap + "indexer.q_layernorm.weight", {k_idx_head_dim}, 0.02f);
            f.add(ap + "indexer.k_layernorm.weight", {k_idx_head_dim}, 0.02f);
        } else {
            const std::string gp = lp + "linear_attn.";
            f.add(gp + "in_proj_qkv.weight", {gdn_qkv, k_hidden});
            f.add(gp + "in_proj_z.weight", {gdn_val, k_hidden});
            f.add(gp + "in_proj_b.weight", {k_gdn_v_heads, k_hidden});
            f.add(gp + "in_proj_a.weight", {k_gdn_v_heads, k_hidden});
            f.add(gp + "conv1d.weight", {gdn_qkv, 1, k_gdn_conv_k}, 0.3f);
            f.add(gp + "A_log", {k_gdn_v_heads}, 0.08f, 0.25f, 0.02f);
            f.add(gp + "dt_bias", {k_gdn_v_heads}, 0.08f, -0.15f, 0.01f);
            f.add(gp + "norm.weight", {k_gdn_head_dim}, 0.02f, 1.0f);
            f.add(gp + "out_proj.weight", {k_hidden, gdn_val}, k_res_amp);
        }
        const std::string mp = lp + "mlp.";
        f.add(mp + "gate.weight", {k_experts, k_hidden}, 0.05f, 0.0f, 0.0f, Pattern::router);
        const std::string first_mp = "model.layers.0.mlp.";
        if (il == 0) {
            f.add(mp + "experts.gate_up_proj", {k_experts, 2 * k_moe_inter, k_hidden});
            f.add(mp + "experts.down_proj", {k_experts, k_hidden, k_moe_inter}, k_res_amp);
        } else {
            f.add_alias(mp + "experts.gate_up_proj", {k_experts, 2 * k_moe_inter, k_hidden},
                        first_mp + "experts.gate_up_proj");
            f.add_alias(mp + "experts.down_proj", {k_experts, k_hidden, k_moe_inter},
                        first_mp + "experts.down_proj");
        }
        f.add(mp + "shared_expert.gate_proj.weight", {k_moe_inter, k_hidden});
        f.add(mp + "shared_expert.up_proj.weight", {k_moe_inter, k_hidden});
        f.add(mp + "shared_expert.down_proj.weight", {k_hidden, k_moe_inter}, k_res_amp);
        f.add(mp + "shared_expert_gate.weight", {1, k_hidden}, 0.05f);
    }
    f.write(dir / "model.safetensors");
}

void add_hc_gguf(GgufWriter& g, const std::string& p, bool with_inject, bool merged) {
    g.add(p + "_norm.weight", {k_hc_dim}, k_ggml_f32, 0.02f, 1.0f);
    if (with_inject && merged) {
        g.add(p + "_down_inject.weight", {k_hc_dim, k_hc_lowrank + k_hc_count}, k_ggml_q8_0, 0.02f);
    } else {
        g.add(p + "_down.weight", {k_hc_dim, k_hc_lowrank}, k_ggml_q8_0, 0.02f);
        if (with_inject) {
            g.add(p + "_inject.weight", {k_hc_dim, k_hc_count}, k_ggml_bf16, 0.02f);
        }
    }
    g.add(p + "_up.weight", {k_hc_lowrank, k_hc_dim}, k_ggml_q8_0, 0.02f);
}

std::filesystem::path write_synthetic_gguf_q8(const std::filesystem::path& dir) {
    const std::filesystem::path path = dir / "qwen4_synth_q8_0.gguf";
    GgufWriter g(0x99f10000ULL);
    g.kv_str("general.architecture", "qwen4exp");
    g.kv_u32("general.alignment", 32);
    g.kv_u32("qwen4exp.embedding_length", k_hidden);
    g.kv_u32("qwen4exp.block_count", k_layers);
    g.kv_u32("qwen4exp.attention.head_count", k_q_heads);
    g.kv_u32("qwen4exp.attention.head_count_kv", k_kv_heads);
    g.kv_u32("qwen4exp.attention.key_length", k_head_dim);
    g.kv_u32("qwen4exp.expert_feed_forward_length", k_moe_inter);
    g.kv_u32("qwen4exp.expert_shared_feed_forward_length", k_moe_inter);
    g.kv_u32("qwen4exp.expert_count", k_experts);
    g.kv_u32("qwen4exp.expert_used_count", k_top_k);
    g.kv_u32("qwen4exp.vocab_size", k_vocab);
    g.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    g.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    g.kv_u32("qwen4exp.rope.dimension_count", 64);
    g.kv_u32("qwen4exp.hyper_connection.count", k_hc_count);
    g.kv_u32("qwen4exp.hyper_connection.low_rank", k_hc_lowrank);
    g.kv_u32("qwen4exp.full_attention_interval", k_full_interval);
    g.kv_u32("qwen4exp.ssm.group_count", k_gdn_k_heads);
    g.kv_u32("qwen4exp.ssm.time_step_rank", k_gdn_v_heads);
    g.kv_u32("qwen4exp.ssm.state_size", k_gdn_head_dim);
    g.kv_u32("qwen4exp.ssm.conv_kernel", k_gdn_conv_k);
    g.kv_u32("qwen4exp.attention.indexer.head_count", k_idx_q_heads);
    g.kv_u32("qwen4exp.attention.indexer.key_length", k_idx_head_dim);
    g.kv_u32("qwen4exp.attention.indexer.top_k", 1024);
    g.kv_u32_arr("qwen4exp.attention.compress_ratios", {16});

    g.add("token_embd.weight", {k_hidden, k_vocab}, k_ggml_q8_0, 0.35f, 0.0f, 0.0f, Pattern::embed);
    g.add("output.weight", {k_hidden, k_vocab}, k_ggml_q8_0, 0.010f, 0.0f, 0.0f, Pattern::head);
    add_hc_gguf(g, "output_hc", false, false);

    const int gdn_key = k_gdn_k_heads * k_gdn_head_dim;
    const int gdn_val = k_gdn_v_heads * k_gdn_head_dim;
    const int gdn_qkv = 2 * gdn_key + gdn_val;

    for (int il = 0; il < k_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc_gguf(g, gp + "hc_attn", true, (il % 2) == 1);
        add_hc_gguf(g, gp + "hc_ffn", true, (il % 2) == 1);
        if ((il + 1) % k_full_interval == 0) {
            const int qg_dim = k_q_heads * k_head_dim * 2;
            const int kv_dim = k_kv_heads * k_head_dim;
            if (il == k_full_interval - 1) {
                g.add(gp + "attn_q.weight", {k_hidden, qg_dim}, k_ggml_q8_0);
                g.add(gp + "attn_k.weight", {k_hidden, kv_dim}, k_ggml_q8_0);
                g.add(gp + "attn_v.weight", {k_hidden, kv_dim}, k_ggml_q8_0);
            } else {
                g.add(gp + "attn_qkv.weight", {k_hidden, qg_dim + 2 * kv_dim}, k_ggml_q8_0);
            }
            g.add(gp + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, k_ggml_q8_0,
                  k_res_amp);
            g.add(gp + "attn_q_norm.weight", {k_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "attn_k_norm.weight", {k_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "indexer.q_proj.weight", {k_hidden, k_idx_q_heads * k_idx_head_dim},
                  k_ggml_q8_0);
            g.add(gp + "indexer.k_proj.weight", {k_hidden, k_idx_kv_heads * k_idx_head_dim},
                  k_ggml_q8_0);
            g.add(gp + "indexer.q_norm.weight", {k_idx_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "indexer.k_norm.weight", {k_idx_head_dim}, k_ggml_f32, 0.02f, 1.0f);
        } else {
            if (il < k_full_interval) {
                g.add(gp + "attn_qkv.weight", {k_hidden, gdn_qkv}, k_ggml_q8_0);
                g.add(gp + "attn_gate.weight", {k_hidden, gdn_val}, k_ggml_q8_0);
                g.add(gp + "ssm_beta.weight", {k_hidden, k_gdn_v_heads}, k_ggml_bf16);
                g.add(gp + "ssm_alpha.weight", {k_hidden, k_gdn_v_heads}, k_ggml_bf16);
            } else {
                g.add(gp + "attn_qkv_gate.weight", {k_hidden, gdn_qkv + gdn_val}, k_ggml_q8_0);
                g.add(gp + "ssm_beta_alpha.weight", {k_hidden, 2 * k_gdn_v_heads}, k_ggml_bf16);
            }
            g.add(gp + "ssm_conv1d.weight", {k_gdn_conv_k, gdn_qkv}, k_ggml_f32, 0.3f, 0.0f);
            g.add(gp + "ssm_a", {k_gdn_v_heads}, k_ggml_f32, 0.08f, -0.35f, -0.04f);
            g.add(gp + "ssm_dt.bias", {k_gdn_v_heads}, k_ggml_f32, 0.08f, -0.25f, 0.02f);
            g.add(gp + "ssm_norm.weight", {k_gdn_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "ssm_out.weight", {gdn_val, k_hidden}, k_ggml_q8_0, k_res_amp);
        }

        g.add(gp + "ffn_gate_inp.weight", {k_hidden, k_experts}, k_ggml_bf16, 0.05f, 0.0f, 0.0f,
              Pattern::router);
        if (il == 0) {
            g.add(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_moe_inter, k_experts},
                  k_ggml_q8_0);
            g.add(gp + "ffn_down_exps.weight", {k_moe_inter, k_hidden, k_experts}, k_ggml_q8_0,
                  k_res_amp);
        } else {
            g.add_alias(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_moe_inter, k_experts},
                        k_ggml_q8_0, "blk.0.ffn_gate_up_exps.weight");
            g.add_alias(gp + "ffn_down_exps.weight", {k_moe_inter, k_hidden, k_experts},
                        k_ggml_q8_0, "blk.0.ffn_down_exps.weight");
        }
        g.add(gp + "ffn_gate_shexp.weight", {k_hidden, k_moe_inter}, k_ggml_q8_0);
        g.add(gp + "ffn_up_shexp.weight", {k_hidden, k_moe_inter}, k_ggml_q8_0);
        g.add(gp + "ffn_down_shexp.weight", {k_moe_inter, k_hidden}, k_ggml_q8_0, k_res_amp);
        g.add(gp + "ffn_gate_inp_shexp.weight", {k_hidden, 1}, k_ggml_bf16, 0.05f);
    }

    g.write(path);
    return path;
}

void write_synthetic_dflash2(const std::filesystem::path& dir) {
    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\""
            << ",\"hidden_size\":" << k_hidden << ",\"intermediate_size\":" << k_dflash_inter
            << ",\"num_hidden_layers\":" << k_dflash_layers
            << ",\"num_attention_heads\":" << k_dflash_q_heads
            << ",\"num_key_value_heads\":" << k_dflash_kv_heads
            << ",\"head_dim\":" << k_dflash_head_dim << ",\"vocab_size\":" << k_vocab
            << ",\"sliding_window\":2048,\"use_sliding_window\":true,\"is_causal\":true"
            << ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000000"
            << ",\"dflash_config\":{\"block_size\":" << k_dflash_block_size
            << ",\"mask_token_id\":" << k_dflash_mask_token
            << ",\"conv_kernel_size\":" << k_dflash_conv_k
            << ",\"conv_group_size\":" << k_dflash_conv_group
            << ",\"selector_rank\":" << k_dflash_rank
            << ",\"selector_top_k\":" << k_dflash_top_k
            << ",\"output_multiplier\":1.0,\"target_layer_ids\":[";
        for (std::size_t i = 0; i < k_tap_layers.size(); ++i) {
            if (i > 0) cfg << ",";
            cfg << k_tap_layers[i];
        }
        cfg << "]}}";
    }
    SafetensorsFile f(0xdf1a5200ULL);
    const int num_taps = static_cast<int>(k_tap_layers.size());
    const int q_dim = k_dflash_q_heads * k_dflash_head_dim;
    const int kv_dim = k_dflash_kv_heads * k_dflash_head_dim;
    const int conv_proj = 2 * k_dflash_conv_k * (k_hidden / k_dflash_conv_group);
    f.add("fc.weight", {k_hidden, num_taps * k_hidden}, 0.02f);
    f.add("hidden_norm.weight", {k_hidden}, 0.02f, 1.0f);
    f.add("norm.weight", {k_hidden}, 0.02f, 1.0f);
    f.add("candidate_selector.hidden_projection.weight", {k_dflash_rank, k_hidden}, 0.02f);
    f.add("candidate_selector.predecessor_codebook", {k_vocab, k_dflash_rank}, 0.02f);
    f.add("candidate_selector.successor_codebook", {k_vocab, k_dflash_rank}, 0.02f);
    for (int l = 0; l < k_dflash_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        f.add(p + "input_layernorm.weight", {k_hidden}, 0.02f, 1.0f);
        f.add(p + "post_attention_layernorm.weight", {k_hidden}, 0.02f, 1.0f);
        f.add(p + "self_attn.q_norm.weight", {k_dflash_head_dim}, 0.02f, 1.0f);
        f.add(p + "self_attn.k_norm.weight", {k_dflash_head_dim}, 0.02f, 1.0f);
        f.add(p + "self_attn.q_proj.weight", {q_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.k_proj.weight", {kv_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.v_proj.weight", {kv_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.o_proj.weight", {k_hidden, q_dim}, 0.02f);
        f.add(p + "mlp.gate_proj.weight", {k_dflash_inter, k_hidden}, 0.02f);
        f.add(p + "mlp.up_proj.weight", {k_dflash_inter, k_hidden}, 0.02f);
        f.add(p + "mlp.down_proj.weight", {k_hidden, k_dflash_inter}, 0.02f);
        f.add(p + "attention_conv.base_kernel", {2, k_dflash_conv_k, k_hidden}, 0.02f);
        f.add(p + "attention_conv.kernel_projection.weight", {conv_proj, k_hidden}, 0.02f);
        f.add(p + "mlp_conv.base_kernel", {2, k_dflash_conv_k, k_hidden}, 0.02f);
        f.add(p + "mlp_conv.kernel_projection.weight", {conv_proj, k_hidden}, 0.02f);
    }
    f.write(dir / "model.safetensors");
}

Options synthetic_options(const std::filesystem::path& path, bool graphs, int tp_ranks,
                          AllReduceMode ar_mode = AllReduceMode::auto_pick,
                          bool force_bf16_dense = false) {
    Options opt = make_base_options(path, 2048, graphs, false);
    opt.overrides.prefill_chunk_tokens = 96;
    if (force_bf16_dense) opt.overrides.dense = weights::DenseFormat::bf16;
    if (tp_ranks > 1) {
        opt.devices.clear();
        for (int r = 0; r < tp_ranks; ++r) opt.devices.push_back(r);
        opt.parallel = ParallelMode::tp;
        opt.allreduce = ar_mode;
    }
    return opt;
}

std::vector<int32_t> synth_ids(uint64_t seed, int n) {
    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(500 + (s % (k_vocab - 1000)));
    }
    return ids;
}

int argmax_of(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return worst;
}

double rel_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double s2 = 0.0;
    double n2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s2 += d * d;
        n2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(s2 / std::max(n2, 1e-30));
}

double logits_spread(const std::vector<float>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return static_cast<double>(*hi - *lo);
}

std::vector<std::vector<float>> collect_logits(const Options& opt,
                                               const std::vector<int32_t>& prompt,
                                               const std::vector<int32_t>& fed) {
    std::vector<std::vector<float>> out;
    validate::LogitsSession s(opt);
    out.push_back(s.prefill_logits(prompt));
    int pos = static_cast<int>(prompt.size());
    for (const int32_t tok : fed) out.push_back(s.decode_logits(tok, pos++));
    return out;
}

void compare_logits_matrix(const char* fmt_tag, const std::filesystem::path& path, int tp_ranks,
                           AllReduceMode primary_ar, bool force_bf16_dense) {
    const std::vector<int32_t> prompt = synth_ids(137, 300);
    std::vector<std::vector<float>> single_logits;
    std::vector<int32_t> fed;
    {
        validate::LogitsSession s(synthetic_options(path, true, 1, AllReduceMode::auto_pick,
                                                    force_bf16_dense));
        single_logits.push_back(s.prefill_logits(prompt));
        int pos = static_cast<int>(prompt.size());
        for (int step = 0; step < 6; ++step) {
            const int32_t tok = static_cast<int32_t>(argmax_of(single_logits.back()));
            fed.push_back(tok);
            single_logits.push_back(s.decode_logits(tok, pos++));
        }
    }

    perf::state().reset();
    const auto tp_graph_primary = collect_logits(
        synthetic_options(path, true, tp_ranks, primary_ar, force_bf16_dense), prompt, fed);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);

    const auto tp_eager_primary = collect_logits(
        synthetic_options(path, false, tp_ranks, primary_ar, force_bf16_dense), prompt, fed);

    perf::state().reset();
    const auto tp_graph_bounce = collect_logits(
        synthetic_options(path, true, tp_ranks, AllReduceMode::bounce, force_bf16_dense), prompt,
        fed);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);

    auto check_vs_single = [&](const char* cfg_tag, const std::vector<std::vector<float>>& tp) {
        SEPPIA_TEST_EQ(single_logits.size(), tp.size());
        double worst_abs = 0.0;
        double worst_rel = 0.0;
        for (std::size_t i = 0; i < single_logits.size(); ++i) {
            const double spread = logits_spread(single_logits[i]);
            const double diff = max_abs_diff(single_logits[i], tp[i]);
            const double r2 = rel_l2_diff(single_logits[i], tp[i]);
            const int as = argmax_of(single_logits[i]);
            const int at = argmax_of(tp[i]);
            if (diff >= 1e-2 || as != at) {
                std::printf(
                    "  [TP=%d %s] %s pos %zu: spread=%.3f diff=%.4e relL2=%.4f argmax=(%d,%d)\n",
                    tp_ranks, fmt_tag, cfg_tag, i, spread, diff, r2, as, at);
                std::fflush(stdout);
            }
            SEPPIA_TEST_CHECK(spread > 1e-3);
            SEPPIA_TEST_CHECK(diff < 1e-2);
            SEPPIA_TEST_EQ(as, at);
            worst_abs = std::max(worst_abs, diff);
            worst_rel = std::max(worst_rel, r2);
        }
        std::printf(
            "PASS [TP=%d %s] logits %s: %zu pos, max|single-tp|=%.3e relL2=%.4f (spread %.3f)\n",
            tp_ranks, fmt_tag, cfg_tag, single_logits.size(), worst_abs, worst_rel,
            logits_spread(single_logits[0]));
    };

    check_vs_single("graphs=1 ar=primary", tp_graph_primary);
    check_vs_single("graphs=0 ar=primary", tp_eager_primary);
    check_vs_single("graphs=1 ar=bounce ", tp_graph_bounce);

    double max_ge = 0.0;
    double max_db = 0.0;
    for (std::size_t i = 0; i < tp_graph_primary.size(); ++i) {
        max_ge = std::max(max_ge, max_abs_diff(tp_graph_primary[i], tp_eager_primary[i]));
        max_db = std::max(max_db, max_abs_diff(tp_graph_primary[i], tp_graph_bounce[i]));
    }
    SEPPIA_TEST_CHECK(max_ge == 0.0);
    SEPPIA_TEST_CHECK(max_db == 0.0);
    std::printf("PASS [TP=%d %s] exact parity: max|graph-eager|=%.1e max|direct-bounce|=%.1e\n",
                tp_ranks, fmt_tag, max_ge, max_db);
}

GenOut generate_with(Engine& e, const std::vector<int32_t>& ids, int n) {
    return run_generate(e, ids, n, greedy_sampling());
}

struct TurnPrompts {
    std::vector<int32_t> repeated;
    std::vector<int32_t> extended;
    std::vector<int32_t> diverged;
};

TurnPrompts make_turn_prompts() {
    const std::vector<int32_t> base = synth_ids(77, 200);
    TurnPrompts p;
    for (int r = 0; r < 4; ++r) {
        p.repeated.insert(p.repeated.end(), base.begin(), base.begin() + 48);
    }
    p.extended = p.repeated;
    p.extended.insert(p.extended.end(), base.begin() + 100, base.begin() + 130);
    p.diverged.assign(p.repeated.begin(), p.repeated.begin() + 150);
    p.diverged.insert(p.diverged.end(), base.begin() + 150, base.begin() + 170);
    return p;
}

std::vector<GenOut> compare_plain_generation(const char* fmt_tag, const std::filesystem::path& path,
                                             int tp_ranks, bool graphs, AllReduceMode ar_mode,
                                             bool force_bf16_dense) {
    const TurnPrompts p = make_turn_prompts();
    auto run = [&](int ranks) {
        auto engine =
            open_engine(synthetic_options(path, graphs, ranks, ar_mode, force_bf16_dense));
        std::vector<GenOut> outs;
        outs.push_back(generate_with(*engine, p.repeated, 32));
        outs.push_back(generate_with(*engine, p.extended, 20));
        outs.push_back(generate_with(*engine, p.diverged, 20));
        outs.push_back(generate_with(*engine, p.repeated, 20));
        return outs;
    };
    perf::state().reset();
    const std::vector<GenOut> single = run(1);
    perf::state().reset();
    const std::vector<GenOut> tp = run(tp_ranks);
    if (graphs) {
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
    }
    SEPPIA_TEST_EQ(single.size(), tp.size());
    for (std::size_t i = 0; i < single.size(); ++i) {
        SEPPIA_TEST_CHECK(!single[i].tokens.empty());
        SEPPIA_TEST_CHECK(tp[i].tokens == single[i].tokens);
        SEPPIA_TEST_EQ(static_cast<int>(single[i].stats.reuse), static_cast<int>(tp[i].stats.reuse));
    }
    std::printf("PASS [TP=%d %s] plain generation graphs=%d: reuse modes", tp_ranks, fmt_tag,
                graphs ? 1 : 0);
    for (const GenOut& g : tp) std::printf(" %s", std::string(name_of(g.stats.reuse)).c_str());
    std::printf("\n");
    return single;
}

class TapProbeDrafter final : public draft::Drafter {
  public:
    TapProbeDrafter(int device, std::vector<std::vector<int32_t>> scripted)
        : device_(device), scripted_(std::move(scripted)) {
        const cuda::ScopedDevice guard(device_);
        dev_tokens_ =
            cuda::DeviceBuffer(static_cast<std::size_t>(k_dflash_block_size) * sizeof(int32_t));
    }

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return k_tap_layers; }
    int max_tokens() const noexcept override { return k_dflash_block_size - 1; }
    uint64_t fingerprint_hash() const noexcept override { return 0x7a9002ULL; }

    draft::Proposal proposal_buffers() const noexcept override {
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = static_cast<const int32_t*>(dev_tokens_.data());
        p.max_tokens = k_dflash_block_size - 1;
        p.host_count = 0;
        return p;
    }

    void reset(Stream) override {
        prefill_taps_.clear();
        decode_taps_.clear();
        round_ = 0;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        SEPPIA_TEST_CHECK(!tokens.empty() && taps_bf16_dev != nullptr);
        const std::size_t row_elems = k_tap_layers.size() * static_cast<std::size_t>(k_hidden);
        SEPPIA_TEST_EQ(prefill_taps_.size(), static_cast<std::size_t>(start_token_pos) * row_elems);
        capture_taps(taps_bf16_dev, static_cast<int>(tokens.size()), stream, prefill_taps_);
    }

    draft::Proposal propose(int32_t, int, float, uint64_t, Stream stream) override {
        return emit_scripted(stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos, float,
                            uint64_t, Stream stream) override {
        SEPPIA_TEST_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr &&
                          first_verified_pos >= 1);
        capture_taps(verified_taps_bf16_dev, static_cast<int>(verified_tokens.size()), stream,
                     decode_taps_);
        return emit_scripted(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        SEPPIA_TEST_CHECK(verified_taps_bf16_dev != nullptr && first_accepted_pos >= 1);
        capture_taps(verified_taps_bf16_dev, static_cast<int>(accepted_tokens.size()) + 1, stream,
                     decode_taps_);
    }

    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

    const std::vector<uint16_t>& prefill_taps() const noexcept { return prefill_taps_; }
    const std::vector<uint16_t>& decode_taps() const noexcept { return decode_taps_; }

  private:
    draft::Proposal emit_scripted(Stream stream) {
        draft::Proposal p = proposal_buffers();
        if (round_ >= scripted_.size() || scripted_[round_].empty()) {
            ++round_;
            p.host_count = 0;
            return p;
        }
        const std::vector<int32_t>& toks = scripted_[round_++];
        const int k = static_cast<int>(toks.size());
        SEPPIA_TEST_CHECK(k <= k_dflash_block_size - 1);
        const cuda::ScopedDevice guard(device_);
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), toks.data(),
                                   static_cast<std::size_t>(k) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        p.host_count = k;
        return p;
    }

    void capture_taps(const uint16_t* taps_dev, int rows, Stream stream,
                      std::vector<uint16_t>& dst) {
        const std::size_t elems = static_cast<std::size_t>(rows) * k_tap_layers.size() *
                                  static_cast<std::size_t>(k_hidden);
        const std::size_t base = dst.size();
        dst.resize(base + elems);
        const cuda::ScopedDevice guard(device_);
        CUDA_CHECK(cudaMemcpyAsync(dst.data() + base, taps_dev, elems * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);
    }

    int device_ = 0;
    cuda::DeviceBuffer dev_tokens_;
    std::vector<std::vector<int32_t>> scripted_;
    std::size_t round_ = 0;
    std::vector<uint16_t> prefill_taps_;
    std::vector<uint16_t> decode_taps_;
};

void verify_tap_buffers(const char* fmt_tag, const char* tag,
                        const std::vector<uint16_t>& single_taps,
                        const std::vector<uint16_t>& tp_taps, int rows) {
    const std::size_t n_taps = k_tap_layers.size();
    const std::size_t expect =
        static_cast<std::size_t>(rows) * n_taps * static_cast<std::size_t>(k_hidden);
    SEPPIA_TEST_EQ(single_taps.size(), expect);
    SEPPIA_TEST_EQ(tp_taps.size(), expect);

    double overall_worst = 0.0;
    double overall_rel = 0.0;
    for (std::size_t slot = 0; slot < n_taps; ++slot) {
        float lo = 1e30f;
        float hi = -1e30f;
        double slot_worst = 0.0;
        double s2 = 0.0;
        double n2 = 0.0;
        for (int r = 0; r < rows; ++r) {
            const std::size_t off =
                (static_cast<std::size_t>(r) * n_taps + slot) * static_cast<std::size_t>(k_hidden);
            for (int d = 0; d < k_hidden; ++d) {
                const float a = bf16_to_f32(single_taps[off + static_cast<std::size_t>(d)]);
                const float b = bf16_to_f32(tp_taps[off + static_cast<std::size_t>(d)]);
                SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(b));
                lo = std::min(lo, a);
                hi = std::max(hi, a);
                const double diff = static_cast<double>(a) - static_cast<double>(b);
                slot_worst = std::max(slot_worst, std::fabs(diff));
                s2 += diff * diff;
                n2 += static_cast<double>(a) * static_cast<double>(a);
            }
        }
        const double slot_rel = std::sqrt(s2 / std::max(n2, 1e-30));
        SEPPIA_TEST_CHECK(static_cast<double>(hi - lo) > 1e-3);
        SEPPIA_TEST_CHECK(slot_worst < 3e-2);
        SEPPIA_TEST_CHECK(slot_rel < 1e-2);
        overall_worst = std::max(overall_worst, slot_worst);
        overall_rel = std::max(overall_rel, slot_rel);
    }
    std::printf("PASS [%s] %s taps: rows=%d slots=%zu, max|single-tp|=%.3e relL2=%.4f\n", fmt_tag,
                tag, rows, n_taps, overall_worst, overall_rel);
}

void compare_taps_and_spec_rollback(const char* fmt_tag, const std::filesystem::path& path,
                                    int tp_ranks, AllReduceMode ar_mode, bool force_bf16_dense) {
    const std::vector<int32_t> prompt = synth_ids(103, 220);
    constexpr int k_gen = 12;

    std::vector<int32_t> truth;
    {
        auto eng = open_engine(
            synthetic_options(path, true, 1, AllReduceMode::auto_pick, force_bf16_dense));
        truth = generate_with(*eng, prompt, k_gen).tokens;
    }
    SEPPIA_TEST_EQ(truth.size(), static_cast<std::size_t>(k_gen));
    auto wrong_tok = [](int32_t t) noexcept -> int32_t {
        return (t + 777) % (k_vocab - 100) + 10;
    };

    const std::vector<std::vector<int32_t>> scripted = {
        {truth[1], truth[2], wrong_tok(truth[3])},
        {wrong_tok(truth[4]), wrong_tok(truth[5]), wrong_tok(truth[6])},
        {truth[5], truth[6], truth[7]},
        {truth[9], wrong_tok(truth[10])},
    };

    struct RunResult {
        std::vector<int32_t> tokens;
        models::SpecStats stats{};
        std::vector<uint16_t> prefill_taps;
        std::vector<uint16_t> decode_taps;
    };

    auto run = [&](int ranks) -> RunResult {
        Options opt = synthetic_options(path, true, ranks, ar_mode, force_bf16_dense);
        opt.overrides.drafter = draft::Kind::dflash2;
        const std::vector<int> devs = resolved_devices(opt);
        CUDA_CHECK(cudaSetDevice(devs.front()));
        const gpu::Facts facts = gpu::read(devs.front());
        const ResolvedOptions resolved = resolve_options(opt, facts);
        register_builtin_models();
        const models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, true);
        auto rt = models::open_model(cfg, edit::Plan{});
        const int hd = rt->head_device() >= 0 ? rt->head_device() : devs.front();
        SEPPIA_TEST_EQ(hd, devs.front());
        CUDA_CHECK(cudaSetDevice(hd));

        TapProbeDrafter probe(hd, scripted);
        rt->bind_drafter(&probe);
        rt->finalize_ctx_and_graphs(2048);

        const models::PrefillRequest req{
            .tokens = prompt,
            .images = {},
            .start_pos = 0,
            .record_taps = true,
            .cancel = {},
        };
        const models::PrefillResult pre = rt->prefill(req, &probe);
        RunResult out;
        out.stats = rt->run_spec_decode(
            pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, greedy_sampling(), {},
            probe,
            [&](std::span<const int32_t> chunk) {
                out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
                return true;
            },
            CancelToken{});
        cuda::sync_download(rt->stream());
        out.prefill_taps = probe.prefill_taps();
        out.decode_taps = probe.decode_taps();
        return out;
    };

    perf::state().reset();
    const RunResult single = run(1);
    perf::state().reset();
    const RunResult tp = run(tp_ranks);
    SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
    SEPPIA_TEST_CHECK(single.tokens == truth);
    SEPPIA_TEST_CHECK(tp.tokens == truth);
    SEPPIA_TEST_EQ(single.stats.rounds, tp.stats.rounds);
    SEPPIA_TEST_EQ(single.stats.accepted_tokens, tp.stats.accepted_tokens);
    SEPPIA_TEST_EQ(tp.stats.accepted_tokens, 6);
    verify_tap_buffers(fmt_tag, "prefill", single.prefill_taps, tp.prefill_taps,
                       static_cast<int>(prompt.size()));
    verify_tap_buffers(fmt_tag, "decode_spec", single.decode_taps, tp.decode_taps, k_gen - 1);
    std::printf(
        "PASS [TP=%d %s] spec rollback+taps: rounds=%d accepted=%d/%d (partial+zero+full)\n",
        tp_ranks, fmt_tag, tp.stats.rounds, tp.stats.accepted_tokens, k_gen - 1);
}

void compare_dflash2_generation(const char* fmt_tag, const std::filesystem::path& path,
                                const std::filesystem::path& dflash_dir, int tp_ranks, bool graphs,
                                AllReduceMode ar_mode, bool force_bf16_dense,
                                const std::vector<GenOut>& greedy_ref) {
    const TurnPrompts p = make_turn_prompts();
    auto run = [&](int ranks) {
        Options opt = synthetic_options(path, graphs, ranks, ar_mode, force_bf16_dense);
        opt.overrides.drafter = draft::Kind::dflash2;
        opt.drafter.weights_path = dflash_dir;
        opt.drafter.max_tokens = k_dflash_block_size - 1;
        opt.drafter.min_confidence = 0.0f;
        opt.drafter.min_confidence_explicit = true;
        auto engine = open_engine(opt);
        SEPPIA_TEST_EQ(static_cast<int>(engine->live_stats().drafter),
                       static_cast<int>(draft::Kind::dflash2));
        std::vector<GenOut> outs;
        outs.push_back(generate_with(*engine, p.repeated, 24));
        outs.push_back(generate_with(*engine, p.extended, 16));
        outs.push_back(generate_with(*engine, p.diverged, 16));
        outs.push_back(generate_with(*engine, p.repeated, 16));
        return outs;
    };
    perf::state().reset();
    const std::vector<GenOut> single = run(1);
    perf::state().reset();
    const std::vector<GenOut> tp = run(tp_ranks);
    if (graphs) {
        SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
    }
    SEPPIA_TEST_EQ(single.size(), tp.size());
    int rounds = 0;
    int accepted = 0;
    for (std::size_t i = 0; i < single.size(); ++i) {
        SEPPIA_TEST_CHECK(!single[i].tokens.empty());
        SEPPIA_TEST_CHECK(tp[i].tokens == single[i].tokens);
        if (i < greedy_ref.size()) {
            const std::size_t n = std::min(tp[i].tokens.size(), greedy_ref[i].tokens.size());
            SEPPIA_TEST_CHECK(
                std::equal(tp[i].tokens.begin(), tp[i].tokens.begin() + static_cast<std::ptrdiff_t>(n),
                           greedy_ref[i].tokens.begin()));
        }
        SEPPIA_TEST_EQ(static_cast<int>(single[i].stats.reuse), static_cast<int>(tp[i].stats.reuse));
        rounds += tp[i].stats.spec_rounds;
        accepted += tp[i].stats.spec_accepted_tokens;
    }
    SEPPIA_TEST_CHECK(rounds > 0);
    std::printf("PASS [TP=%d %s] dflash2 graphs=%d: reuse modes", tp_ranks, fmt_tag,
                graphs ? 1 : 0);
    for (const GenOut& g : tp) std::printf(" %s", std::string(name_of(g.stats.reuse)).c_str());
    std::printf(", spec rounds=%d accepted=%d\n", rounds, accepted);
}

void compare_sharded_penalties_and_temp(const char* fmt_tag, const std::filesystem::path& path,
                                        const std::filesystem::path& dflash_dir, int tp_ranks,
                                        AllReduceMode ar_mode, bool force_bf16_dense) {
    const std::vector<int32_t> prompt = synth_ids(271, 180);

    auto make_opt = [&](int ranks, bool use_dflash) {
        Options opt = synthetic_options(path, true, ranks, ar_mode, force_bf16_dense);
        if (use_dflash) {
            opt.overrides.drafter = draft::Kind::dflash2;
            opt.drafter.weights_path = dflash_dir;
            opt.drafter.max_tokens = k_dflash_block_size - 1;
            opt.drafter.min_confidence = 0.0f;
            opt.drafter.min_confidence_explicit = true;
        }
        return opt;
    };

    Sampling greedy_pen{};
    greedy_pen.temperature = 0.0f;
    greedy_pen.repetition_penalty = 1.25f;
    greedy_pen.frequency_penalty = 0.3f;
    greedy_pen.presence_penalty = 0.2f;

    {
        auto eng_single = open_engine(make_opt(1, false));
        auto eng_tp = open_engine(make_opt(tp_ranks, false));
        const GenOut r_single = run_generate(*eng_single, prompt, 20, greedy_pen);
        perf::state().reset();
        const GenOut r_tp = run_generate(*eng_tp, prompt, 20, greedy_pen);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        SEPPIA_TEST_CHECK(r_tp.tokens == r_single.tokens);

        Sampling topk1_temp = greedy_pen;
        topk1_temp.temperature = 0.7f;
        topk1_temp.top_k = 1;
        topk1_temp.seed = 42ULL;
        const GenOut k1_single = run_generate(*eng_single, prompt, 20, topk1_temp);
        perf::state().reset();
        const GenOut k1_tp = run_generate(*eng_tp, prompt, 20, topk1_temp);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        SEPPIA_TEST_CHECK(k1_tp.tokens == k1_single.tokens);
        SEPPIA_TEST_CHECK(k1_tp.tokens == r_single.tokens);
    }

    {
        auto eng_single = open_engine(make_opt(1, true));
        auto eng_tp = open_engine(make_opt(tp_ranks, true));
        const GenOut r_single = run_generate(*eng_single, prompt, 20, greedy_pen);
        perf::state().reset();
        const GenOut r_tp = run_generate(*eng_tp, prompt, 20, greedy_pen);
        SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
        SEPPIA_TEST_CHECK(r_tp.tokens == r_single.tokens);
    }

    Sampling temp_plain{};
    temp_plain.temperature = 0.8f;
    temp_plain.top_p = 1.0f;
    temp_plain.seed = 42ULL;
    temp_plain.repetition_penalty = 1.15f;
    temp_plain.frequency_penalty = 0.1f;

    {
        auto eng_tp = open_engine(make_opt(tp_ranks, false));
        perf::state().reset();
        const GenOut a = run_generate(*eng_tp, prompt, 20, temp_plain);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        const GenOut b = run_generate(*eng_tp, prompt, 20, temp_plain);
        SEPPIA_TEST_EQ(a.tokens.size(), std::size_t{20});
        SEPPIA_TEST_CHECK(a.tokens == b.tokens);
        for (int32_t t : a.tokens) SEPPIA_TEST_CHECK(t >= 0 && t < k_vocab);
        Sampling temp_w2 = temp_plain;
        temp_w2.temperature = 0.7f;
        temp_w2.top_k = 20;
        temp_w2.top_p = 0.80f;
        temp_w2.min_p = 0.05f;
        perf::state().reset();
        const GenOut e = run_generate(*eng_tp, prompt, 20, temp_w2);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        const GenOut f = run_generate(*eng_tp, prompt, 20, temp_w2);
        SEPPIA_TEST_EQ(e.tokens.size(), std::size_t{20});
        SEPPIA_TEST_CHECK(e.tokens == f.tokens);
        for (int32_t t : e.tokens) SEPPIA_TEST_CHECK(t >= 0 && t < k_vocab);
    }

    {
        auto eng_tp = open_engine(make_opt(tp_ranks, true));
        perf::state().reset();
        const GenOut a = run_generate(*eng_tp, prompt, 20, temp_plain);
        SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
        const GenOut b = run_generate(*eng_tp, prompt, 20, temp_plain);
        SEPPIA_TEST_EQ(a.tokens.size(), std::size_t{20});
        SEPPIA_TEST_CHECK(a.tokens == b.tokens);
        for (int32_t t : a.tokens) SEPPIA_TEST_CHECK(t >= 0 && t < k_vocab);

        Sampling temp_w2 = temp_plain;
        temp_w2.temperature = 0.7f;
        temp_w2.top_k = 20;
        temp_w2.top_p = 0.80f;
        temp_w2.min_p = 0.05f;
        perf::state().reset();
        const GenOut w1 = run_generate(*eng_tp, prompt, 20, temp_w2);
        SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
        const GenOut w2 = run_generate(*eng_tp, prompt, 20, temp_w2);
        SEPPIA_TEST_EQ(w1.tokens.size(), std::size_t{20});
        SEPPIA_TEST_CHECK(w1.tokens == w2.tokens);
        for (int32_t t : w1.tokens) SEPPIA_TEST_CHECK(t >= 0 && t < k_vocab);

        Sampling temp_trunc = temp_plain;
        temp_trunc.top_k = 40;
        temp_trunc.top_p = 0.9f;
        const GenOut c = run_generate(*eng_tp, prompt, 16, temp_trunc);
        const GenOut d = run_generate(*eng_tp, prompt, 16, temp_trunc);
        SEPPIA_TEST_EQ(c.tokens.size(), std::size_t{16});
        SEPPIA_TEST_CHECK(c.tokens == d.tokens);
    }
    std::printf("PASS [TP=%d %s] sharded penalties + temp>0 (plain + dflash2 + topk<=32 + fallback)\n",
                tp_ranks, fmt_tag);
}

void compare_sharded_unembed_partial_shard(const char* fmt_tag, const std::filesystem::path& path,
                                           int tp_ranks, AllReduceMode ar_mode,
                                           bool force_bf16_dense) {
    auto open_rt = [&](int ranks) {
        Options opt = synthetic_options(path, true, ranks, ar_mode, force_bf16_dense);
        const std::vector<int> devs = resolved_devices(opt);
        CUDA_CHECK(cudaSetDevice(devs.front()));
        const gpu::Facts facts = gpu::read(devs.front());
        const ResolvedOptions resolved = resolve_options(opt, facts);
        register_builtin_models();
        const models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, true);
        auto rt = models::open_model(cfg, edit::Plan{});
        const int hd = rt->head_device() >= 0 ? rt->head_device() : devs.front();
        CUDA_CHECK(cudaSetDevice(hd));
        rt->finalize_ctx_and_graphs(2048);
        return rt;
    };

    constexpr int k_rows = 4;
    constexpr int k_topk = 16;
    const int vocab_loc = k_vocab / tp_ranks;
    const int valid_vocab = vocab_loc + 3;

    std::vector<uint16_t> h_x(static_cast<std::size_t>(k_rows) * k_hidden);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const uint64_t h = math::splitmix64(0x5A170000ULL + static_cast<uint64_t>(i));
        const float v = (static_cast<float>(h >> 40) / 16777216.0f - 0.5f) * 0.6f;
        h_x[i] = f32_to_bf16(v);
    }

    std::vector<float> ref_logits(static_cast<std::size_t>(k_rows) * k_vocab);
    {
        auto rt_single = open_rt(1);
        const draft::SharedWeights sw = rt_single->shared_drafter_weights();
        const cuda::ScopedDevice guard(rt_single->head_device());
        const Stream s = rt_single->stream();
        cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
        d_x.copy_from_host_async(h_x.data(), h_x.size() * sizeof(uint16_t), s);
        cuda::DeviceBuffer d_logits(ref_logits.size() * sizeof(float));
        kernels::dense::gemv(d_x.data(), k_rows, k_hidden, sw.unembed,
                             reinterpret_cast<float*>(d_logits.data()), rt_single->facts(),
                             rt_single->paths(), s);
        CUDA_CHECK(cudaMemcpyAsync(ref_logits.data(), d_logits.data(),
                                   ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
    }

    std::vector<int32_t> exp_ids(static_cast<std::size_t>(k_rows) * k_topk);
    std::vector<float> exp_vals(static_cast<std::size_t>(k_rows) * k_topk);
    for (int r = 0; r < k_rows; ++r) {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row = ref_logits.data() + static_cast<std::size_t>(r) * k_vocab;
        std::partial_sort(order.begin(), order.begin() + k_topk, order.end(),
                          [row](int32_t a, int32_t b) {
                              if (row[a] != row[b]) return row[a] > row[b];
                              return a < b;
                          });
        for (int k = 0; k < k_topk; ++k) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_topk + k;
            exp_ids[idx] = order[static_cast<std::size_t>(k)];
            exp_vals[idx] = row[order[static_cast<std::size_t>(k)]];
        }
    }

    {
        auto rt_tp = open_rt(tp_ranks);
        const draft::SharedWeights sw = rt_tp->shared_drafter_weights();
        SEPPIA_TEST_CHECK(static_cast<bool>(sw.sharded_unembed));
        const cuda::ScopedDevice guard(rt_tp->head_device());
        const Stream s = rt_tp->stream();
        cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
        d_x.copy_from_host_async(h_x.data(), h_x.size() * sizeof(uint16_t), s);
        const std::size_t out_n = static_cast<std::size_t>(k_rows) * k_topk;
        cuda::DeviceBuffer d_ids(out_n * sizeof(int32_t));
        cuda::DeviceBuffer d_vals(out_n * sizeof(float));
        std::vector<int32_t> got_ids(out_n);
        std::vector<float> got_vals(out_n);

        for (const bool use_graph : {false, true, true}) {
            perf::state().reset();
            sw.sharded_unembed(d_x.data(), k_rows, valid_vocab, k_topk, 1.0f, 0.0f,
                               reinterpret_cast<int32_t*>(d_ids.data()),
                               reinterpret_cast<float*>(d_vals.data()), s, use_graph);
            CUDA_CHECK(cudaMemcpyAsync(got_ids.data(), d_ids.data(), out_n * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(got_vals.data(), d_vals.data(), out_n * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            rt_tp->drain_all();
            if (use_graph) SEPPIA_TEST_CHECK(!perf::state().spec_graph.off);
            for (std::size_t i = 0; i < out_n; ++i) {
                SEPPIA_TEST_CHECK(got_ids[i] >= 0 && got_ids[i] < valid_vocab);
                SEPPIA_TEST_EQ(got_ids[i], exp_ids[i]);
                SEPPIA_TEST_NEAR(got_vals[i], exp_vals[i], 1e-4);
            }
        }
    }
    std::printf("PASS [TP=%d %s] sharded_unembed partial shard (valid_vocab=%d=%d+3, top_k=%d)\n",
                tp_ranks, fmt_tag, valid_vocab, vocab_loc, k_topk);
}

void run_format_suite(const char* fmt_tag, const std::filesystem::path& path,
                      const std::filesystem::path& dflash_dir, int tp_ranks,
                      AllReduceMode primary_ar, bool force_bf16_dense) {
    compare_logits_matrix(fmt_tag, path, tp_ranks, primary_ar, force_bf16_dense);
    const std::vector<GenOut> greedy =
        compare_plain_generation(fmt_tag, path, tp_ranks, true, primary_ar, force_bf16_dense);
    compare_taps_and_spec_rollback(fmt_tag, path, tp_ranks, primary_ar, force_bf16_dense);
    compare_dflash2_generation(fmt_tag, path, dflash_dir, tp_ranks, true, primary_ar,
                               force_bf16_dense, greedy);
    compare_sharded_penalties_and_temp(fmt_tag, path, dflash_dir, tp_ranks, primary_ar,
                                       force_bf16_dense);
    compare_sharded_unembed_partial_shard(fmt_tag, path, tp_ranks, primary_ar, force_bf16_dense);
}

bool all_pairs_p2p(int n_devs) {
    for (int i = 0; i < n_devs; ++i) {
        for (int j = i + 1; j < n_devs; ++j) {
            if (!cuda::enable_peer_access(i, j)) return false;
        }
    }
    return true;
}

struct CpuProbEntry {
    int32_t id = 0;
    double prob = 0.0;
};

float cpu_head_uniform(uint64_t seed, uint64_t counter, uint32_t idx) noexcept {
    const uint64_t k = math::splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    const uint64_t r = math::splitmix64(k ^ ((0xFFFFFFFFULL << 32) | static_cast<uint64_t>(idx)));
    return static_cast<float>(static_cast<uint32_t>(r >> 40)) * (1.0f / 16777216.0f);
}

std::vector<CpuProbEntry> cpu_topk_dist(const float* logits, int vocab, int top_k, float temp,
                                        float top_p, float min_p) {
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        const float raw = logits[i];
        const float v = std::isnan(raw) ? -INFINITY : (raw + 0.0f);
        items.emplace_back(v, static_cast<int32_t>(i));
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int k_use = std::min(top_k, vocab);
    const float inv_t = 1.0f / temp;
    std::vector<float> z(static_cast<std::size_t>(k_use));
    for (int i = 0; i < k_use; ++i) {
        const float zt = items[static_cast<std::size_t>(i)].first * inv_t;
        z[static_cast<std::size_t>(i)] = std::isnan(zt) ? -INFINITY : (zt + 0.0f);
    }
    const float zmax = z[0];
    const float log_mp = (min_p > 0.0f) ? std::log(min_p) : -INFINITY;
    int n_mp = 1;
    for (int i = 1; i < k_use; ++i) {
        if (min_p > 0.0f && z[static_cast<std::size_t>(i)] < zmax + log_mp) break;
        n_mp = i + 1;
    }
    std::vector<double> w(static_cast<std::size_t>(n_mp), 0.0);
    double sum = 0.0;
    for (int i = 0; i < n_mp; ++i) {
        if (std::isfinite(zmax)) {
            w[static_cast<std::size_t>(i)] =
                std::exp(static_cast<double>(z[static_cast<std::size_t>(i)]) -
                         static_cast<double>(zmax));
        } else if (zmax > 0.0f) {
            w[static_cast<std::size_t>(i)] = (z[static_cast<std::size_t>(i)] == zmax) ? 1.0 : 0.0;
        }
        sum += w[static_cast<std::size_t>(i)];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return {};
    int kept = n_mp;
    if (top_p < 1.0f) {
        double cum = 0.0;
        float last_z = z[0];
        kept = 0;
        for (int i = 0; i < n_mp; ++i) {
            if (i > 0 && cum > static_cast<double>(top_p) &&
                z[static_cast<std::size_t>(i)] != last_z) {
                break;
            }
            cum += w[static_cast<std::size_t>(i)] / sum;
            last_z = z[static_cast<std::size_t>(i)];
            kept = i + 1;
        }
        if (kept < 1) kept = 1;
    }
    double kept_sum = 0.0;
    for (int i = 0; i < kept; ++i) kept_sum += w[static_cast<std::size_t>(i)];
    std::vector<CpuProbEntry> out;
    out.reserve(static_cast<std::size_t>(kept));
    for (int i = 0; i < kept; ++i) {
        out.push_back(CpuProbEntry{items[static_cast<std::size_t>(i)].second,
                                   w[static_cast<std::size_t>(i)] / kept_sum});
    }
    return out;
}

void test_sharded_topk_kernels() {
    namespace kq4 = seppia::models::qwen4::kernels_q4;
    const cuda::ScopedDevice guard(0);
    cuda::OwnedStream stream = cuda::OwnedStream::create(true);
    const cudaStream_t s = stream.get();

    constexpr int k_test_vocab = 4096;
    constexpr int k_rows = 4;
    constexpr int k_top = 20;
    constexpr float k_temp = 0.7f;
    constexpr float k_inv_t = 1.0f / k_temp;
    constexpr float k_top_p = 0.80f;
    constexpr float k_min_p = 0.05f;
    const float k_log_min_p = std::log(k_min_p);

    for (const int tp : {2, 4}) {
        const int v_loc = k_test_vocab / tp;
        const std::size_t topk_elems =
            static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(k_top);
        const std::size_t topk_bytes = topk_elems * sizeof(kq4::ValId);

        std::vector<float> full_logits(static_cast<std::size_t>(k_rows) * k_test_vocab, -12.0f);
        for (int r = 0; r < k_rows; ++r) {
            float* row = full_logits.data() + static_cast<std::size_t>(r) * k_test_vocab;
            for (int v = 0; v < k_test_vocab; ++v) {
                const uint64_t h = math::splitmix64(0x70910000ULL +
                                                    static_cast<uint64_t>(tp * 100000 + r * 8192 + v));
                const float u = static_cast<float>(h >> 40) / 16777216.0f;
                row[v] = -10.0f + 4.0f * u;
            }
            for (int rnk = 0; rnk < tp; ++rnk) {
                row[rnk * v_loc + 17 + r * 3] = std::numeric_limits<float>::quiet_NaN();
            }
            for (int k = 0; k < 24; ++k) {
                const int rnk = (k + r) % tp;
                const int tok = rnk * v_loc + 64 + k * 29;
                row[tok] = 7.0f - 0.35f * static_cast<float>(k);
            }
            row[13] = 5.5f;
            row[(tp - 1) * v_loc + 13] = 5.5f;
        }

        auto extract_shards = [&](const std::vector<float>& logits_in, int n_rows, int top_k_val,
                                  cuda::DeviceBuffer& d_local0, cuda::DeviceBuffer& d_peers) {
            const std::size_t r_shard_elems =
                static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(v_loc);
            const std::size_t r_topk_elems =
                static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(top_k_val);
            d_local0 = cuda::DeviceBuffer(r_topk_elems * sizeof(kq4::ValId));
            d_peers = cuda::DeviceBuffer(static_cast<std::size_t>(tp - 1) * r_topk_elems *
                                         sizeof(kq4::ValId));
            cuda::DeviceBuffer d_shard(r_shard_elems * sizeof(float));
            std::vector<float> host_shard(r_shard_elems);
            for (int rnk = 0; rnk < tp; ++rnk) {
                for (int r = 0; r < n_rows; ++r) {
                    std::memcpy(host_shard.data() + static_cast<std::size_t>(r) * v_loc,
                                logits_in.data() + static_cast<std::size_t>(r) * k_test_vocab +
                                    static_cast<std::size_t>(rnk) * v_loc,
                                static_cast<std::size_t>(v_loc) * sizeof(float));
                }
                d_shard.copy_from_host_async(host_shard.data(), r_shard_elems * sizeof(float), s);
                auto* dst =
                    (rnk == 0)
                        ? reinterpret_cast<kq4::ValId*>(d_local0.data())
                        : (reinterpret_cast<kq4::ValId*>(d_peers.data()) +
                           static_cast<std::size_t>(rnk - 1) * r_topk_elems);
                kq4::sharded_topk_from_logits(reinterpret_cast<const float*>(d_shard.data()),
                                              n_rows, v_loc, rnk * v_loc, top_k_val, dst, s);
                cuda::sync_download(s);
            }
        };

        cuda::DeviceBuffer d_local0;
        cuda::DeviceBuffer d_peers;
        extract_shards(full_logits, k_rows, k_top, d_local0, d_peers);
        cuda::sync_download(s);

        std::vector<kq4::ValId> h_local0(topk_elems);
        std::vector<kq4::ValId> h_peers(static_cast<std::size_t>(tp - 1) * topk_elems);
        CUDA_CHECK(cudaMemcpyAsync(h_local0.data(), d_local0.data(), topk_bytes,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(h_peers.data(), d_peers.data(),
                                   static_cast<std::size_t>(tp - 1) * topk_bytes,
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        for (int r = 0; r < k_rows; ++r) {
            std::vector<kq4::ValId> merged;
            for (int k = 0; k < k_top; ++k) {
                merged.push_back(h_local0[static_cast<std::size_t>(r) * k_top + k]);
                for (int p = 0; p < tp - 1; ++p) {
                    merged.push_back(
                        h_peers[static_cast<std::size_t>(p) * topk_elems +
                                static_cast<std::size_t>(r) * k_top + k]);
                }
            }
            std::sort(merged.begin(), merged.end(), [](const kq4::ValId& a, const kq4::ValId& b) {
                if (a.val != b.val) return a.val > b.val;
                return a.id < b.id;
            });
            std::vector<std::pair<float, int32_t>> ref_row;
            ref_row.reserve(k_test_vocab);
            const float* row = full_logits.data() + static_cast<std::size_t>(r) * k_test_vocab;
            for (int v = 0; v < k_test_vocab; ++v) {
                const float x = std::isnan(row[v]) ? -INFINITY : (row[v] + 0.0f);
                ref_row.emplace_back(x, static_cast<int32_t>(v));
            }
            std::sort(ref_row.begin(), ref_row.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int k = 0; k < k_top; ++k) {
                SEPPIA_TEST_EQ(merged[static_cast<std::size_t>(k)].id,
                               ref_row[static_cast<std::size_t>(k)].second);
                SEPPIA_TEST_CHECK(merged[static_cast<std::size_t>(k)].val ==
                                  ref_row[static_cast<std::size_t>(k)].first);
            }
        }

        const std::vector<CpuProbEntry> ref0 =
            cpu_topk_dist(full_logits.data(), k_test_vocab, k_top, k_temp, k_top_p, k_min_p);
        SEPPIA_TEST_CHECK(ref0.size() >= 3 && ref0.size() < static_cast<std::size_t>(k_top));
        std::vector<float> row0_only(full_logits.begin(), full_logits.begin() + k_test_vocab);
        cuda::DeviceBuffer d_s1_loc0;
        cuda::DeviceBuffer d_s1_peers;
        extract_shards(row0_only, 1, k_top, d_s1_loc0, d_s1_peers);

        constexpr int k_draws = 4000;
        cuda::DeviceBuffer d_out_toks(static_cast<std::size_t>(k_draws) * sizeof(int32_t));
        auto* out_toks_ptr = reinterpret_cast<int32_t*>(d_out_toks.data());
        for (int i = 0; i < k_draws; ++i) {
            kq4::sharded_topk_sample_step1(
                reinterpret_cast<const kq4::ValId*>(d_s1_loc0.data()),
                reinterpret_cast<const kq4::ValId*>(d_s1_peers.data()), tp, k_top, k_inv_t, k_top_p,
                k_log_min_p, 0xCAFE1234ULL + static_cast<uint64_t>(tp),
                static_cast<uint64_t>(i), out_toks_ptr + i, s);
        }
        std::vector<int32_t> h_draws(k_draws);
        CUDA_CHECK(cudaMemcpyAsync(h_draws.data(), d_out_toks.data(),
                                   static_cast<std::size_t>(k_draws) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);

        std::map<int32_t, int> counts;
        for (int32_t tok : h_draws) ++counts[tok];
        for (const auto& kv : counts) {
            const int32_t tok = kv.first;
            const bool in_ref = std::any_of(ref0.begin(), ref0.end(),
                                            [tok](const CpuProbEntry& e) { return e.id == tok; });
            SEPPIA_TEST_CHECK(in_ref);
        }
        double max_tv = 0.0;
        for (const CpuProbEntry& e : ref0) {
            const double emp = static_cast<double>(counts[e.id]) / static_cast<double>(k_draws);
            max_tv = std::max(max_tv, std::fabs(emp - e.prob));
        }
        SEPPIA_TEST_CHECK(max_tv < 0.035);

        std::vector<float> tie_row(k_test_vocab, -50.0f);
        const int32_t tie_a = 10;
        const int32_t tie_b = 20;
        const int32_t tie_c = (tp - 1) * v_loc + 20;
        const int32_t tie_d = 30;
        tie_row[tie_a] = std::log(0.60f);
        tie_row[tie_b] = std::log(0.15f);
        tie_row[tie_c] = std::log(0.15f);
        tie_row[tie_d] = std::log(0.10f);
        cuda::DeviceBuffer d_tie_loc0;
        cuda::DeviceBuffer d_tie_peers;
        extract_shards(tie_row, 1, k_top, d_tie_loc0, d_tie_peers);
        constexpr int k_tie_draws = 512;
        for (int i = 0; i < k_tie_draws; ++i) {
            kq4::sharded_topk_sample_step1(
                reinterpret_cast<const kq4::ValId*>(d_tie_loc0.data()),
                reinterpret_cast<const kq4::ValId*>(d_tie_peers.data()), tp, k_top, 1.0f, 0.70f,
                -INFINITY, 0x51E000ULL, static_cast<uint64_t>(i), out_toks_ptr + i, s);
        }
        std::vector<int32_t> h_tie(k_tie_draws);
        CUDA_CHECK(cudaMemcpyAsync(h_tie.data(), d_out_toks.data(),
                                   static_cast<std::size_t>(k_tie_draws) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        int cnt_b = 0;
        int cnt_c = 0;
        int cnt_d = 0;
        for (int32_t tok : h_tie) {
            if (tok == tie_b) ++cnt_b;
            else if (tok == tie_c) ++cnt_c;
            else if (tok == tie_d) ++cnt_d;
            else SEPPIA_TEST_EQ(tok, tie_a);
        }
        SEPPIA_TEST_CHECK(cnt_b > 0 && cnt_c > 0 && cnt_d == 0);

        std::array<std::vector<CpuProbEntry>, k_rows> refs;
        for (int r = 0; r < k_rows; ++r) {
            refs[static_cast<std::size_t>(r)] =
                cpu_topk_dist(full_logits.data() + static_cast<std::size_t>(r) * k_test_vocab,
                              k_test_vocab, k_top, k_temp, k_top_p, k_min_p);
            SEPPIA_TEST_CHECK(refs[static_cast<std::size_t>(r)].size() >= 2);
        }
        const std::array<int32_t, 3> h_drafts = {
            refs[0][0].id,
            refs[1][1].id,
            refs[2][0].id,
        };
        cuda::DeviceBuffer d_drafts(h_drafts.size() * sizeof(int32_t));
        d_drafts.copy_from_host_async(h_drafts.data(), h_drafts.size() * sizeof(int32_t), s);
        constexpr int k_ver_draws = 256;
        cuda::DeviceBuffer d_acc(static_cast<std::size_t>(k_ver_draws) *
                                 sizeof(kernels::head::AcceptResult));
        auto* acc_ptr = reinterpret_cast<kernels::head::AcceptResult*>(d_acc.data());
        constexpr uint64_t k_vseed = 0x99887766ULL;
        for (int i = 0; i < k_ver_draws; ++i) {
            kq4::sharded_topk_verify_decide(
                reinterpret_cast<const kq4::ValId*>(d_local0.data()),
                reinterpret_cast<const kq4::ValId*>(d_peers.data()), tp, k_rows, k_top,
                reinterpret_cast<const int32_t*>(d_drafts.data()), nullptr, 3, k_test_vocab,
                k_inv_t, k_top_p, k_log_min_p, k_vseed, static_cast<uint64_t>(2 * i),
                static_cast<uint64_t>(2 * i + 1), acc_ptr + i, s);
        }
        std::vector<kernels::head::AcceptResult> h_acc(k_ver_draws);
        CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc.data(),
                                   static_cast<std::size_t>(k_ver_draws) *
                                       sizeof(kernels::head::AcceptResult),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        bool saw_reject = false;
        bool saw_full_accept = false;
        for (int i = 0; i < k_ver_draws; ++i) {
            int exp_acc = 0;
            bool near_boundary = false;
            for (int r = 0; r < 3; ++r) {
                const float u = cpu_head_uniform(k_vseed, static_cast<uint64_t>(2 * i),
                                                 static_cast<uint32_t>(r));
                double pd = 0.0;
                for (const CpuProbEntry& e : refs[static_cast<std::size_t>(r)]) {
                    if (e.id == h_drafts[static_cast<std::size_t>(r)]) {
                        pd = e.prob;
                        break;
                    }
                }
                if (std::fabs(static_cast<double>(u) - pd) < 1e-5) near_boundary = true;
                if (!(static_cast<double>(u) < pd)) break;
                ++exp_acc;
            }
            const kernels::head::AcceptResult got = h_acc[static_cast<std::size_t>(i)];
            if (!near_boundary) SEPPIA_TEST_EQ(got.accepted, exp_acc);
            SEPPIA_TEST_CHECK(got.accepted >= 0 && got.accepted <= 3);
            const auto& row_ref = refs[static_cast<std::size_t>(got.accepted)];
            const bool in_supp = std::any_of(
                row_ref.begin(), row_ref.end(),
                [tok = got.next](const CpuProbEntry& e) { return e.id == tok; });
            SEPPIA_TEST_CHECK(in_supp);
            if (got.accepted < 3) {
                saw_reject = true;
                SEPPIA_TEST_CHECK(got.next != h_drafts[static_cast<std::size_t>(got.accepted)]);
            } else {
                saw_full_accept = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_reject && saw_full_accept);

        int32_t outside_tok = -1;
        for (int v = 0; v < k_test_vocab; ++v) {
            const bool in_top = std::any_of(refs[0].begin(), refs[0].end(),
                                            [v](const CpuProbEntry& e) { return e.id == v; });
            if (!in_top && !std::isnan(full_logits[static_cast<std::size_t>(v)])) {
                outside_tok = v;
                break;
            }
        }
        SEPPIA_TEST_CHECK(outside_tok >= 0);
        const std::array<int32_t, 3> h_out_drafts = {outside_tok, refs[1][0].id, refs[2][0].id};
        d_drafts.copy_from_host_async(h_out_drafts.data(), h_out_drafts.size() * sizeof(int32_t), s);
        for (int i = 0; i < 64; ++i) {
            kq4::sharded_topk_verify_decide(
                reinterpret_cast<const kq4::ValId*>(d_local0.data()),
                reinterpret_cast<const kq4::ValId*>(d_peers.data()), tp, k_rows, k_top,
                reinterpret_cast<const int32_t*>(d_drafts.data()), nullptr, 3, k_test_vocab,
                k_inv_t, k_top_p, k_log_min_p, 0xBAD000ULL, static_cast<uint64_t>(2 * i),
                static_cast<uint64_t>(2 * i + 1), acc_ptr + i, s);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc.data(),
                                   64u * sizeof(kernels::head::AcceptResult),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        for (int i = 0; i < 64; ++i) {
            SEPPIA_TEST_EQ(h_acc[static_cast<std::size_t>(i)].accepted, 0);
            const int32_t nxt = h_acc[static_cast<std::size_t>(i)].next;
            SEPPIA_TEST_CHECK(std::any_of(refs[0].begin(), refs[0].end(),
                                          [nxt](const CpuProbEntry& e) { return e.id == nxt; }));
        }

        std::vector<float> peak_logits(static_cast<std::size_t>(k_rows) * k_test_vocab, -60.0f);
        const int32_t peak0 = (tp - 1) * v_loc + 42;
        const int32_t peak1 = 77;
        const int32_t peak2 = v_loc + 19;
        peak_logits[static_cast<std::size_t>(0) * k_test_vocab + peak0] = 60.0f;
        peak_logits[static_cast<std::size_t>(1) * k_test_vocab + peak1] = 60.0f;
        peak_logits[static_cast<std::size_t>(2) * k_test_vocab + peak2] = 60.0f;
        peak_logits[static_cast<std::size_t>(3) * k_test_vocab + peak0] = 60.0f;
        cuda::DeviceBuffer d_pk_loc0;
        cuda::DeviceBuffer d_pk_peers;
        extract_shards(peak_logits, k_rows, k_top, d_pk_loc0, d_pk_peers);

        const std::array<int32_t, 3> pk_wrong0 = {peak1, peak1, peak2};
        d_drafts.copy_from_host_async(pk_wrong0.data(), pk_wrong0.size() * sizeof(int32_t), s);
        for (int i = 0; i < 32; ++i) {
            kq4::sharded_topk_verify_decide(
                reinterpret_cast<const kq4::ValId*>(d_pk_loc0.data()),
                reinterpret_cast<const kq4::ValId*>(d_pk_peers.data()), tp, k_rows, k_top,
                reinterpret_cast<const int32_t*>(d_drafts.data()), nullptr, 3, k_test_vocab,
                k_inv_t, k_top_p, k_log_min_p, 0x1001ULL, static_cast<uint64_t>(2 * i),
                static_cast<uint64_t>(2 * i + 1), acc_ptr + i, s);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc.data(),
                                   32u * sizeof(kernels::head::AcceptResult),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        for (int i = 0; i < 32; ++i) {
            SEPPIA_TEST_EQ(h_acc[static_cast<std::size_t>(i)].accepted, 0);
            SEPPIA_TEST_EQ(h_acc[static_cast<std::size_t>(i)].next, peak0);
        }

        const std::array<int32_t, 3> pk_all = {peak0, peak1, peak2};
        const int32_t dev_cnt_val = 1;
        cuda::DeviceBuffer d_cnt(sizeof(int32_t));
        d_cnt.copy_from_host_async(&dev_cnt_val, sizeof(int32_t), s);
        d_drafts.copy_from_host_async(pk_all.data(), pk_all.size() * sizeof(int32_t), s);
        kq4::sharded_topk_verify_decide(
            reinterpret_cast<const kq4::ValId*>(d_pk_loc0.data()),
            reinterpret_cast<const kq4::ValId*>(d_pk_peers.data()), tp, k_rows, k_top,
            reinterpret_cast<const int32_t*>(d_drafts.data()),
            reinterpret_cast<const int32_t*>(d_cnt.data()), 3, k_test_vocab, k_inv_t, k_top_p,
            k_log_min_p, 0x1002ULL, 0ULL, 1ULL, acc_ptr, s);
        CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc.data(), sizeof(kernels::head::AcceptResult),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        SEPPIA_TEST_EQ(h_acc[0].accepted, 1);
        SEPPIA_TEST_EQ(h_acc[0].next, peak1);

        std::vector<float> neginf_logits(static_cast<std::size_t>(k_rows) * k_test_vocab, -INFINITY);
        cuda::DeviceBuffer d_ni_loc0;
        cuda::DeviceBuffer d_ni_peers;
        extract_shards(neginf_logits, k_rows, k_top, d_ni_loc0, d_ni_peers);
        kq4::sharded_topk_verify_decide(
            reinterpret_cast<const kq4::ValId*>(d_ni_loc0.data()),
            reinterpret_cast<const kq4::ValId*>(d_ni_peers.data()), tp, k_rows, k_top,
            reinterpret_cast<const int32_t*>(d_drafts.data()), nullptr, 3, k_test_vocab, k_inv_t,
            k_top_p, k_log_min_p, 0x1003ULL, 0ULL, 1ULL, acc_ptr, s);
        CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc.data(), sizeof(kernels::head::AcceptResult),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        SEPPIA_TEST_EQ(h_acc[0].accepted, 0);
        SEPPIA_TEST_EQ(h_acc[0].next, 0);

        std::printf("PASS [TP=%d] sharded_topk kernels (extract + step1 TV=%.4f + ties + verify + edges)\n",
                    tp, max_tv);
    }
}

}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", count);
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("model_tp_synthetic", [count] {
        test_sharded_topk_kernels();
        const seppia::test::TempDir dflash_dir("seppia_tp_dflash2");
        write_synthetic_dflash2(dflash_dir.path());
        const seppia::test::TempDir bf16_dir("seppia_tp_bf16");
        write_synthetic_bf16(bf16_dir.path());
        const seppia::test::TempDir gguf_dir("seppia_tp_gguf");
        const std::filesystem::path gguf_path = write_synthetic_gguf_q8(gguf_dir.path());

        std::vector<int> tp_configs = {2};
        if (count >= 4) tp_configs.push_back(4);
        for (const int tp_ranks : tp_configs) {
            const bool p2p = all_pairs_p2p(tp_ranks);
            const AllReduceMode primary_ar = p2p ? AllReduceMode::direct : AllReduceMode::auto_pick;
            std::printf("TP=%d synthetic suite: pairwise_p2p=%s primary_ar=%s\n", tp_ranks,
                        p2p ? "ON" : "OFF", std::string(name_of(primary_ar)).c_str());
            run_format_suite("safetensors_bf16_grouped", bf16_dir.path(), dflash_dir.path(),
                             tp_ranks, primary_ar, true);
            run_format_suite("gguf_q8_0_tiled", gguf_path, dflash_dir.path(), tp_ranks, primary_ar,
                             false);
        }
    });
}
