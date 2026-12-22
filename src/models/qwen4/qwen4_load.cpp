#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "models/common/host_stage.h"
#include "models/common/nvfp4_reorder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

struct SliceRange {
    int begin = 0;
    int count = 0;
};

struct StorageBlock {
    int qk = 1;
    std::size_t block_bytes = 0;
};

std::optional<StorageBlock> storage_block(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::f32:        return StorageBlock{1, 4};
        case weights::Storage::f16:        return StorageBlock{1, 2};
        case weights::Storage::bf16:       return StorageBlock{1, 2};
        case weights::Storage::q4_0:       return StorageBlock{32, 18};
        case weights::Storage::q5_0:       return StorageBlock{32, 22};
        case weights::Storage::q8_0:       return StorageBlock{32, 34};
        case weights::Storage::q4_k:       return StorageBlock{256, 144};
        case weights::Storage::q5_k:       return StorageBlock{256, 176};
        case weights::Storage::q6_k:       return StorageBlock{256, 210};
        case weights::Storage::iq4_nl:     return StorageBlock{32, 18};
        case weights::Storage::iq4_xs:     return StorageBlock{256, 136};
        case weights::Storage::mxfp4:      return StorageBlock{32, 17};
        case weights::Storage::nvfp4_ggml: return StorageBlock{64, 36};
        default:                           return std::nullopt;
    }
}

std::vector<SliceRange> gdn_v_head_ranges(int k_heads, int v_heads, kernels::gdn::HeadMap hm,
                                          int rank, int tp) {
    if (tp <= 1) return {SliceRange{0, v_heads}};
    SEPPIA_CHECK((tp == 2 || tp == 4) && (k_heads % tp) == 0 && (v_heads % k_heads) == 0,
                 "qwen4 load: GDN head counts incompatible with TP=" + std::to_string(tp));
    const int kh_loc = k_heads / tp;
    const int vh_loc = v_heads / tp;
    if (hm == kernels::gdn::HeadMap::grouped) {
        return {SliceRange{rank * vh_loc, vh_loc}};
    }
    const int v_per_k = v_heads / k_heads;
    std::vector<SliceRange> out;
    out.reserve(static_cast<std::size_t>(v_per_k));
    for (int p = 0; p < v_per_k; ++p) {
        out.push_back(SliceRange{p * k_heads + rank * kh_loc, kh_loc});
    }
    return out;
}

std::vector<SliceRange> scale_ranges(std::span<const SliceRange> ranges, int mult,
                                     int base = 0) {
    std::vector<SliceRange> out;
    out.reserve(ranges.size());
    for (const SliceRange& r : ranges) {
        out.push_back(SliceRange{base + r.begin * mult, r.count * mult});
    }
    return out;
}

int sum_counts(std::span<const SliceRange> ranges) noexcept {
    int total = 0;
    for (const SliceRange& r : ranges) total += r.count;
    return total;
}

std::optional<weights::DenseFormat> storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::DenseFormat::bf16;
        case weights::Storage::q4_0:   return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0:   return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0:   return weights::DenseFormat::q8_0;
        case weights::Storage::q4_k:   return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k:   return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k:   return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::DenseFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

std::optional<weights::ExpertFormat> storage_to_expert(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0:   return weights::ExpertFormat::q4_0;
        case weights::Storage::q5_0:   return weights::ExpertFormat::q5_0;
        case weights::Storage::q8_0:   return weights::ExpertFormat::q8_0;
        case weights::Storage::q4_k:   return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k:   return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k:   return weights::ExpertFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::ExpertFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

bool is_float_storage(weights::Storage s) noexcept {
    return s == weights::Storage::bf16 || s == weights::Storage::f16 || s == weights::Storage::f32;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct ByteInterval {
    std::size_t begin = 0;
    std::size_t end = 0;
};

std::vector<const os::MappedFile*> collect_bundle_files(const checkpoint::Bundle& bundle) {
    std::vector<const os::MappedFile*> out;
    if (bundle.container() == weights::Container::gguf) {
        for (const auto& gf : bundle.gguf_files()) {
            if (gf && gf->mapped_file() && gf->mapped_file()->size() > 0) {
                out.push_back(gf->mapped_file());
            }
        }
    } else if (const safetensors::Bundle* st = bundle.safetensors(); st != nullptr) {
        for (const auto& sf : st->files()) {
            if (sf && sf->mapped_file() && sf->mapped_file()->size() > 0) {
                out.push_back(sf->mapped_file());
            }
        }
    }
    return out;
}

std::vector<const checkpoint::TensorInfo*> collect_ple_host_tensors(
    const checkpoint::Bundle& bundle, const ModelConfig& model) {
    std::vector<const checkpoint::TensorInfo*> out;
    if (model.ple_layer_idx < 0) return out;
    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        out.push_back(gg);
        return out;
    }
    const int lyr = model.ple_layer_idx;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };
    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight");
            single != nullptr) {
            out.push_back(single);
            return out;
        }
        if (!bundle.contains(pfx + "shard_0.weight")) continue;
        for (int s = 0;; ++s) {
            const checkpoint::TensorInfo* ti =
                bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
            if (ti == nullptr) break;
            out.push_back(ti);
        }
        return out;
    }
    return out;
}

bool same_mapped_file(const checkpoint::TensorInfo& ti, const os::MappedFile& mf) noexcept {
    if (ti.mapped == &mf) return true;
    if (ti.file_path.empty() || mf.path().empty()) return false;
    std::error_code ec;
    return std::filesystem::equivalent(ti.file_path, mf.path(), ec) && !ec;
}

void evict_uploaded_bundle_cache(const checkpoint::Bundle& bundle, const ModelConfig& model,
                                 bool preserve_ple_host_table) noexcept {
    try {
        const std::vector<const os::MappedFile*> files = collect_bundle_files(bundle);
        const std::vector<const checkpoint::TensorInfo*> excluded =
            preserve_ple_host_table ? collect_ple_host_tensors(bundle, model)
                                    : std::vector<const checkpoint::TensorInfo*>{};
        std::vector<ByteInterval> intervals;
        for (const os::MappedFile* mf : files) {
            if (mf == nullptr || mf->size() == 0) continue;
            const std::size_t file_size = mf->size();
            intervals.clear();
            for (const checkpoint::TensorInfo* ti : excluded) {
                if (ti == nullptr || ti->bytes == 0 || !same_mapped_file(*ti, *mf)) continue;
                if (ti->file_offset >= file_size) continue;
                const auto begin = static_cast<std::size_t>(ti->file_offset);
                const std::size_t end =
                    ti->bytes > file_size - begin ? file_size : (begin + ti->bytes);
                if (begin < end) intervals.push_back(ByteInterval{begin, end});
            }
            if (intervals.empty()) {
                mf->evict_cache(0, file_size);
                continue;
            }
            std::sort(intervals.begin(), intervals.end(),
                      [](const ByteInterval& a, const ByteInterval& b) {
                          return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
                      });
            std::size_t merged_n = 0;
            for (const ByteInterval& iv : intervals) {
                if (merged_n == 0 || iv.begin > intervals[merged_n - 1].end) {
                    intervals[merged_n++] = iv;
                } else {
                    intervals[merged_n - 1].end = std::max(intervals[merged_n - 1].end, iv.end);
                }
            }
            intervals.resize(merged_n);

            std::size_t cursor = 0;
            for (const ByteInterval& iv : intervals) {
                if (cursor < iv.begin) {
                    mf->evict_cache(cursor, iv.begin - cursor);
                }
                cursor = std::max(cursor, iv.end);
            }
            if (cursor < file_size) {
                mf->evict_cache(cursor, file_size - cursor);
            }
        }
    } catch (...) {
    }
}

class Loader {
  public:
    Loader(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
           Stream stream, weights::DenseFormat target_dense)
        : bundle_(bundle),
          uploader_(uploader),
          heap_(heap),
          stream_(stream),
          target_dense_(target_dense),
          is_gguf_(bundle.container() == weights::Container::gguf) {
        if (!is_gguf_) {
            if (bundle_.contains("model.language_model.embed_tokens.weight")) {
                hf_prefix_ = "model.language_model.";
            } else {
                hf_prefix_ = "model.";
            }
        }
    }

    bool is_gguf() const noexcept { return is_gguf_; }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const checkpoint::Bundle& bundle() const noexcept { return bundle_; }

    ~Loader() noexcept {
        if (quant_stage_ || q8_stage_) cuda::drain_teardown(stream_);
    }

    void release_scratch() noexcept {
        quant_stage_.reset();
        q8_stage_.reset();
        q8_stage_used_ = 0;
        nvfp4_raw_.clear();
        nvfp4_raw_.shrink_to_fit();
    }

    void flush() {
        host_stage_.flush_to(pending_, uploader_, stream_);
        if (!pending_q8_.empty()) {
            const auto* base = static_cast<const std::byte*>(q8_stage_.data());
            for (const Q8SplitJob& j : pending_q8_) {
                kernels::dense::split_q8_0(base + j.src_off, j.num_blocks, j.dst_qs, j.dst_ds,
                                           stream_);
            }
            pending_q8_.clear();
        }
        q8_stage_used_ = 0;
    }

    cuda::UploadSlice make_slice(const checkpoint::TensorInfo& t, void* dst,
                                 std::size_t byte_off = 0, std::size_t byte_len = 0) const {
        const std::size_t n = byte_len == 0 ? (t.bytes - byte_off) : byte_len;
        SEPPIA_CHECK(byte_off <= t.bytes && n <= t.bytes - byte_off,
                     "qwen4 load: upload slice out of bounds");
        return cuda::UploadSlice{
            t.mapped,
            t.file_offset + byte_off,
            n,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + byte_off) : nullptr),
        };
    }

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t byte_off = 0,
                     std::size_t byte_len = 0) {
        pending_.push_back(make_slice(t, dst, byte_off, byte_len));
    }

    void* raw_upload(const checkpoint::TensorInfo& t) {
        void* d = heap_.alloc(t.bytes, 256);
        queue_slice(t, d);
        return d;
    }

    const float* upload_f32(std::span<const float> vals) {
        return host_stage_.upload_f32(vals, heap_, uploader_, stream_);
    }

    const __nv_bfloat16* upload_bf16_from_f32(std::span<const float> vals) {
        return host_stage_.upload_bf16_from_f32<__nv_bfloat16>(vals, heap_, uploader_, stream_);
    }

    const float* norm_f32_rows(std::string_view name, int full_rows, int row_width,
                               std::span<const SliceRange> ranges, bool add_one_hf) {
        std::vector<float> vals = bundle_.read_f32(name);
        const std::size_t expect =
            static_cast<std::size_t>(full_rows) * static_cast<std::size_t>(row_width);
        SEPPIA_CHECK(vals.size() == expect,
                     "qwen4 load: f32 slice numel mismatch for " + std::string(name));
        if (add_one_hf && !is_gguf_) {
            for (float& v : vals) v += 1.0f;
        }
        const int out_rows = sum_counts(ranges);
        if (ranges.size() == 1 && ranges[0].begin == 0 && out_rows == full_rows) {
            return upload_f32(vals);
        }
        std::vector<float> sliced;
        sliced.reserve(static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(row_width));
        for (const SliceRange& r : ranges) {
            SEPPIA_CHECK(r.begin >= 0 && r.count >= 0 && r.begin + r.count <= full_rows,
                         "qwen4 load: f32 slice out of bounds for " + std::string(name));
            const auto b =
                static_cast<std::size_t>(r.begin) * static_cast<std::size_t>(row_width);
            const auto n =
                static_cast<std::size_t>(r.count) * static_cast<std::size_t>(row_width);
            sliced.insert(sliced.end(), vals.begin() + static_cast<std::ptrdiff_t>(b),
                          vals.begin() + static_cast<std::ptrdiff_t>(b + n));
        }
        return upload_f32(sliced);
    }

    struct RawSlicePart {
        const checkpoint::TensorInfo* tensor = nullptr;
        std::size_t byte_off = 0;
        std::size_t byte_len = 0;
    };

    std::optional<weights::Dense> upload_q8_split_parts(std::span<const RawSlicePart> parts,
                                                        int total_rows, int cols,
                                                        std::size_t total_bytes) {
        if (total_rows < 1 || (cols % 32) != 0) return std::nullopt;
        const std::size_t n_blk =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
        if (total_bytes != n_blk * 34) return std::nullopt;
        for (const RawSlicePart& p : parts) {
            if (p.tensor == nullptr ||
                (p.tensor->mapped == nullptr && p.tensor->data == nullptr) ||
                p.byte_off > p.tensor->bytes || p.byte_len > p.tensor->bytes - p.byte_off) {
                return std::nullopt;
            }
        }
        const std::size_t qs_bytes = static_cast<std::size_t>(total_rows) * cols;
        void* d = heap_.alloc(total_bytes, 256);
        auto* ds_dst = static_cast<uint8_t*>(d) + qs_bytes;
        const std::size_t aligned_need = math::align_up(total_bytes, std::size_t{256});

        if (aligned_need > k_q8_batch_bytes) {
            cuda::DeviceBuffer temp_stage(aligned_need);
            auto* dst_base = static_cast<std::byte*>(temp_stage.data());
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(parts.size());
            std::size_t part_off = 0;
            for (const RawSlicePart& p : parts) {
                slices.push_back(cuda::UploadSlice{
                    p.tensor->mapped,
                    p.tensor->file_offset + p.byte_off,
                    p.byte_len,
                    dst_base + part_off,
                    p.tensor->mapped ? nullptr : (p.tensor->data + p.byte_off),
                });
                part_off += p.byte_len;
            }
            uploader_.upload(slices, stream_);
            kernels::dense::split_q8_0(temp_stage.data(), n_blk, d, ds_dst, stream_);
            cuda::sync_setup(stream_);
            return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        }

        if (!q8_stage_) {
            q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
        } else if (q8_stage_used_ + aligned_need > q8_stage_.bytes()) {
            flush();
        }
        auto* dst_base = static_cast<std::byte*>(q8_stage_.data()) + q8_stage_used_;
        std::size_t part_off = 0;
        for (const RawSlicePart& p : parts) {
            queue_slice(*p.tensor, dst_base + part_off, p.byte_off, p.byte_len);
            part_off += p.byte_len;
        }
        pending_q8_.push_back(Q8SplitJob{q8_stage_used_, n_blk, d, ds_dst});
        q8_stage_used_ += aligned_need;
        return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    weights::Dense upload_q8_split_host(const std::byte* packed, int rows, int cols,
                                        std::size_t total_bytes) {
        const std::size_t n_blk =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
        SEPPIA_CHECK(total_bytes == n_blk * 34, "qwen4 load: q8_0 host byte count mismatch");
        const std::size_t qs_bytes = static_cast<std::size_t>(rows) * cols;
        void* d = heap_.alloc(total_bytes, 256);
        auto* ds_dst = static_cast<uint8_t*>(d) + qs_bytes;
        const std::size_t aligned_need = math::align_up(total_bytes, std::size_t{256});

        if (aligned_need > k_q8_batch_bytes) {
            cuda::DeviceBuffer temp_stage(aligned_need);
            const cuda::UploadSlice s{nullptr, 0, total_bytes, temp_stage.data(), packed};
            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            kernels::dense::split_q8_0(temp_stage.data(), n_blk, d, ds_dst, stream_);
            cuda::sync_setup(stream_);
            return weights::Dense{d, ds_dst, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        }

        if (!q8_stage_) {
            q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
        } else if (q8_stage_used_ + aligned_need > q8_stage_.bytes()) {
            flush();
        }
        auto* dst_base = static_cast<std::byte*>(q8_stage_.data()) + q8_stage_used_;
        const cuda::UploadSlice s{nullptr, 0, total_bytes, dst_base, packed};
        uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
        kernels::dense::split_q8_0(dst_base, n_blk, d, ds_dst, stream_);
        q8_stage_used_ += aligned_need;
        return weights::Dense{d, ds_dst, nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    weights::Dense quantize_or_store_bf16_host(const uint16_t* bf_data, int rows, int cols,
                                               std::optional<weights::DenseFormat> force_fmt) {
        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool quantize =
            (req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) && rows >= 32 &&
            (cols % 16) == 0;
        const std::size_t elems = static_cast<std::size_t>(rows) * cols;
        const std::size_t bytes = elems * sizeof(uint16_t);
        if (!quantize) {
            void* d = heap_.alloc(bytes, 256);
            host_stage_.stage_bytes(d, bf_data, bytes, uploader_, stream_);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::bf16};
        }
        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
        auto run_quant = [&](const void* stage_ptr) {
            if (req == weights::DenseFormat::int8) {
                kernels::dense::quantize_int8_rows(stage_ptr, rows, cols, q_dev,
                                                   static_cast<float*>(sc_dev), stream_);
            } else {
                kernels::dense::quantize_fp8_rows(stage_ptr, rows, cols, q_dev,
                                                  static_cast<float*>(sc_dev), stream_);
            }
        };
        const auto* raw_src = reinterpret_cast<const std::byte*>(bf_data);
        if (bytes <= k_quant_stage_retain_bytes) {
            if (quant_stage_.bytes() < bytes) {
                if (quant_stage_) cuda::sync_setup(stream_);
                const std::size_t alloc_bytes = std::min(
                    k_quant_stage_retain_bytes, std::max(bytes, std::size_t{32} << 20));
                quant_stage_ = cuda::DeviceBuffer(alloc_bytes);
            }
            const cuda::UploadSlice s{nullptr, 0, bytes, quant_stage_.data(), raw_src};
            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            run_quant(quant_stage_.data());
        } else {
            cuda::DeviceBuffer temp_stage(bytes);
            const cuda::UploadSlice s{nullptr, 0, bytes, temp_stage.data(), raw_src};
            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            run_quant(temp_stage.data());
            cuda::sync_setup(stream_);
        }
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0, req};
    }

    weights::Dense dense_rows(std::string_view name, int full_rows, int cols,
                              std::span<const SliceRange> ranges,
                              std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const int out_rows = sum_counts(ranges);
        if (ranges.size() == 1 && ranges[0].begin == 0 && out_rows == full_rows) {
            return dense(name, full_rows, cols, force_fmt);
        }
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const auto sb = storage_block(t.storage);
        SEPPIA_CHECK(sb.has_value() && (cols % sb->qk) == 0,
                     "qwen4 load: unsupported storage for row slice " + std::string(name));
        const std::size_t row_bytes = static_cast<std::size_t>(cols / sb->qk) * sb->block_bytes;
        SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(full_rows) * row_bytes,
                     "qwen4 load: row slice byte size mismatch for " + std::string(name));

        if (!is_float_storage(t.storage)) {
            const auto fmt = storage_to_dense(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported quantized dense format for " + std::string(name));
            std::vector<RawSlicePart> parts;
            parts.reserve(ranges.size());
            std::size_t total_bytes = 0;
            for (const SliceRange& r : ranges) {
                SEPPIA_CHECK(r.begin >= 0 && r.count >= 0 && r.begin + r.count <= full_rows,
                             "qwen4 load: row slice out of bounds for " + std::string(name));
                const std::size_t off = static_cast<std::size_t>(r.begin) * row_bytes;
                const std::size_t len = static_cast<std::size_t>(r.count) * row_bytes;
                parts.push_back(RawSlicePart{&t, off, len});
                total_bytes += len;
            }
            if (*fmt == weights::DenseFormat::q8_0) {
                if (const auto split = upload_q8_split_parts(parts, out_rows, cols, total_bytes)) {
                    return *split;
                }
            }
            auto* d = static_cast<std::byte*>(heap_.alloc(total_bytes, 256));
            std::size_t dst_off = 0;
            for (const RawSlicePart& p : parts) {
                queue_slice(t, d + dst_off, p.byte_off, p.byte_len);
                dst_off += p.byte_len;
            }
            return weights::Dense{d, nullptr, nullptr, nullptr, out_rows, cols, 0, *fmt};
        }

        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool quantize =
            (req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) &&
            out_rows >= 32 && (cols % 16) == 0;
        const std::size_t elems = static_cast<std::size_t>(out_rows) * cols;

        if (!quantize && t.storage == weights::Storage::bf16) {
            auto* d = static_cast<std::byte*>(heap_.alloc(elems * sizeof(uint16_t), 256));
            std::size_t dst_off = 0;
            for (const SliceRange& r : ranges) {
                SEPPIA_CHECK(r.begin >= 0 && r.count >= 0 && r.begin + r.count <= full_rows,
                             "qwen4 load: bf16 row slice out of bounds for " + std::string(name));
                const std::size_t off = static_cast<std::size_t>(r.begin) * row_bytes;
                const std::size_t len = static_cast<std::size_t>(r.count) * row_bytes;
                queue_slice(t, d + dst_off, off, len);
                dst_off += len;
            }
            return weights::Dense{d, nullptr, nullptr, nullptr, out_rows, cols, 0,
                                  weights::DenseFormat::bf16};
        }

        if (t.storage == weights::Storage::bf16) {
            const std::size_t stage_bytes = elems * sizeof(uint16_t);
            auto upload_stage = [&](void* stage_ptr) {
                std::vector<cuda::UploadSlice> slices;
                slices.reserve(ranges.size());
                auto* dst_base = static_cast<std::byte*>(stage_ptr);
                std::size_t dst_off = 0;
                for (const SliceRange& r : ranges) {
                    const std::size_t off = static_cast<std::size_t>(r.begin) * row_bytes;
                    const std::size_t len = static_cast<std::size_t>(r.count) * row_bytes;
                    slices.push_back(cuda::UploadSlice{
                        t.mapped,
                        t.file_offset + off,
                        len,
                        dst_base + dst_off,
                        t.mapped ? nullptr : (t.data + off),
                    });
                    dst_off += len;
                }
                uploader_.upload(slices, stream_);
            };
            void* q_dev = heap_.alloc(elems, 256);
            void* sc_dev = heap_.alloc(static_cast<std::size_t>(out_rows) * sizeof(float), 256);
            auto run_quant = [&](const void* stage_ptr) {
                if (req == weights::DenseFormat::int8) {
                    kernels::dense::quantize_int8_rows(stage_ptr, out_rows, cols, q_dev,
                                                       static_cast<float*>(sc_dev), stream_);
                } else {
                    kernels::dense::quantize_fp8_rows(stage_ptr, out_rows, cols, q_dev,
                                                      static_cast<float*>(sc_dev), stream_);
                }
            };
            if (stage_bytes <= k_quant_stage_retain_bytes) {
                if (quant_stage_.bytes() < stage_bytes) {
                    if (quant_stage_) cuda::sync_setup(stream_);
                    const std::size_t alloc_bytes = std::min(
                        k_quant_stage_retain_bytes, std::max(stage_bytes, std::size_t{32} << 20));
                    quant_stage_ = cuda::DeviceBuffer(alloc_bytes);
                }
                upload_stage(quant_stage_.data());
                run_quant(quant_stage_.data());
            } else {
                cuda::DeviceBuffer temp_stage(stage_bytes);
                upload_stage(temp_stage.data());
                run_quant(temp_stage.data());
                cuda::sync_setup(stream_);
            }
            return weights::Dense{q_dev, sc_dev, nullptr, nullptr, out_rows, cols, 0, req};
        }

        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == static_cast<std::size_t>(full_rows) * cols,
                     "qwen4 load: float row slice numel mismatch for " + std::string(name));
        std::vector<uint16_t> bf(elems);
        std::size_t dst_idx = 0;
        for (const SliceRange& r : ranges) {
            const std::size_t b = static_cast<std::size_t>(r.begin) * cols;
            const std::size_t n = static_cast<std::size_t>(r.count) * cols;
            for (std::size_t i = 0; i < n; ++i) bf[dst_idx++] = f32_to_bf16(vals[b + i]);
        }
        return quantize_or_store_bf16_host(bf.data(), out_rows, cols, force_fmt);
    }

    weights::Dense dense_cols(std::string_view name, int rows, int full_cols,
                              std::span<const SliceRange> col_ranges,
                              std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const int out_cols = sum_counts(col_ranges);
        if (col_ranges.size() == 1 && col_ranges[0].begin == 0 && out_cols == full_cols) {
            return dense(name, rows, full_cols, force_fmt);
        }
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const auto sb = storage_block(t.storage);
        SEPPIA_CHECK(sb.has_value() && (full_cols % sb->qk) == 0,
                     "qwen4 load: unsupported storage for col slice " + std::string(name));
        for (const SliceRange& r : col_ranges) {
            SEPPIA_CHECK(r.begin >= 0 && r.count > 0 && r.begin + r.count <= full_cols &&
                             (r.begin % sb->qk) == 0 && (r.count % sb->qk) == 0,
                         "qwen4 load: col slice unaligned or out of bounds for " +
                             std::string(name));
        }

        if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
            const std::vector<float> vals = bundle_.read_f32(name);
            SEPPIA_CHECK(vals.size() == static_cast<std::size_t>(rows) * full_cols,
                         "qwen4 load: float col slice numel mismatch for " + std::string(name));
            std::vector<uint16_t> bf(static_cast<std::size_t>(rows) * out_cols);
            for (int row = 0; row < rows; ++row) {
                const float* src = vals.data() + static_cast<std::size_t>(row) * full_cols;
                uint16_t* dst = bf.data() + static_cast<std::size_t>(row) * out_cols;
                int dst_c = 0;
                for (const SliceRange& r : col_ranges) {
                    for (int c = 0; c < r.count; ++c) dst[dst_c++] = f32_to_bf16(src[r.begin + c]);
                }
            }
            return quantize_or_store_bf16_host(bf.data(), rows, out_cols, force_fmt);
        }

        const std::size_t src_row_bytes =
            static_cast<std::size_t>(full_cols / sb->qk) * sb->block_bytes;
        const std::size_t dst_row_bytes =
            static_cast<std::size_t>(out_cols / sb->qk) * sb->block_bytes;
        SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(rows) * src_row_bytes,
                     "qwen4 load: col slice byte size mismatch for " + std::string(name));

        const auto* src_base = static_cast<const std::byte*>(
            model::read_cold_tensor(t, nvfp4_raw_, uploader_));
        std::vector<std::byte> packed(static_cast<std::size_t>(rows) * dst_row_bytes);
        for (int row = 0; row < rows; ++row) {
            const std::byte* src = src_base + static_cast<std::size_t>(row) * src_row_bytes;
            std::byte* dst = packed.data() + static_cast<std::size_t>(row) * dst_row_bytes;
            std::size_t off = 0;
            for (const SliceRange& r : col_ranges) {
                const std::size_t b_off =
                    static_cast<std::size_t>(r.begin / sb->qk) * sb->block_bytes;
                const std::size_t b_len =
                    static_cast<std::size_t>(r.count / sb->qk) * sb->block_bytes;
                std::memcpy(dst + off, src + b_off, b_len);
                off += b_len;
            }
        }

        if (t.storage == weights::Storage::bf16) {
            return quantize_or_store_bf16_host(reinterpret_cast<const uint16_t*>(packed.data()),
                                               rows, out_cols, force_fmt);
        }
        const auto fmt = storage_to_dense(t.storage);
        SEPPIA_CHECK(fmt.has_value(),
                     "qwen4 load: unsupported quantized dense col format for " + std::string(name));
        if (*fmt == weights::DenseFormat::q8_0 && (out_cols % 32) == 0) {
            return upload_q8_split_host(packed.data(), rows, out_cols, packed.size());
        }
        void* d = heap_.alloc(packed.size(), 256);
        host_stage_.stage_bytes(d, packed.data(), packed.size(), uploader_, stream_);
        return weights::Dense{d, nullptr, nullptr, nullptr, rows, out_cols, 0, *fmt};
    }

    weights::Dense dense_stacked_3_sliced(std::string_view n0, int full0, SliceRange s0,
                                          std::string_view n1, int full1, SliceRange s1,
                                          std::string_view n2, int full2, SliceRange s2,
                                          int cols) {
        const checkpoint::TensorInfo& t0 = bundle_.require(n0);
        const checkpoint::TensorInfo& t1 = bundle_.require(n1);
        const checkpoint::TensorInfo& t2 = bundle_.require(n2);
        if (is_float_storage(t0.storage) || t0.storage != t1.storage || t0.storage != t2.storage) {
            return {};
        }
        const auto fmt = storage_to_dense(t0.storage);
        const auto sb = storage_block(t0.storage);
        if (!fmt.has_value() || !sb.has_value() || (cols % sb->qk) != 0) return {};
        const std::size_t rb = static_cast<std::size_t>(cols / sb->qk) * sb->block_bytes;
        SEPPIA_CHECK(t0.bytes == static_cast<std::size_t>(full0) * rb &&
                         t1.bytes == static_cast<std::size_t>(full1) * rb &&
                         t2.bytes == static_cast<std::size_t>(full2) * rb,
                     "qwen4 load: stacked_3 tensor size mismatch");
        const int total_rows = s0.count + s1.count + s2.count;
        const std::array<RawSlicePart, 3> parts{{
            {&t0, static_cast<std::size_t>(s0.begin) * rb, static_cast<std::size_t>(s0.count) * rb},
            {&t1, static_cast<std::size_t>(s1.begin) * rb, static_cast<std::size_t>(s1.count) * rb},
            {&t2, static_cast<std::size_t>(s2.begin) * rb, static_cast<std::size_t>(s2.count) * rb},
        }};
        const std::size_t total_bytes = parts[0].byte_len + parts[1].byte_len + parts[2].byte_len;
        if (*fmt == weights::DenseFormat::q8_0) {
            if (const auto split = upload_q8_split_parts(parts, total_rows, cols, total_bytes)) {
                return *split;
            }
        }
        auto* d = static_cast<std::byte*>(heap_.alloc(total_bytes, 256));
        std::size_t dst_off = 0;
        for (const RawSlicePart& p : parts) {
            queue_slice(*p.tensor, d + dst_off, p.byte_off, p.byte_len);
            dst_off += p.byte_len;
        }
        return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0, *fmt};
    }

    const float* norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf) {
        std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "qwen4 load: norm numel mismatch for " + std::string(name));
        if (add_one_hf && !is_gguf_) {
            for (float& v : vals) v += 1.0f;
        }
        return upload_f32(vals);
    }

    const __nv_bfloat16* bf16_matrix(std::string_view name, int rows, int cols) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const std::size_t expect_elems = static_cast<std::size_t>(rows) * cols;
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == expect_elems * sizeof(uint16_t),
                         "qwen4 load: bf16 matrix size mismatch for " + std::string(name));
            return static_cast<const __nv_bfloat16*>(raw_upload(t));
        }
        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == expect_elems,
                     "qwen4 load: bf16 matrix numel mismatch for " + std::string(name));
        return upload_bf16_from_f32(vals);
    }

    weights::Dense dense(std::string_view name, int rows, int cols,
                         std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        if (!is_float_storage(t.storage)) {
            const auto fmt = storage_to_dense(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported quantized dense format for " + std::string(name));
            if (*fmt == weights::DenseFormat::q8_0) {
                const std::array<RawSlicePart, 1> part{RawSlicePart{&t, 0, t.bytes}};
                if (const auto split = upload_q8_split_parts(part, rows, cols, t.bytes)) {
                    return *split;
                }
            }
            void* d = raw_upload(t);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }

        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool quantize =
            (req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) && rows >= 32 &&
            (cols % 16) == 0;
        const std::size_t elems = static_cast<std::size_t>(rows) * cols;

        if (!quantize) {
            if (t.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(t.bytes == elems * sizeof(uint16_t),
                             "qwen4 load: bf16 dense size mismatch for " + std::string(name));
                return weights::Dense{raw_upload(t), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::bf16};
            }
            const std::vector<float> vals = bundle_.read_f32(name);
            SEPPIA_CHECK(vals.size() == elems,
                         "qwen4 load: float dense numel mismatch for " + std::string(name));
            return weights::Dense{upload_bf16_from_f32(vals), nullptr, nullptr, nullptr, rows,
                                  cols, 0, weights::DenseFormat::bf16};
        }

        const std::size_t stage_bytes = elems * sizeof(uint16_t);
        auto upload_stage = [&](void* stage_ptr) {
            if (t.storage == weights::Storage::bf16) {
                const cuda::UploadSlice s{t.mapped, t.file_offset, t.bytes, stage_ptr,
                                          t.mapped ? nullptr : t.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            } else {
                const std::vector<float> vals = bundle_.read_f32(name);
                SEPPIA_CHECK(vals.size() == elems,
                             "qwen4 load: quantize numel mismatch for " + std::string(name));
                host_stage_.upload_bf16_to(stage_ptr, vals, uploader_, stream_);
            }
        };

        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
        auto run_quant = [&](const void* stage_ptr) {
            if (req == weights::DenseFormat::int8) {
                kernels::dense::quantize_int8_rows(stage_ptr, rows, cols, q_dev,
                                                   static_cast<float*>(sc_dev), stream_);
            } else {
                kernels::dense::quantize_fp8_rows(stage_ptr, rows, cols, q_dev,
                                                  static_cast<float*>(sc_dev), stream_);
            }
        };

        if (stage_bytes <= k_quant_stage_retain_bytes) {
            if (quant_stage_.bytes() < stage_bytes) {
                if (quant_stage_) cuda::sync_setup(stream_);
                const std::size_t alloc_bytes = std::min(
                    k_quant_stage_retain_bytes, std::max(stage_bytes, std::size_t{32} << 20));
                quant_stage_ = cuda::DeviceBuffer(alloc_bytes);
            }
            upload_stage(quant_stage_.data());
            run_quant(quant_stage_.data());
        } else {
            cuda::DeviceBuffer temp_stage(stage_bytes);
            upload_stage(temp_stage.data());
            run_quant(temp_stage.data());
            cuda::sync_setup(stream_);
        }
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0, req};
    }

    struct SplitExpertBuf {
        void* qs = nullptr;
        void* ds = nullptr;
    };

    template <class FillBatchFn>
    SplitExpertBuf upload_q8_split_experts_batched(int num_experts, int rows_per_exp, int cols,
                                                   FillBatchFn&& fill_batch) {
        SEPPIA_CHECK(num_experts > 0 && rows_per_exp > 0 && cols > 0 && (cols % 32) == 0,
                     "qwen4 load: invalid q8_0 split expert shape");
        const std::size_t blk_per_exp =
            static_cast<std::size_t>(rows_per_exp) * static_cast<std::size_t>(cols / 32);
        const std::size_t exp_raw_b = blk_per_exp * 34;
        const std::size_t exp_qs = kernels::moe::q8_0_split_qs_bytes(blk_per_exp);
        const std::size_t exp_ds = kernels::moe::q8_0_split_ds_bytes(blk_per_exp);
        const std::size_t total_qs = static_cast<std::size_t>(num_experts) * exp_qs;
        const std::size_t total_ds = static_cast<std::size_t>(num_experts) * exp_ds;
        auto* qs_base = static_cast<std::byte*>(heap_.alloc(total_qs + total_ds, 256));
        auto* ds_base = qs_base + total_qs;

        if (q8_stage_used_ > 0) flush();
        std::byte* stage_ptr = nullptr;
        cuda::DeviceBuffer temp_stage;
        int chunk_exps = 1;
        if (exp_raw_b <= k_q8_batch_bytes) {
            if (!q8_stage_) q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
            stage_ptr = static_cast<std::byte*>(q8_stage_.data());
            chunk_exps = std::max(1, static_cast<int>(q8_stage_.bytes() / exp_raw_b));
        } else {
            temp_stage = cuda::DeviceBuffer(math::align_up(exp_raw_b, std::size_t{256}));
            stage_ptr = static_cast<std::byte*>(temp_stage.data());
            chunk_exps = 1;
        }

        for (int e0 = 0; e0 < num_experts; e0 += chunk_exps) {
            const int cnt = std::min(chunk_exps, num_experts - e0);
            fill_batch(e0, cnt, stage_ptr);
            kernels::moe::split_q8_0_experts(
                stage_ptr, static_cast<std::size_t>(cnt) * blk_per_exp,
                qs_base + static_cast<std::size_t>(e0) * exp_qs,
                ds_base + static_cast<std::size_t>(e0) * exp_ds, stream_);
        }
        if (temp_stage) cuda::sync_setup(stream_);
        return SplitExpertBuf{qs_base, ds_base};
    }

    weights::Expert experts_for_layer(int layer, int num_experts, int inter, int hidden,
                                      int rank = 0, int tp = 1,
                                      std::string_view hf_layer_prefix = {}) {
        weights::Expert ex{};
        ex.gate_up = weights::GateUpLayout::split;
        const bool sharded = tp > 1;
        SEPPIA_CHECK(!sharded || ((tp == 2 || tp == 4) && (inter % tp) == 0),
                     "qwen4 load: MoE inter incompatible with TP=" + std::to_string(tp));
        const int loc_inter = inter / tp;

        auto load_w13_3d = [&](const checkpoint::TensorInfo& t) {
            if (!sharded) {
                if (t.storage == weights::Storage::nvfp4_ggml) {
                    const void* raw_ptr = model::read_cold_tensor(t, nvfp4_raw_, uploader_);
                    std::vector<uint8_t> codes(static_cast<std::size_t>(num_experts) *
                                               (2 * inter) * (hidden / 2));
                    std::vector<uint8_t> scales(static_cast<std::size_t>(num_experts) *
                                                (2 * inter) * (hidden / 16));
                    model::reorder_nvfp4_gate_up_experts(raw_ptr, num_experts, inter, hidden,
                                                         codes.data(), scales.data());
                    ex.gate_up = weights::GateUpLayout::interleaved;
                    model::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(),
                                       heap_, uploader_, stream_, ex.w13, ex.w13_scale);
                    std::vector<float> gguf_sc;
                    std::string sc_name = t.name;
                    if (const std::size_t pos = sc_name.rfind(".weight");
                        pos != std::string::npos) {
                        sc_name.replace(pos, 7, ".scale");
                    }
                    if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                    std::vector<float> factors(static_cast<std::size_t>(num_experts));
                    model::resolve_nvfp4_factors(gguf_sc, num_experts, factors);
                    ex.w13_factor = upload_f32(factors);
                    ex.w13_format = weights::ExpertFormat::nvfp4;
                    return;
                }
                if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                    ex.w13 = upload_bf16_from_f32(bundle_.read_f32(t.name));
                    ex.w13_format = weights::ExpertFormat::bf16;
                    return;
                }
                const auto fmt = storage_to_expert(t.storage);
                SEPPIA_CHECK(fmt.has_value(),
                             "qwen4 load: unsupported expert format for " + t.name);
                if (*fmt == weights::ExpertFormat::q8_0 && (hidden % 32) == 0) {
                    const std::size_t exp_raw_b = static_cast<std::size_t>(2 * inter) *
                                                  static_cast<std::size_t>(hidden / 32) * 34;
                    SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(num_experts) * exp_raw_b,
                                 "qwen4 load: expert w13 byte size mismatch for " + t.name);
                    const SplitExpertBuf sp = upload_q8_split_experts_batched(
                        num_experts, 2 * inter, hidden,
                        [&](int e0, int cnt, std::byte* stage) {
                            const std::size_t off = static_cast<std::size_t>(e0) * exp_raw_b;
                            const std::size_t len = static_cast<std::size_t>(cnt) * exp_raw_b;
                            const cuda::UploadSlice s = make_slice(t, stage, off, len);
                            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
                        });
                    ex.w13 = sp.qs;
                    ex.w13_scale = sp.ds;
                    ex.w13_format = *fmt;
                    return;
                }
                ex.w13 = raw_upload(t);
                ex.w13_format = *fmt;
                return;
            }

            SEPPIA_CHECK(t.storage != weights::Storage::nvfp4_ggml,
                         "qwen4 load: TP does not support nvfp4 MoE experts");
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                const std::vector<float> vals = bundle_.read_f32(t.name);
                const std::size_t row_elems = static_cast<std::size_t>(hidden);
                const std::size_t full_gate = static_cast<std::size_t>(inter) * row_elems;
                const std::size_t loc_gate = static_cast<std::size_t>(loc_inter) * row_elems;
                std::vector<float> sliced(static_cast<std::size_t>(num_experts) * 2 * loc_gate);
                for (int e = 0; e < num_experts; ++e) {
                    const float* src_e = vals.data() + static_cast<std::size_t>(e) * 2 * full_gate;
                    float* dst_e = sliced.data() + static_cast<std::size_t>(e) * 2 * loc_gate;
                    std::memcpy(dst_e, src_e + static_cast<std::size_t>(rank) * loc_gate,
                                loc_gate * sizeof(float));
                    std::memcpy(dst_e + loc_gate,
                                src_e + full_gate + static_cast<std::size_t>(rank) * loc_gate,
                                loc_gate * sizeof(float));
                }
                ex.w13 = upload_bf16_from_f32(sliced);
                ex.w13_format = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = storage_to_expert(t.storage);
            const auto sb = storage_block(t.storage);
            SEPPIA_CHECK(fmt.has_value() && sb.has_value() && (hidden % sb->qk) == 0,
                         "qwen4 load: unsupported TP expert w13 format for " + t.name);
            const std::size_t rb = static_cast<std::size_t>(hidden / sb->qk) * sb->block_bytes;
            const std::size_t full_gate_b = static_cast<std::size_t>(inter) * rb;
            const std::size_t loc_gate_b = static_cast<std::size_t>(loc_inter) * rb;
            SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(num_experts) * 2 * full_gate_b,
                         "qwen4 load: expert w13 byte size mismatch for " + t.name);
            if (*fmt == weights::ExpertFormat::q8_0 && (hidden % 32) == 0) {
                std::vector<cuda::UploadSlice> slices;
                const SplitExpertBuf sp = upload_q8_split_experts_batched(
                    num_experts, 2 * loc_inter, hidden,
                    [&](int e0, int cnt, std::byte* stage) {
                        slices.clear();
                        slices.reserve(static_cast<std::size_t>(cnt) * 2);
                        for (int i = 0; i < cnt; ++i) {
                            const int e = e0 + i;
                            const std::size_t src_e = static_cast<std::size_t>(e) * 2 * full_gate_b;
                            const std::size_t dst_i = static_cast<std::size_t>(i) * 2 * loc_gate_b;
                            const std::size_t g_off =
                                src_e + static_cast<std::size_t>(rank) * loc_gate_b;
                            const std::size_t u_off =
                                src_e + full_gate_b + static_cast<std::size_t>(rank) * loc_gate_b;
                            slices.push_back(make_slice(t, stage + dst_i, g_off, loc_gate_b));
                            slices.push_back(
                                make_slice(t, stage + dst_i + loc_gate_b, u_off, loc_gate_b));
                        }
                        uploader_.upload(slices, stream_);
                    });
                ex.w13 = sp.qs;
                ex.w13_scale = sp.ds;
                ex.w13_format = *fmt;
                return;
            }
            auto* dst = static_cast<std::byte*>(
                heap_.alloc(static_cast<std::size_t>(num_experts) * 2 * loc_gate_b, 256));
            for (int e = 0; e < num_experts; ++e) {
                const std::size_t src_e = static_cast<std::size_t>(e) * 2 * full_gate_b;
                const std::size_t dst_e = static_cast<std::size_t>(e) * 2 * loc_gate_b;
                queue_slice(t, dst + dst_e, src_e + static_cast<std::size_t>(rank) * loc_gate_b,
                            loc_gate_b);
                queue_slice(t, dst + dst_e + loc_gate_b,
                            src_e + full_gate_b + static_cast<std::size_t>(rank) * loc_gate_b,
                            loc_gate_b);
            }
            ex.w13 = dst;
            ex.w13_format = *fmt;
        };

        auto load_w2_3d = [&](const checkpoint::TensorInfo& t) {
            if (!sharded) {
                if (t.storage == weights::Storage::nvfp4_ggml) {
                    const void* raw_ptr = model::read_cold_tensor(t, nvfp4_raw_, uploader_);
                    std::vector<uint8_t> codes(static_cast<std::size_t>(num_experts) * hidden *
                                               (inter / 2));
                    std::vector<uint8_t> scales(static_cast<std::size_t>(num_experts) * hidden *
                                                (inter / 16));
                    model::reorder_nvfp4_down_experts(raw_ptr, num_experts, hidden, inter,
                                                      codes.data(), scales.data());
                    model::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(),
                                       heap_, uploader_, stream_, ex.w2, ex.w2_scale);
                    std::vector<float> gguf_sc;
                    std::string sc_name = t.name;
                    if (const std::size_t pos = sc_name.rfind(".weight");
                        pos != std::string::npos) {
                        sc_name.replace(pos, 7, ".scale");
                    }
                    if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                    std::vector<float> factors(static_cast<std::size_t>(num_experts));
                    model::resolve_nvfp4_factors(gguf_sc, num_experts, factors);
                    ex.w2_factor = upload_f32(factors);
                    ex.w2_format = weights::ExpertFormat::nvfp4;
                    return;
                }
                if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                    ex.w2 = upload_bf16_from_f32(bundle_.read_f32(t.name));
                    ex.w2_format = weights::ExpertFormat::bf16;
                    return;
                }
                const auto fmt = storage_to_expert(t.storage);
                SEPPIA_CHECK(fmt.has_value(),
                             "qwen4 load: unsupported expert format for " + t.name);
                if (*fmt == weights::ExpertFormat::q8_0 && (inter % 32) == 0) {
                    const std::size_t exp_raw_b = static_cast<std::size_t>(hidden) *
                                                  static_cast<std::size_t>(inter / 32) * 34;
                    SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(num_experts) * exp_raw_b,
                                 "qwen4 load: expert w2 byte size mismatch for " + t.name);
                    const SplitExpertBuf sp = upload_q8_split_experts_batched(
                        num_experts, hidden, inter,
                        [&](int e0, int cnt, std::byte* stage) {
                            const std::size_t off = static_cast<std::size_t>(e0) * exp_raw_b;
                            const std::size_t len = static_cast<std::size_t>(cnt) * exp_raw_b;
                            const cuda::UploadSlice s = make_slice(t, stage, off, len);
                            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
                        });
                    ex.w2 = sp.qs;
                    ex.w2_scale = sp.ds;
                    ex.w2_format = *fmt;
                    return;
                }
                ex.w2 = raw_upload(t);
                ex.w2_format = *fmt;
                return;
            }

            SEPPIA_CHECK(t.storage != weights::Storage::nvfp4_ggml,
                         "qwen4 load: TP does not support nvfp4 MoE experts");
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                const std::vector<float> vals = bundle_.read_f32(t.name);
                const std::size_t total_rows = static_cast<std::size_t>(num_experts) * hidden;
                SEPPIA_CHECK(vals.size() == total_rows * inter,
                             "qwen4 load: float expert w2 numel mismatch for " + t.name);
                std::vector<float> sliced(total_rows * loc_inter);
                const std::size_t col_off = static_cast<std::size_t>(rank) * loc_inter;
                for (std::size_t r = 0; r < total_rows; ++r) {
                    std::memcpy(sliced.data() + r * loc_inter, vals.data() + r * inter + col_off,
                                static_cast<std::size_t>(loc_inter) * sizeof(float));
                }
                ex.w2 = upload_bf16_from_f32(sliced);
                ex.w2_format = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = storage_to_expert(t.storage);
            const auto sb = storage_block(t.storage);
            SEPPIA_CHECK(fmt.has_value() && sb.has_value() && (inter % sb->qk) == 0 &&
                             (loc_inter % sb->qk) == 0,
                         "qwen4 load: unsupported TP expert w2 format for " + t.name);
            const std::size_t src_rb = static_cast<std::size_t>(inter / sb->qk) * sb->block_bytes;
            const std::size_t dst_rb =
                static_cast<std::size_t>(loc_inter / sb->qk) * sb->block_bytes;
            const std::size_t exp_src_b = static_cast<std::size_t>(hidden) * src_rb;
            const std::size_t exp_dst_b = static_cast<std::size_t>(hidden) * dst_rb;
            SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(num_experts) * exp_src_b,
                         "qwen4 load: expert w2 byte size mismatch for " + t.name);
            const std::size_t col_byte_off = static_cast<std::size_t>(rank) * dst_rb;
            std::vector<std::byte> src_chunk;
            std::vector<std::byte> dst_chunk;
            auto slice_chunk_to = [&](int e0, int cnt, void* dev_dst) {
                const std::size_t c_src_b = static_cast<std::size_t>(cnt) * exp_src_b;
                const std::size_t c_dst_b = static_cast<std::size_t>(cnt) * exp_dst_b;
                const std::size_t c_src_off = static_cast<std::size_t>(e0) * exp_src_b;
                const std::byte* src_ptr = nullptr;
                if (t.mapped != nullptr &&
                    (t.mapped->prefers_cached_read() ||
                     !t.mapped->is_cached(static_cast<std::size_t>(t.file_offset) + c_src_off,
                                          c_src_b))) {
                    src_chunk.resize(c_src_b);
                    uploader_.read_host(src_chunk.data(), t.mapped, t.file_offset + c_src_off,
                                        c_src_b);
                    src_ptr = src_chunk.data();
                } else {
                    src_ptr = t.data + c_src_off;
                }
                dst_chunk.resize(c_dst_b);
                const std::size_t rows = static_cast<std::size_t>(cnt) * hidden;
                for (std::size_t r = 0; r < rows; ++r) {
                    std::memcpy(dst_chunk.data() + r * dst_rb, src_ptr + r * src_rb + col_byte_off,
                                dst_rb);
                }
                const cuda::UploadSlice s{nullptr, 0, c_dst_b, dev_dst, dst_chunk.data()};
                uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            };
            if (*fmt == weights::ExpertFormat::q8_0 && (loc_inter % 32) == 0) {
                const SplitExpertBuf sp = upload_q8_split_experts_batched(
                    num_experts, hidden, loc_inter,
                    [&](int e0, int cnt, std::byte* stage) { slice_chunk_to(e0, cnt, stage); });
                ex.w2 = sp.qs;
                ex.w2_scale = sp.ds;
                ex.w2_format = *fmt;
                return;
            }
            auto* dst_dev = static_cast<std::byte*>(
                heap_.alloc(static_cast<std::size_t>(num_experts) * exp_dst_b, 256));
            constexpr int k_exp_chunk = 16;
            for (int e0 = 0; e0 < num_experts; e0 += k_exp_chunk) {
                const int cnt = std::min(k_exp_chunk, num_experts - e0);
                slice_chunk_to(e0, cnt, dst_dev + static_cast<std::size_t>(e0) * exp_dst_b);
            }
            ex.w2 = dst_dev;
            ex.w2_format = *fmt;
        };

        if (!is_gguf_) {
            const std::string pfx =
                hf_layer_prefix.empty()
                    ? (hf_prefix_ + "layers." + std::to_string(layer) + ".mlp.experts.")
                    : (std::string(hf_layer_prefix) + "mlp.experts.");
            const checkpoint::TensorInfo& w13 = bundle_.require(pfx + "gate_up_proj");
            const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "down_proj");
            load_w13_3d(w13);
            load_w2_3d(w2);
            return ex;
        }

        const std::string pfx = "blk." + std::to_string(layer) + ".";
        if (const checkpoint::TensorInfo* merged = bundle_.find(pfx + "ffn_gate_up_exps.weight");
            merged != nullptr) {
            load_w13_3d(*merged);
        } else {
            const checkpoint::TensorInfo& wg = bundle_.require(pfx + "ffn_gate_exps.weight");
            const checkpoint::TensorInfo& wu = bundle_.require(pfx + "ffn_up_exps.weight");
            SEPPIA_CHECK(wg.storage == wu.storage && wg.bytes == wu.bytes,
                         "qwen4 load: mismatched separate gate/up expert tensors");
            const auto fmt = storage_to_expert(wg.storage);
            SEPPIA_CHECK(fmt.has_value(), "qwen4 load: unsupported separate expert format");
            SEPPIA_CHECK((wg.bytes % static_cast<std::size_t>(num_experts)) == 0,
                         "qwen4 load: expert byte alignment mismatch");
            const std::size_t exp_bytes = wg.bytes / static_cast<std::size_t>(num_experts);
            SEPPIA_CHECK((exp_bytes % static_cast<std::size_t>(tp)) == 0,
                         "qwen4 load: expert TP byte alignment mismatch");
            const std::size_t loc_exp_bytes = exp_bytes / static_cast<std::size_t>(tp);
            if (*fmt == weights::ExpertFormat::q8_0 && (hidden % 32) == 0) {
                const std::size_t expect_loc = static_cast<std::size_t>(loc_inter) *
                                               static_cast<std::size_t>(hidden / 32) * 34;
                SEPPIA_CHECK(loc_exp_bytes == expect_loc,
                             "qwen4 load: separate q8_0 expert byte size mismatch");
                std::vector<cuda::UploadSlice> slices;
                const SplitExpertBuf sp = upload_q8_split_experts_batched(
                    num_experts, 2 * loc_inter, hidden,
                    [&](int e0, int cnt, std::byte* stage) {
                        slices.clear();
                        slices.reserve(static_cast<std::size_t>(cnt) * 2);
                        for (int i = 0; i < cnt; ++i) {
                            const int e = e0 + i;
                            const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes +
                                                        static_cast<std::size_t>(rank) * loc_exp_bytes;
                            const std::size_t dst_i = static_cast<std::size_t>(i) * 2 * loc_exp_bytes;
                            slices.push_back(make_slice(wg, stage + dst_i, src_off, loc_exp_bytes));
                            slices.push_back(make_slice(wu, stage + dst_i + loc_exp_bytes, src_off,
                                                        loc_exp_bytes));
                        }
                        uploader_.upload(slices, stream_);
                    });
                ex.w13 = sp.qs;
                ex.w13_scale = sp.ds;
                ex.w13_format = *fmt;
            } else {
                auto* dst = static_cast<std::byte*>(
                    heap_.alloc(static_cast<std::size_t>(num_experts) * 2 * loc_exp_bytes, 256));
                for (int e = 0; e < num_experts; ++e) {
                    const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes +
                                                static_cast<std::size_t>(rank) * loc_exp_bytes;
                    const std::size_t dst_off = static_cast<std::size_t>(e) * 2 * loc_exp_bytes;
                    queue_slice(wg, dst + dst_off, src_off, loc_exp_bytes);
                    queue_slice(wu, dst + dst_off + loc_exp_bytes, src_off, loc_exp_bytes);
                }
                ex.w13 = dst;
                ex.w13_format = *fmt;
            }
        }

        const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "ffn_down_exps.weight");
        load_w2_3d(w2);
        return ex;
    }

  private:
    const checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    weights::DenseFormat target_dense_ = weights::DenseFormat::bf16;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    static constexpr std::size_t k_q8_batch_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_quant_stage_retain_bytes = std::size_t{64} << 20;

    struct Q8SplitJob {
        std::size_t src_off = 0;
        std::size_t num_blocks = 0;
        void* dst_qs = nullptr;
        void* dst_ds = nullptr;
    };

    std::vector<cuda::UploadSlice> pending_;
    model::HostStage host_stage_;
    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer q8_stage_;
    std::size_t q8_stage_used_ = 0;
    std::vector<Q8SplitJob> pending_q8_;
    std::vector<std::byte> nvfp4_raw_;
};

HcWeights load_hc(Loader& ld, std::string_view gguf_prefix, std::string_view hf_prefix,
                  int hc_count, int hidden, int hc_lowrank, bool with_inject) {
    HcWeights hc{};
    const int hc_dim = hc_count * hidden;
    if (ld.is_gguf()) {
        const std::string p(gguf_prefix);
        hc.norm = ld.norm_f32(p + "_norm.weight", static_cast<std::size_t>(hc_dim), false);
        hc.up = ld.dense(p + "_up.weight", hc_dim, hc_lowrank);
        if (with_inject && ld.bundle().contains(p + "_down_inject.weight")) {
            hc.down_inject = ld.dense(p + "_down_inject.weight", hc_lowrank + hc_count, hc_dim);
        } else {
            hc.down = ld.dense(p + "_down.weight", hc_lowrank, hc_dim);
            if (with_inject) {
                hc.inject = ld.dense(p + "_inject.weight", hc_count, hc_dim,
                                     weights::DenseFormat::bf16);
            }
        }
    } else {
        const std::string p(hf_prefix);
        hc.norm = ld.norm_f32(p + "hc_norm.weight", static_cast<std::size_t>(hc_dim), true);
        hc.down = ld.dense(p + "input_mix_weight_down.weight", hc_lowrank, hc_dim);
        hc.up = ld.dense(p + "input_mix_weight_up.weight", hc_dim, hc_lowrank);
        if (with_inject) {
            hc.inject = ld.dense(p + "block_inject_weight.weight", hc_count, hc_dim,
                                 weights::DenseFormat::bf16);
        }
    }
    return hc;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      std::span<const StageSpec> stages,
                                      std::span<const Stream> streams) {
    SEPPIA_CHECK(!stages.empty() && stages.size() == streams.size(),
                 "qwen4 load: stage and stream counts differ");
    std::vector<std::filesystem::path> extra;
    if (cfg.ple_path.has_value() && !cfg.ple_path->empty()) {
        extra.push_back(*cfg.ple_path);
    }
    checkpoint::Bundle bundle(cfg.model_path, extra);

    auto w = std::make_unique<Weights>();
    const std::size_t n_stages = stages.size();
    w->stages.resize(n_stages);

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    std::vector<std::unique_ptr<cuda::Uploader>> uploaders(n_stages);
    std::vector<std::unique_ptr<Loader>> loaders(n_stages);
    std::size_t head_stage = 0;
    for (std::size_t s = 0; s < n_stages; ++s) {
        const cuda::ScopedDevice guard(stages[s].device);
        uploaders[s] = std::make_unique<cuda::Uploader>();
        w->stages[s].heap.ensure_reserved();
        w->stages[s].layers.resize(static_cast<std::size_t>(model.num_layers));
        loaders[s] = std::make_unique<Loader>(bundle, *uploaders[s], w->stages[s].heap, streams[s],
                                              dense_fmt);
        if (stages[s].head) head_stage = s;
    }
    const std::size_t front_stage = 0;
    cuda::Uploader& uploader = *uploaders[front_stage];
    Loader& front_ld = *loaders[front_stage];
    Loader& head_ld = *loaders[head_stage];
    const cuda::ScopedDevice front_guard(stages[front_stage].device);

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_key_dim = gdn_k_heads * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int gdn_qkv_dim = 2 * gdn_key_dim + gdn_val_dim;
    const int idx_q_heads = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;
    const int ple_conv_k = model.ple_conv_k > 0 ? model.ple_conv_k : k_ple_conv_k;

    const std::string embed_name =
        front_ld.is_gguf() ? std::string("token_embd.weight") : (front_ld.hf_prefix() + "embed_tokens.weight");
    const std::string head_name =
        front_ld.is_gguf() ? (bundle.contains("output.weight") ? std::string("output.weight") : embed_name)
                     : (bundle.contains("lm_head.weight") ? std::string("lm_head.weight") : embed_name);

    const checkpoint::TensorInfo& embed_ti = bundle.require(embed_name);
    if (cfg.policy.is_embed_host) {
        const bool native_quant = !is_float_storage(embed_ti.storage);
        const weights::DenseFormat efmt =
            native_quant ? storage_to_dense(embed_ti.storage).value_or(weights::DenseFormat::bf16)
                         : weights::DenseFormat::bf16;
        const std::size_t host_bytes =
            native_quant ? embed_ti.bytes
                         : (static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t));
        auto copy_embed_host = [&](void* dst) {
            if (native_quant || embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(dst, embed_ti.mapped, embed_ti.file_offset, host_bytes,
                                   embed_ti.data);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = static_cast<uint16_t*>(dst);
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
        };
        if (auto mapped = cuda::try_map(host_bytes)) {
            copy_embed_host(mapped->data());
            w->embed = weights::Dense{mapped->device_ptr(), nullptr, nullptr, nullptr, vocab,
                                      hidden, 0, efmt};
            w->embed_mapped = std::move(*mapped);
            w->embed_on_host = false;
        } else {
            const std::size_t bf_bytes =
                static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t);
            auto pinned = cuda::try_pin(bf_bytes);
            w->embed_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(bf_bytes);
            if (embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(w->embed_pinned.data(), embed_ti.mapped, embed_ti.file_offset,
                                   bf_bytes, embed_ti.data);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = reinterpret_cast<uint16_t*>(w->embed_pinned.data());
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
            w->embed = weights::Dense{w->embed_pinned.data(), nullptr, nullptr, nullptr, vocab,
                                      hidden, 0, weights::DenseFormat::bf16};
            w->embed_on_host = true;
        }
        for (std::size_t s = 0; s < n_stages; ++s) {
            if (stages[s].front) w->stages[s].embed = w->embed;
        }
    } else {
        for (std::size_t s = 0; s < n_stages; ++s) {
            if (!stages[s].front) continue;
            const cuda::ScopedDevice sg(stages[s].device);
            w->stages[s].embed = loaders[s]->dense(embed_name, vocab, hidden, weights::DenseFormat::bf16);
        }
        w->embed = w->stages[front_stage].embed;
        w->embed_on_host = false;
    }

    w->head_embed = w->stages[head_stage].embed.data != nullptr ? w->stages[head_stage].embed : w->embed;
    if (!stages[head_stage].front && !w->embed_on_host && w->embed_mapped.data() == nullptr &&
        cfg.enable_spec) {
        const cuda::ScopedDevice head_guard(stages[head_stage].device);
        w->head_embed = head_ld.dense(embed_name, vocab, hidden, weights::DenseFormat::bf16);
    }
    const bool shard_head = (stages[0].tp_size > 1) &&
                            (n_stages == static_cast<std::size_t>(stages[0].tp_size)) &&
                            can_shard_head(model, stages[0].tp_size);
    if (shard_head) {
        const int vocab_loc = vocab / stages[0].tp_size;
        for (std::size_t s = 0; s < n_stages; ++s) {
            const cuda::ScopedDevice sg(stages[s].device);
            Loader& ld = *loaders[s];
            const std::array<SliceRange, 1> head_arr{
                SliceRange{stages[s].rank * vocab_loc, vocab_loc}};
            w->stages[s].hc_head =
                load_hc(ld, "output_hc", ld.hf_prefix() + "hyper_connection_mixer.", hc_count,
                        hidden, hc_lowrank, false);
            w->stages[s].lm_head =
                ld.dense_rows(head_name, vocab, hidden, head_arr, cfg.policy.head);
        }
        w->hc_head = w->stages[head_stage].hc_head;
        w->lm_head = w->stages[head_stage].lm_head;
    } else {
        const cuda::ScopedDevice head_guard(stages[head_stage].device);
        w->hc_head = load_hc(head_ld, "output_hc", head_ld.hf_prefix() + "hyper_connection_mixer.",
                             hc_count, hidden, hc_lowrank, false);
        w->lm_head = head_ld.dense(head_name, vocab, hidden, cfg.policy.head);
        w->stages[head_stage].hc_head = w->hc_head;
        w->stages[head_stage].lm_head = w->lm_head;
    }

    w->resolved_policy.wproj.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.wo.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(model.num_layers),
                                         weights::ExpertFormat::bf16);
    w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(model.num_layers),
                                        weights::ExpertFormat::bf16);
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.embed = w->embed.format;
    w->resolved_policy.is_embed_host = cfg.policy.is_embed_host;

    for (int il = 0; il < model.num_layers; ++il) {
        bool owned_any = false;
        for (std::size_t s = 0; s < n_stages; ++s) {
            const StageSpec& sp = stages[s];
            if (il < sp.layer_begin || il >= sp.layer_end) continue;
            owned_any = true;
            const cuda::ScopedDevice layer_guard(sp.device);
            Loader& ld = *loaders[s];
            LayerWeights& lw = w->stages[s].layers[static_cast<std::size_t>(il)];
            const int r = sp.rank;
            const int tp = sp.tp_size;
            lw.idx = il;
            lw.full_attn = is_full_attn(il, full_iv);
            lw.has_ple = (il == model.ple_layer_idx);

            const std::string gp = "blk." + std::to_string(il) + ".";
            const std::string hp = ld.hf_prefix() + "layers." + std::to_string(il) + ".";

            lw.hc_attn = load_hc(ld, gp + "hc_attn", hp + "attn_hyper_connection.", hc_count,
                                 hidden, hc_lowrank, true);
            lw.hc_mlp = load_hc(ld, gp + "hc_ffn", hp + "mlp_hyper_connection.", hc_count, hidden,
                                hc_lowrank, true);

            if (lw.full_attn) {
                const int qg_full = q_heads * head_dim * 2;
                const int kv_full = kv_heads * head_dim;
                const int o_full = q_heads * head_dim;
                const int qg_loc = qg_full / tp;
                const int kv_rep = std::max(1, tp / kv_heads);
                const int kv_heads_loc = std::max(1, kv_heads / tp);
                const int kv_loc = kv_heads_loc * head_dim;
                const int kv_rank = r / kv_rep;
                const int o_loc = o_full / tp;
                const SliceRange q_sr{r * qg_loc, qg_loc};
                const SliceRange k_sr{kv_rank * kv_loc, kv_loc};
                const SliceRange v_sr{kv_rank * kv_loc, kv_loc};
                const std::array<SliceRange, 1> q_arr{q_sr};
                const std::array<SliceRange, 1> k_arr{k_sr};
                const std::array<SliceRange, 1> v_arr{v_sr};
                const std::array<SliceRange, 1> o_arr{SliceRange{r * o_loc, o_loc}};

                if (ld.is_gguf()) {
                    if (bundle.contains(gp + "attn_qkv.weight")) {
                        const int total_qkv = qg_full + 2 * kv_full;
                        const std::array<SliceRange, 3> qkv_arr{{
                            q_sr,
                            SliceRange{qg_full + k_sr.begin, k_sr.count},
                            SliceRange{qg_full + kv_full + v_sr.begin, v_sr.count},
                        }};
                        lw.qsa.qkv = ld.dense_rows(gp + "attn_qkv.weight", total_qkv, hidden,
                                                   qkv_arr);
                    } else {
                        lw.qsa.qkv = ld.dense_stacked_3_sliced(
                            gp + "attn_q.weight", qg_full, q_sr, gp + "attn_k.weight", kv_full,
                            k_sr, gp + "attn_v.weight", kv_full, v_sr, hidden);
                        if (lw.qsa.qkv.data == nullptr) {
                            lw.qsa.q = ld.dense_rows(gp + "attn_q.weight", qg_full, hidden, q_arr);
                            lw.qsa.k = ld.dense_rows(gp + "attn_k.weight", kv_full, hidden, k_arr);
                            lw.qsa.v = ld.dense_rows(gp + "attn_v.weight", kv_full, hidden, v_arr);
                        }
                    }
                    lw.qsa.o = ld.dense_cols(gp + "attn_output.weight", hidden, o_full, o_arr);
                    lw.qsa.q_norm = ld.norm_f32(gp + "attn_q_norm.weight", head_dim, false);
                    lw.qsa.k_norm = ld.norm_f32(gp + "attn_k_norm.weight", head_dim, false);
                    lw.qsa.idx_q =
                        ld.dense(gp + "indexer.q_proj.weight", idx_q_heads * idx_hd, hidden);
                    lw.qsa.idx_k =
                        ld.dense(gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden);
                    lw.qsa.idx_q_norm = ld.norm_f32(gp + "indexer.q_norm.weight", idx_hd, false);
                    lw.qsa.idx_k_norm = ld.norm_f32(gp + "indexer.k_norm.weight", idx_hd, false);
                } else {
                    const std::string ap = hp + "self_attn.";
                    lw.qsa.q = ld.dense_rows(ap + "q_proj.weight", qg_full, hidden, q_arr);
                    lw.qsa.k = ld.dense_rows(ap + "k_proj.weight", kv_full, hidden, k_arr);
                    lw.qsa.v = ld.dense_rows(ap + "v_proj.weight", kv_full, hidden, v_arr);
                    lw.qsa.o = ld.dense_cols(ap + "o_proj.weight", hidden, o_full, o_arr);
                    lw.qsa.q_norm = ld.norm_f32(ap + "q_norm.weight", head_dim, true);
                    lw.qsa.k_norm = ld.norm_f32(ap + "k_norm.weight", head_dim, true);
                    lw.qsa.idx_qk = ld.dense(ap + "indexer.index_qk_proj.weight",
                                             (idx_q_heads + idx_kv_heads) * idx_hd, hidden);
                    lw.qsa.idx_q_norm =
                        ld.norm_f32(ap + "indexer.q_layernorm.weight", idx_hd, true);
                    lw.qsa.idx_k_norm =
                        ld.norm_f32(ap + "indexer.k_layernorm.weight", idx_hd, true);
                }
                if (r == 0) {
                    w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                        lw.qsa.qkv.data ? lw.qsa.qkv.format : lw.qsa.q.format;
                    w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.qsa.o.format;
                }
            } else {
                const kernels::gdn::HeadMap hm =
                    ld.is_gguf() ? kernels::gdn::HeadMap::tiled : kernels::gdn::HeadMap::grouped;
                const std::vector<SliceRange> vh_ranges =
                    gdn_v_head_ranges(gdn_k_heads, gdn_v_heads, hm, r, tp);
                const int kh_loc = gdn_k_heads / tp;
                const int key_loc = kh_loc * gdn_hd;
                std::vector<SliceRange> qkv_ranges;
                qkv_ranges.push_back(SliceRange{r * key_loc, key_loc});
                qkv_ranges.push_back(SliceRange{gdn_key_dim + r * key_loc, key_loc});
                for (const SliceRange& vr : vh_ranges) {
                    qkv_ranges.push_back(
                        SliceRange{2 * gdn_key_dim + vr.begin * gdn_hd, vr.count * gdn_hd});
                }
                const std::vector<SliceRange> z_ranges = scale_ranges(vh_ranges, gdn_hd);
                std::vector<SliceRange> qkv_z_ranges = qkv_ranges;
                for (const SliceRange& zr : z_ranges) {
                    qkv_z_ranges.push_back(SliceRange{gdn_qkv_dim + zr.begin, zr.count});
                }
                std::vector<SliceRange> ba_ranges = vh_ranges;
                for (const SliceRange& vr : vh_ranges) {
                    ba_ranges.push_back(SliceRange{gdn_v_heads + vr.begin, vr.count});
                }

                if (ld.is_gguf()) {
                    if (bundle.contains(gp + "attn_qkv_gate.weight")) {
                        lw.gdn.qkv_z = ld.dense_rows(gp + "attn_qkv_gate.weight",
                                                     gdn_qkv_dim + gdn_val_dim, hidden,
                                                     qkv_z_ranges);
                    } else {
                        lw.gdn.qkv =
                            ld.dense_rows(gp + "attn_qkv.weight", gdn_qkv_dim, hidden, qkv_ranges);
                        lw.gdn.z =
                            ld.dense_rows(gp + "attn_gate.weight", gdn_val_dim, hidden, z_ranges);
                    }
                    if (bundle.contains(gp + "ssm_beta_alpha.weight")) {
                        lw.gdn.ba = ld.dense_rows(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads,
                                                  hidden, ba_ranges, weights::DenseFormat::bf16);
                    } else {
                        lw.gdn.b = ld.dense_rows(gp + "ssm_beta.weight", gdn_v_heads, hidden,
                                                 vh_ranges, weights::DenseFormat::bf16);
                        lw.gdn.a = ld.dense_rows(gp + "ssm_alpha.weight", gdn_v_heads, hidden,
                                                 vh_ranges, weights::DenseFormat::bf16);
                    }
                    lw.gdn.conv_w = ld.norm_f32_rows(gp + "ssm_conv1d.weight", gdn_qkv_dim,
                                                     gdn_conv_k, qkv_ranges, false);
                    lw.gdn.a_log =
                        ld.norm_f32_rows(gp + "ssm_a", gdn_v_heads, 1, vh_ranges, false);
                    lw.gdn.dt_bias =
                        ld.norm_f32_rows(gp + "ssm_dt.bias", gdn_v_heads, 1, vh_ranges, false);
                    lw.gdn.norm_w = ld.norm_f32(gp + "ssm_norm.weight", gdn_hd, false);
                    lw.gdn.out = ld.dense_cols(gp + "ssm_out.weight", hidden, gdn_val_dim, z_ranges);
                    lw.gdn.a_is_neg_exp = true;
                    lw.gdn.head_map = hm;
                } else {
                    const std::string lp = hp + "linear_attn.";
                    lw.gdn.qkv =
                        ld.dense_rows(lp + "in_proj_qkv.weight", gdn_qkv_dim, hidden, qkv_ranges);
                    lw.gdn.z =
                        ld.dense_rows(lp + "in_proj_z.weight", gdn_val_dim, hidden, z_ranges);
                    lw.gdn.b = ld.dense_rows(lp + "in_proj_b.weight", gdn_v_heads, hidden,
                                             vh_ranges, weights::DenseFormat::bf16);
                    lw.gdn.a = ld.dense_rows(lp + "in_proj_a.weight", gdn_v_heads, hidden,
                                             vh_ranges, weights::DenseFormat::bf16);
                    lw.gdn.conv_w = ld.norm_f32_rows(lp + "conv1d.weight", gdn_qkv_dim, gdn_conv_k,
                                                     qkv_ranges, false);
                    lw.gdn.a_log = ld.norm_f32_rows(lp + "A_log", gdn_v_heads, 1, vh_ranges, false);
                    lw.gdn.dt_bias =
                        ld.norm_f32_rows(lp + "dt_bias", gdn_v_heads, 1, vh_ranges, false);
                    lw.gdn.norm_w = ld.norm_f32(lp + "norm.weight", gdn_hd, false);
                    lw.gdn.out =
                        ld.dense_cols(lp + "out_proj.weight", hidden, gdn_val_dim, z_ranges);
                    lw.gdn.a_is_neg_exp = false;
                    lw.gdn.head_map = hm;
                }
                if (r == 0) {
                    w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                        lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
                    w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
                }
            }

            if (lw.has_ple) {
                if (ld.is_gguf()) {
                    if (bundle.contains(gp + "ple_key.weight")) {
                        lw.ple.key = ld.dense(gp + "ple_key.weight", hc_dim, ple_embed_dim);
                        lw.ple.value = ld.dense(gp + "ple_value.weight", hidden, ple_embed_dim);
                        lw.ple.norm_key = ld.norm_f32(gp + "ple_norm_key.weight", hc_dim, false);
                        lw.ple.norm_query =
                            ld.norm_f32(gp + "ple_norm_query.weight", hc_dim, false);
                        lw.ple.norm_conv = ld.norm_f32(gp + "ple_norm_conv.weight", hc_dim, false);
                        lw.ple.conv_w = ld.norm_f32(
                            gp + "ple_conv1d.weight",
                            static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                    }
                } else {
                    const std::string pp = hp + "ple.";
                    if (bundle.contains(pp + "key_proj.weight")) {
                        lw.ple.key = ld.dense(pp + "key_proj.weight", hc_dim, ple_embed_dim);
                        lw.ple.value = ld.dense(pp + "value_proj.weight", hidden, ple_embed_dim);
                        lw.ple.norm_key = ld.norm_f32(pp + "norm_key.weight", hc_dim, true);
                        lw.ple.norm_query = ld.norm_f32(pp + "norm_query.weight", hc_dim, true);
                        lw.ple.norm_conv = ld.norm_f32(pp + "norm_conv.weight", hc_dim, true);
                        lw.ple.conv_w = ld.norm_f32(
                            pp + "conv1d.weight", static_cast<std::size_t>(hc_dim) * ple_conv_k,
                            false);
                    }
                }
            }

            const int sh_loc = sh_inter / tp;
            const std::array<SliceRange, 1> sh_arr{SliceRange{r * sh_loc, sh_loc}};
            if (ld.is_gguf()) {
                lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
                lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, r, tp);
                lw.moe.shared_gate =
                    ld.dense_rows(gp + "ffn_gate_shexp.weight", sh_inter, hidden, sh_arr);
                lw.moe.shared_up =
                    ld.dense_rows(gp + "ffn_up_shexp.weight", sh_inter, hidden, sh_arr);
                lw.moe.shared_down =
                    ld.dense_cols(gp + "ffn_down_shexp.weight", hidden, sh_inter, sh_arr);
                lw.moe.shared_gate_inp = ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden,
                                                  weights::DenseFormat::bf16);
            } else {
                const std::string mp = hp + "mlp.";
                lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
                lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, r, tp);
                lw.moe.shared_gate =
                    ld.dense_rows(mp + "shared_expert.gate_proj.weight", sh_inter, hidden, sh_arr);
                lw.moe.shared_up =
                    ld.dense_rows(mp + "shared_expert.up_proj.weight", sh_inter, hidden, sh_arr);
                lw.moe.shared_down =
                    ld.dense_cols(mp + "shared_expert.down_proj.weight", hidden, sh_inter, sh_arr);
                lw.moe.shared_gate_inp = ld.dense(mp + "shared_expert_gate.weight", 1, hidden,
                                                  weights::DenseFormat::bf16);
            }
            if (r == 0) {
                w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] =
                    lw.moe.experts.w13_format;
                w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] =
                    lw.moe.experts.w2_format;
            }
        }
        SEPPIA_CHECK(owned_any, "qwen4 load: layer outside every stage");
    }

    for (std::size_t s = 0; s < n_stages; ++s) {
        const cuda::ScopedDevice guard(stages[s].device);
        loaders[s]->flush();
        uploaders[s]->drain();
        w->stages[s].heap.trim();
        cuda::sync_setup(streams[s]);
        loaders[s]->release_scratch();
    }

    if (model.ple_layer_idx >= 0) {
        const PleParams ple_params = PleParams::from_bundle(model, bundle);
        w->has_ple_table = w->ple_table.load_from_bundle(ple_params, bundle);
        if (w->has_ple_table) {
            if (cfg.parallel != ParallelMode::tp) {
                const cuda::ScopedDevice guard(stages[0].device);
                (void)kernels_q4::enable_ple_uva(w->ple_table, true);
            }
            w->ple_dev_params = kernels_q4::make_ple_device_params(w->ple_table);
            w->ple_uva_dev_ptr = w->ple_table.uva_device_ptr();
        } else {
            std::fprintf(stderr,
                         "seppia[qwen4]: warning: PLE n-gram table not found in checkpoint; "
                         "running with PLE disabled (pass --ple-path to load external table)\n");
        }
    }

    if (front_ld.is_gguf()) {
        const std::string mtp_pfx = "blk." + std::to_string(model.num_layers) + ".";
        w->has_mtp_tensors = bundle.contains(mtp_pfx + "nextn.eh_proj.weight") &&
                             bundle.contains(mtp_pfx + "nextn.enorm.weight") &&
                             bundle.contains(mtp_pfx + "nextn.hnorm.weight");
    } else {
        w->has_mtp_tensors = bundle.contains("mtp.fc_embedding.weight") &&
                             bundle.contains("mtp.fc_hidden.weight") &&
                             bundle.contains("mtp.layers.0.self_attn.q_proj.weight");
    }

    evict_uploaded_bundle_cache(bundle, model, w->has_ple_table);

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &model, sizeof(model));
    const std::string path_s = cfg.model_path.string();
    h = fnv1a_bytes(h, path_s.data(), path_s.size());
    w->hash = h;

    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    checkpoint::Bundle bundle(cfg.model_path);
    cuda::Uploader uploader;

    auto w = std::make_unique<MtpWeights>();
    w->heap.reserve(std::size_t{8} << 30);

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    Loader ld(bundle, uploader, w->heap, stream, dense_fmt);

    const int hidden = model.hidden;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;
    lw.has_ple = false;

    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm = ld.norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden), false);
        w->hnorm = ld.norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hc_dim), false);
        w->eh_proj = ld.dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden);
        w->hc_head = load_hc(ld, gp + "nextn.hc_head", "", hc_count, hidden, hc_lowrank, false);

        lw.hc_attn = load_hc(ld, gp + "hc_attn", "", hc_count, hidden, hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, gp + "hc_ffn", "", hc_count, hidden, hc_lowrank, true);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            lw.qsa.qkv = ld.dense(gp + "attn_qkv.weight", total_qkv, hidden);
        } else {
            lw.qsa.q = ld.dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
            lw.qsa.k = ld.dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
            lw.qsa.v = ld.dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
        }
        lw.qsa.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.qsa.k_norm =
            ld.norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(mtp_idx, experts, moe_inter, hidden);
        lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.norm_f32("mtp.pre_fc_norm_embedding.weight",
                               static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.norm_f32("mtp.pre_fc_norm_hidden.weight",
                               static_cast<std::size_t>(hc_dim), true);
        w->fc_embedding = ld.dense("mtp.fc_embedding.weight", hidden, hidden);
        w->fc_hidden = ld.dense("mtp.fc_hidden.weight", hidden, hidden);
        w->hc_head =
            load_hc(ld, "", "mtp.hyper_connection_mixer.", hc_count, hidden, hc_lowrank, false);

        lw.hc_attn = load_hc(ld, "", lp + "attn_hyper_connection.", hc_count, hidden, hc_lowrank,
                             true);
        lw.hc_mlp =
            load_hc(ld, "", lp + "mlp_hyper_connection.", hc_count, hidden, hc_lowrank, true);

        const std::string ap = lp + "self_attn.";
        lw.qsa.q = ld.dense(ap + "q_proj.weight", q_heads * head_dim * 2, hidden);
        lw.qsa.k = ld.dense(ap + "k_proj.weight", kv_heads * head_dim, hidden);
        lw.qsa.v = ld.dense(ap + "v_proj.weight", kv_heads * head_dim, hidden);
        lw.qsa.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.qsa.k_norm =
            ld.norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(0, experts, moe_inter, hidden, 0, 1, lp);
        lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(mp + "shared_expert_gate.weight", 1, hidden, weights::DenseFormat::bf16);
    }

    ld.flush();
    uploader.drain();
    w->heap.trim();
    cuda::sync_setup(stream);
    ld.release_scratch();
    evict_uploaded_bundle_cache(bundle, model, model.ple_layer_idx >= 0);

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &model, sizeof(model));
    const std::string path_s = cfg.model_path.string();
    h = fnv1a_bytes(h, path_s.data(), path_s.size());
    h = fnv1a_bytes(h, &mtp_idx, sizeof(mtp_idx));
    w->hash = h;

    return w;
}

}  // namespace seppia::models::qwen4
