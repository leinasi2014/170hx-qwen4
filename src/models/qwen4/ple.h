#pragma once

#include "core/host/checkpoint.h"
#include "core/host/os.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace seppia::models::qwen4 {

struct PleParams {
    int layer_idx = k_ple_layer;
    int ngram_size = k_ple_ngram_size;
    int heads_per_ngram = k_ple_heads_per_ngram;
    int n_heads = k_ple_n_heads;
    int head_dim = k_ple_head_dim;
    int embed_dim = k_ple_embed_dim;
    int conv_k = k_ple_conv_k;
    int eos_token_id = 248044;
    int image_token_id = 248056;
    std::array<uint64_t, k_max_ple_ngram> multipliers{};
    std::array<uint32_t, k_max_ple_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_ple_heads> head_offsets{};
    uint64_t total_rows = 0;

    static PleParams from_config(const ModelConfig& cfg, uint64_t seed = 42, int ple_index = 0);
    static PleParams from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle);
};

uint64_t splitmix64(uint64_t value) noexcept;

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows,
                 std::span<const int8_t> tree_parents = {});

std::size_t storage_row_bytes(weights::Storage storage, int cols);

constexpr bool supports_ple_uva_storage(weights::Storage storage) noexcept {
    return storage == weights::Storage::f32 || storage == weights::Storage::f16 ||
           storage == weights::Storage::bf16 || storage == weights::Storage::fp8_e4m3 ||
           storage == weights::Storage::q4_0 || storage == weights::Storage::q5_0 ||
           storage == weights::Storage::q8_0 || storage == weights::Storage::iq4_nl ||
           storage == weights::Storage::mxfp4;
}

struct PleUvaRegion {
    const std::byte* data = nullptr;
    std::size_t bytes = 0;
    void* aligned_base = nullptr;
    std::size_t aligned_bytes = 0;
    std::size_t page_offset = 0;
};

struct PleUvaBackend {
    bool (*register_readonly)(void* aligned_base, std::size_t aligned_bytes,
                              std::size_t headroom_bytes, void** out_dev_base,
                              std::string* out_reason) noexcept = nullptr;
    bool (*register_shared_rw)(void* aligned_base, std::size_t aligned_bytes,
                               std::size_t headroom_bytes, bool already_resident,
                               void** out_dev_base, std::string* out_reason) noexcept = nullptr;
    void (*unregister)(void* aligned_base) noexcept = nullptr;
};

bool register_default_ple_uva_backend(const PleUvaBackend& backend) noexcept;

class ReadOnlyFileMap {
  public:
    ReadOnlyFileMap() noexcept = default;
    explicit ReadOnlyFileMap(const std::filesystem::path& path);
    ~ReadOnlyFileMap() noexcept;

    ReadOnlyFileMap(const ReadOnlyFileMap&) = delete;
    ReadOnlyFileMap& operator=(const ReadOnlyFileMap&) = delete;
    ReadOnlyFileMap(ReadOnlyFileMap&& other) noexcept;
    ReadOnlyFileMap& operator=(ReadOnlyFileMap&& other) noexcept;

    const std::byte* data() const noexcept;
    std::size_t size() const noexcept;
    std::size_t mapped_bytes() const noexcept;
    uint64_t identity_hash() const noexcept;

  private:
    void close() noexcept;

#ifdef _WIN32
    os::MappedFile file_;
    uint64_t identity_hash_ = 0;
#else
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t mapped_bytes_ = 0;
    uint64_t identity_hash_ = 0;
#endif
};

class SharedPleShm {
  public:
    SharedPleShm() noexcept = default;
    ~SharedPleShm() noexcept;
    SharedPleShm(const SharedPleShm&) = delete;
    SharedPleShm& operator=(const SharedPleShm&) = delete;
    SharedPleShm(SharedPleShm&& other) noexcept;
    SharedPleShm& operator=(SharedPleShm&& other) noexcept;

    bool open_or_create(uint64_t content_key, const std::byte* src_data, std::size_t payload_bytes,
                        std::size_t headroom_bytes, bool& out_already_resident,
                        std::string* out_reason) noexcept;
    void acquire_registration_lock() noexcept;
    void release_registration_lock() noexcept;
    void reset() noexcept;

    void* payload_base() const noexcept { return payload_base_; }
    std::size_t payload_aligned_bytes() const noexcept { return payload_aligned_bytes_; }
    const std::string& path() const noexcept { return path_; }
    explicit operator bool() const noexcept { return payload_base_ != nullptr; }

  private:
    int fd_ = -1;
    int reg_lock_fd_ = -1;
    void* map_base_ = nullptr;
    std::size_t map_bytes_ = 0;
    void* payload_base_ = nullptr;
    std::size_t payload_aligned_bytes_ = 0;
    std::string path_;
    std::string lock_path_;
};

class PleHostTable {
  public:
    PleHostTable() noexcept = default;
    ~PleHostTable() noexcept;
    PleHostTable(const PleHostTable&) = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;
    PleHostTable(PleHostTable&& other) noexcept;
    PleHostTable& operator=(PleHostTable&& other) noexcept;

    bool load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle);

    bool loaded() const noexcept { return !shards_.empty(); }
    bool is_single_shard() const noexcept { return shards_.size() == 1; }
    const PleParams& params() const noexcept { return params_; }
    weights::Storage storage() const noexcept { return storage_; }
    float fp8_scale() const noexcept { return fp8_scale_; }
    std::size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_rows() const noexcept { return total_rows_; }
    std::size_t total_bytes() const noexcept;

    std::optional<PleUvaRegion> uva_region() const noexcept;
    bool enable_uva(bool allow = true, std::size_t headroom_bytes = 0,
                    const PleUvaBackend* backend = nullptr) noexcept;
    void disable_uva() noexcept;

    bool uva_enabled() const noexcept { return uva_dev_ptr_ != nullptr; }
    bool uva_uses_shared_shm() const noexcept { return static_cast<bool>(uva_shm_); }
    const std::string& uva_shm_path() const noexcept { return uva_shm_.path(); }
    const void* uva_device_ptr() const noexcept { return uva_dev_ptr_; }
    std::size_t uva_registered_bytes() const noexcept { return uva_reg_bytes_; }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const;

  private:
    struct Shard {
        const std::byte* data = nullptr;
        std::size_t file_index = 0;
        std::size_t file_offset = 0;
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
    };

    PleParams params_{};
    weights::Storage storage_ = weights::Storage::bf16;
    float fp8_scale_ = 1.0f;
    std::size_t row_bytes_ = 0;
    uint64_t total_rows_ = 0;
    std::vector<ReadOnlyFileMap> owned_files_;
    std::vector<Shard> shards_;
    SharedPleShm uva_shm_;
    void* uva_reg_base_ = nullptr;
    std::size_t uva_reg_bytes_ = 0;
    const void* uva_dev_ptr_ = nullptr;
    void (*uva_unregister_)(void*) noexcept = nullptr;
};

struct PlePrefetchJob {
    int slot = 0;
    const PleHostTable* table = nullptr;
    std::vector<int32_t> row_ids;
    std::byte* host_dst = nullptr;
    std::function<void()> before_gather;
    std::function<void()> after_gather;
};

class PlePrefetchWorker {
  public:
    PlePrefetchWorker() = default;
    ~PlePrefetchWorker() noexcept { shutdown(); }
    PlePrefetchWorker(const PlePrefetchWorker&) = delete;
    PlePrefetchWorker& operator=(const PlePrefetchWorker&) = delete;

    void submit(PlePrefetchJob job);
    void wait_slot(int slot);
    void cancel_pending();
    void drain();
    void cancel_noexcept() noexcept;
    void shutdown() noexcept;

  private:
    struct QueueItem {
        uint64_t seq = 0;
        PlePrefetchJob job{};
    };

    void run_loop() noexcept;
    void drop_pending_unlocked() noexcept;

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::deque<QueueItem> queue_;
    std::array<uint64_t, 2> submitted_seq_{0, 0};
    std::array<uint64_t, 2> completed_seq_{0, 0};
    uint64_t next_seq_ = 0;
    bool stop_ = false;
    std::exception_ptr err_;
};

}  // namespace seppia::models::qwen4
