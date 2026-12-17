#include "engine/cuda/validate.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "engine/cuda/slot_pool.h"
#include "engine/host/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::validate {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{512} << 20;

}

LogitsSession::LogitsSession(const Options& options) {
    const std::vector<int> devices = resolved_devices(options);
    const int front_device = devices.front();
    CUDA_CHECK(cudaSetDevice(front_device));

    const gpu::Facts facts = gpu::read(front_device);
    for (std::size_t i = 1; i < devices.size(); ++i) {
        const gpu::Facts other = gpu::read(devices[i]);
        if (other.cc() != facts.cc() || other.sms != facts.sms) {
            throw std::invalid_argument(
                "validate::LogitsSession: multi-GPU devices must be identical GPU models (device " +
                std::to_string(devices[i]) + " differs from device " +
                std::to_string(front_device) + ")");
        }
    }
    CUDA_CHECK(cudaSetDevice(front_device));
    const ResolvedOptions resolved = resolve_options(options, facts);

#ifdef NDEBUG
    for (const int dev : devices) {
        const cuda::ScopedDevice guard(dev);
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
    }
#endif

    edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr);
    register_builtin_models();
    const models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, false);
    runtime_ = models::open_model(cfg, std::move(edit_plan));
    if (const int hd = runtime_->head_device(); hd >= 0) CUDA_CHECK(cudaSetDevice(hd));
    gpu::Profile fit_profile = resolved.profile;
    fit_profile.precision.kv = runtime_->kv_format();
    ModelConfig fit_model = runtime_->config();
    const std::vector<models::DeviceShare> shares = runtime_->device_shares();
    if (options.parallel == ParallelMode::tp && shares.size() > 1 &&
        fit_model.indexer_head_dim > 0) {
        const double share = std::max(shares.front().fraction, 1e-6);
        fit_model.indexer_head_dim *=
            std::max(1, static_cast<int>(std::lround(1.0 / share)));
    }
    runtime_->finalize_ctx_and_graphs(fit_ctx_or_throw(
        fit_profile, k_auto_fit_margin_bytes, "validate::LogitsSession", fit_model, shares));
}

LogitsSession::~LogitsSession() noexcept {
    if (runtime_) {
        if (const int hd = runtime_->head_device(); hd >= 0) (void)cudaSetDevice(hd);
        cuda::drain_teardown(runtime_->stream());
    }
}

std::vector<float> LogitsSession::prefill_logits(std::span<const int32_t> ids) {
    if (ids.empty()) {
        throw std::invalid_argument("validate::LogitsSession::prefill_logits: empty prompt");
    }
    if (static_cast<int>(ids.size()) > runtime_->max_ctx_tokens()) {
        throw std::invalid_argument(
            "validate::LogitsSession::prefill_logits: prompt exceeds max_ctx_tokens");
    }
    runtime_->reset_state();
    const models::PrefillRequest req{
        .tokens = ids,
        .images = {},
        .start_pos = 0,
        .record_taps = false,
        .cancel = {},
    };
    const models::PrefillResult res = runtime_->prefill(req, nullptr);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(res.last_logits_dev, out);
    return out;
}

std::vector<float> LogitsSession::decode_logits(int32_t token, int pos) {
    if (pos < 0 || pos >= runtime_->max_ctx_tokens()) {
        throw std::invalid_argument("validate::LogitsSession::decode_logits: pos out of range");
    }
    const float* logits_dev = runtime_->decode_logits(token, pos);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(logits_dev, out);
    return out;
}

}
