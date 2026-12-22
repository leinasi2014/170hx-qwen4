#pragma once

#include "engine/host/scheduler.h"
#include "image/image.h"
#include "seppia/engine.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve {

using Json = nlohmann::ordered_json;

struct BadRequest : std::runtime_error {
    BadRequest(const std::string& message, std::optional<std::string> param_in = std::nullopt,
               int status_in = 400)
        : std::runtime_error(message), param(std::move(param_in)), status(status_in) {}

    std::optional<std::string> param;
    int status;
};

struct ImageOptions {
    bool enabled = true;
    image::Limits limits{};
    int max_images = 16;
    int max_total_tokens = 32768;
};

struct ChatRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prefill_ids;
    std::vector<PromptImage> images;
    std::string prompt_text;
    int max_new_tokens = 0;
    Sampling sampling{};
    std::vector<std::string> stop;
    text::ToolParamTypes tool_param_types;
    bool has_tools = false;
    bool stream = false;
    bool include_usage = false;
};

struct SamplingDefaults {
    Sampling thinking{};
    std::optional<Sampling> non_thinking;
};

struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<float> top_p;
    bool has_top_k = false;
    std::optional<int> top_k;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
};

Sampling sampling_defaults_from_model(const std::filesystem::path& model_path);
SamplingDefaults sampling_defaults_for_model(const std::filesystem::path& model_path);
void apply_sampling_overrides(SamplingDefaults& defaults, const SamplingOverrides& overrides) noexcept;

std::string load_append_system_file(const std::filesystem::path& path);

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const SamplingDefaults& defaults, const ImageOptions& image_options = {},
                          std::string_view append_system = {});
ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const Sampling& defaults = {}, const ImageOptions& image_options = {},
                          std::string_view append_system = {});
int64_t count_prompt_tokens(const Json& body, const text::ChatFormat& fmt,
                            const ImageOptions& image_options = {},
                            std::string_view append_system = {});

Json error_body(int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt);
Json delta_json(const text::Delta& delta);
Json chunk_json(std::string_view id, int64_t created, std::string_view model_id, Json delta,
                const std::optional<std::string>& finish_reason, bool include_usage,
                std::optional<int> completion_tokens = std::nullopt);
Json usage_json(int prompt_tokens, int completion_tokens, int cached_tokens = 0,
                int reasoning_tokens = 0);
Json usage_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                      int prompt_tokens, int completion_tokens, int cached_tokens = 0,
                      int reasoning_tokens = 0);
Json completion_json(std::string_view id, int64_t created, std::string_view model_id,
                     const text::Completion& result, int prompt_tokens, int completion_tokens,
                     int cached_tokens = 0, int reasoning_tokens = 0);
Json stats_json(const LiveStats& stats, const SchedulerStats& queue);

std::string dump(const Json& value);
bool truthy(const Json& value);

}  // namespace seppia::serve
