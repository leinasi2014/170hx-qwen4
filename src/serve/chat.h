#pragma once

#include "engine/host/scheduler.h"
#include "seppia/engine.h"
#include "serve/openai.h"
#include "serve/responses.h"
#include "text/chat.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

namespace seppia::serve {

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    double request_timeout_s = 0.0;
    std::string model_id;
    std::string append_system_prompt;
    Sampling sampling{};
    std::optional<Sampling> non_thinking_sampling;
    ImageOptions images{};
    double decode_idle_timeout_s = 0.0;
};

bool should_skip_system_patch(const httplib::Request& req);

class ChatService {
  public:
    ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return model_id_; }
    int max_model_len() const noexcept { return max_model_len_; }
    Scheduler& scheduler() noexcept { return scheduler_; }

    Json model_card() const;
    Json health_json() const;
    Json live_stats_json() const;

    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_messages(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses_create(const httplib::Request& req, httplib::Response& res);
    void handle_responses_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses_get(const httplib::Request& req, httplib::Response& res,
                              std::string_view id);
    void handle_responses_delete(const httplib::Request& req, httplib::Response& res,
                                 std::string_view id);
    void close();

  private:
    std::string_view effective_system_patch(const httplib::Request& req) const;
    void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request);
    void complete_anthropic(const httplib::Request& req, httplib::Response& res,
                            ChatRequest request);
    void complete_responses(const httplib::Request& req, httplib::Response& res,
                            ChatRequest request, TranslatedResponses translated);

    Engine& engine_;
    const text::ChatFormat& fmt_;
    const std::string model_id_;
    const std::string append_system_prompt_;
    const int max_model_len_;
    const double request_timeout_s_;
    const double decode_idle_timeout_s_;
    const SamplingDefaults sampling_defaults_;
    const ImageOptions image_options_;
    const int64_t created_;
    ResponsesStore responses_store_;
    Scheduler scheduler_;
};

}  // namespace seppia::serve
