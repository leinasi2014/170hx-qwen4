#pragma once

#include "serve/openai.h"
#include "text/chat.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::serve {

struct StoredResponse {
    std::string id;
    std::string model;
    Json instructions;
    Json tools;
    std::vector<Json> messages_history;
    Json response_json;
    int64_t created_at = 0;
    std::size_t approx_bytes = 0;
};

class ResponsesStore {
  public:
    explicit ResponsesStore(std::size_t max_entries = 256,
                            std::size_t max_bytes = std::size_t{128} << 20);

    void put(StoredResponse entry);
    std::optional<StoredResponse> get(std::string_view id);
    bool erase(std::string_view id);
    std::size_t size() const;

  private:
    std::size_t max_entries_;
    std::size_t max_bytes_;
    mutable std::mutex mu_;
    std::deque<StoredResponse> entries_;
    std::size_t total_bytes_ = 0;
};

struct TranslatedResponses {
    Json oai_body;
    Json echo;
    Json instructions;
    Json tools;
    std::vector<Json> history_before_output;
    bool store = true;
    bool stream = false;
    bool emit_reasoning_summary = false;
};

std::vector<Json> responses_items_to_messages(const Json& items);
TranslatedResponses convert_responses_to_oai(const Json& body, ResponsesStore& store,
                                             bool count_only = false);

std::string responses_sse_frame(std::string_view event_name, const Json& payload);
std::string derive_protocol_id(std::string_view prefix, std::string_view job_id);

class ResponsesReply {
  public:
    using EmitFn = std::function<void(std::string_view)>;

    ResponsesReply(std::string id, std::string model_id, int64_t created_at,
                   const TranslatedResponses& translated, bool streaming, EmitFn emit);

    void start();
    void on_delta(const text::Delta& delta);
    void replace_reasoning(std::string clean_reasoning);
    Json finish(const std::optional<std::string>& finish_reason, int prompt_tokens,
                int completion_tokens, int cached_tokens, int reasoning_tokens,
                ResponsesStore& store);
    Json fail(std::string_view code, std::string_view message);
    Json from_completion(const text::Completion& result, int prompt_tokens,
                         int completion_tokens, int cached_tokens, int reasoning_tokens,
                         ResponsesStore& store);

  private:
    enum class ItemKind { none, reasoning, message, function_call };

    struct OpenItem {
        ItemKind kind = ItemKind::none;
        int output_index = 0;
        std::string id;
        std::string call_id;
        std::string name;
        std::string buffer;
        Json json_item;
    };

    void send_event(std::string_view event_type, Json payload);
    OpenItem& open_item(ItemKind kind, std::string_view call_id, std::string_view name);
    void close_active(std::string_view status);
    Json build_output_array() const;
    void persist_if_stored(const Json& final_response, ResponsesStore& store) const;

    std::string id_;
    std::string model_id_;
    int64_t created_at_ = 0;
    Json base_;
    Json instructions_;
    Json tools_;
    std::vector<Json> history_before_output_;
    bool store_enabled_ = true;
    bool streaming_ = false;
    bool emit_summary_ = false;
    EmitFn emit_;
    uint64_t seq_ = 0;
    std::vector<OpenItem> items_;
    std::optional<std::size_t> active_item_;
    std::unordered_map<int, std::size_t> tool_items_;
    bool finished_ = false;
};

}  // namespace seppia::serve
