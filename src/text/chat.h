#pragma once

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::gguf {
class File;
}

namespace seppia::text {

inline constexpr std::string_view k_message_model = "<|message_model|>";
inline constexpr std::string_view k_message_user = "<|message_user|>";
inline constexpr std::string_view k_message_system = "<|message_system|>";
inline constexpr std::string_view k_message_tool = "<|message_tool|>";
inline constexpr std::string_view k_content_text = "<|content_text|>";
inline constexpr std::string_view k_content_thinking = "<|content_thinking|>";
inline constexpr std::string_view k_content_image = "<|content_image|>";
inline constexpr std::string_view k_image_placeholder = "<|unused_200054|>";
inline constexpr std::string_view k_content_invoke_tool_json = "<|content_invoke_tool_json|>";
inline constexpr std::string_view k_content_invoke_tool_text = "<|content_invoke_tool_text|>";
inline constexpr std::string_view k_content_tool_error = "<|content_tool_error|>";
inline constexpr std::string_view k_end_message = "<|end_message|>";
inline constexpr std::string_view k_end_sampling = "<|content_model_end_sampling|>";
inline constexpr std::string_view k_endoftext = "<|endoftext|>";
inline constexpr std::string_view k_effort_levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};

struct ChatError : std::runtime_error {
  std::string param;
  explicit ChatError(const std::string& message, std::string param_name = "messages")
      : std::runtime_error(message), param(std::move(param_name)) {}
};

using ToolParamTypes = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ChatOptions {
  nlohmann::ordered_json reasoning_effort;
  nlohmann::ordered_json enable_thinking = true;
  bool enable_thinking_explicit = false;
  nlohmann::ordered_json tool_choice;
  nlohmann::ordered_json template_kwargs = nlohmann::ordered_json::object();
};

struct StreamOptions {
  std::vector<std::string> stop;
  std::function<std::string()> id_factory;
  bool accumulate = true;
  bool parse_think_tags = false;
  ToolParamTypes tool_param_types;
};

struct RenderedPrompt {
  std::vector<int32_t> ids;
  std::string text;
  std::vector<int32_t> prefill_ids;
  bool thinking_enabled = true;
};

struct ToolCallDelta {
  int index = 0;
  std::optional<std::string> id;
  std::optional<std::string> name;
  std::string arguments;
  bool operator==(const ToolCallDelta&) const = default;
};

struct Delta {
  std::string reasoning_content;
  std::string content;
  std::optional<ToolCallDelta> tool_call;
  bool operator==(const Delta&) const = default;
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;
  bool operator==(const ToolCall&) const = default;
};

struct Completion {
  std::string reasoning_content;
  std::string content;
  std::vector<ToolCall> tool_calls;
  std::optional<std::string> finish_reason;
  std::optional<std::string> stop_sequence;
};

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas);
nlohmann::ordered_json normalize_effort(const nlohmann::ordered_json& effort);
ToolParamTypes extract_tool_param_types(const nlohmann::ordered_json& tools);

namespace detail {
struct FormatData;

struct XmlValueScanState {
  std::size_t scanned_bytes = 0;
  std::size_t depth_scanned_bytes = 0;
  int inner_tool_depth = 0;
  int inner_invoke_depth = 0;
  int inner_param_depth = 0;
  int same_line_param_depth = 0;

  void reset() noexcept { *this = XmlValueScanState{}; }
  bool is_nested() const noexcept { return inner_tool_depth > 0 || inner_invoke_depth > 0; }
};

struct XmlToolState {
  enum class Phase : std::uint8_t { open, invoke, value, raw };

  Phase phase = Phase::open;
  std::string buf;
  std::string raw_backup;
  std::string active_fn;
  std::string param_key;
  nlohmann::ordered_json active_args = nlohmann::ordered_json::object();
  std::vector<std::string> seen_params;
  XmlValueScanState scan{};
  bool raw_json = false;
  bool raw_in_string = false;
  bool raw_escaped = false;
  bool has_any_invoke = false;
  bool emitted_any_call = false;

  void reset() {
    phase = Phase::open;
    buf.clear();
    raw_backup.clear();
    active_fn.clear();
    param_key.clear();
    active_args = nlohmann::ordered_json::object();
    seen_params.clear();
    scan.reset();
    raw_json = false;
    raw_in_string = false;
    raw_escaped = false;
    has_any_invoke = false;
    emitted_any_call = false;
  }
};
}  // namespace detail

class StreamParser {
 public:
  void feed(int32_t token, std::vector<Delta>& out);
  std::vector<Delta> feed(int32_t token);
  void finish(std::vector<Delta>& out);
  std::vector<Delta> finish();

  bool finished() const noexcept { return saw_stop_token_ || stopped_by_string_ || finish_reason_.has_value(); }
  bool in_reasoning() const noexcept {
    return state_ == State::Body &&
           (kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_));
  }
  bool content_emitted() const noexcept { return content_emitted_; }
  int tool_call_count() const noexcept { return tool_call_count_; }
  Completion result() const;
  int num_tokens() const noexcept { return num_tokens_; }
  int reasoning_tokens() const noexcept { return reasoning_tokens_; }
  const std::optional<std::string>& finish_reason() const noexcept { return finish_reason_; }
  const std::optional<std::string>& stop_sequence() const noexcept { return matched_stop_sequence_; }
  std::size_t pending_utf8_bytes() const noexcept { return pending_utf8_.size(); }
  std::size_t held_stop_bytes() const noexcept { return hold_.size(); }
  std::size_t pending_tag_bytes() const noexcept { return tag_buf_.size() + tool_tag_buf_.size(); }

 private:
  friend class ChatFormat;
  enum class State { Outside, Header, Body };
  enum class Kind { None, Thinking, Text, ToolJson, ToolXml };

  struct ToolState {
    int index = 0;
    std::string id;
    std::string header;
    std::string prefix_buf;
    std::string pending_args;
    std::optional<std::string> name;
    bool prefix_matched = false;
  };

  StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options);

  std::string decode_ids(std::span<const int32_t> ids) const;
  std::string detok_push(int32_t token);
  std::string detok_flush();
  void begin_body(Kind kind);
  void end_body(std::vector<Delta>& out);
  void route(std::string_view text, std::vector<Delta>& out);
  void emit_reasoning(std::string_view text, std::vector<Delta>& out);
  void emit_content(std::string_view text, std::vector<Delta>& out);
  void push_text(std::string_view text, std::vector<Delta>& out);
  void push_body_text(std::string_view text, std::vector<Delta>& out);
  void push_chatml_text(std::string_view text, std::vector<Delta>& out);
  void push_chatml_plain(std::string_view text, std::vector<Delta>& out);
  void enter_xml_tool(std::vector<Delta>& out);
  void push_xml_tool_text(std::string_view text, std::vector<Delta>& out);
  void flush_xml_tool_block(std::vector<Delta>& out);
  void emit_parsed_tool_call(std::string_view name, std::string_view arguments, std::vector<Delta>& out);
  void drain_pending_route(std::vector<Delta>& out);
  void push_think_tagged(std::string_view text, std::vector<Delta>& out);
  void flush_think_tag_buf(std::vector<Delta>& out);
  void announce_tool(ToolState& t, std::vector<Delta>& out);
  void emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out);
  void flush_pending_args(ToolState& t, std::vector<Delta>& out);
  void push_tool_text(std::string_view text, std::vector<Delta>& out);
  void close_tool(std::vector<Delta>& out);

  std::shared_ptr<const detail::FormatData> fmt_;
  std::vector<std::string> stop_;
  std::size_t hold_len_ = 0;
  std::function<std::string()> new_id_;
  ToolParamTypes tool_param_types_;
  bool accumulate_ = true;
  bool parse_think_tags_ = false;
  bool in_think_tag_ = false;
  bool content_emitted_ = false;
  bool after_tool_call_ = false;
  State state_ = State::Outside;
  std::vector<int32_t> header_ids_;
  std::string header_;
  Kind kind_ = Kind::None;
  std::string pending_utf8_;
  std::string hold_;
  std::string tag_buf_;
  std::string tool_tag_buf_;
  std::string ws_buf_;
  detail::XmlToolState xml_tool_;
  std::vector<std::string> pending_route_;
  bool draining_route_ = false;
  std::optional<ToolState> tool_;
  std::string reasoning_;
  std::string content_;
  std::vector<ToolCall> tool_calls_;
  int tool_call_count_ = 0;
  int num_tokens_ = 0;
  int reasoning_tokens_ = 0;
  bool saw_stop_token_ = false;
  bool stopped_by_string_ = false;
  std::optional<std::string> finish_reason_;
  std::optional<std::string> matched_stop_sequence_;
};

class ChatFormat {
 public:
  static ChatFormat load(const std::filesystem::path& model_path);
  static ChatFormat from_gguf(const gguf::File& file);
  static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template);

  RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                        const ChatOptions& options) const;
  StreamParser parser(std::span<const int32_t> prefill_ids, StreamOptions options) const;
  StreamParser parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop = {},
                      std::function<std::string()> id_factory = {}) const;
  Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids = {},
                   std::vector<std::string> stop = {}, std::function<std::string()> id_factory = {}) const;
  Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                   StreamOptions options) const;
  std::vector<int32_t> stop_ids() const;
  std::vector<int32_t> no_thinking_prefill() const;
  std::vector<int32_t> close_thinking_ids() const;
  std::optional<int32_t> close_thinking_token() const noexcept;
  bool close_thinking_from_template() const noexcept;
  std::string decode(std::span<const int32_t> ids) const;
  const Tokenizer& tokenizer() const;
  void note_generation(std::string_view prompt_text, std::span<const int32_t> prompt_ids,
                       std::span<const int32_t> materialized_ids) const;

 private:
  explicit ChatFormat(std::shared_ptr<const detail::FormatData> data) : data_(std::move(data)) {}
  std::shared_ptr<const detail::FormatData> data_;
};

}  // namespace seppia::text
