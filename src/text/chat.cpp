#include "text/chat.h"

#include "core/host/gguf.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "text/jinja.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace seppia::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace detail {

struct RenderCache {
  struct Entry {
    std::string text;
    std::vector<int32_t> ids;
    std::vector<TokenBoundary> boundaries;
    std::vector<std::pair<std::size_t, std::size_t>> drift_spans;
  };
  static constexpr std::size_t k_entries = 4;
  std::mutex mu;
  std::deque<std::shared_ptr<const Entry>> entries;
};

struct DriftMap {
  struct Entry {
    std::size_t prefix_byte_len = 0;
    uint64_t prefix_hash = 0;
    std::string gen_bytes;
    std::vector<int32_t> materialized_ids;
    std::size_t approx_bytes = 0;
  };
  static constexpr std::size_t k_max_entries = 512;
  static constexpr std::size_t k_max_bytes = std::size_t{20} << 20;
  std::mutex mu;
  std::deque<std::shared_ptr<const Entry>> entries;
  std::size_t total_bytes = 0;
};

struct FormatData {
  Tokenizer tokenizer;
  JinjaTemplate chat_template;
  int32_t message_model = -1;
  int32_t message_user = -1;
  int32_t message_system = -1;
  int32_t message_tool = -1;
  int32_t content_text = -1;
  int32_t end_message = -1;
  int32_t end_sampling = -1;
  int32_t endoftext = -1;
  bool is_chatml = false;
  bool has_template = false;
  bool is_qwen4_effort = false;
  int32_t im_start = -1;
  int32_t im_end = -1;
  int32_t think_start = -1;
  int32_t think_end = -1;
  int32_t tool_call_start = -1;
  int32_t tool_call_end = -1;
  std::unordered_set<int32_t> stop_ids;
  std::unordered_map<int32_t, int> content_kind;
  std::vector<int32_t> close_thinking_ids;
  int32_t close_thinking_token = -1;
  bool close_thinking_from_template = false;
  std::unique_ptr<RenderCache> cache = std::make_unique<RenderCache>();
  std::unique_ptr<DriftMap> drift = std::make_unique<DriftMap>();
  std::array<std::vector<std::size_t>, 256> added_candidates{};
};

}  // namespace detail

namespace {

constexpr std::string_view k_replacement = "\xEF\xBF\xBD";
constexpr std::string_view k_think_open = "<think>";
constexpr std::string_view k_think_close = "</think>";
constexpr std::string_view k_tool_call_open = "<tool_call>";
constexpr std::string_view k_tool_call_close = "</tool_call>";
constexpr std::string_view k_fn_open = "<function=";
constexpr std::string_view k_fn_close = "</function>";
constexpr std::string_view k_param_open = "<parameter=";
constexpr std::string_view k_param_close = "</parameter>";
constexpr std::size_t k_max_pending_utf8_bytes = 64;
constexpr std::size_t k_max_header_tokens = 1024;
constexpr std::size_t k_max_xml_tool_bytes = std::size_t{512} << 10;
constexpr std::size_t k_max_xml_value_bytes = std::size_t{4} << 20;
constexpr std::size_t k_max_value_probe_bytes = 192;
constexpr std::size_t k_max_xml_tag_bytes = k_tool_call_close.size();
constexpr std::size_t k_prefix_block_bytes = 4096;

static_assert(k_max_xml_tag_bytes >= k_tool_call_open.size());
static_assert(k_max_xml_tag_bytes >= k_tool_call_close.size());
static_assert(k_max_xml_tag_bytes >= k_fn_open.size());
static_assert(k_max_xml_tag_bytes >= k_fn_close.size());
static_assert(k_max_xml_tag_bytes >= k_param_open.size());
static_assert(k_max_xml_tag_bytes >= k_param_close.size());

int32_t require_id(const Tokenizer& tok, std::string_view name) {
  const auto id = tok.token_id(name);
  if (!id) throw std::invalid_argument("tokenizer lacks " + std::string(name));
  return *id;
}

const Json* get_field(const Json& object, const char* key) {
  if (!object.is_object()) return nullptr;
  const auto it = object.find(key);
  return it == object.end() ? nullptr : &*it;
}

bool is_none(const Json* v) noexcept { return v == nullptr || v->is_null(); }

Json normalize_tool_call(const Json& tc) {
  const Json* function = get_field(tc, "function");
  if (!tc.is_object() || function == nullptr || !function->is_object()) {
    throw ChatError("tool_calls entries must be objects with a 'function' object");
  }
  const Json* name = get_field(*function, "name");
  if (name == nullptr || !name->is_string()) throw ChatError("tool call function name must be a string");
  const std::string& fname = name->get_ref<const std::string&>();
  const Json* arguments = get_field(*function, "arguments");
  Json args;
  if (is_none(arguments) || (arguments->is_string() && arguments->get_ref<const std::string&>().empty())) {
    args = Json::object();
  } else if (arguments->is_string()) {
    try {
      args = py::json_loads(arguments->get_ref<const std::string&>());
    } catch (const py::JsonDecodeError& e) {
      throw ChatError("tool call arguments for " + py::str_repr(fname) + " are not valid JSON: " + e.what());
    }
  } else {
    args = *arguments;
  }
  if (!args.is_object()) throw ChatError("tool call arguments for " + py::str_repr(fname) + " must be a JSON object");

  Json fn = Json::object();
  bool wrote_args = false;
  for (const auto& [k, v] : function->items()) {
    if (k == "arguments") {
      fn[k] = std::move(args);
      wrote_args = true;
    } else {
      fn[k] = v;
    }
  }
  if (!wrote_args) fn["arguments"] = std::move(args);

  Json out = Json::object();
  for (const auto& [k, v] : tc.items()) {
    if (k == "function") {
      out[k] = std::move(fn);
    } else {
      out[k] = v;
    }
  }
  return out;
}

void validate_content(const Json* content) {
  if (is_none(content)) return;
  if (content->is_array()) {
    for (const Json& part : *content) {
      if (part.is_object()) {
        const Json* type = get_field(part, "type");
        if (!is_none(type) && !(*type == "text" || *type == "input_text" || *type == "image_url" ||
                                *type == "input_image" || *type == "image")) {
          throw ChatError("unsupported content part type " + py::repr(*type) + " (text and images only)");
        }
      } else if (!part.is_string()) {
        throw ChatError("content parts must be strings or objects");
      }
    }
  } else if (!content->is_string()) {
    throw ChatError("message content must be a string, a list of parts, or null");
  }
}

Json normalize_messages_impl(const Json& messages, bool for_template) {
  if (!messages.is_array() || messages.empty()) throw ChatError("'messages' must be a non-empty list");
  Json out = Json::array();
  for (const Json& message : messages) {
    const Json* role_field = get_field(message, "role");
    if (!message.is_object() || role_field == nullptr || !role_field->is_string()) {
      throw ChatError("each message must be an object with a string 'role'");
    }
    const std::string& raw_role = role_field->get_ref<const std::string&>();
    const std::string_view role = raw_role == "developer" ? std::string_view("system") : std::string_view(raw_role);
    if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
      throw ChatError("unsupported message role " + py::str_repr(role));
    }
    validate_content(get_field(message, "content"));

    const bool is_assistant = role == "assistant";
    const Json* rc = get_field(message, "reasoning_content");
    const Json* reasoning = get_field(message, "reasoning");
    const Json* thinking = get_field(message, "thinking");
    const bool promote_reasoning =
        is_assistant && !(rc != nullptr && py::truthy(*rc)) && reasoning != nullptr && reasoning->is_string();

    const Json* effective_rc = promote_reasoning ? reasoning : (rc != nullptr && !rc->is_null() ? rc : nullptr);
    const Json* alias_reasoning = nullptr;
    bool prepend_thinking = false;
    if (for_template) {
      if (effective_rc != nullptr) {
        alias_reasoning = effective_rc;
      } else if (thinking != nullptr && !thinking->is_null()) {
        alias_reasoning = thinking;
      } else if (!is_assistant && reasoning != nullptr && !reasoning->is_null()) {
        alias_reasoning = reasoning;
      }
      prepend_thinking = alias_reasoning != nullptr && (thinking == nullptr || thinking->is_null());
    }

    const Json* calls = is_assistant ? get_field(message, "tool_calls") : nullptr;
    Json normalized_calls;
    const bool keep_calls = calls != nullptr && py::truthy(*calls);
    if (keep_calls) {
      if (!calls->is_array()) throw ChatError("'tool_calls' must be a list");
      normalized_calls = Json::array();
      for (const Json& tc : *calls) normalized_calls.push_back(normalize_tool_call(tc));
    }

    Json m = Json::object();
    if (prepend_thinking) m["thinking"] = *alias_reasoning;
    bool wrote_rc = false;
    for (const auto& [k, v] : message.items()) {
      if (k == "role") {
        m[k] = std::string(role);
      } else if (k == "content") {
        if (!v.is_null()) m[k] = v;
      } else if (is_assistant && k == "reasoning") {
        continue;
      } else if (is_assistant && k == "tool_calls") {
        if (keep_calls) m[k] = std::move(normalized_calls);
      } else if (k == "reasoning_content") {
        if (for_template) {
          if (alias_reasoning != nullptr) {
            m[k] = *alias_reasoning;
            wrote_rc = true;
          }
        } else if (promote_reasoning) {
          m[k] = *reasoning;
          wrote_rc = true;
        } else {
          m[k] = v;
          wrote_rc = true;
        }
      } else {
        if (for_template && v.is_null()) continue;
        m[k] = v;
      }
    }
    if (!wrote_rc) {
      if (for_template && alias_reasoning != nullptr) {
        m["reasoning_content"] = *alias_reasoning;
      } else if (!for_template && promote_reasoning) {
        m["reasoning_content"] = *reasoning;
      }
    }
    out.push_back(std::move(m));
  }
  return out;
}

struct PrefixMatch {
  std::string name_literal;
  std::size_t end = 0;
};

std::optional<PrefixMatch> match_tool_prefix(std::string_view s) {
  std::size_t pos = 0;
  const auto skip_ws = [&] {
    while (pos < s.size()) {
      const auto cp = uni::utf8_codepoint_at(s, pos, "tool call");
      if (!uni::is_py_space(cp.value)) break;
      pos += cp.length;
    }
  };
  const auto literal = [&](std::string_view lit) {
    if (pos + lit.size() > s.size() || s.compare(pos, lit.size(), lit) != 0) return false;
    pos += lit.size();
    return true;
  };
  skip_ws();
  if (!literal("{")) return std::nullopt;
  skip_ws();
  if (!literal("\"name\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  const std::size_t start = pos;
  if (!literal("\"")) return std::nullopt;
  while (true) {
    if (pos >= s.size()) return std::nullopt;
    if (s[pos] == '"') break;
    if (s[pos] == '\\') {
      if (pos + 1 >= s.size()) return std::nullopt;
      pos += 1 + uni::utf8_codepoint_at(s, pos + 1, "tool call").length;
    } else {
      pos += uni::utf8_codepoint_at(s, pos, "tool call").length;
    }
  }
  ++pos;
  PrefixMatch m;
  m.name_literal = std::string(s.substr(start, pos - start));
  skip_ws();
  if (!literal(",")) return std::nullopt;
  skip_ws();
  if (!literal("\"args\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  m.end = pos;
  return m;
}

std::size_t args_emit_len(std::string_view tail) {
  tail = uni::py_rstrip(tail);
  if (!tail.empty() && tail.back() == '}') tail.remove_suffix(1);
  return tail.size();
}

std::string random_call_id() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^
                                   (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
  static constexpr char k_hex[] = "0123456789abcdef";
  std::string id = "call_";
  id.reserve(29);
  for (int i = 0; i < 24; ++i) id.push_back(k_hex[rng() & 15]);
  return id;
}

std::size_t common_prefix(std::string_view a, std::string_view b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  std::size_t i = 0;
  while (i + k_prefix_block_bytes <= n && std::memcmp(a.data() + i, b.data() + i, k_prefix_block_bytes) == 0) {
    i += k_prefix_block_bytes;
  }
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

std::size_t partial_tag_suffix(std::string_view text, std::string_view tag) noexcept {
  const std::size_t max_len = std::min(text.size(), tag.size() - 1);
  for (std::size_t len = max_len; len > 0; --len) {
    if (text.compare(text.size() - len, len, tag.data(), len) == 0) return len;
  }
  return 0;
}

bool is_ascii_ws(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view strip_tag_newlines(std::string_view s) noexcept {
  if (s.size() >= 2 && s[0] == '\r' && s[1] == '\n') {
    s.remove_prefix(2);
  } else if (!s.empty() && s[0] == '\n') {
    s.remove_prefix(1);
  }
  if (s.size() >= 2 && s[s.size() - 2] == '\r' && s[s.size() - 1] == '\n') {
    s.remove_suffix(2);
  } else if (!s.empty() && s.back() == '\n') {
    s.remove_suffix(1);
  }
  return s;
}

bool is_all_finite_json(const Json& v) noexcept {
  if (v.is_number_float()) return std::isfinite(v.get<double>());
  if (v.is_array()) {
    for (const Json& item : v) {
      if (!is_all_finite_json(item)) return false;
    }
  } else if (v.is_object()) {
    for (const auto& [k, item] : v.items()) {
      (void)k;
      if (!is_all_finite_json(item)) return false;
    }
  }
  return true;
}

std::optional<Json> try_parse_strict_json(std::string_view s) {
  if (s.empty()) return std::nullopt;
  try {
    Json v = py::json_loads(s);
    if (!is_all_finite_json(v)) return std::nullopt;
    return v;
  } catch (const py::JsonDecodeError&) {
    return std::nullopt;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

std::int32_t decode_utf8_noexcept(std::string_view text, std::size_t& out_len) noexcept {
  out_len = 0;
  if (text.empty()) return -1;
  const unsigned char b0 = static_cast<unsigned char>(text[0]);
  if (b0 < 0x80u) {
    out_len = 1u;
    return static_cast<std::int32_t>(b0);
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu && text.size() >= 2u) {
    const unsigned char b1 = static_cast<unsigned char>(text[1]);
    if ((b1 & 0xC0u) == 0x80u) {
      out_len = 2u;
      return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
    }
  } else if (b0 >= 0xE0u && b0 <= 0xEFu && text.size() >= 3u) {
    const unsigned char b1 = static_cast<unsigned char>(text[1]);
    const unsigned char b2 = static_cast<unsigned char>(text[2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      const std::int32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        out_len = 3u;
        return cp;
      }
    }
  } else if (b0 >= 0xF0u && b0 <= 0xF4u && text.size() >= 4u) {
    const unsigned char b1 = static_cast<unsigned char>(text[1]);
    const unsigned char b2 = static_cast<unsigned char>(text[2]);
    const unsigned char b3 = static_cast<unsigned char>(text[3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      const std::int32_t cp =
          ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      if (cp >= 0x10000 && cp <= 0x10FFFF) {
        out_len = 4u;
        return cp;
      }
    }
  }
  return -1;
}

std::string_view lstrip_unicode(std::string_view text) noexcept {
  std::size_t begin = 0;
  while (begin < text.size()) {
    std::size_t len = 0;
    const std::int32_t cp = decode_utf8_noexcept(text.substr(begin), len);
    if (len == 0 || !uni::is_py_space(cp)) break;
    begin += len;
  }
  return text.substr(begin);
}

std::string_view rstrip_unicode(std::string_view text) noexcept {
  std::size_t end = text.size();
  while (end > 0) {
    const unsigned char last = static_cast<unsigned char>(text[end - 1u]);
    if (last < 0x80u) {
      if (!uni::is_py_space(static_cast<std::int32_t>(last))) break;
      --end;
      continue;
    }
    std::size_t begin = end - 1u;
    std::size_t steps = 0;
    while (begin > 0 && steps < 3u && (static_cast<unsigned char>(text[begin]) & 0xC0u) == 0x80u) {
      --begin;
      ++steps;
    }
    std::size_t len = 0;
    const std::int32_t cp = decode_utf8_noexcept(text.substr(begin, end - begin), len);
    if (len != end - begin || !uni::is_py_space(cp)) break;
    end = begin;
  }
  return text.substr(0, end);
}

std::string_view strip_unicode(std::string_view text) noexcept {
  return lstrip_unicode(rstrip_unicode(text));
}

bool is_partial_prefix(std::string_view input, std::string_view tag) noexcept {
  return !tag.empty() && input.size() < tag.size() && tag.starts_with(input);
}

void erase_leading_ws(std::string& buf) {
  buf.erase(0, buf.size() - lstrip_unicode(buf).size());
}

void erase_to_next_tag(std::string& buf) {
  const std::size_t lt = buf.find('<', 1);
  buf.erase(0, lt == std::string::npos ? buf.size() : lt);
}

struct JsonStringTracker {
  bool is_in_string = false;
  bool is_escaped = false;

  void feed(char ch) noexcept {
    if (is_in_string) {
      if (is_escaped) {
        is_escaped = false;
      } else if (ch == '\\') {
        is_escaped = true;
      } else if (ch == '"') {
        is_in_string = false;
      }
    } else if (ch == '"') {
      is_in_string = true;
    }
  }
};

std::size_t find_tag_respecting_json_strings(std::string_view body, std::string_view tag) noexcept {
  if (tag.empty()) return std::string_view::npos;
  const std::string_view trimmed = lstrip_unicode(body);
  if (trimmed.empty() || (trimmed[0] != '{' && trimmed[0] != '[')) {
    return body.find(tag);
  }
  JsonStringTracker str;
  for (std::size_t i = 0; i + tag.size() <= body.size(); ++i) {
    if (!str.is_in_string && body.compare(i, tag.size(), tag) == 0) return i;
    str.feed(body[i]);
  }
  return std::string_view::npos;
}

enum class HeaderStatus : std::uint8_t { incomplete, matched, rejected };

struct ParsedHeader {
  HeaderStatus status = HeaderStatus::rejected;
  std::string_view inner;
  std::size_t end = 0;
};

ParsedHeader parse_tag_header(std::string_view input, std::string_view open,
                              std::string_view close) noexcept {
  if (open.empty() || close.empty()) return {};
  if (input.size() < open.size()) {
    return open.starts_with(input) ? ParsedHeader{HeaderStatus::incomplete, {}, 0} : ParsedHeader{};
  }
  if (!input.starts_with(open)) return {};
  const std::string_view tail = input.substr(open.size());
  const std::string_view bounded = tail.substr(0, std::min(tail.size(), k_max_value_probe_bytes));
  const std::size_t close_pos = bounded.find(close);
  const std::string_view scan =
      close_pos == std::string_view::npos ? bounded : bounded.substr(0, close_pos);
  for (const char ch : scan) {
    if (ch == '\r' || ch == '\n' || ch == '<') return {};
  }
  if (close_pos == std::string_view::npos) {
    return tail.size() >= k_max_value_probe_bytes ? ParsedHeader{}
                                                  : ParsedHeader{HeaderStatus::incomplete, {}, 0};
  }
  return ParsedHeader{HeaderStatus::matched, scan, open.size() + close_pos + close.size()};
}

const std::unordered_map<std::string, std::string>* lookup_fn_params(
    const ToolParamTypes& types, std::string_view fn_name) {
  const auto fn_it = types.find(std::string(fn_name));
  return (fn_it == types.end() || fn_it->second.empty()) ? nullptr : &fn_it->second;
}

std::string_view lookup_param_type(const ToolParamTypes& types, std::string_view fn_name,
                                   std::string_view param_name) {
  const auto* props = lookup_fn_params(types, fn_name);
  if (props == nullptr) return {};
  const auto p_it = props->find(std::string(param_name));
  if (p_it == props->end()) return {};
  return p_it->second;
}

bool is_string_like_param(const ToolParamTypes& types, std::string_view fn_name,
                          std::string_view param_name) {
  const std::string_view ty = lookup_param_type(types, fn_name, param_name);
  if (ty.empty()) return true;
  const std::size_t bar = ty.find('|');
  const std::string_view base = bar == std::string_view::npos ? ty : ty.substr(0, bar);
  return base == "string";
}

Json coerce_param_value(std::string_view raw, std::string_view schema_type) {
  const std::string_view trimmed = uni::py_strip(raw);
  if (!schema_type.empty()) {
    const std::size_t bar = schema_type.find('|');
    const std::string_view base = bar == std::string_view::npos ? schema_type : schema_type.substr(0, bar);
    const bool allow_null = bar != std::string_view::npos && schema_type.substr(bar + 1) == "null";
    if (allow_null && uni::py_lower(trimmed) == "null") return Json(nullptr);
    if (base == "string") return Json(std::string(raw));
    if (base == "boolean") {
      const std::string low = uni::py_lower(trimmed);
      if (low == "true") return Json(true);
      if (low == "false") return Json(false);
      return Json(std::string(raw));
    }
    if (base == "null") {
      const std::string low = uni::py_lower(trimmed);
      if (low == "null" || low == "none") return Json(nullptr);
      return Json(std::string(raw));
    }
    if (base == "integer") {
      if (const auto v = try_parse_strict_json(trimmed);
          v && (v->is_number_integer() || v->is_number_unsigned())) {
        return *v;
      }
      return Json(std::string(raw));
    }
    if (base == "number") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_number()) return *v;
      return Json(std::string(raw));
    }
    if (base == "object") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_object()) return *v;
      return Json(std::string(raw));
    }
    if (base == "array") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_array()) return *v;
      return Json(std::string(raw));
    }
  }

  if (trimmed == "true") return Json(true);
  if (trimmed == "false") return Json(false);
  if (trimmed == "null") return Json(nullptr);
  if (!trimmed.empty() &&
      (trimmed[0] == '{' || trimmed[0] == '[' || trimmed[0] == '-' ||
       (trimmed[0] >= '0' && trimmed[0] <= '9'))) {
    if (const auto v = try_parse_strict_json(trimmed);
        v && (v->is_object() || v->is_array() || v->is_number())) {
      return *v;
    }
  }
  return Json(std::string(raw));
}

struct ParsedToolCall {
  std::string name;
  std::string arguments;
};

void extract_json_tool_call(const Json& obj, std::vector<ParsedToolCall>& out) {
  if (!obj.is_object()) return;
  const Json* fn_obj = get_field(obj, "function");
  const Json& src = (fn_obj != nullptr && fn_obj->is_object()) ? *fn_obj : obj;
  const Json* n = get_field(src, "name");
  if (n == nullptr || !n->is_string() || n->get_ref<const std::string&>().empty()) return;
  const Json* args = get_field(src, "arguments");
  if (args == nullptr) args = get_field(src, "args");
  std::string args_str = "{}";
  if (args != nullptr && !args->is_null()) {
    if (args->is_string()) {
      const std::string_view s = uni::py_strip(args->get_ref<const std::string&>());
      if (!s.empty()) {
        if (const auto parsed = try_parse_strict_json(s)) {
          args_str = py::json_dumps(*parsed);
        } else {
          args_str = py::json_dumps(Json{{"raw", std::string(s)}});
        }
      }
    } else if (is_all_finite_json(*args)) {
      args_str = py::json_dumps(*args);
    }
  }
  out.push_back(ParsedToolCall{n->get<std::string>(), std::move(args_str)});
}

enum class XmlStepOutcome : std::uint8_t { continue_loop, need_more, closed };
enum class XmlCloseVerdict : std::uint8_t { no_candidate, need_more, confirm_close, reject_literal };

struct XmlToolFeedResult {
  bool closed = false;
  std::string remainder;
};

using XmlToolState = detail::XmlToolState;

void update_xml_nesting_depth(XmlToolState& st, std::size_t scan_limit) noexcept {
  const std::size_t limit = std::min(scan_limit, st.buf.size());
  std::size_t cursor = st.scan.depth_scanned_bytes;
  if (cursor >= limit) return;
  const std::string_view slice(st.buf.data(), std::min(st.buf.size(), limit + k_max_xml_tag_bytes));
  const std::array<std::string_view, 7> markers = {
      k_tool_call_open, k_tool_call_close, k_fn_open, k_fn_close,
      k_param_open,     k_param_close,     "\n",
  };
  std::array<std::size_t, 7> next_at = {0, 0, 0, 0, 0, 0, 0};
  std::array<bool, 7> has_cached = {false, false, false, false, false, false, false};
  while (cursor < limit) {
    std::size_t best_pos = std::string::npos;
    int kind = -1;
    for (int k = 0; k < 7; ++k) {
      const auto idx = static_cast<std::size_t>(k);
      const std::string_view tag = markers[idx];
      if (!has_cached[idx] || (next_at[idx] != std::string::npos && next_at[idx] < cursor)) {
        next_at[idx] = slice.find(tag, cursor);
        has_cached[idx] = true;
      }
      if (next_at[idx] < limit && next_at[idx] < best_pos) {
        best_pos = next_at[idx];
        kind = k;
      }
    }
    if (best_pos == std::string::npos) {
      st.scan.depth_scanned_bytes = limit;
      return;
    }
    if (kind == 0) {
      ++st.scan.inner_tool_depth;
    } else if (kind == 1 && st.scan.inner_tool_depth > 0) {
      --st.scan.inner_tool_depth;
    } else if (kind == 2) {
      ++st.scan.inner_invoke_depth;
    } else if (kind == 3 && st.scan.inner_invoke_depth > 0) {
      --st.scan.inner_invoke_depth;
    } else if (kind == 4) {
      ++st.scan.inner_param_depth;
      ++st.scan.same_line_param_depth;
    } else if (kind == 5) {
      if (st.scan.inner_param_depth > 0) --st.scan.inner_param_depth;
      if (st.scan.same_line_param_depth > 0) --st.scan.same_line_param_depth;
    } else if (kind == 6) {
      st.scan.same_line_param_depth = 0;
    }
    cursor = best_pos + markers[static_cast<std::size_t>(kind)].size();
  }
  st.scan.depth_scanned_bytes = cursor;
}

XmlCloseVerdict validate_xml_close_tail(const XmlToolState& st, std::string_view after_close,
                                        bool nested_active, bool is_eof) noexcept {
  const std::string_view ws = lstrip_unicode(after_close);
  if (st.scan.inner_tool_depth == 0 && ws.starts_with(k_tool_call_open)) {
    return XmlCloseVerdict::confirm_close;
  }
  if (ws.empty()) {
    return (is_eof || after_close.size() >= k_max_value_probe_bytes)
               ? XmlCloseVerdict::confirm_close
               : XmlCloseVerdict::need_more;
  }
  if (nested_active) {
    if (st.scan.inner_tool_depth == 0 && is_partial_prefix(ws, k_tool_call_open)) {
      return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
    }
    return XmlCloseVerdict::reject_literal;
  }
  const std::string_view probe =
      after_close.substr(0, std::min(after_close.size(), k_max_value_probe_bytes + k_max_xml_tag_bytes));
  std::size_t next_block = std::string_view::npos;
  bool next_block_incomplete = false;
  std::size_t pos = 0;
  while ((pos = probe.find(k_tool_call_open, pos)) != std::string_view::npos) {
    const std::string_view after_tag = lstrip_unicode(probe.substr(pos + k_tool_call_open.size()));
    if (after_tag.empty()) {
      next_block = pos;
      next_block_incomplete = true;
      break;
    }
    const ParsedHeader im = parse_tag_header(after_tag, k_fn_open, ">");
    if (im.status == HeaderStatus::matched && !strip_unicode(im.inner).empty()) {
      next_block = pos;
      break;
    }
    if (im.status == HeaderStatus::incomplete) {
      next_block = pos;
      next_block_incomplete = true;
      break;
    }
    pos += k_tool_call_open.size();
  }
  const std::string_view before_next =
      next_block == std::string_view::npos ? probe : probe.substr(0, next_block);
  if (before_next.find(k_param_close) != std::string_view::npos ||
      before_next.find(k_fn_close) != std::string_view::npos) {
    return XmlCloseVerdict::reject_literal;
  }
  if (next_block != std::string_view::npos && !next_block_incomplete) {
    return XmlCloseVerdict::confirm_close;
  }
  return (is_eof || after_close.size() >= k_max_value_probe_bytes)
             ? XmlCloseVerdict::confirm_close
             : XmlCloseVerdict::need_more;
}

XmlCloseVerdict validate_xml_invoke_tail(const XmlToolState& st, std::string_view after_invoke,
                                         bool nested_active, bool is_eof) noexcept {
  const auto incomplete = [&](std::size_t n) noexcept {
    if (is_eof) return XmlCloseVerdict::confirm_close;
    return n >= k_max_value_probe_bytes ? XmlCloseVerdict::reject_literal
                                        : XmlCloseVerdict::need_more;
  };
  const std::string_view ws = lstrip_unicode(after_invoke);
  if (ws.empty()) return incomplete(after_invoke.size());
  if (ws.starts_with(k_tool_call_close)) {
    return validate_xml_close_tail(st, ws.substr(k_tool_call_close.size()), nested_active, is_eof);
  }
  if (is_partial_prefix(ws, k_tool_call_close)) return incomplete(after_invoke.size());

  if (!nested_active) {
    const auto check_next_invoke = [&](std::string_view invoke_start) noexcept -> XmlCloseVerdict {
      const ParsedHeader im = parse_tag_header(invoke_start, k_fn_open, ">");
      if (im.status == HeaderStatus::incomplete) return incomplete(after_invoke.size());
      if (im.status != HeaderStatus::matched || strip_unicode(im.inner).empty()) {
        return XmlCloseVerdict::reject_literal;
      }
      const std::string_view after_hdr = invoke_start.substr(im.end);
      const std::string_view next = lstrip_unicode(after_hdr);
      if (next.empty()) return incomplete(after_invoke.size());
      if (!next.starts_with(k_fn_close)) {
        if (is_partial_prefix(next, k_fn_close)) return incomplete(after_invoke.size());
        const ParsedHeader pm = parse_tag_header(next, k_param_open, ">");
        if (pm.status == HeaderStatus::incomplete) return incomplete(after_invoke.size());
        if (pm.status != HeaderStatus::matched || strip_unicode(pm.inner).empty()) {
          return XmlCloseVerdict::reject_literal;
        }
      }
      const std::string_view probe_hdr = after_hdr.substr(
          0, std::min(after_hdr.size(), k_max_value_probe_bytes + k_max_xml_tag_bytes));
      const std::size_t i2 = probe_hdr.find(k_fn_close);
      if (i2 == std::string_view::npos) {
        return (is_eof || after_invoke.size() >= k_max_value_probe_bytes)
                   ? XmlCloseVerdict::confirm_close
                   : XmlCloseVerdict::need_more;
      }
      const std::string_view after_i2 = lstrip_unicode(after_hdr.substr(i2 + k_fn_close.size()));
      if (after_i2.empty()) return incomplete(after_invoke.size());
      if (after_i2.starts_with(k_tool_call_close)) {
        return validate_xml_close_tail(st, after_i2.substr(k_tool_call_close.size()), false, is_eof);
      }
      if (is_partial_prefix(after_i2, k_tool_call_close)) return incomplete(after_invoke.size());
      if (after_i2.starts_with(k_fn_open) || after_i2.starts_with(k_tool_call_open)) {
        return XmlCloseVerdict::confirm_close;
      }
      if (is_partial_prefix(after_i2, k_fn_open) || is_partial_prefix(after_i2, k_tool_call_open)) {
        return incomplete(after_invoke.size());
      }
      return XmlCloseVerdict::reject_literal;
    };

    if (ws.starts_with(k_fn_open) || is_partial_prefix(ws, k_fn_open)) {
      return check_next_invoke(ws);
    }
    if (ws.starts_with(k_tool_call_open)) {
      const std::string_view next = lstrip_unicode(ws.substr(k_tool_call_open.size()));
      if (next.empty()) return incomplete(after_invoke.size());
      return check_next_invoke(next);
    }
    if (is_partial_prefix(ws, k_tool_call_open)) return incomplete(after_invoke.size());
  }
  return XmlCloseVerdict::reject_literal;
}

XmlCloseVerdict validate_xml_next_param(const XmlToolState& st, std::string_view after_param_open,
                                        std::string_view param_name, std::size_t probe_bytes,
                                        bool nested_active, bool has_explicit_close, bool is_eof,
                                        const ToolParamTypes& param_types) {
  const bool is_seen =
      std::find(st.seen_params.begin(), st.seen_params.end(), param_name) != st.seen_params.end();
  if (is_seen && is_string_like_param(param_types, st.active_fn, st.param_key)) {
    return XmlCloseVerdict::reject_literal;
  }
  const auto* props = lookup_fn_params(param_types, st.active_fn);
  const bool has_schema = props != nullptr;
  const bool declared = has_schema && props->contains(std::string(param_name));
  if (has_schema && !declared) return XmlCloseVerdict::reject_literal;
  if (!nested_active && has_explicit_close && declared) {
    if (after_param_open.empty()) {
      return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
    }
    if (after_param_open[0] == '\n') return XmlCloseVerdict::confirm_close;
    if (after_param_open[0] == '\r') {
      if (after_param_open.size() < 2u) {
        return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
      }
      if (after_param_open[1] == '\n') return XmlCloseVerdict::confirm_close;
    }
  }

  const auto probe_incomplete = [&]() noexcept {
    if (is_eof) return XmlCloseVerdict::confirm_close;
    if (probe_bytes >= k_max_value_probe_bytes) {
      return nested_active ? XmlCloseVerdict::reject_literal : XmlCloseVerdict::confirm_close;
    }
    return XmlCloseVerdict::need_more;
  };

  constexpr std::size_t k_probe_window = k_max_value_probe_bytes + k_max_xml_tag_bytes;
  std::string_view cur_body = after_param_open;
  std::size_t consumed = 0;
  while (consumed < k_probe_window) {
    const std::string_view probe_body =
        cur_body.substr(0, std::min(cur_body.size(), k_probe_window - consumed));
    const std::size_t p2 = find_tag_respecting_json_strings(probe_body, k_param_close);
    const std::size_t i2 = find_tag_respecting_json_strings(probe_body, k_fn_close);
    if (p2 < i2) {
      const std::string_view raw_after_p2 = cur_body.substr(p2 + k_param_close.size());
      const std::string_view after_p2 = lstrip_unicode(raw_after_p2);
      if (after_p2.empty()) {
        return probe_incomplete();
      }
      if (after_p2.starts_with(k_fn_close)) {
        return validate_xml_invoke_tail(st, after_p2.substr(k_fn_close.size()), nested_active,
                                        is_eof);
      }
      if (is_partial_prefix(after_p2, k_fn_close)) {
        return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
      }
      if (after_p2.starts_with(k_tool_call_close)) {
        return validate_xml_close_tail(st, after_p2.substr(k_tool_call_close.size()), nested_active,
                                       is_eof);
      }
      if (is_partial_prefix(after_p2, k_tool_call_close)) {
        return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
      }
      const ParsedHeader pm2 = parse_tag_header(after_p2, k_param_open, ">");
      if (pm2.status == HeaderStatus::matched && !strip_unicode(pm2.inner).empty()) {
        if (!nested_active) return XmlCloseVerdict::confirm_close;
        const std::string_view next_name = strip_unicode(pm2.inner);
        if (has_schema && !props->contains(std::string(next_name))) {
          return XmlCloseVerdict::reject_literal;
        }
        const std::size_t ws_skipped = raw_after_p2.size() - after_p2.size();
        consumed += p2 + k_param_close.size() + ws_skipped + pm2.end;
        cur_body = after_p2.substr(pm2.end);
        continue;
      }
      if (pm2.status == HeaderStatus::incomplete) {
        return is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more;
      }
      const ParsedHeader im2 = parse_tag_header(after_p2, k_fn_open, ">");
      if (im2.status == HeaderStatus::matched && !strip_unicode(im2.inner).empty()) {
        return validate_xml_invoke_tail(st, after_p2, nested_active, is_eof);
      }
      return im2.status == HeaderStatus::incomplete
                 ? (is_eof ? XmlCloseVerdict::confirm_close : XmlCloseVerdict::need_more)
                 : XmlCloseVerdict::reject_literal;
    }
    if (i2 != std::string_view::npos) {
      return validate_xml_invoke_tail(st, cur_body.substr(i2 + k_fn_close.size()), nested_active,
                                      is_eof);
    }
    return probe_incomplete();
  }
  return probe_incomplete();
}

XmlCloseVerdict classify_xml_value_close(const XmlToolState& st, std::size_t pos,
                                         std::string_view matched_tag, bool is_eof,
                                         const ToolParamTypes& param_types) {
  const bool nested_active = st.scan.is_nested();
  const std::string_view tail = std::string_view(st.buf).substr(pos + matched_tag.size());
  if (matched_tag == k_fn_close) {
    return validate_xml_invoke_tail(st, tail, nested_active, is_eof);
  }
  if (matched_tag == k_param_close) {
    if (!is_eof && st.scan.same_line_param_depth > 0) return XmlCloseVerdict::reject_literal;
    const auto incomplete = [&]() noexcept {
      if (is_eof) return XmlCloseVerdict::confirm_close;
      return tail.size() >= k_max_value_probe_bytes ? XmlCloseVerdict::reject_literal
                                                    : XmlCloseVerdict::need_more;
    };
    const std::string_view ws = lstrip_unicode(tail);
    if (ws.empty()) return incomplete();
    if (ws.starts_with(k_fn_close)) {
      return validate_xml_invoke_tail(st, ws.substr(k_fn_close.size()), nested_active, is_eof);
    }
    if (is_partial_prefix(ws, k_fn_close)) return incomplete();
    const ParsedHeader pm = parse_tag_header(ws, k_param_open, ">");
    if (pm.status == HeaderStatus::incomplete) return incomplete();
    if (pm.status == HeaderStatus::matched) {
      const std::string_view name = strip_unicode(pm.inner);
      if (name.empty()) return XmlCloseVerdict::reject_literal;
      return validate_xml_next_param(st, ws.substr(pm.end), name, tail.size(), nested_active, true,
                                     is_eof, param_types);
    }
    const ParsedHeader im = parse_tag_header(ws, k_fn_open, ">");
    if (im.status == HeaderStatus::incomplete) return incomplete();
    if (im.status == HeaderStatus::matched && !strip_unicode(im.inner).empty()) {
      return validate_xml_invoke_tail(st, ws, nested_active, is_eof);
    }
    if (ws.starts_with(k_tool_call_close)) {
      return validate_xml_close_tail(st, ws.substr(k_tool_call_close.size()), nested_active, is_eof);
    }
    if (is_partial_prefix(ws, k_tool_call_close)) return incomplete();
    return XmlCloseVerdict::reject_literal;
  }

  if (nested_active || st.scan.inner_param_depth > 0) return XmlCloseVerdict::reject_literal;
  std::size_t value_start = 0;
  if (st.buf.size() >= 2u && st.buf[0] == '\r' && st.buf[1] == '\n') {
    value_start = 2u;
  } else if (!st.buf.empty() && st.buf[0] == '\n') {
    value_start = 1u;
  }
  if (pos <= value_start) return XmlCloseVerdict::reject_literal;
  if (st.buf[pos - 1u] != '\n') return XmlCloseVerdict::reject_literal;
  const std::string_view from_tag = std::string_view(st.buf).substr(pos);
  const ParsedHeader pm = parse_tag_header(from_tag, k_param_open, ">");
  if (pm.status == HeaderStatus::rejected) return XmlCloseVerdict::reject_literal;
  if (pm.status == HeaderStatus::incomplete) {
    return (is_eof || from_tag.size() >= k_max_value_probe_bytes) ? XmlCloseVerdict::reject_literal
                                                                  : XmlCloseVerdict::need_more;
  }
  const std::string_view name = strip_unicode(pm.inner);
  if (name.empty() ||
      std::find(st.seen_params.begin(), st.seen_params.end(), name) != st.seen_params.end()) {
    return XmlCloseVerdict::reject_literal;
  }
  const auto* props = lookup_fn_params(param_types, st.active_fn);
  if (props != nullptr && !props->contains(std::string(name))) {
    return XmlCloseVerdict::reject_literal;
  }
  const std::string_view body = from_tag.substr(pm.end);
  const std::string_view probe_body =
      body.substr(0, std::min(body.size(), k_max_value_probe_bytes + k_max_xml_tag_bytes));
  const std::size_t p2 = find_tag_respecting_json_strings(probe_body, k_param_close);
  const std::size_t i2 = find_tag_respecting_json_strings(probe_body, k_fn_close);
  if (p2 < i2) {
    if (lstrip_unicode(body.substr(0, p2)).empty()) return XmlCloseVerdict::reject_literal;
    return validate_xml_next_param(st, body, name, from_tag.size(), false, false, is_eof,
                                   param_types);
  }
  if (i2 != std::string_view::npos) {
    return validate_xml_invoke_tail(st, body.substr(i2 + k_fn_close.size()), false, is_eof);
  }
  return (is_eof || from_tag.size() >= k_max_value_probe_bytes) ? XmlCloseVerdict::reject_literal
                                                                : XmlCloseVerdict::need_more;
}

void finish_xml_invoke(XmlToolState& st, std::vector<ParsedToolCall>& out) {
  if (!st.active_fn.empty()) {
    out.push_back(ParsedToolCall{std::move(st.active_fn), py::json_dumps(st.active_args)});
    st.emitted_any_call = true;
  }
  st.active_fn.clear();
  st.active_args = Json::object();
  st.seen_params.clear();
}

void finish_xml_raw(XmlToolState& st, std::string_view body, std::vector<ParsedToolCall>& out) {
  const std::string_view trimmed = strip_unicode(body);
  if (const auto parsed = try_parse_strict_json(trimmed)) {
    const std::size_t before = out.size();
    if (parsed->is_object()) {
      extract_json_tool_call(*parsed, out);
    } else if (parsed->is_array()) {
      for (const Json& item : *parsed) extract_json_tool_call(item, out);
    }
    if (out.size() > before) st.emitted_any_call = true;
  }
}

XmlStepOutcome step_xml_raw(XmlToolState& st, std::vector<ParsedToolCall>& out,
                            std::string& remainder) {
  if (st.raw_json) {
    std::size_t pos = st.scan.scanned_bytes;
    while (pos < st.buf.size()) {
      if (st.raw_in_string) {
        if (st.raw_escaped) {
          st.raw_escaped = false;
        } else if (st.buf[pos] == '\\') {
          st.raw_escaped = true;
        } else if (st.buf[pos] == '"') {
          st.raw_in_string = false;
        }
        ++pos;
        continue;
      }
      if (st.buf[pos] == k_tool_call_close[0]) {
        const std::size_t avail = st.buf.size() - pos;
        if (avail >= k_tool_call_close.size()) {
          if (std::string_view(st.buf).compare(pos, k_tool_call_close.size(), k_tool_call_close) ==
              0) {
            remainder = st.buf.substr(pos + k_tool_call_close.size());
            finish_xml_raw(st, std::string_view(st.buf).substr(0, pos), out);
            return XmlStepOutcome::closed;
          }
        } else if (k_tool_call_close.starts_with(std::string_view(st.buf).substr(pos))) {
          st.scan.scanned_bytes = pos;
          return XmlStepOutcome::need_more;
        }
      }
      if (st.buf[pos] == '"') st.raw_in_string = true;
      ++pos;
    }
    st.scan.scanned_bytes = pos;
    return XmlStepOutcome::need_more;
  }
  const std::size_t end = st.buf.find(k_tool_call_close, st.scan.scanned_bytes);
  if (end == std::string::npos) {
    st.scan.scanned_bytes = st.buf.size() - std::min(st.buf.size(), k_tool_call_close.size());
    return XmlStepOutcome::need_more;
  }
  remainder = st.buf.substr(end + k_tool_call_close.size());
  finish_xml_raw(st, std::string_view(st.buf).substr(0, end), out);
  return XmlStepOutcome::closed;
}

XmlStepOutcome step_xml_value(XmlToolState& st, bool is_eof, const ToolParamTypes& param_types) {
  const std::array<std::string_view, 3> cand_tags = {k_param_close, k_fn_close, k_param_open};
  std::array<std::size_t, 3> next_at = {0, 0, 0};
  std::array<bool, 3> has_cached = {false, false, false};
  while (true) {
    std::size_t end = std::string::npos;
    std::string_view matched_tag;
    for (std::size_t k = 0; k < cand_tags.size(); ++k) {
      if (!has_cached[k] || (next_at[k] != std::string::npos && next_at[k] < st.scan.scanned_bytes)) {
        next_at[k] = st.buf.find(cand_tags[k], st.scan.scanned_bytes);
        has_cached[k] = true;
      }
      if (next_at[k] < end) {
        end = next_at[k];
        matched_tag = cand_tags[k];
      }
    }
    XmlCloseVerdict verdict = XmlCloseVerdict::no_candidate;
    if (end != std::string::npos) {
      update_xml_nesting_depth(st, end);
      verdict = classify_xml_value_close(st, end, matched_tag, is_eof, param_types);
    }
    switch (verdict) {
      case XmlCloseVerdict::no_candidate:
        st.scan.scanned_bytes = std::max(
            st.scan.scanned_bytes, st.buf.size() - std::min(st.buf.size(), k_max_xml_tag_bytes));
        return XmlStepOutcome::need_more;
      case XmlCloseVerdict::reject_literal:
        st.scan.scanned_bytes = end + matched_tag.size();
        continue;
      case XmlCloseVerdict::need_more:
        st.scan.scanned_bytes = end;
        return XmlStepOutcome::need_more;
      case XmlCloseVerdict::confirm_close:
        if (!st.param_key.empty()) {
          const std::string_view raw = strip_tag_newlines(std::string_view(st.buf).substr(0, end));
          st.active_args[st.param_key] =
              coerce_param_value(raw, lookup_param_type(param_types, st.active_fn, st.param_key));
        }
        st.buf.erase(0, end + (matched_tag == k_param_close ? matched_tag.size() : 0u));
        st.param_key.clear();
        st.phase = XmlToolState::Phase::invoke;
        st.scan.reset();
        return XmlStepOutcome::continue_loop;
    }
  }
}

XmlStepOutcome step_xml_open(XmlToolState& st, std::string& remainder) {
  erase_leading_ws(st.buf);
  if (st.buf.empty()) return XmlStepOutcome::need_more;
  if (st.buf.starts_with(k_tool_call_close)) {
    remainder = st.buf.substr(k_tool_call_close.size());
    return XmlStepOutcome::closed;
  }
  if (st.buf.starts_with(k_tool_call_open)) {
    st.buf.erase(0, k_tool_call_open.size());
    st.scan.scanned_bytes = 0;
    return XmlStepOutcome::continue_loop;
  }
  if (st.buf.starts_with(k_fn_open)) {
    const ParsedHeader hdr = parse_tag_header(st.buf, k_fn_open, ">");
    if (hdr.status == HeaderStatus::incomplete) return XmlStepOutcome::need_more;
    if (hdr.status == HeaderStatus::matched) {
      const std::string_view func_name = strip_unicode(hdr.inner);
      if (!func_name.empty()) {
        st.has_any_invoke = true;
        st.raw_backup.clear();
        st.raw_backup.shrink_to_fit();
        st.active_fn.assign(func_name);
        st.active_args = Json::object();
        st.seen_params.clear();
        st.buf.erase(0, hdr.end);
        st.phase = XmlToolState::Phase::invoke;
        st.scan.reset();
        return XmlStepOutcome::continue_loop;
      }
    }
    if (!st.has_any_invoke) {
      st.phase = XmlToolState::Phase::raw;
      st.scan.reset();
      st.raw_json = false;
      st.raw_in_string = false;
      st.raw_escaped = false;
      return XmlStepOutcome::continue_loop;
    }
    st.buf.erase(0, k_fn_open.size());
    st.scan.scanned_bytes = 0;
    return XmlStepOutcome::continue_loop;
  }
  if (is_partial_prefix(st.buf, k_fn_open) || is_partial_prefix(st.buf, k_tool_call_close) ||
      is_partial_prefix(st.buf, k_tool_call_open)) {
    return XmlStepOutcome::need_more;
  }
  if (!st.has_any_invoke) {
    st.phase = XmlToolState::Phase::raw;
    st.scan.reset();
    st.raw_json = !st.buf.empty() && (st.buf[0] == '{' || st.buf[0] == '[');
    st.raw_in_string = false;
    st.raw_escaped = false;
    return XmlStepOutcome::continue_loop;
  }
  erase_to_next_tag(st.buf);
  st.scan.scanned_bytes = 0;
  return st.buf.empty() ? XmlStepOutcome::need_more : XmlStepOutcome::continue_loop;
}

XmlStepOutcome step_xml_invoke(XmlToolState& st, std::vector<ParsedToolCall>& out,
                               std::string& remainder) {
  erase_leading_ws(st.buf);
  if (st.buf.empty()) return XmlStepOutcome::need_more;
  if (st.buf.starts_with(k_tool_call_close)) {
    finish_xml_invoke(st, out);
    st.phase = XmlToolState::Phase::open;
    remainder = st.buf.substr(k_tool_call_close.size());
    return XmlStepOutcome::closed;
  }
  if (st.buf.starts_with(k_param_open)) {
    const ParsedHeader hdr = parse_tag_header(st.buf, k_param_open, ">");
    if (hdr.status == HeaderStatus::incomplete) return XmlStepOutcome::need_more;
    if (hdr.status == HeaderStatus::rejected) {
      st.buf.erase(0, k_param_open.size());
      st.scan.scanned_bytes = 0;
      return XmlStepOutcome::continue_loop;
    }
    const std::string_view key = strip_unicode(hdr.inner);
    st.param_key.assign(key);
    if (!st.param_key.empty()) st.seen_params.push_back(st.param_key);
    st.buf.erase(0, hdr.end);
    st.phase = XmlToolState::Phase::value;
    st.scan.reset();
    return XmlStepOutcome::continue_loop;
  }
  if (st.buf.starts_with(k_fn_close) || st.buf.starts_with(k_fn_open) ||
      st.buf.starts_with(k_tool_call_open)) {
    if (st.buf.starts_with(k_fn_close)) st.buf.erase(0, k_fn_close.size());
    finish_xml_invoke(st, out);
    st.phase = XmlToolState::Phase::open;
    st.scan.reset();
    return XmlStepOutcome::continue_loop;
  }
  if (is_partial_prefix(st.buf, k_param_open) || is_partial_prefix(st.buf, k_fn_close) ||
      is_partial_prefix(st.buf, k_fn_open) || is_partial_prefix(st.buf, k_tool_call_close) ||
      is_partial_prefix(st.buf, k_tool_call_open)) {
    return XmlStepOutcome::need_more;
  }
  erase_to_next_tag(st.buf);
  st.scan.scanned_bytes = 0;
  return st.buf.empty() ? XmlStepOutcome::need_more : XmlStepOutcome::continue_loop;
}

XmlToolFeedResult drive_xml_tool(XmlToolState& st, bool is_eof, const ToolParamTypes& param_types,
                                 std::vector<ParsedToolCall>& out) {
  std::string remainder;
  while (true) {
    XmlStepOutcome outcome = XmlStepOutcome::need_more;
    switch (st.phase) {
      case XmlToolState::Phase::raw:
        outcome = is_eof ? XmlStepOutcome::need_more : step_xml_raw(st, out, remainder);
        break;
      case XmlToolState::Phase::value:
        outcome = step_xml_value(st, is_eof, param_types);
        break;
      case XmlToolState::Phase::open:
        outcome = step_xml_open(st, remainder);
        break;
      case XmlToolState::Phase::invoke:
        outcome = step_xml_invoke(st, out, remainder);
        break;
    }
    if (outcome == XmlStepOutcome::continue_loop) continue;
    if (outcome == XmlStepOutcome::closed) return XmlToolFeedResult{true, std::move(remainder)};
    return XmlToolFeedResult{false, {}};
  }
}

XmlToolFeedResult flush_xml_tool(XmlToolState& st, const ToolParamTypes& param_types,
                                 std::vector<ParsedToolCall>& out) {
  const XmlToolFeedResult pre = drive_xml_tool(st, false, param_types, out);
  if (pre.closed) return pre;
  const XmlToolFeedResult res = drive_xml_tool(st, true, param_types, out);
  if (res.closed) return res;
  if (st.phase == XmlToolState::Phase::value) {
    std::string_view value = st.buf;
    const std::string_view trimmed = rstrip_unicode(value);
    if (trimmed.ends_with(k_tool_call_close)) {
      value = trimmed.substr(0, trimmed.size() - k_tool_call_close.size());
    }
    value.remove_suffix(partial_tag_suffix(value, k_param_close));
    if (!st.param_key.empty()) {
      const std::string_view raw = strip_tag_newlines(value);
      st.active_args[st.param_key] =
          coerce_param_value(raw, lookup_param_type(param_types, st.active_fn, st.param_key));
    }
    finish_xml_invoke(st, out);
  } else if (st.phase == XmlToolState::Phase::invoke) {
    finish_xml_invoke(st, out);
  } else if (st.phase == XmlToolState::Phase::raw) {
    finish_xml_raw(st, st.buf, out);
  }
  return XmlToolFeedResult{false, {}};
}

std::string tool_name_of(const Json& tool) {
  if (!tool.is_object()) return {};
  if (const Json* fn = get_field(tool, "function"); fn != nullptr && fn->is_object()) {
    if (const Json* n = get_field(*fn, "name"); n != nullptr && n->is_string()) {
      return n->get<std::string>();
    }
  }
  if (const Json* n = get_field(tool, "name"); n != nullptr && n->is_string()) {
    return n->get<std::string>();
  }
  return {};
}

void append_system_directive(Json& msgs, std::string_view directive) {
  for (std::size_t i = msgs.size(); i > 0; --i) {
    Json& m = msgs[i - 1];
    if (m.is_object() && m.value("role", "") == "system") {
      if (!m.contains("content") || m["content"].is_null()) {
        m["content"] = std::string(directive);
      } else if (m["content"].is_string()) {
        std::string& s = m["content"].get_ref<std::string&>();
        if (!s.empty()) s += "\n\n";
        s += directive;
      } else if (m["content"].is_array()) {
        m["content"].push_back(Json{{"type", "text"}, {"text", "\n\n" + std::string(directive)}});
      }
      return;
    }
  }
  Json sys = Json::object();
  sys["role"] = "system";
  sys["content"] = std::string(directive);
  msgs.insert(msgs.begin(), std::move(sys));
}

void normalize_chatml_content_parts(Json& msgs) {
  for (Json& m : msgs) {
    if (!m.is_object()) continue;
    const auto it = m.find("content");
    if (it == m.end() || !it->is_array()) continue;
    for (Json& part : *it) {
      if (!part.is_object()) continue;
      const auto t = part.find("type");
      if (t == part.end() || !t->is_string()) continue;
      if (*t == "input_text") {
        *t = "text";
      } else if (*t == "input_image") {
        *t = "image_url";
      }
    }
  }
}

bool effort_disables_thinking(const Json& effort) noexcept {
  if (effort.is_string()) {
    const std::string& s = effort.get_ref<const std::string&>();
    return s == "none" || s == "off";
  }
  if (effort.is_number()) return effort.get<double>() <= 0.0;
  return false;
}

Json map_qwen4_effort(const Json& effort) {
  if (effort.is_null()) return nullptr;
  if (effort.is_string()) {
    const std::string& s = effort.get_ref<const std::string&>();
    if (s == "none" || s == "off") return Json("off");
    if (s == "minimal" || s == "low") return Json("low");
    if (s == "medium" || s == "high") return Json("high");
    if (s == "xhigh" || s == "max") return Json("xhigh");
  }
  if (effort.is_number()) {
    const double v = effort.get<double>();
    if (v <= 0.0) return Json("off");
    if (v <= 0.4) return Json("low");
    if (v <= 0.8) return Json("high");
    return Json("xhigh");
  }
  return effort;
}

void apply_tool_choice(const Json& tool_choice, Json& tool_schemas, Json& msgs) {
  if (tool_choice.is_null()) return;
  if (tool_choice.is_string()) {
    const std::string& mode = tool_choice.get_ref<const std::string&>();
    if (mode == "auto") return;
    if (mode == "none") {
      tool_schemas = nullptr;
      return;
    }
    if (mode == "required") {
      if (!tool_schemas.is_array() || tool_schemas.empty()) {
        throw ChatError("tool_choice='required' requires non-empty 'tools'", "tool_choice");
      }
      append_system_directive(msgs, "You must call at least one of the provided tools.");
      return;
    }
    throw ChatError(
        "invalid tool_choice " + py::repr(tool_choice) +
            ": expected 'auto', 'none', 'required', or {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
        "tool_choice");
  }
  if (tool_choice.is_object()) {
    const Json* type = get_field(tool_choice, "type");
    const Json* fn = get_field(tool_choice, "function");
    const Json* name = (fn != nullptr && fn->is_object()) ? get_field(*fn, "name") : nullptr;
    if (type == nullptr || !type->is_string() || *type != "function" || name == nullptr ||
        !name->is_string() || name->get_ref<const std::string&>().empty()) {
      throw ChatError(
          "invalid tool_choice object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
          "tool_choice");
    }
    const std::string& target = name->get_ref<const std::string&>();
    if (tool_schemas.is_array()) {
      for (const Json& tool : tool_schemas) {
        if (tool_name_of(tool) == target) {
          tool_schemas = Json::array({tool});
          append_system_directive(msgs, "You must call the function '" + target + "'.");
          return;
        }
      }
    }
    throw ChatError("tool_choice function " + py::str_repr(target) + " is not in 'tools'", "tool_choice");
  }
  throw ChatError("invalid tool_choice type", "tool_choice");
}

std::string render_chatml_fallback(const detail::FormatData& data, const Json& mlist,
                                   const Json& tool_schemas, const Json& effort,
                                   const ChatOptions& options, std::vector<int32_t>& prefill_ids) {
  auto extract_text = [](const Json& c) -> std::string {
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
      std::string out;
      for (const auto& item : c) {
        if (item.is_string()) {
          out += item.get<std::string>();
        } else if (item.is_object()) {
          const std::string t = item.value("type", "");
          if (t == "text" || t == "input_text") {
            out += item.value("text", "");
          } else if (t == "image" || t == "image_url" || t == "input_image") {
            out += "<|vision_start|><|image_pad|><|vision_end|>";
          }
        }
      }
      return out;
    }
    return c.is_null() ? std::string{} : c.dump();
  };

  std::string text;
  if (tool_schemas.is_array() && !tool_schemas.empty()) {
    text += "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Json& tool : tool_schemas) {
      text += py::json_dumps(tool) + "\n";
    }
    text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
  }

  for (const auto& m : mlist) {
    std::string role = m.value("role", "user");
    if (role == "developer") role = "system";
    text += "<|im_start|>" + role + "\n";
    if (role == "assistant") {
      std::string rc;
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
        rc = m["reasoning_content"].get<std::string>();
      } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
        rc = m["reasoning"].get<std::string>();
      }
      if (data.think_start >= 0 && data.think_end >= 0) {
        text += "<think>" + rc + "</think>";
      }
      text += extract_text(m.contains("content") ? m["content"] : Json(nullptr));
      if (const Json* tcs = get_field(m, "tool_calls"); tcs != nullptr && tcs->is_array()) {
        for (const Json& tc : *tcs) {
          const Json* fn = get_field(tc, "function");
          const Json& src = (fn != nullptr && fn->is_object()) ? *fn : tc;
          const std::string fname = src.value("name", "");
          text += "<tool_call>\n<function=" + fname + ">\n";
          if (const Json* args = get_field(src, "arguments"); args != nullptr && args->is_object()) {
            for (const auto& [ak, av] : args->items()) {
              text += "<parameter=" + ak + ">\n";
              text += av.is_string() ? av.get<std::string>() : py::json_dumps(av);
              text += "\n</parameter>\n";
            }
          }
          text += "</function>\n</tool_call>";
        }
      }
    } else if (role == "tool") {
      text += "<tool_response>\n" + extract_text(m.contains("content") ? m["content"] : Json(nullptr)) +
              "\n</tool_response>";
    } else {
      text += extract_text(m.contains("content") ? m["content"] : Json(nullptr));
    }
    text += "<|im_end|>\n";
  }
  text += "<|im_start|>assistant\n";
  const bool want_think = py::truthy(options.enable_thinking) && !effort_disables_thinking(effort);
  if (data.think_start >= 0 && data.think_end >= 0) {
    text += "<think>";
    if (!want_think) {
      text += "</think>";
      prefill_ids = {data.think_start, data.think_end};
    } else {
      prefill_ids = {data.think_start};
    }
  }
  return text;
}

std::size_t added_token_match_len(const detail::FormatData& fmt, std::string_view text,
                                  std::size_t pos) noexcept {
  if (pos >= text.size()) return 0;
  const auto& added = fmt.tokenizer.added_tokens();
  for (const std::size_t idx : fmt.added_candidates[static_cast<unsigned char>(text[pos])]) {
    const std::string& content = added[idx].content;
    if (text.compare(pos, content.size(), content) == 0) return content.size();
  }
  return 0;
}

bool added_token_straddles(const detail::FormatData& fmt, std::string_view text,
                           std::size_t boundary) noexcept {
  const std::size_t max_len = fmt.tokenizer.max_added_token_bytes();
  if (max_len <= 1 || boundary == 0 || boundary >= text.size()) return false;
  const std::size_t from = boundary > max_len - 1 ? (boundary - (max_len - 1)) : 0;
  for (std::size_t p = from; p < boundary; ++p) {
    const std::size_t len = added_token_match_len(fmt, text, p);
    if (len > 0 && p + len > boundary) return true;
  }
  return false;
}

bool drift_boundaries_ok(const detail::FormatData& fmt, std::string_view text, std::size_t start,
                         std::size_t end, const detail::DriftMap::Entry& e) noexcept {
  if (e.materialized_ids.empty()) return false;
  if (added_token_straddles(fmt, text, start)) return false;
  if (added_token_straddles(fmt, text, end)) return false;
  if (end == text.size()) return true;
  if (added_token_match_len(fmt, text, end) > 0) return true;
  return fmt.tokenizer.is_added(e.materialized_ids.back());
}

struct MatchedDrift {
  std::size_t start = 0;
  std::size_t end = 0;
  std::shared_ptr<const detail::DriftMap::Entry> entry;
};

bool has_span(const std::vector<MatchedDrift>& spans, std::size_t s, std::size_t e) noexcept {
  for (const MatchedDrift& m : spans) {
    if (m.start == s && m.end == e) return true;
  }
  return false;
}

bool has_pair_span(const std::vector<std::pair<std::size_t, std::size_t>>& spans,
                   std::size_t s, std::size_t e) noexcept {
  for (const auto& [ds, de] : spans) {
    if (ds == s && de == e) return true;
  }
  return false;
}

std::vector<MatchedDrift> find_drift_matches(const detail::FormatData& fmt, std::string_view text) {
  std::vector<std::shared_ptr<const detail::DriftMap::Entry>> candidates;
  {
    std::lock_guard lock(fmt.drift->mu);
    if (fmt.drift->entries.empty()) return {};
    for (const auto& e : fmt.drift->entries) {
      if (e->prefix_byte_len > text.size() || e->gen_bytes.size() > text.size() - e->prefix_byte_len) {
        continue;
      }
      if (text.compare(e->prefix_byte_len, e->gen_bytes.size(), e->gen_bytes) != 0) continue;
      if (!drift_boundaries_ok(fmt, text, e->prefix_byte_len,
                               e->prefix_byte_len + e->gen_bytes.size(), *e)) {
        continue;
      }
      candidates.push_back(e);
    }
  }
  if (candidates.empty()) return {};

  std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a->prefix_byte_len != b->prefix_byte_len) return a->prefix_byte_len < b->prefix_byte_len;
    return a->gen_bytes.size() > b->gen_bytes.size();
  });

  std::vector<MatchedDrift> verified;
  uint64_t h = math::k_fnv1a64_offset;
  std::size_t hashed_to = 0;
  for (const auto& e : candidates) {
    if (e->prefix_byte_len > hashed_to) {
      h = math::fnv1a64(text.substr(hashed_to, e->prefix_byte_len - hashed_to), h);
      hashed_to = e->prefix_byte_len;
    }
    if (h != e->prefix_hash) continue;
    const std::size_t start = e->prefix_byte_len;
    const std::size_t end = start + e->gen_bytes.size();
    if (!verified.empty() && start < verified.back().end) continue;
    verified.push_back(MatchedDrift{start, end, e});
  }
  if (!verified.empty()) {
    std::lock_guard lock(fmt.drift->mu);
    for (const MatchedDrift& m : verified) {
      auto it = std::find(fmt.drift->entries.begin(), fmt.drift->entries.end(), m.entry);
      if (it != fmt.drift->entries.end() && it != fmt.drift->entries.begin()) {
        auto keep = *it;
        fmt.drift->entries.erase(it);
        fmt.drift->entries.push_front(std::move(keep));
      }
    }
  }
  return verified;
}

std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text) {
  const std::vector<MatchedDrift> matched = find_drift_matches(fmt, text);
  detail::RenderCache& cache = *fmt.cache;
  std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
  {
    std::lock_guard lock(cache.mu);
    entries = cache.entries;
  }
  std::shared_ptr<const detail::RenderCache::Entry> base;
  std::size_t common = 0;
  for (const auto& e : entries) {
    const std::size_t p = common_prefix(e->text, text);
    if (p > common || !base) {
      base = e;
      common = p;
    }
  }

  auto entry = std::make_shared<detail::RenderCache::Entry>();
  entry->text = text;
  entry->drift_spans.reserve(matched.size());
  for (const MatchedDrift& m : matched) entry->drift_spans.emplace_back(m.start, m.end);

  bool exact_drift_match = base != nullptr && base->drift_spans.size() == matched.size();
  if (exact_drift_match) {
    for (std::size_t i = 0; i < matched.size(); ++i) {
      if (base->drift_spans[i].first != matched[i].start ||
          base->drift_spans[i].second != matched[i].end) {
        exact_drift_match = false;
        break;
      }
    }
  }

  if (base && exact_drift_match && common == text.size() && base->text.size() == text.size()) {
    entry->ids = base->ids;
    entry->boundaries = base->boundaries;
  } else {
    std::size_t byte = 0;
    std::size_t tokens = 0;
    std::size_t kept = 0;
    if (base) {
      const std::size_t reach = fmt.tokenizer.max_added_token_bytes();
      std::size_t safe_limit = common + 1;
      for (const auto& [ds, de] : base->drift_spans) {
        if (!has_span(matched, ds, de)) safe_limit = std::min(safe_limit, ds);
      }
      for (const MatchedDrift& m : matched) {
        if (!has_pair_span(base->drift_spans, m.start, m.end)) {
          safe_limit = std::min(safe_limit, m.start);
        }
      }
      for (const TokenBoundary& b : base->boundaries) {
        if (b.byte > safe_limit || b.byte + reach > common + 1) break;
        byte = b.byte;
        tokens = b.tokens;
        ++kept;
      }
      for (auto it = matched.rbegin(); it != matched.rend(); ++it) {
        const MatchedDrift& m = *it;
        if (m.start < byte && byte < m.end) {
          while (kept > 0 && base->boundaries[kept - 1].byte > m.start) --kept;
          byte = kept > 0 ? base->boundaries[kept - 1].byte : 0;
          tokens = kept > 0 ? base->boundaries[kept - 1].tokens : 0;
        }
      }
    }
    entry->ids.reserve(tokens + (text.size() - byte) / 3 + 1);
    if (base && tokens > 0) {
      entry->ids.assign(base->ids.begin(), base->ids.begin() + static_cast<std::ptrdiff_t>(tokens));
      entry->boundaries.assign(base->boundaries.begin(),
                               base->boundaries.begin() + static_cast<std::ptrdiff_t>(kept));
    }
    std::size_t cursor = byte;
    for (const MatchedDrift& m : matched) {
      if (m.start < cursor) continue;
      if (m.start > cursor) {
        fmt.tokenizer.encode_special(std::string_view(text).substr(cursor, m.start - cursor),
                                     entry->ids, &entry->boundaries, cursor);
      }
      std::size_t bpos = m.start;
      for (const int32_t id : m.entry->materialized_ids) {
        bpos += fmt.tokenizer.token_bytes_view(id).size();
        entry->ids.push_back(id);
        if (fmt.tokenizer.is_added(id)) {
          entry->boundaries.push_back(TokenBoundary{bpos, entry->ids.size()});
        }
      }
      cursor = m.end;
    }
    if (cursor < text.size()) {
      fmt.tokenizer.encode_special(std::string_view(text).substr(cursor), entry->ids,
                                   &entry->boundaries, cursor);
    }
  }
  std::vector<int32_t> ids = entry->ids;
  {
    std::lock_guard lock(cache.mu);
    if (base && common >= base->text.size() - base->text.size() / 10) {
      cache.entries.erase(std::remove(cache.entries.begin(), cache.entries.end(), base), cache.entries.end());
    }
    cache.entries.push_front(std::move(entry));
    while (cache.entries.size() > detail::RenderCache::k_entries) cache.entries.pop_back();
  }
  return ids;
}

struct CloseThinkingProbe {
  std::vector<int32_t> ids;
  bool from_template = false;
};

CloseThinkingProbe derive_close_thinking(const detail::FormatData& data,
                                         std::string_view required_marker,
                                         std::vector<int32_t> fallback) {
  if (fallback.empty()) return {};
  if (data.has_template) {
    constexpr std::string_view k_probe_r = "SEPPIA_PROBE_REASON_X";
    constexpr std::string_view k_probe_c = "SEPPIA_PROBE_CONTENT_Y";
    try {
      Json ctx = Json::object();
      ctx["messages"] = Json::array({
          {{"role", "user"}, {"content", "u"}},
          {{"role", "assistant"},
           {"reasoning_content", std::string(k_probe_r)},
           {"content", std::string(k_probe_c)}},
      });
      ctx["tools"] = nullptr;
      ctx["documents"] = nullptr;
      ctx["add_generation_prompt"] = false;
      ctx["enable_thinking"] = true;
      ctx["reasoning_effort"] = data.is_qwen4_effort ? Json("high") : Json(nullptr);
      const std::string rendered = data.chat_template.render(ctx);
      const std::size_t p1 = rendered.find(k_probe_r);
      if (p1 != std::string::npos) {
        const std::size_t sep_start = p1 + k_probe_r.size();
        const std::size_t p2 = rendered.find(k_probe_c, sep_start);
        if (p2 != std::string::npos && p2 > sep_start && (p2 - sep_start) <= 64) {
          const std::string_view sep(rendered.data() + sep_start, p2 - sep_start);
          if (sep.find(required_marker) != std::string_view::npos) {
            std::vector<int32_t> ids;
            data.tokenizer.encode_special(sep, ids, nullptr, 0);
            if (!ids.empty()) return CloseThinkingProbe{std::move(ids), true};
          }
        }
      }
    } catch (const std::exception&) {
    }
  }
  return CloseThinkingProbe{std::move(fallback), false};
}

}  // namespace

Json normalize_effort(const Json& effort) {
  if (effort.is_null()) return effort;
  if (effort.is_boolean()) throw ChatError("invalid reasoning_effort: " + py::repr(effort), "reasoning_effort");
  Json value = effort;
  if (effort.is_string()) {
    const std::string key = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
    if (key == "off") return Json("none");
    for (const std::string_view level : k_effort_levels) {
      if (key == level) return Json(key);
    }
    const auto parsed = py::parse_float(key);
    if (!parsed) {
      throw ChatError(
          "invalid reasoning_effort " + py::repr(effort) +
              ": expected one of none, off, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]",
          "reasoning_effort");
    }
    value = Json(*parsed);
  }
  if (!value.is_number() || !(value.get<double>() >= 0.0 && value.get<double>() <= 0.99)) {
    throw ChatError("reasoning_effort must be in [0.0, 0.99], got " + py::repr(value), "reasoning_effort");
  }
  return Json(value.get<double>());
}

ToolParamTypes extract_tool_param_types(const Json& tools) {
  ToolParamTypes out;
  if (!tools.is_array()) return out;
  for (const Json& tool : tools) {
    if (!tool.is_object()) continue;
    const Json* fn = get_field(tool, "function");
    const Json& src = (fn != nullptr && fn->is_object()) ? *fn : tool;
    const Json* name = get_field(src, "name");
    if (name == nullptr || !name->is_string() || name->get_ref<const std::string&>().empty()) continue;
    const Json* params = get_field(src, "parameters");
    if (params == nullptr || !params->is_object()) continue;
    const Json* props = get_field(*params, "properties");
    if (props == nullptr || !props->is_object()) continue;
    auto& fn_map = out[name->get<std::string>()];
    for (const auto& [pk, pv] : props->items()) {
      if (!pv.is_object()) continue;
      const Json* ty = get_field(pv, "type");
      if (ty == nullptr) {
        const Json* vals = get_field(pv, "enum");
        const bool all_str =
            vals != nullptr && vals->is_array() && !vals->empty() &&
            std::all_of(vals->begin(), vals->end(), [](const Json& v) { return v.is_string(); });
        fn_map[pk] = all_str ? "string" : "";
        continue;
      }
      if (ty->is_string()) {
        fn_map[pk] = ty->get<std::string>();
      } else if (ty->is_array()) {
        std::string primary;
        bool nullable = false;
        for (const Json& item : *ty) {
          if (!item.is_string()) continue;
          const std::string& s = item.get_ref<const std::string&>();
          if (s == "null") nullable = true;
          else if (primary.empty()) primary = s;
        }
        if (primary.empty() && nullable) {
          fn_map[pk] = "null";
        } else if (!primary.empty()) {
          fn_map[pk] = nullable ? (primary + "|null") : primary;
        }
      }
    }
  }
  return out;
}

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas) {
  std::vector<Delta> out;
  for (const Delta& d : deltas) {
    if (!out.empty()) {
      Delta& last = out.back();
      if (!d.reasoning_content.empty() && !last.reasoning_content.empty()) {
        last.reasoning_content += d.reasoning_content;
        continue;
      }
      if (!d.content.empty() && !last.content.empty()) {
        last.content += d.content;
        continue;
      }
      if (d.tool_call && last.tool_call && !d.tool_call->id && d.tool_call->index == last.tool_call->index) {
        last.tool_call->arguments += d.tool_call->arguments;
        continue;
      }
    }
    out.push_back(d);
  }
  return out;
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template) {
  const bool has_inkling = tokenizer.token_id(k_message_model).has_value();
  const bool has_chatml = !has_inkling && tokenizer.token_id("<|im_start|>").has_value() &&
                          tokenizer.token_id("<|im_end|>").has_value();
  const bool has_tmpl = !chat_template.empty();
  auto data = std::make_shared<detail::FormatData>(detail::FormatData{
      std::move(tokenizer), JinjaTemplate(has_tmpl ? chat_template : std::string{})});
  data->has_template = has_tmpl;
  data->is_qwen4_effort =
      has_tmpl && chat_template.find("('xhigh', 'high', 'low', 'off')") != std::string::npos;
  const Tokenizer& tok = data->tokenizer;
  {
    const auto& added = tok.added_tokens();
    for (std::size_t i = 0; i < added.size(); ++i) {
      if (!added[i].content.empty()) {
        data->added_candidates[static_cast<unsigned char>(added[i].content.front())].push_back(i);
      }
    }
    for (auto& bucket : data->added_candidates) {
      std::stable_sort(bucket.begin(), bucket.end(), [&](std::size_t a, std::size_t b) {
        return added[a].content.size() > added[b].content.size();
      });
    }
  }
  if (has_chatml) {
    data->is_chatml = true;
    data->im_start = require_id(tok, "<|im_start|>");
    data->im_end = require_id(tok, "<|im_end|>");
    if (const auto eot = tok.token_id(k_endoftext)) data->endoftext = *eot;
    if (const auto ts = tok.token_id("<think>")) data->think_start = *ts;
    if (const auto te = tok.token_id("</think>")) data->think_end = *te;
    if (const auto tcs = tok.token_id(k_tool_call_open)) data->tool_call_start = *tcs;
    if (const auto tce = tok.token_id(k_tool_call_close)) data->tool_call_end = *tce;
    data->stop_ids = {data->im_end};
    if (data->endoftext >= 0) data->stop_ids.insert(data->endoftext);
    if (data->think_start >= 0) data->content_kind[data->think_start] = 1;
    if (data->think_end >= 0) data->content_kind[data->think_end] = 2;
    data->close_thinking_token = data->think_end;
    std::vector<int32_t> chatml_fallback;
    if (data->think_end >= 0) chatml_fallback.push_back(data->think_end);
    CloseThinkingProbe probe = derive_close_thinking(*data, k_think_close, std::move(chatml_fallback));
    data->close_thinking_ids = std::move(probe.ids);
    data->close_thinking_from_template = probe.from_template;
    return ChatFormat(std::move(data));
  }
  data->message_model = require_id(tok, k_message_model);
  data->message_user = require_id(tok, k_message_user);
  data->message_system = require_id(tok, k_message_system);
  data->message_tool = require_id(tok, k_message_tool);
  data->content_text = require_id(tok, k_content_text);
  data->end_message = require_id(tok, k_end_message);
  data->end_sampling = require_id(tok, k_end_sampling);
  data->endoftext = require_id(tok, k_endoftext);
  data->stop_ids = {data->end_sampling, data->endoftext, data->message_user, data->message_system,
                    data->message_tool};
  data->content_kind = {{require_id(tok, k_content_thinking), 1},
                        {data->content_text, 2},
                        {require_id(tok, k_content_tool_error), 2},
                        {require_id(tok, k_content_invoke_tool_text), 2},
                        {require_id(tok, k_content_invoke_tool_json), 3}};
  data->close_thinking_token = data->content_text;
  CloseThinkingProbe ink_probe = derive_close_thinking(
      *data, k_content_text, {data->end_message, data->message_model, data->content_text});
  data->close_thinking_ids = std::move(ink_probe.ids);
  data->close_thinking_from_template = ink_probe.from_template;
  return ChatFormat(std::move(data));
}

ChatFormat ChatFormat::from_gguf(const gguf::File& file) {
  const auto tmpl = file.kv_string("tokenizer.chat_template");
  if (!tmpl || tmpl->empty()) throw std::invalid_argument("gguf: missing tokenizer.chat_template");
  return from_parts(Tokenizer::from_gguf(file), std::string(*tmpl));
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path) {
  if (std::filesystem::is_regular_file(model_path)) {
    const gguf::File file(model_path);
    return from_gguf(file);
  }
  const auto jinja_path = model_path / "chat_template.jinja";
  std::string tmpl;
  if (std::filesystem::exists(jinja_path)) {
    tmpl = os::read_text(jinja_path);
  } else if (const auto tok_cfg = model_path / "tokenizer_config.json"; std::filesystem::exists(tok_cfg)) {
    try {
      const Json cfg = Json::parse(os::read_text(tok_cfg));
      if (const Json* ct = get_field(cfg, "chat_template"); ct != nullptr && ct->is_string()) {
        tmpl = ct->get<std::string>();
      }
    } catch (const std::exception&) {
    }
  }
  return from_parts(Tokenizer::load(model_path), tmpl);
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }

void ChatFormat::note_generation(std::string_view prompt_text, std::span<const int32_t> prompt_ids,
                                 std::span<const int32_t> materialized_ids) const {
  if (prompt_text.empty() || materialized_ids.empty()) return;
  const Tokenizer& tok = data_->tokenizer;
  const std::size_t vocab = tok.vocab_size();
  for (const int32_t id : materialized_ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab) return;
  }
  std::string gen_bytes = tok.decode(materialized_ids);
  if (gen_bytes.empty()) return;

  bool drifted = false;
  if (!prompt_ids.empty() && !tok.is_added(prompt_ids.back())) {
    std::size_t tail_start = prompt_ids.size();
    bool tail_valid = true;
    while (tail_start > 0) {
      const int32_t prev = prompt_ids[tail_start - 1];
      if (prev < 0 || static_cast<std::size_t>(prev) >= vocab) {
        tail_valid = false;
        break;
      }
      if (tok.is_added(prev)) break;
      --tail_start;
    }
    if (tail_valid && tail_start < prompt_ids.size()) {
      const std::span<const int32_t> tail = prompt_ids.subspan(tail_start);
      std::string combined = tok.decode(tail);
      combined.append(gen_bytes);
      std::vector<int32_t> canonical;
      tok.encode_special(combined, canonical, nullptr, 0);
      if (canonical.size() != tail.size() + materialized_ids.size() ||
          !std::equal(tail.begin(), tail.end(), canonical.begin()) ||
          !std::equal(materialized_ids.begin(), materialized_ids.end(),
                      canonical.begin() + static_cast<std::ptrdiff_t>(tail.size()))) {
        drifted = true;
      }
    }
  }
  if (!drifted) {
    std::vector<int32_t> canonical;
    tok.encode_special(gen_bytes, canonical, nullptr, 0);
    drifted = canonical.size() != materialized_ids.size() ||
              !std::equal(materialized_ids.begin(), materialized_ids.end(), canonical.begin());
  }
  const std::size_t prefix_len = prompt_text.size();
  if (!drifted) {
    bool erased_stale = false;
    {
      std::lock_guard lock(data_->drift->mu);
      auto& entries = data_->drift->entries;
      if (!entries.empty()) {
        const uint64_t prefix_hash = math::fnv1a64(prompt_text);
        for (auto it = entries.begin(); it != entries.end();) {
          if ((*it)->prefix_byte_len == prefix_len && (*it)->prefix_hash == prefix_hash &&
              (*it)->gen_bytes == gen_bytes) {
            data_->drift->total_bytes -= (*it)->approx_bytes;
            it = entries.erase(it);
            erased_stale = true;
          } else {
            ++it;
          }
        }
      }
    }
    if (erased_stale) {
      std::lock_guard lock(data_->cache->mu);
      auto& rcache = data_->cache->entries;
      for (auto it = rcache.begin(); it != rcache.end();) {
        const std::string& t = (*it)->text;
        if (t.size() >= prefix_len + gen_bytes.size() &&
            t.compare(prefix_len, gen_bytes.size(), gen_bytes) == 0 &&
            t.compare(0, prefix_len, prompt_text) == 0) {
          it = rcache.erase(it);
        } else {
          ++it;
        }
      }
    }
    return;
  }

  const uint64_t prefix_hash = math::fnv1a64(prompt_text);
  const std::size_t approx =
      sizeof(detail::DriftMap::Entry) + gen_bytes.size() + materialized_ids.size() * sizeof(int32_t);
  if (approx <= detail::DriftMap::k_max_bytes) {
    auto d = std::make_shared<detail::DriftMap::Entry>();
    d->prefix_byte_len = prefix_len;
    d->prefix_hash = prefix_hash;
    d->gen_bytes = gen_bytes;
    d->materialized_ids.assign(materialized_ids.begin(), materialized_ids.end());
    d->approx_bytes = approx;
    std::lock_guard lock(data_->drift->mu);
    auto& entries = data_->drift->entries;
    for (auto it = entries.begin(); it != entries.end();) {
      if ((*it)->prefix_byte_len == prefix_len && (*it)->prefix_hash == prefix_hash &&
          (*it)->gen_bytes == gen_bytes) {
        data_->drift->total_bytes -= (*it)->approx_bytes;
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
    data_->drift->total_bytes += d->approx_bytes;
    entries.push_front(std::move(d));
    while (!entries.empty() && (entries.size() > detail::DriftMap::k_max_entries ||
                                data_->drift->total_bytes > detail::DriftMap::k_max_bytes)) {
      data_->drift->total_bytes -= entries.back()->approx_bytes;
      entries.pop_back();
    }
  }

  std::shared_ptr<detail::RenderCache::Entry> updated;
  if (!prompt_ids.empty() &&
      std::all_of(prompt_ids.begin(), prompt_ids.end(),
                  [vocab](int32_t id) { return id >= 0 && static_cast<std::size_t>(id) < vocab; })) {
    std::vector<TokenBoundary> boundaries;
    std::size_t byte_off = 0;
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
      const int32_t id = prompt_ids[i];
      byte_off += tok.token_bytes_view(id).size();
      if (tok.is_added(id)) boundaries.push_back(TokenBoundary{byte_off, i + 1});
    }
    if (byte_off == prompt_text.size()) {
      updated = std::make_shared<detail::RenderCache::Entry>();
      updated->text.reserve(prompt_text.size() + gen_bytes.size());
      updated->text.append(prompt_text);
      updated->text.append(gen_bytes);
      updated->ids.reserve(prompt_ids.size() + materialized_ids.size());
      updated->ids.assign(prompt_ids.begin(), prompt_ids.end());
      for (const int32_t id : materialized_ids) {
        byte_off += tok.token_bytes_view(id).size();
        updated->ids.push_back(id);
        if (tok.is_added(id)) {
          boundaries.push_back(TokenBoundary{byte_off, updated->ids.size()});
        }
      }
      updated->boundaries = std::move(boundaries);
      updated->drift_spans.emplace_back(prefix_len, prefix_len + gen_bytes.size());
    }
  }

  std::lock_guard lock(data_->cache->mu);
  auto& rcache = data_->cache->entries;
  for (auto it = rcache.begin(); it != rcache.end();) {
    const std::string& t = (*it)->text;
    if (t.size() >= prefix_len + gen_bytes.size() &&
        t.compare(prefix_len, gen_bytes.size(), gen_bytes) == 0 &&
        t.compare(0, prefix_len, prompt_text) == 0) {
      it = rcache.erase(it);
    } else {
      ++it;
    }
  }
  if (updated) {
    bool found_parent = false;
    for (const auto& e : rcache) {
      if (e->text == prompt_text) {
        found_parent = true;
        for (const auto& sp : e->drift_spans) updated->drift_spans.push_back(sp);
        std::sort(updated->drift_spans.begin(), updated->drift_spans.end());
        updated->drift_spans.erase(
            std::unique(updated->drift_spans.begin(), updated->drift_spans.end()),
            updated->drift_spans.end());
        break;
      }
    }
    if (found_parent) {
      rcache.push_front(std::move(updated));
      while (rcache.size() > detail::RenderCache::k_entries) rcache.pop_back();
    }
  }
}

std::vector<int32_t> ChatFormat::stop_ids() const {
  std::vector<int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

std::vector<int32_t> ChatFormat::no_thinking_prefill() const {
  if (data_->is_chatml) {
    if (data_->think_start >= 0 && data_->think_end >= 0) return {data_->think_start, data_->think_end};
    return {};
  }
  return {data_->message_model, data_->content_text};
}

std::vector<int32_t> ChatFormat::close_thinking_ids() const { return data_->close_thinking_ids; }

std::optional<int32_t> ChatFormat::close_thinking_token() const noexcept {
  if (data_->close_thinking_token < 0) return std::nullopt;
  return data_->close_thinking_token;
}

bool ChatFormat::close_thinking_from_template() const noexcept {
  return data_->close_thinking_from_template;
}

std::string ChatFormat::decode(std::span<const int32_t> ids) const { return data_->tokenizer.decode_lossy(ids); }

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools, const ChatOptions& options) const {
  Json msgs = normalize_messages_impl(messages, true);
  if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
  const Json effort = normalize_effort(options.reasoning_effort);

  Json context = Json::object();
  if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
    throw ChatError("chat template error: template kwargs must be an object");
  }
  if (options.template_kwargs.is_object()) {
    for (const auto& [key, value] : options.template_kwargs.items()) {
      if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
          key == "reasoning_effort" || key == "enable_thinking") {
        throw ChatError("chat template error: got multiple values for keyword argument '" + key + "'");
      }
      if (key == "chat_template" || key == "continue_final_message" || key == "sanitize_control_tokens" ||
          key == "return_assistant_tokens_mask") {
        throw ChatError("chat template error: chat_template_kwargs key '" + key + "' is not supported");
      }
      if (key == "documents" || key == "add_generation_prompt" || key == "padding" || key == "truncation" ||
          key == "max_length" || key == "return_tensors" || key == "return_dict" || key == "tokenizer_kwargs") {
        continue;
      }
      context[key] = value;
    }
  }
  Json tool_schemas = nullptr;
  if (tools.is_array() && !tools.empty()) {
    for (const Json& tool : tools) {
      if (!tool.is_object()) {
        throw ChatError(
            "chat template error: Tools should either be a JSON schema, or a callable function with type hints and "
            "a docstring suitable for auto-conversion to a schema.");
      }
    }
    tool_schemas = tools;
  }
  apply_tool_choice(options.tool_choice, tool_schemas, msgs);
  if (data_->is_chatml) normalize_chatml_content_parts(msgs);

  context["messages"] = std::move(msgs);
  context["tools"] = std::move(tool_schemas);
  context["documents"] = nullptr;
  context["add_generation_prompt"] = data_->is_chatml;
  const bool want_think = py::truthy(options.enable_thinking) && !effort_disables_thinking(effort);
  if (data_->is_chatml && data_->has_template) {
    if (data_->is_qwen4_effort) {
      const bool pass_et = options.enable_thinking_explicit || !py::truthy(options.enable_thinking);
      context["enable_thinking"] = pass_et ? Json(py::truthy(options.enable_thinking)) : Json(nullptr);
      context["reasoning_effort"] = map_qwen4_effort(effort);
    } else {
      context["enable_thinking"] = want_think;
      context["reasoning_effort"] = effort;
    }
  } else {
    context["reasoning_effort"] = effort;
  }

  RenderedPrompt prompt;
  prompt.thinking_enabled = want_think;
  if (data_->is_chatml) {
    if (data_->has_template) {
      try {
        prompt.text = data_->chat_template.render(context);
      } catch (const TemplateError& e) {
        throw ChatError(std::string("chat template error: ") + e.what());
      }
      const std::size_t last_turn = prompt.text.rfind("<|im_start|>");
      std::string_view gen_tail =
          last_turn == std::string::npos ? std::string_view(prompt.text)
                                         : std::string_view(prompt.text).substr(last_turn);
      while (!gen_tail.empty() && (gen_tail.back() == '\n' || gen_tail.back() == '\r')) {
        gen_tail.remove_suffix(1);
      }
      if (data_->think_start >= 0 && data_->think_end >= 0 && gen_tail.ends_with(k_think_close)) {
        prompt.prefill_ids = {data_->think_start, data_->think_end};
        prompt.thinking_enabled = false;
      } else if (data_->think_start >= 0 && gen_tail.ends_with(k_think_open)) {
        prompt.prefill_ids = {data_->think_start};
        prompt.thinking_enabled = true;
      }
    } else {
      prompt.text = render_chatml_fallback(*data_, context["messages"], context["tools"], effort,
                                           options, prompt.prefill_ids);
    }
    prompt.ids = encode_prompt(*data_, prompt.text);
    return prompt;
  }
  try {
    prompt.text = data_->chat_template.render(context);
  } catch (const TemplateError& e) {
    throw ChatError(std::string("chat template error: ") + e.what());
  }
  if (!py::truthy(options.enable_thinking)) {
    prompt.text += k_message_model;
    prompt.text += k_content_text;
    prompt.prefill_ids = no_thinking_prefill();
  }
  prompt.ids = encode_prompt(*data_, prompt.text);
  return prompt;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, StreamOptions options) const {
  StreamParser p(data_, std::move(options));
  std::vector<Delta> discard;
  for (const int32_t t : prefill_ids) p.feed(t, discard);
  p.num_tokens_ = 0;
  p.reasoning_tokens_ = 0;
  return p;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop,
                                std::function<std::string()> id_factory) const {
  StreamOptions options;
  options.stop = std::move(stop);
  options.id_factory = std::move(id_factory);
  return parser(prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop, std::function<std::string()> id_factory) const {
  StreamOptions options;
  options.stop = std::move(stop);
  options.id_factory = std::move(id_factory);
  return parse(ids, prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             StreamOptions options) const {
  options.accumulate = true;
  StreamParser p = parser(prefill_ids, std::move(options));
  std::vector<Delta> discard;
  for (const int32_t t : ids) {
    if (p.finished()) break;
    discard.clear();
    p.feed(t, discard);
  }
  discard.clear();
  p.finish(discard);
  return p.result();
}

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options)
    : fmt_(std::move(fmt)),
      new_id_(options.id_factory ? std::move(options.id_factory) : std::function<std::string()>(random_call_id)),
      tool_param_types_(std::move(options.tool_param_types)),
      accumulate_(options.accumulate),
      parse_think_tags_(options.parse_think_tags) {
  std::size_t longest = 1;
  bool any = false;
  for (auto& s : options.stop) {
    if (s.empty()) continue;
    const std::size_t n = uni::utf8_length(s);
    longest = any ? std::max(longest, n) : n;
    any = true;
    stop_.push_back(std::move(s));
  }
  hold_len_ = longest - 1;
  if (fmt_->is_chatml) {
    state_ = State::Body;
    kind_ = Kind::Text;
  }
}

Completion StreamParser::result() const {
  return Completion{reasoning_, content_, tool_calls_, finish_reason_, matched_stop_sequence_};
}

std::string StreamParser::decode_ids(std::span<const int32_t> ids) const { return fmt_->tokenizer.decode_lossy(ids); }

void StreamParser::feed(int32_t tok, std::vector<Delta>& out) {
  if (finished()) return;
  ++num_tokens_;
  const detail::FormatData& fmt = *fmt_;
  if (fmt.stop_ids.contains(tok)) {
    end_body(out);
    saw_stop_token_ = true;
    return;
  }
  if (fmt.is_chatml) {
    if (kind_ == Kind::ToolXml) {
      if (tok == fmt.tool_call_end) {
        const std::string tail = detok_flush();
        if (!tail.empty()) push_xml_tool_text(tail, out);
        if (stopped_by_string_) return;
        if (kind_ == Kind::ToolXml) {
          push_xml_tool_text(k_tool_call_close, out);
        }
        return;
      }
      if (fmt.tokenizer.is_special(tok)) {
        const std::string tail = detok_flush();
        if (!tail.empty()) push_xml_tool_text(tail, out);
        if (stopped_by_string_) return;
        const std::string_view sv = fmt.tokenizer.token_bytes_view(tok);
        if (!sv.empty()) {
          if (kind_ == Kind::ToolXml) {
            push_xml_tool_text(sv, out);
          } else {
            route(sv, out);
          }
        }
        return;
      }
      const std::string text = detok_push(tok);
      if (!text.empty()) push_xml_tool_text(text, out);
      return;
    }
    if (tok == fmt.tool_call_start) {
      if (kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_)) {
        ++reasoning_tokens_;
        const std::string tail = detok_flush();
        if (!tail.empty()) emit_reasoning(tail, out);
        emit_reasoning(k_tool_call_open, out);
        return;
      }
      enter_xml_tool(out);
      return;
    }
    if (tok == fmt.tool_call_end) {
      if (kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_)) {
        ++reasoning_tokens_;
        const std::string tail = detok_flush();
        if (!tail.empty()) emit_reasoning(tail, out);
        emit_reasoning(k_tool_call_close, out);
      }
      return;
    }
  }
  if (const auto kind = fmt.content_kind.find(tok); kind != fmt.content_kind.end()) {
    if (state_ == State::Body) {
      end_body(out);
    } else if (state_ == State::Header) {
      header_ = decode_ids(header_ids_);
    } else {
      header_.clear();
    }
    header_ids_.clear();
    begin_body(static_cast<Kind>(kind->second));
    return;
  }
  if (fmt.tokenizer.is_special(tok)) {
    if (tok == fmt.message_model) {
      end_body(out);
      state_ = State::Header;
      header_ids_.clear();
    } else if (tok == fmt.end_message) {
      end_body(out);
      state_ = State::Outside;
    }
    return;
  }
  if (state_ == State::Header) {
    if (header_ids_.size() < k_max_header_tokens) header_ids_.push_back(tok);
  } else if (state_ == State::Body) {
    const bool in_reasoning =
        kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_);
    if (in_reasoning) ++reasoning_tokens_;
    const std::string text = detok_push(tok);
    if (!text.empty()) route(text, out);
  }
}

std::vector<Delta> StreamParser::feed(int32_t tok) {
  std::vector<Delta> out;
  feed(tok, out);
  return out;
}

void StreamParser::finish(std::vector<Delta>& out) {
  if (finish_reason_) return;
  if (!(saw_stop_token_ || stopped_by_string_)) end_body(out);
  if (stopped_by_string_) {
    finish_reason_ = "stop";
  } else if (saw_stop_token_) {
    finish_reason_ = tool_call_count_ == 0 ? "stop" : "tool_calls";
  } else {
    finish_reason_ = "length";
  }
}

std::vector<Delta> StreamParser::finish() {
  std::vector<Delta> out;
  finish(out);
  return out;
}

std::string StreamParser::detok_push(int32_t tok) {
  const std::string_view bytes = fmt_->tokenizer.token_bytes_view(tok);
  if (bytes.empty()) return {};
  if (pending_utf8_.empty() && uni::is_valid_utf8(bytes) && !bytes.ends_with(k_replacement)) {
    return std::string(bytes);
  }
  pending_utf8_.append(bytes);
  std::string decoded = uni::utf8_lossy(pending_utf8_);
  if (!decoded.empty() && !decoded.ends_with(k_replacement)) {
    pending_utf8_.clear();
    return decoded;
  }
  if (pending_utf8_.size() > k_max_pending_utf8_bytes) {
    const std::size_t cut = pending_utf8_.size() - 3;
    std::string flushed = uni::utf8_lossy(std::string_view(pending_utf8_).substr(0, cut));
    pending_utf8_.erase(0, cut);
    return flushed;
  }
  return {};
}

std::string StreamParser::detok_flush() {
  if (pending_utf8_.empty()) return {};
  std::string out = uni::utf8_lossy(pending_utf8_);
  pending_utf8_.clear();
  return out;
}

void StreamParser::begin_body(Kind kind) {
  state_ = State::Body;
  kind_ = kind;
  in_think_tag_ = false;
  tag_buf_.clear();
  tool_tag_buf_.clear();
  if (kind == Kind::ToolJson) {
    tool_ = ToolState{};
    tool_->index = tool_call_count_;
    tool_->id = new_id_();
    tool_->header = std::string(uni::py_strip(header_));
  } else if (kind == Kind::ToolXml) {
    xml_tool_.reset();
  }
}

void StreamParser::end_body(std::vector<Delta>& out) {
  if (state_ != State::Body) {
    if (state_ == State::Header) state_ = State::Outside;
    return;
  }
  const std::string tail = detok_flush();
  if (!tail.empty()) {
    if (kind_ == Kind::ToolXml) {
      push_xml_tool_text(tail, out);
    } else {
      route(tail, out);
    }
  }
  if (stopped_by_string_) return;
  while ((!pending_route_.empty() || kind_ == Kind::ToolXml) && !stopped_by_string_) {
    if (!pending_route_.empty()) {
      std::string chunk = std::move(pending_route_.front());
      pending_route_.erase(pending_route_.begin());
      if (!chunk.empty()) route(chunk, out);
    } else {
      flush_xml_tool_block(out);
    }
  }
  if (stopped_by_string_) return;
  if (kind_ == Kind::Text) {
    flush_think_tag_buf(out);
    while ((!pending_route_.empty() || kind_ == Kind::ToolXml) && !stopped_by_string_) {
      if (!pending_route_.empty()) {
        std::string chunk = std::move(pending_route_.front());
        pending_route_.erase(pending_route_.begin());
        if (!chunk.empty()) route(chunk, out);
      } else {
        flush_xml_tool_block(out);
      }
    }
    if (fmt_->is_chatml && !stopped_by_string_) {
      if (!tool_tag_buf_.empty()) {
        std::string leftover = std::move(tool_tag_buf_);
        tool_tag_buf_.clear();
        push_chatml_plain(leftover, out);
      }
      if (!stopped_by_string_ && !ws_buf_.empty()) {
        std::string ws = std::move(ws_buf_);
        ws_buf_.clear();
        if (tool_call_count_ == 0) push_text(ws, out);
      }
    }
    if (!stopped_by_string_ && !hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
  } else if (kind_ == Kind::ToolJson && tool_) {
    close_tool(out);
  }
  in_think_tag_ = false;
  state_ = State::Outside;
  kind_ = Kind::None;
}

void StreamParser::drain_pending_route(std::vector<Delta>& out) {
  if (draining_route_) return;
  draining_route_ = true;
  while (!pending_route_.empty() && !stopped_by_string_) {
    std::string chunk = std::move(pending_route_.front());
    pending_route_.erase(pending_route_.begin());
    if (!chunk.empty()) route(chunk, out);
  }
  if (stopped_by_string_) pending_route_.clear();
  draining_route_ = false;
}

void StreamParser::route(std::string_view text, std::vector<Delta>& out) {
  if (kind_ == Kind::Thinking) {
    emit_reasoning(text, out);
  } else if (kind_ == Kind::Text) {
    if (parse_think_tags_) {
      push_think_tagged(text, out);
    } else {
      push_body_text(text, out);
    }
  } else if (kind_ == Kind::ToolJson) {
    push_tool_text(text, out);
  } else if (kind_ == Kind::ToolXml) {
    push_xml_tool_text(text, out);
  }
  if (!draining_route_ && !pending_route_.empty()) drain_pending_route(out);
}

void StreamParser::push_body_text(std::string_view text, std::vector<Delta>& out) {
  if (fmt_->is_chatml) {
    push_chatml_text(text, out);
  } else {
    push_text(text, out);
  }
}

void StreamParser::push_chatml_plain(std::string_view text, std::vector<Delta>& out) {
  if (text.empty() || stopped_by_string_) return;
  if (!content_emitted_ || !ws_buf_.empty() || after_tool_call_) {
    std::size_t ws_end = 0;
    while (ws_end < text.size() && is_ascii_ws(text[ws_end])) ++ws_end;
    if (ws_end == text.size()) {
      ws_buf_.append(text);
      if (!stop_.empty()) {
        for (const std::string& s : stop_) {
          if (ws_buf_.find(s) != std::string::npos) {
            std::string ws = std::move(ws_buf_);
            ws_buf_.clear();
            push_text(ws, out);
            return;
          }
        }
      }
      return;
    }
    if (ws_end > 0) {
      ws_buf_.append(text.substr(0, ws_end));
      text.remove_prefix(ws_end);
      if (!stop_.empty()) {
        for (const std::string& s : stop_) {
          if (ws_buf_.find(s) != std::string::npos) {
            std::string ws = std::move(ws_buf_);
            ws_buf_.clear();
            content_emitted_ = true;
            after_tool_call_ = false;
            push_text(ws, out);
            if (!stopped_by_string_) push_text(text, out);
            return;
          }
        }
      }
    }
    std::string combined;
    if (!ws_buf_.empty()) {
      if (tool_call_count_ == 0 || content_emitted_) {
        combined = std::move(ws_buf_);
      }
      ws_buf_.clear();
    }
    combined.append(text);
    content_emitted_ = true;
    after_tool_call_ = false;
    push_text(combined, out);
    return;
  }
  push_text(text, out);
}

void StreamParser::push_chatml_text(std::string_view text, std::vector<Delta>& out) {
  tool_tag_buf_.append(text);
  std::size_t pos = 0;
  while (pos < tool_tag_buf_.size() && !stopped_by_string_) {
    const std::string_view rem(tool_tag_buf_.data() + pos, tool_tag_buf_.size() - pos);
    const std::size_t hit = rem.find(k_tool_call_open);
    if (hit != std::string_view::npos) {
      if (hit > 0) push_chatml_plain(rem.substr(0, hit), out);
      if (stopped_by_string_) break;
      ws_buf_.clear();
      if (!hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      std::string after(rem.substr(hit + k_tool_call_open.size()));
      tool_tag_buf_.clear();
      state_ = State::Body;
      kind_ = Kind::ToolXml;
      xml_tool_.reset();
      if (!after.empty()) {
        pending_route_.insert(pending_route_.begin(), std::move(after));
        if (!draining_route_) drain_pending_route(out);
      }
      return;
    }
    const std::size_t hold_tag = partial_tag_suffix(rem, k_tool_call_open);
    const std::size_t safe = rem.size() - hold_tag;
    if (safe > 0) {
      push_chatml_plain(rem.substr(0, safe), out);
      pos += safe;
    }
    break;
  }
  tool_tag_buf_.erase(0, pos);
}

void StreamParser::enter_xml_tool(std::vector<Delta>& out) {
  if (state_ == State::Body && kind_ == Kind::Text) {
    const std::string tail = detok_flush();
    if (!tail.empty()) route(tail, out);
    if (kind_ == Kind::ToolXml || stopped_by_string_) return;
    if (parse_think_tags_ && !tag_buf_.empty()) flush_think_tag_buf(out);
    if (kind_ == Kind::ToolXml || stopped_by_string_) return;
    if (!tool_tag_buf_.empty()) {
      std::string leftover = std::move(tool_tag_buf_);
      tool_tag_buf_.clear();
      push_chatml_plain(leftover, out);
    }
    if (stopped_by_string_) return;
    ws_buf_.clear();
    if (!hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
  }
  state_ = State::Body;
  kind_ = Kind::ToolXml;
  xml_tool_.reset();
}

void StreamParser::push_xml_tool_text(std::string_view text, std::vector<Delta>& out) {
  if (stopped_by_string_) return;
  const std::size_t prev_buf_len = xml_tool_.buf.size();
  const std::size_t prev_raw_len = xml_tool_.raw_backup.size();
  xml_tool_.buf.append(text);
  if (!xml_tool_.has_any_invoke) xml_tool_.raw_backup.append(text);

  if (!stop_.empty()) {
    const std::string& hay = xml_tool_.has_any_invoke ? xml_tool_.buf : xml_tool_.raw_backup;
    const std::size_t prev_len = xml_tool_.has_any_invoke ? prev_buf_len : prev_raw_len;
    std::size_t stop_pos = std::string::npos;
    const std::string* matched = nullptr;
    for (const std::string& s : stop_) {
      if (s.empty()) continue;
      const std::size_t scan = prev_len > s.size() ? (prev_len - s.size() + 1u) : 0u;
      const std::size_t hit = hay.find(s, scan);
      if (hit != std::string::npos && hit < stop_pos) {
        stop_pos = hit;
        matched = &s;
      }
    }
    if (stop_pos != std::string::npos) {
      if (!xml_tool_.has_any_invoke) {
        xml_tool_.raw_backup.resize(stop_pos);
        xml_tool_.buf = xml_tool_.raw_backup;
        xml_tool_.phase = XmlToolState::Phase::open;
        xml_tool_.scan.reset();
      } else {
        xml_tool_.buf.resize(stop_pos);
      }
      pending_route_.clear();
      while ((!pending_route_.empty() || kind_ == Kind::ToolXml) && !stopped_by_string_) {
        if (!pending_route_.empty()) {
          std::string chunk = std::move(pending_route_.front());
          pending_route_.erase(pending_route_.begin());
          if (!chunk.empty()) route(chunk, out);
        } else {
          flush_xml_tool_block(out);
        }
      }
      if (!stopped_by_string_ && kind_ == Kind::Text) {
        if (!tool_tag_buf_.empty()) {
          std::string leftover = std::move(tool_tag_buf_);
          tool_tag_buf_.clear();
          push_chatml_plain(leftover, out);
        }
        if (!stopped_by_string_ && !ws_buf_.empty()) {
          std::string ws = std::move(ws_buf_);
          ws_buf_.clear();
          if (tool_call_count_ == 0) push_text(ws, out);
        }
      }
      if (!hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      stopped_by_string_ = true;
      if (matched != nullptr) matched_stop_sequence_ = *matched;
      state_ = State::Body;
      kind_ = Kind::Text;
      return;
    }
  }

  std::vector<ParsedToolCall> calls;
  XmlToolFeedResult res = drive_xml_tool(xml_tool_, false, tool_param_types_, calls);
  if (!calls.empty()) {
    for (const ParsedToolCall& tc : calls) {
      emit_parsed_tool_call(tc.name, tc.arguments, out);
    }
    after_tool_call_ = true;
    if (!content_emitted_) ws_buf_.clear();
  }
  if (res.closed) {
    std::string fallback;
    if (!xml_tool_.emitted_any_call && !xml_tool_.raw_backup.empty()) {
      const std::size_t suffix_len = res.remainder.size() + k_tool_call_close.size();
      const std::size_t raw_len =
          xml_tool_.raw_backup.size() > suffix_len ? (xml_tool_.raw_backup.size() - suffix_len) : 0u;
      if (raw_len > 0) {
        fallback.reserve(k_tool_call_open.size() + raw_len + k_tool_call_close.size());
        fallback.append(k_tool_call_open);
        fallback.append(xml_tool_.raw_backup.data(), raw_len);
        fallback.append(k_tool_call_close);
      }
    }
    xml_tool_.reset();
    state_ = State::Body;
    kind_ = Kind::Text;
    if (!fallback.empty() && !stopped_by_string_) push_chatml_plain(fallback, out);
    if (!res.remainder.empty() && !stopped_by_string_) {
      pending_route_.insert(pending_route_.begin(), std::move(res.remainder));
      if (!draining_route_) drain_pending_route(out);
    }
    return;
  }

  if (!xml_tool_.has_any_invoke && xml_tool_.raw_backup.size() > k_max_xml_tool_bytes) {
    std::string raw;
    raw.reserve(k_tool_call_open.size() + xml_tool_.raw_backup.size());
    raw.append(k_tool_call_open);
    raw.append(xml_tool_.raw_backup);
    xml_tool_.reset();
    xml_tool_.buf.shrink_to_fit();
    xml_tool_.raw_backup.shrink_to_fit();
    state_ = State::Body;
    kind_ = Kind::Text;
    push_chatml_plain(raw, out);
    return;
  }
  if (xml_tool_.has_any_invoke && xml_tool_.buf.size() > k_max_xml_value_bytes) {
    flush_xml_tool_block(out);
  }
}

void StreamParser::emit_parsed_tool_call(std::string_view name, std::string_view arguments,
                                         std::vector<Delta>& out) {
  if (name.empty()) return;
  const int index = tool_call_count_++;
  const std::string id = new_id_();
  if (accumulate_) tool_calls_.push_back(ToolCall{id, std::string(name), std::string(arguments)});
  out.push_back(
      Delta{.tool_call = ToolCallDelta{index, id, std::string(name), std::string(arguments)}});
}

void StreamParser::flush_xml_tool_block(std::vector<Delta>& out) {
  std::vector<ParsedToolCall> calls;
  XmlToolFeedResult res = flush_xml_tool(xml_tool_, tool_param_types_, calls);
  if (!calls.empty()) {
    for (const ParsedToolCall& tc : calls) {
      emit_parsed_tool_call(tc.name, tc.arguments, out);
    }
    after_tool_call_ = true;
    if (!content_emitted_) ws_buf_.clear();
  }
  std::string fallback;
  if (!xml_tool_.emitted_any_call && !xml_tool_.raw_backup.empty()) {
    if (res.closed) {
      const std::size_t suffix_len = res.remainder.size() + k_tool_call_close.size();
      const std::size_t raw_len =
          xml_tool_.raw_backup.size() > suffix_len ? (xml_tool_.raw_backup.size() - suffix_len) : 0u;
      if (raw_len > 0) {
        fallback.reserve(k_tool_call_open.size() + raw_len + k_tool_call_close.size());
        fallback.append(k_tool_call_open);
        fallback.append(xml_tool_.raw_backup.data(), raw_len);
        fallback.append(k_tool_call_close);
      }
    } else {
      fallback.reserve(k_tool_call_open.size() + xml_tool_.raw_backup.size());
      fallback.append(k_tool_call_open);
      fallback.append(xml_tool_.raw_backup);
    }
  }
  xml_tool_.reset();
  state_ = State::Body;
  kind_ = Kind::Text;
  if (!fallback.empty() && !stopped_by_string_) push_chatml_plain(fallback, out);
  if (!res.remainder.empty() && !stopped_by_string_) {
    pending_route_.insert(pending_route_.begin(), std::move(res.remainder));
    if (!draining_route_) drain_pending_route(out);
  }
}

void StreamParser::emit_reasoning(std::string_view text, std::vector<Delta>& out) {
  if (text.empty()) return;
  if (accumulate_) reasoning_ += text;
  out.push_back(Delta{.reasoning_content = std::string(text)});
}

void StreamParser::emit_content(std::string_view text, std::vector<Delta>& out) {
  if (text.empty()) return;
  if (accumulate_) content_ += text;
  out.push_back(Delta{.content = std::string(text)});
}

void StreamParser::push_text(std::string_view text, std::vector<Delta>& out) {
  if (stop_.empty()) {
    emit_content(text, out);
    return;
  }
  hold_.append(text);
  std::size_t first = std::string::npos;
  const std::string* matched = nullptr;
  for (const std::string& s : stop_) {
    const std::size_t hit = hold_.find(s);
    if (hit < first) {
      first = hit;
      matched = &s;
    }
  }
  if (first != std::string::npos) {
    emit_content(std::string_view(hold_).substr(0, first), out);
    hold_.clear();
    stopped_by_string_ = true;
    if (matched != nullptr) matched_stop_sequence_ = *matched;
    return;
  }
  const std::size_t len = uni::utf8_length(hold_);
  const std::size_t keep = std::min(hold_len_, len);
  const std::size_t cut = uni::utf8_offset(hold_, len - keep);
  emit_content(std::string_view(hold_).substr(0, cut), out);
  hold_.erase(0, cut);
}

void StreamParser::push_think_tagged(std::string_view text, std::vector<Delta>& out) {
  tag_buf_.append(text);
  std::size_t pos = 0;
  while (pos < tag_buf_.size() && !stopped_by_string_) {
    const std::string_view rem(tag_buf_.data() + pos, tag_buf_.size() - pos);
    const std::string_view target = in_think_tag_ ? k_think_close : k_think_open;
    const std::size_t hit = rem.find(target);
    if (hit != std::string_view::npos) {
      if (hit > 0) {
        if (in_think_tag_) {
          emit_reasoning(rem.substr(0, hit), out);
        } else {
          push_body_text(rem.substr(0, hit), out);
        }
      }
      if (stopped_by_string_) break;
      if (!in_think_tag_ && !hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      in_think_tag_ = !in_think_tag_;
      pos += hit + target.size();
      continue;
    }
    const std::size_t hold_tag = partial_tag_suffix(rem, target);
    const std::size_t safe = rem.size() - hold_tag;
    if (safe > 0) {
      if (in_think_tag_) {
        emit_reasoning(rem.substr(0, safe), out);
      } else {
        push_body_text(rem.substr(0, safe), out);
      }
      pos += safe;
    }
    break;
  }
  tag_buf_.erase(0, pos);
}

void StreamParser::flush_think_tag_buf(std::vector<Delta>& out) {
  if (tag_buf_.empty()) return;
  const std::string leftover = std::move(tag_buf_);
  tag_buf_.clear();
  if (in_think_tag_) {
    emit_reasoning(leftover, out);
  } else {
    push_body_text(leftover, out);
  }
}

void StreamParser::announce_tool(ToolState& t, std::vector<Delta>& out) {
  ++tool_call_count_;
  if (accumulate_) tool_calls_.push_back(ToolCall{t.id, t.name.value_or(""), ""});
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, t.id, t.name, ""}});
}

void StreamParser::emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out) {
  if (args.empty()) return;
  if (accumulate_) tool_calls_[static_cast<std::size_t>(t.index)].arguments += args;
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, std::nullopt, std::nullopt, std::string(args)}});
}

void StreamParser::flush_pending_args(ToolState& t, std::vector<Delta>& out) {
  const std::size_t emit_len = args_emit_len(t.pending_args);
  if (emit_len > 0) {
    emit_tool_args(t, std::string_view(t.pending_args).substr(0, emit_len), out);
    t.pending_args.erase(0, emit_len);
  }
}

void StreamParser::push_tool_text(std::string_view text, std::vector<Delta>& out) {
  ToolState& t = *tool_;
  if (!t.prefix_matched) {
    t.prefix_buf.append(text);
    const auto m = match_tool_prefix(t.prefix_buf);
    if (!m) return;
    std::string name;
    try {
      const Json loaded = py::json_loads(m->name_literal);
      name = loaded.is_string() ? loaded.get<std::string>() : std::string();
    } catch (const py::JsonDecodeError&) {
      name.clear();
    }
    if (name.empty()) name = t.header;
    t.name = name;
    if (name.empty()) return;
    t.prefix_matched = true;
    t.pending_args.assign(t.prefix_buf, m->end, std::string::npos);
    t.prefix_buf.clear();
    t.prefix_buf.shrink_to_fit();
    announce_tool(t, out);
    flush_pending_args(t, out);
    return;
  }
  t.pending_args.append(text);
  flush_pending_args(t, out);
}

void StreamParser::close_tool(std::vector<Delta>& out) {
  ToolState t = std::move(*tool_);
  tool_.reset();
  if (t.prefix_matched) {
    flush_pending_args(t, out);
    return;
  }
  std::string name = t.header;
  std::string arguments(uni::py_strip(t.prefix_buf));
  std::optional<Json> obj;
  try {
    obj = py::json_loads(t.prefix_buf);
  } catch (const py::JsonDecodeError&) {
    obj.reset();
  }
  if (obj && obj->is_object()) {
    const Json* n = get_field(*obj, "name");
    if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) name = n->get<std::string>();
    const Json* args = get_field(*obj, "args");
    arguments = py::json_dumps(args != nullptr ? *args : Json::object());
  }
  if (name.empty()) return;
  t.name = name;
  announce_tool(t, out);
  emit_tool_args(t, arguments, out);
}

}  // namespace seppia::text
