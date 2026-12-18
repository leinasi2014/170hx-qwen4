// Adapted from ggml-org/llama.cpp (MIT, commit 845648f8) and ashhart/TensorFold (Apache-2.0, commit 2aa23fad).

#include "serve/responses.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

const Json* find_non_null(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it == obj.end() || it->is_null() ? nullptr : &*it;
}

const std::string* find_string(const Json& obj, const char* key) {
    const Json* v = find_non_null(obj, key);
    return v && v->is_string() ? &v->get_ref<const std::string&>() : nullptr;
}

int64_t require_positive_int(const Json& v, const char* key, const char* param) {
    if (v.is_boolean() || !v.is_number() ||
        (v.is_number_float() && std::trunc(v.get<double>()) != v.get<double>())) {
        throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
    }
    int64_t n = 0;
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u == 0 || u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
        }
        n = static_cast<int64_t>(u);
    } else if (v.is_number_integer()) {
        n = v.get<int64_t>();
    } else {
        const double d = v.get<double>();
        if (!std::isfinite(d) || d <= 0.0 || d >= 9.2233720368547758e18) {
            throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
        }
        n = static_cast<int64_t>(d);
    }
    if (n <= 0) throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
    return n;
}

std::string function_call_item_id(std::string_view call_id) {
    constexpr std::string_view k_call = "call_";
    if (call_id.starts_with(k_call) && call_id.size() > k_call.size()) {
        return "fc_" + std::string(call_id.substr(k_call.size()));
    }
    if (call_id.empty()) return "fc_" + random_hex32();
    return "fc_" + std::string(call_id);
}

Json convert_message_content(const Json* content) {
    if (!content) return "";
    if (content->is_string()) return *content;
    if (!content->is_array()) {
        throw BadRequest("message content must be a string or an array of content parts", "input");
    }
    std::string text_joined;
    Json parts = Json::array();
    bool has_image = false;
    for (const Json& part : *content) {
        if (!part.is_object()) {
            throw BadRequest("content parts must be objects", "input");
        }
        const std::string* ptype = find_string(part, "type");
        if (!ptype) throw BadRequest("content part missing 'type'", "input");
        if (*ptype == "input_text" || *ptype == "output_text" || *ptype == "text") {
            const std::string* t = find_string(part, "text");
            if (!t) throw BadRequest("text content part requires string 'text'", "input");
            text_joined.append(*t);
            parts.push_back(Json{{"type", "text"}, {"text", *t}});
        } else if (*ptype == "refusal") {
            const std::string* r = find_string(part, "refusal");
            if (!r) r = find_string(part, "text");
            if (!r) throw BadRequest("refusal content part requires string 'refusal'", "input");
            text_joined.append(*r);
            parts.push_back(Json{{"type", "text"}, {"text", *r}});
        } else if (*ptype == "input_image") {
            const Json* img = find_non_null(part, "image_url");
            std::string url;
            if (img && img->is_string()) {
                url = img->get<std::string>();
            } else if (img && img->is_object()) {
                const std::string* nested = find_string(*img, "url");
                if (nested) url = *nested;
            }
            if (url.empty()) {
                throw BadRequest("input_image requires 'image_url'", "input");
            }
            Json url_obj{{"url", std::move(url)}};
            if (const Json* detail = find_non_null(part, "detail")) url_obj["detail"] = *detail;
            parts.push_back(Json{{"type", "image_url"}, {"image_url", std::move(url_obj)}});
            has_image = true;
        } else {
            throw BadRequest("unsupported content part type '" + *ptype + "'", "input");
        }
    }
    return has_image ? std::move(parts) : Json(std::move(text_joined));
}

Json convert_function_output(const Json* output) {
    if (!output) return "";
    if (output->is_string()) return *output;
    if (!output->is_array()) {
        throw BadRequest("function_call_output.output must be a string or an array of parts",
                         "input");
    }
    return convert_message_content(output);
}

Json responses_usage_json(int prompt_tokens, int completion_tokens, int cached_tokens,
                          int reasoning_tokens) {
    const int cached = std::clamp(cached_tokens, 0, std::max(0, prompt_tokens));
    const int thought = std::clamp(reasoning_tokens, 0, std::max(0, completion_tokens));
    return Json{
        {"input_tokens", prompt_tokens},
        {"input_tokens_details", {{"cached_tokens", cached}}},
        {"output_tokens", completion_tokens},
        {"output_tokens_details", {{"reasoning_tokens", thought}}},
        {"total_tokens", prompt_tokens + completion_tokens},
    };
}

}  // namespace

ResponsesStore::ResponsesStore(std::size_t max_entries, std::size_t max_bytes)
    : max_entries_(std::max<std::size_t>(1, max_entries)),
      max_bytes_(std::max<std::size_t>(4096, max_bytes)) {}

void ResponsesStore::put(StoredResponse entry) {
    if (entry.approx_bytes == 0) {
        std::size_t bytes = entry.id.size() + entry.model.size() + dump(entry.response_json).size();
        for (const Json& m : entry.messages_history) bytes += dump(m).size();
        entry.approx_bytes = std::max<std::size_t>(bytes, sizeof(StoredResponse));
    }
    if (entry.approx_bytes > max_bytes_) return;

    std::lock_guard lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id == entry.id) {
            total_bytes_ -= it->approx_bytes;
            entries_.erase(it);
            break;
        }
    }
    total_bytes_ += entry.approx_bytes;
    entries_.push_front(std::move(entry));
    while (!entries_.empty() && (entries_.size() > max_entries_ || total_bytes_ > max_bytes_)) {
        total_bytes_ -= entries_.back().approx_bytes;
        entries_.pop_back();
    }
}

std::optional<StoredResponse> ResponsesStore::get(std::string_view id) {
    std::lock_guard lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id == id) {
            StoredResponse copy = *it;
            if (it != entries_.begin()) {
                StoredResponse moved = std::move(*it);
                entries_.erase(it);
                entries_.push_front(std::move(moved));
            }
            return copy;
        }
    }
    return std::nullopt;
}

bool ResponsesStore::erase(std::string_view id) {
    std::lock_guard lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id == id) {
            total_bytes_ -= it->approx_bytes;
            entries_.erase(it);
            return true;
        }
    }
    return false;
}

std::size_t ResponsesStore::size() const {
    std::lock_guard lock(mu_);
    return entries_.size();
}

std::vector<Json> responses_items_to_messages(const Json& items) {
    if (!items.is_array()) {
        throw BadRequest("'input' items must be an array", "input");
    }
    std::vector<Json> out;
    std::string pending_thought;

    auto flush_thought_into = [&](Json& assistant_msg) {
        if (pending_thought.empty()) return;
        if (assistant_msg.contains("reasoning_content") && assistant_msg["reasoning_content"].is_string()) {
            assistant_msg["reasoning_content"].get_ref<std::string&>().append(pending_thought);
        } else {
            assistant_msg["reasoning_content"] = pending_thought;
        }
        pending_thought.clear();
    };

    auto flush_orphan_thought = [&] {
        if (pending_thought.empty()) return;
        out.push_back(Json{
            {"role", "assistant"},
            {"content", ""},
            {"reasoning_content", std::exchange(pending_thought, {})},
        });
    };

    for (const Json& item : items) {
        if (!item.is_object()) throw BadRequest("each input item must be an object", "input");
        std::string kind;
        if (const std::string* t = find_string(item, "type")) {
            kind = *t;
        } else if (find_string(item, "role") != nullptr) {
            kind = "message";
        }

        if (kind == "message") {
            const std::string* role = find_string(item, "role");
            if (!role || (*role != "user" && *role != "assistant" && *role != "system" &&
                          *role != "developer")) {
                throw BadRequest("message role must be 'user', 'assistant', 'system', or 'developer'",
                                 "input");
            }
            if (*role != "assistant") flush_orphan_thought();
            Json msg = Json::object();
            msg["role"] = *role;
            msg["content"] = convert_message_content(find_non_null(item, "content"));
            if (*role == "assistant") flush_thought_into(msg);
            out.push_back(std::move(msg));
        } else if (kind == "reasoning") {
            std::string extracted;
            if (const Json* c = find_non_null(item, "content")) {
                if (!c->is_array()) {
                    throw BadRequest("reasoning.content must be an array", "input");
                }
                for (const Json& part : *c) {
                    if (!part.is_object()) {
                        throw BadRequest("reasoning content parts must be objects", "input");
                    }
                    if (const std::string* pt = find_string(part, "type")) {
                        if (*pt != "reasoning_text" && *pt != "text") {
                            throw BadRequest("reasoning content part type must be 'reasoning_text' or 'text'",
                                             "input");
                        }
                    }
                    const std::string* t = find_string(part, "text");
                    if (!t) throw BadRequest("reasoning content part requires string 'text'", "input");
                    extracted.append(*t);
                }
            }
            if (extracted.empty()) {
                if (const Json* sum = find_non_null(item, "summary"); sum && sum->is_array()) {
                    for (const Json& part : *sum) {
                        if (part.is_object()) {
                            if (const std::string* t = find_string(part, "text")) extracted.append(*t);
                        }
                    }
                }
            }
            if (extracted.empty() && item.contains("encrypted_content") &&
                truthy(item["encrypted_content"])) {
                throw BadRequest("encrypted reasoning is not supported without plaintext content",
                                 "input");
            }
            pending_thought.append(extracted);
        } else if (kind == "function_call") {
            const std::string* call_id = find_string(item, "call_id");
            const std::string* name = find_string(item, "name");
            if (!call_id || call_id->empty() || !name || name->empty()) {
                throw BadRequest("function_call item requires non-empty 'call_id' and 'name'",
                                 "input");
            }
            std::string args = "{}";
            if (const Json* a = find_non_null(item, "arguments")) {
                if (!a->is_string()) {
                    throw BadRequest("function_call.arguments must be a string", "input");
                }
                if (!a->get_ref<const std::string&>().empty()) args = a->get<std::string>();
            }
            Json tc{
                {"id", *call_id},
                {"type", "function"},
                {"function", {{"name", *name}, {"arguments", std::move(args)}}},
            };
            if (out.empty() || out.back().value("role", "") != "assistant") {
                out.push_back(Json{{"role", "assistant"}, {"content", ""}});
            }
            Json& last = out.back();
            flush_thought_into(last);
            if (!last.contains("tool_calls") || !last["tool_calls"].is_array()) {
                last["tool_calls"] = Json::array();
            }
            last["tool_calls"].push_back(std::move(tc));
        } else if (kind == "function_call_output") {
            const std::string* call_id = find_string(item, "call_id");
            if (!call_id || call_id->empty()) {
                throw BadRequest("function_call_output item requires non-empty 'call_id'", "input");
            }
            flush_orphan_thought();
            out.push_back(Json{
                {"role", "tool"},
                {"tool_call_id", *call_id},
                {"content", convert_function_output(find_non_null(item, "output"))},
            });
        } else {
            throw BadRequest("unsupported input item type '" + kind + "'", "input");
        }
    }

    if (!pending_thought.empty()) {
        if (out.empty() || out.back().value("role", "") != "assistant") {
            out.push_back(Json{{"role", "assistant"}, {"content", ""}});
        }
        flush_thought_into(out.back());
    }
    return out;
}

TranslatedResponses convert_responses_to_oai(const Json& body, ResponsesStore& store,
                                             bool count_only) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    if (const Json* trunc = find_non_null(body, "truncation")) {
        if (!trunc->is_string() || *trunc != "disabled") {
            throw BadRequest("truncation must be 'disabled'", "truncation");
        }
    }

    const Json* instructions_field = find_non_null(body, "instructions");
    if (instructions_field && !instructions_field->is_string()) {
        throw BadRequest("'instructions' must be a string", "instructions");
    }

    std::vector<Json> earlier;
    Json prev_id_echo = nullptr;
    if (const Json* prev = find_non_null(body, "previous_response_id")) {
        if (!prev->is_string() || prev->get_ref<const std::string&>().empty()) {
            throw BadRequest("'previous_response_id' must be a non-empty string",
                             "previous_response_id");
        }
        const std::string& prev_id = prev->get_ref<const std::string&>();
        const auto found = store.get(prev_id);
        if (!found.has_value()) {
            throw BadRequest("No stored response found with id '" + prev_id + "'",
                             "previous_response_id", 404);
        }
        earlier = found->messages_history;
        prev_id_echo = prev_id;
    }

    const Json* input = find_non_null(body, "input");
    std::vector<Json> added;
    if (!input) {
        if (!(count_only && !earlier.empty())) {
            throw BadRequest("'input' is required", "input");
        }
    } else if (input->is_string()) {
        added.push_back(Json{{"role", "user"}, {"content", *input}});
    } else if (input->is_array() && !input->empty()) {
        added = responses_items_to_messages(*input);
    } else if (count_only && input->is_array() && input->empty() && !earlier.empty()) {
    } else {
        throw BadRequest("'input' must be a string or a non-empty array of items", "input");
    }

    Json oai_tools = Json::array();
    if (const Json* tools = find_non_null(body, "tools")) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        for (const Json& t : *tools) {
            if (!t.is_object()) throw BadRequest("each tool must be an object", "tools");
            const std::string* ttype = find_string(t, "type");
            if (!ttype || *ttype != "function") {
                throw BadRequest("only function tools are supported", "tools");
            }
            const std::string* name = find_string(t, "name");
            if (!name || name->empty()) {
                throw BadRequest("function tool requires non-empty 'name'", "tools");
            }
            Json fn = Json::object();
            fn["name"] = *name;
            for (const char* k : {"description", "parameters", "strict"}) {
                if (const Json* v = find_non_null(t, k)) fn[k] = *v;
            }
            oai_tools.push_back(Json{{"type", "function"}, {"function", std::move(fn)}});
        }
    }

    Json oai_tool_choice = nullptr;
    if (const Json* tc = find_non_null(body, "tool_choice")) {
        if (tc->is_string()) {
            const std::string& mode = tc->get_ref<const std::string&>();
            if (mode != "auto" && mode != "none" && mode != "required") {
                throw BadRequest("tool_choice must be 'auto', 'none', 'required', or a function object",
                                 "tool_choice");
            }
            oai_tool_choice = mode;
        } else if (tc->is_object()) {
            const std::string* kind = find_string(*tc, "type");
            if (kind && *kind == "function") {
                const std::string* name = find_string(*tc, "name");
                if (!name || name->empty()) {
                    throw BadRequest("tool_choice function requires non-empty 'name'", "tool_choice");
                }
                oai_tool_choice = Json{{"type", "function"}, {"function", {{"name", *name}}}};
            } else if (kind && *kind == "allowed_tools") {
                std::string mode = "auto";
                if (const Json* m = find_non_null(*tc, "mode")) {
                    if (!m->is_string() || (*m != "auto" && *m != "required")) {
                        throw BadRequest("allowed_tools.mode must be 'auto' or 'required'",
                                         "tool_choice");
                    }
                    mode = m->get<std::string>();
                }
                std::vector<std::string> allowed_names;
                if (const Json* list = find_non_null(*tc, "tools")) {
                    if (!list->is_array()) {
                        throw BadRequest("allowed_tools.tools must be an array", "tool_choice");
                    }
                    for (const Json& entry : *list) {
                        if (!entry.is_object()) {
                            throw BadRequest("allowed_tools entries must be function objects",
                                             "tool_choice");
                        }
                        const std::string* etype = find_string(entry, "type");
                        const std::string* ename = find_string(entry, "name");
                        if (!etype || *etype != "function" || !ename || ename->empty()) {
                            throw BadRequest("allowed_tools may name function tools only",
                                             "tool_choice");
                        }
                        allowed_names.push_back(*ename);
                    }
                }
                Json filtered = Json::array();
                for (const Json& t : oai_tools) {
                    const std::string& fname = t["function"]["name"].get_ref<const std::string&>();
                    if (std::find(allowed_names.begin(), allowed_names.end(), fname) !=
                        allowed_names.end()) {
                        filtered.push_back(t);
                    }
                }
                oai_tools = std::move(filtered);
                oai_tool_choice = mode;
            } else {
                throw BadRequest("unsupported tool_choice object", "tool_choice");
            }
        } else {
            throw BadRequest("invalid tool_choice type", "tool_choice");
        }
    }

    Json reasoning_effort = nullptr;
    Json reasoning_summary = nullptr;
    bool emit_summary = false;
    if (const Json* r = find_non_null(body, "reasoning")) {
        if (!r->is_object()) throw BadRequest("'reasoning' must be an object", "reasoning");
        if (const Json* eff = find_non_null(*r, "effort")) reasoning_effort = *eff;
        if (const Json* sum = find_non_null(*r, "summary")) {
            if (!sum->is_string()) {
                throw BadRequest("'reasoning.summary' must be a string", "reasoning");
            }
            reasoning_summary = *sum;
            emit_summary = !sum->get_ref<const std::string&>().empty();
        }
    }

    Json text_format_echo = Json{{"type", "text"}};
    if (const Json* text = find_non_null(body, "text")) {
        if (!text->is_object()) throw BadRequest("'text' must be an object", "text");
        if (const Json* fmt = find_non_null(*text, "format")) {
            if (!fmt->is_object()) throw BadRequest("'text.format' must be an object", "text");
            const std::string* ftype = find_string(*fmt, "type");
            if (!ftype || *ftype != "text") {
                throw BadRequest("only text.format.type='text' is supported", "text");
            }
            text_format_echo = *fmt;
        }
    }

    bool store_flag = true;
    if (const Json* st = find_non_null(body, "store")) {
        if (!st->is_boolean()) throw BadRequest("'store' must be a boolean", "store");
        store_flag = st->get<bool>();
    }

    bool stream_flag = false;
    if (const Json* sm = find_non_null(body, "stream")) {
        if (!sm->is_boolean()) throw BadRequest("'stream' must be a boolean", "stream");
        stream_flag = sm->get<bool>();
    }

    Json oai = Json::object();
    Json messages = Json::array();
    if (instructions_field && !instructions_field->get_ref<const std::string&>().empty()) {
        messages.push_back(Json{{"role", "system"}, {"content", *instructions_field}});
    }
    for (const Json& m : earlier) messages.push_back(m);
    for (const Json& m : added) messages.push_back(m);
    oai["messages"] = std::move(messages);

    if (!oai_tools.empty()) oai["tools"] = oai_tools;
    if (!oai_tool_choice.is_null()) oai["tool_choice"] = oai_tool_choice;
    if (!count_only) {
        if (const Json* max_out = find_non_null(body, "max_output_tokens")) {
            oai["max_tokens"] =
                require_positive_int(*max_out, "max_output_tokens", "max_output_tokens");
        }
    }
    if (!reasoning_effort.is_null()) oai["reasoning_effort"] = reasoning_effort;

    for (const char* key : {"temperature", "top_p", "top_k", "min_p", "presence_penalty",
                            "frequency_penalty", "repetition_penalty", "seed", "stream", "stop",
                            "chat_template_kwargs"}) {
        if (const auto it = body.find(key); it != body.end() && !it->is_null()) {
            oai[key] = *it;
        }
    }
    if (const Json* extra = find_non_null(body, "extra_params")) {
        if (!extra->is_object()) {
            throw BadRequest("'extra_params' must be an object", "extra_params");
        }
        for (const auto& [k, v] : extra->items()) oai[k] = v;
    }

    Json echo = Json::object();
    echo["instructions"] = instructions_field ? *instructions_field : Json(nullptr);
    echo["max_output_tokens"] =
        find_non_null(body, "max_output_tokens") ? body["max_output_tokens"] : Json(nullptr);
    echo["metadata"] =
        find_non_null(body, "metadata") ? body["metadata"] : Json::object();
    echo["parallel_tool_calls"] =
        find_non_null(body, "parallel_tool_calls") ? body["parallel_tool_calls"] : Json(true);
    echo["previous_response_id"] = std::move(prev_id_echo);
    echo["reasoning"] = Json{{"effort", reasoning_effort}, {"summary", reasoning_summary}};
    echo["store"] = store_flag;
    echo["temperature"] =
        find_non_null(body, "temperature") ? body["temperature"] : Json(nullptr);
    echo["text"] = Json{{"format", std::move(text_format_echo)}};
    echo["tool_choice"] =
        find_non_null(body, "tool_choice") ? body["tool_choice"] : Json("auto");
    echo["tools"] = find_non_null(body, "tools") ? body["tools"] : Json::array();
    echo["top_p"] = find_non_null(body, "top_p") ? body["top_p"] : Json(nullptr);
    echo["truncation"] = "disabled";
    echo["user"] = find_non_null(body, "user") ? body["user"] : Json(nullptr);

    TranslatedResponses out;
    out.oai_body = std::move(oai);
    out.instructions = echo["instructions"];
    out.tools = echo["tools"];
    out.echo = std::move(echo);
    out.history_before_output = std::move(earlier);
    out.history_before_output.insert(out.history_before_output.end(),
                                     std::make_move_iterator(added.begin()),
                                     std::make_move_iterator(added.end()));
    out.store = store_flag;
    out.stream = stream_flag;
    out.emit_reasoning_summary = emit_summary;
    return out;
}

std::string responses_sse_frame(std::string_view event_name, const Json& payload) {
    const std::string data = dump(payload);
    std::string out;
    out.reserve(event_name.size() + data.size() + 18);
    out.append("event: ").append(event_name).append("\ndata: ").append(data).append("\n\n");
    return out;
}

std::string derive_protocol_id(std::string_view prefix, std::string_view job_id) {
    constexpr std::string_view k_chat_prefix = "chatcmpl-";
    if (job_id.starts_with(k_chat_prefix) && job_id.size() > k_chat_prefix.size()) {
        return std::string(prefix) + std::string(job_id.substr(k_chat_prefix.size()));
    }
    return std::string(prefix) + random_hex32();
}

ResponsesReply::ResponsesReply(std::string id, std::string model_id, int64_t created_at,
                               const TranslatedResponses& translated, bool streaming, EmitFn emit)
    : id_(std::move(id)),
      model_id_(std::move(model_id)),
      created_at_(created_at),
      instructions_(translated.instructions),
      tools_(translated.tools),
      history_before_output_(translated.history_before_output),
      store_enabled_(translated.store),
      streaming_(streaming),
      emit_summary_(translated.emit_reasoning_summary),
      emit_(std::move(emit)) {
    base_ = Json{
        {"id", id_},
        {"object", "response"},
        {"created_at", created_at_},
        {"status", "in_progress"},
        {"error", nullptr},
        {"incomplete_details", nullptr},
        {"model", model_id_},
        {"output", Json::array()},
        {"usage", nullptr},
    };
    for (const auto& [k, v] : translated.echo.items()) base_[k] = v;
}

void ResponsesReply::send_event(std::string_view event_type, Json payload) {
    if (!streaming_) return;
    Json full = Json::object();
    full["type"] = event_type;
    full["sequence_number"] = seq_++;
    for (auto& [k, v] : payload.items()) full[k] = std::move(v);
    emit_(responses_sse_frame(event_type, full));
}

void ResponsesReply::start() {
    send_event("response.created", Json{{"response", base_}});
    send_event("response.in_progress", Json{{"response", base_}});
}

ResponsesReply::OpenItem& ResponsesReply::open_item(ItemKind kind, std::string_view call_id,
                                                    std::string_view name) {
    close_active("completed");

    OpenItem entry;
    entry.kind = kind;
    entry.output_index = static_cast<int>(items_.size());
    if (kind == ItemKind::reasoning) {
        entry.id = "rs_" + random_hex32();
        entry.json_item = Json{
            {"id", entry.id},
            {"type", "reasoning"},
            {"summary", Json::array()},
            {"content", Json::array()},
            {"status", "in_progress"},
        };
    } else if (kind == ItemKind::message) {
        entry.id = "msg_" + random_hex32();
        entry.json_item = Json{
            {"id", entry.id},
            {"type", "message"},
            {"role", "assistant"},
            {"status", "in_progress"},
            {"content", Json::array()},
        };
    } else {
        entry.call_id = std::string(call_id);
        entry.name = std::string(name);
        entry.id = function_call_item_id(entry.call_id);
        entry.json_item = Json{
            {"id", entry.id},
            {"type", "function_call"},
            {"call_id", entry.call_id},
            {"name", entry.name},
            {"arguments", ""},
            {"status", "in_progress"},
        };
    }

    items_.push_back(std::move(entry));
    active_item_ = items_.size() - 1;
    OpenItem& ref = items_.back();

    send_event("response.output_item.added",
               Json{{"output_index", ref.output_index}, {"item", ref.json_item}});

    if (kind == ItemKind::reasoning) {
        Json part{{"type", "reasoning_text"}, {"text", ""}};
        ref.json_item["content"].push_back(part);
        send_event("response.content_part.added",
                   Json{{"item_id", ref.id},
                        {"output_index", ref.output_index},
                        {"content_index", 0},
                        {"part", std::move(part)}});
        if (emit_summary_) {
            Json spart{{"type", "summary_text"}, {"text", ""}};
            ref.json_item["summary"].push_back(spart);
            send_event("response.reasoning_summary_part.added",
                       Json{{"item_id", ref.id},
                            {"output_index", ref.output_index},
                            {"summary_index", 0},
                            {"part", std::move(spart)}});
        }
    } else if (kind == ItemKind::message) {
        Json part{
            {"type", "output_text"},
            {"text", ""},
            {"annotations", Json::array()},
            {"logprobs", Json::array()},
        };
        ref.json_item["content"].push_back(part);
        send_event("response.content_part.added",
                   Json{{"item_id", ref.id},
                        {"output_index", ref.output_index},
                        {"content_index", 0},
                        {"part", std::move(part)}});
    }
    return ref;
}

void ResponsesReply::close_active(std::string_view status) {
    if (!active_item_.has_value()) return;
    OpenItem& item = items_[*active_item_];
    active_item_.reset();
    item.json_item["status"] = status;

    if (item.kind == ItemKind::function_call) {
        item.json_item["arguments"] = item.buffer;
        send_event("response.function_call_arguments.done",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"name", item.name},
                        {"arguments", item.buffer}});
    } else if (item.kind == ItemKind::message) {
        item.json_item["content"][0]["text"] = item.buffer;
        send_event("response.output_text.done",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"text", item.buffer},
                        {"logprobs", Json::array()}});
        send_event("response.content_part.done",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"part", item.json_item["content"][0]}});
    } else if (item.kind == ItemKind::reasoning) {
        item.json_item["content"][0]["text"] = item.buffer;
        send_event("response.reasoning_text.done",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"text", item.buffer}});
        send_event("response.content_part.done",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"part", item.json_item["content"][0]}});
        if (emit_summary_) {
            item.json_item["summary"][0]["text"] = item.buffer;
            send_event("response.reasoning_summary_text.done",
                       Json{{"item_id", item.id},
                            {"output_index", item.output_index},
                            {"summary_index", 0},
                            {"text", item.buffer}});
            send_event("response.reasoning_summary_part.done",
                       Json{{"item_id", item.id},
                            {"output_index", item.output_index},
                            {"summary_index", 0},
                            {"part", item.json_item["summary"][0]}});
        }
    }
    send_event("response.output_item.done",
               Json{{"output_index", item.output_index}, {"item", item.json_item}});
}

void ResponsesReply::on_delta(const text::Delta& delta) {
    if (finished_) return;
    if (!delta.reasoning_content.empty()) {
        OpenItem& item = (active_item_.has_value() && items_[*active_item_].kind == ItemKind::reasoning)
                             ? items_[*active_item_]
                             : open_item(ItemKind::reasoning, {}, {});
        item.buffer.append(delta.reasoning_content);
        item.json_item["content"][0]["text"] = item.buffer;
        send_event("response.reasoning_text.delta",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"delta", delta.reasoning_content}});
        if (emit_summary_) {
            item.json_item["summary"][0]["text"] = item.buffer;
            send_event("response.reasoning_summary_text.delta",
                       Json{{"item_id", item.id},
                            {"output_index", item.output_index},
                            {"summary_index", 0},
                            {"delta", delta.reasoning_content}});
        }
    }
    if (!delta.content.empty()) {
        OpenItem& item = (active_item_.has_value() && items_[*active_item_].kind == ItemKind::message)
                             ? items_[*active_item_]
                             : open_item(ItemKind::message, {}, {});
        item.buffer.append(delta.content);
        item.json_item["content"][0]["text"] = item.buffer;
        send_event("response.output_text.delta",
                   Json{{"item_id", item.id},
                        {"output_index", item.output_index},
                        {"content_index", 0},
                        {"delta", delta.content},
                        {"logprobs", Json::array()}});
    }
    if (delta.tool_call.has_value()) {
        const text::ToolCallDelta& tc = *delta.tool_call;
        std::size_t idx = 0;
        const auto it = tool_items_.find(tc.index);
        if (it == tool_items_.end()) {
            const std::string call_id =
                tc.id.has_value() && !tc.id->empty() ? *tc.id : ("call_" + random_hex32());
            const std::string name = tc.name.value_or("");
            open_item(ItemKind::function_call, call_id, name);
            idx = items_.size() - 1;
            tool_items_.emplace(tc.index, idx);
        } else {
            idx = it->second;
        }
        if (!tc.arguments.empty()) {
            OpenItem& item = items_[idx];
            item.buffer.append(tc.arguments);
            item.json_item["arguments"] = item.buffer;
            send_event("response.function_call_arguments.delta",
                       Json{{"item_id", item.id},
                            {"output_index", item.output_index},
                            {"delta", tc.arguments}});
        }
    }
}

void ResponsesReply::replace_reasoning(std::string clean_reasoning) {
    if (finished_) return;
    for (auto it = items_.rbegin(); it != items_.rend(); ++it) {
        if (it->kind == ItemKind::reasoning) {
            it->buffer = std::move(clean_reasoning);
            it->json_item["content"][0]["text"] = it->buffer;
            if (emit_summary_) {
                it->json_item["summary"][0]["text"] = it->buffer;
            }
            return;
        }
    }
}

Json ResponsesReply::build_output_array() const {
    Json arr = Json::array();
    for (const OpenItem& item : items_) arr.push_back(item.json_item);
    return arr;
}

void ResponsesReply::persist_if_stored(const Json& final_response, ResponsesStore& store) const {
    if (!store_enabled_) return;
    std::vector<Json> full_history = history_before_output_;
    const std::vector<Json> output_msgs = responses_items_to_messages(final_response.at("output"));
    full_history.insert(full_history.end(), output_msgs.begin(), output_msgs.end());
    StoredResponse entry;
    entry.id = id_;
    entry.model = model_id_;
    entry.instructions = instructions_;
    entry.tools = tools_;
    entry.messages_history = std::move(full_history);
    entry.response_json = final_response;
    entry.created_at = created_at_;
    store.put(std::move(entry));
}

Json ResponsesReply::finish(const std::optional<std::string>& finish_reason, int prompt_tokens,
                            int completion_tokens, int cached_tokens, int reasoning_tokens,
                            ResponsesStore& store) {
    if (finished_) return base_;
    const bool incomplete = finish_reason.has_value() && *finish_reason == "length";
    const std::string_view status = incomplete ? "incomplete" : "completed";
    if (!incomplete) {
        const bool all_reasoning =
            std::all_of(items_.begin(), items_.end(),
                        [](const OpenItem& item) { return item.kind == ItemKind::reasoning; });
        if (all_reasoning) (void)open_item(ItemKind::message, {}, {});
    }
    close_active(status);

    Json final_resp = base_;
    final_resp["status"] = status;
    final_resp["output"] = build_output_array();
    final_resp["usage"] =
        responses_usage_json(prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens);
    if (incomplete) {
        final_resp["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
    } else {
        final_resp["incomplete_details"] = nullptr;
        final_resp["completed_at"] = static_cast<int64_t>(std::time(nullptr));
    }

    persist_if_stored(final_resp, store);
    send_event(incomplete ? "response.incomplete" : "response.completed",
               Json{{"response", final_resp}});
    finished_ = true;
    return final_resp;
}

Json ResponsesReply::fail(std::string_view code, std::string_view message) {
    if (finished_) return base_;
    close_active("incomplete");
    Json final_resp = base_;
    final_resp["status"] = "failed";
    final_resp["output"] = build_output_array();
    final_resp["error"] = Json{{"code", code}, {"message", message}};
    send_event("response.failed", Json{{"response", final_resp}});
    finished_ = true;
    return final_resp;
}

Json ResponsesReply::from_completion(const text::Completion& result, int prompt_tokens,
                                     int completion_tokens, int cached_tokens,
                                     int reasoning_tokens, ResponsesStore& store) {
    if (!result.reasoning_content.empty()) {
        on_delta(text::Delta{.reasoning_content = result.reasoning_content});
    }
    if (!result.content.empty()) {
        on_delta(text::Delta{.content = result.content});
    }
    for (int i = 0; i < static_cast<int>(result.tool_calls.size()); ++i) {
        const text::ToolCall& tc = result.tool_calls[static_cast<std::size_t>(i)];
        on_delta(text::Delta{.tool_call = text::ToolCallDelta{i, tc.id, tc.name, tc.arguments}});
    }
    return finish(result.finish_reason, prompt_tokens, completion_tokens, cached_tokens,
                  reasoning_tokens, store);
}

}  // namespace seppia::serve
