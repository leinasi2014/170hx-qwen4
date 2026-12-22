#include "serve/openai.h"
#include "serve/telemetry.h"

#include "core/host/gguf.h"
#include "core/host/log.h"
#include "models/common/registry.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/kv.h"
#include "text/unicode.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <system_error>

namespace seppia::serve {
namespace {

constexpr int32_t k_fallback_image_placeholder_id = 200054;
constexpr std::size_t k_max_append_system_bytes = std::size_t{1} << 20;
constexpr std::string_view k_utf8_bom = "\xEF\xBB\xBF";

struct Bound {
    double value;
    const char* text;
};

const Json* find_non_null(const Json& body, const char* key) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null() ? nullptr : &*it;
}

std::string range_message(const char* key, const std::optional<Bound>& lo,
                          const std::optional<Bound>& hi) {
    return std::string("'") + key + "' must be in [" + (lo ? lo->text : "None") + ", " +
           (hi ? hi->text : "None") + "]";
}

int64_t saturate_i64(double v) {
    if (v >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
    if (v <= -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(v);
}

std::optional<int64_t> parse_int_field(const Json& body, const char* key,
                                       std::optional<Bound> lo = std::nullopt,
                                       std::optional<Bound> hi = std::nullopt) {
    const Json* v = find_non_null(body, key);
    if (!v) return std::nullopt;
    if (v->is_boolean() || !v->is_number() ||
        (v->is_number_float() && std::trunc(v->get<double>()) != v->get<double>())) {
        throw BadRequest(std::string("'") + key + "' must be an integer", key);
    }
    int64_t value = 0;
    if (v->is_number_unsigned()) {
        value = static_cast<int64_t>(
            std::min<uint64_t>(v->get<uint64_t>(), static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
    } else if (v->is_number_integer()) {
        value = v->get<int64_t>();
    } else {
        value = saturate_i64(v->get<double>());
    }
    if ((lo && static_cast<double>(value) < lo->value) ||
        (hi && static_cast<double>(value) > hi->value)) {
        throw BadRequest(range_message(key, lo, hi), key);
    }
    return value;
}

std::optional<double> parse_float_field(const Json& body, const char* key,
                                        std::optional<Bound> lo, std::optional<Bound> hi) {
    const Json* v = find_non_null(body, key);
    if (!v) return std::nullopt;
    if (v->is_boolean() || !v->is_number()) {
        throw BadRequest(std::string("'") + key + "' must be a number", key);
    }
    const double value = v->get<double>();
    if (!std::isfinite(value) || (lo && value < lo->value) || (hi && value > hi->value)) {
        throw BadRequest(range_message(key, lo, hi), key);
    }
    return value;
}

int clamp_int(int64_t v) { return static_cast<int>(std::clamp<int64_t>(v, INT_MIN, INT_MAX)); }

struct ImagePart {
    std::string where;
    const std::string* uri = nullptr;
    const std::string* base64 = nullptr;
};

const std::string* string_at(const Json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

bool is_image_part(const Json& part) {
    if (!part.is_object()) return false;
    const std::string* type = string_at(part, "type");
    return type && (*type == "image_url" || *type == "input_image" || *type == "image");
}

Json trim_excess_images(const Json& messages, int max_images, std::size_t total) {
    Json trimmed = messages;
    const std::size_t keep = static_cast<std::size_t>(max_images);
    const std::size_t dropped = total - keep;
    std::size_t seen = 0;
    std::size_t last_dropped_msg = 0;
    bool found_dropped = false;
    for (std::size_t i = 0; i < trimmed.size(); ++i) {
        Json& message = trimmed[i];
        if (!message.is_object()) continue;
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array()) continue;
        Json kept_parts = Json::array();
        for (const Json& part : *content) {
            if (is_image_part(part)) {
                if (seen < keep) {
                    kept_parts.push_back(part);
                } else {
                    last_dropped_msg = i;
                    found_dropped = true;
                }
                ++seen;
            } else {
                kept_parts.push_back(part);
            }
        }
        *content = std::move(kept_parts);
    }
    const std::string note =
        "[Note: the user attached " + std::to_string(total) +
        " images, but only up to " + std::to_string(keep) +
        " are supported; the first " + std::to_string(keep) +
        " images were provided and " + std::to_string(dropped) +
        " extra were omitted.]";
    if (found_dropped) {
        trimmed[last_dropped_msg]["content"].push_back(Json{{"type", "text"}, {"text", note}});
    }
    log::warn("serve: request attached " + std::to_string(total) + " images (max_images=" +
              std::to_string(keep) + "); keeping first " + std::to_string(keep) +
              " and omitting " + std::to_string(dropped));
    return trimmed;
}

std::vector<ImagePart> collect_images(const Json& messages) {
    std::vector<ImagePart> parts;
    if (!messages.is_array()) return parts;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Json& message = messages[i];
        if (!message.is_object()) continue;
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array()) continue;
        for (std::size_t j = 0; j < content->size(); ++j) {
            const Json& part = (*content)[j];
            if (!is_image_part(part)) continue;

            ImagePart found;
            found.where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]";
            if (const auto url = part.find("image_url"); url != part.end() && url->is_object()) {
                found.uri = string_at(*url, "url");
            } else {
                found.uri = string_at(part, "image_url");
            }
            if (!found.uri) found.uri = string_at(part, "image");
            if (!found.uri) found.uri = string_at(part, "url");
            if (!found.uri) {
                if (const auto source = part.find("source"); source != part.end() && source->is_object()) {
                    const std::string* kind = string_at(*source, "type");
                    if (kind && *kind == "base64") found.base64 = string_at(*source, "data");
                    if (kind && *kind == "url") found.uri = string_at(*source, "url");
                }
            }
            if (!found.uri && !found.base64) {
                throw BadRequest(found.where + ": an image part needs a base64 data: URI (image_url.url)", "messages");
            }
            parts.push_back(std::move(found));
        }
    }
    return parts;
}

void expand_images(const std::vector<ImagePart>& parts, const ImageOptions& options,
                   int32_t placeholder_id, std::vector<int32_t>& ids,
                   std::vector<PromptImage>& images) {
    if (static_cast<int64_t>(parts.size()) > options.max_images) {
        throw BadRequest("the request has " + std::to_string(parts.size()) + " images; at most " +
                             std::to_string(options.max_images) + " are accepted",
                         "messages");
    }
    const auto placeholders = std::count(ids.begin(), ids.end(), placeholder_id);
    if (placeholders != static_cast<std::ptrdiff_t>(parts.size())) {
        throw BadRequest(
            "message text must not contain the image placeholder token <|unused_200054|> in a request with images",
            "messages");
    }

    std::vector<image::Image> decoded;
    decoded.reserve(parts.size());
    int64_t total_image_tokens = 0;
    for (const ImagePart& part : parts) {
        try {
            if (part.uri) {
                decoded.push_back(image::decode_data_uri(*part.uri, options.limits));
            } else {
                const std::string raw = image::decode_base64(*part.base64);
                const std::span<const uint8_t> view(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
                decoded.push_back(image::decode(view, options.limits));
            }
        } catch (const image::Error& e) {
            throw BadRequest(part.where + ": " + e.what(), "messages");
        }
        total_image_tokens += decoded.back().tokens();
    }
    if (total_image_tokens > options.max_total_tokens) {
        throw BadRequest("the images of the request take " + std::to_string(total_image_tokens) +
                             " tokens; at most " + std::to_string(options.max_total_tokens) + " are accepted",
                         "messages");
    }

    std::vector<int32_t> expanded;
    expanded.reserve(ids.size() + static_cast<std::size_t>(total_image_tokens));
    std::size_t next = 0;
    for (const int32_t id : ids) {
        if (id != placeholder_id) {
            expanded.push_back(id);
            continue;
        }
        image::Image& img = decoded[next++];
        PromptImage entry;
        entry.token_pos = static_cast<int>(expanded.size());
        entry.height_px = img.height_px;
        entry.width_px = img.width_px;
        const int count = img.tokens();
        for (int k = 0; k < count; ++k) expanded.push_back(image::token_id(img.hash, k));
        entry.rgb = std::make_shared<const std::vector<uint8_t>>(std::move(img.rgb));
        images.push_back(std::move(entry));
    }
    ids = std::move(expanded);
}

Sampling sampling_from_gguf(const gguf::File& file) {
    Sampling s;
    if (const auto t = file.kv_f64("general.sampling.temp");
        t && std::isfinite(*t) && *t >= 0.0 && *t <= 2.0) {
        s.temperature = static_cast<float>(*t);
    }
    if (const auto tp = file.kv_f64("general.sampling.top_p");
        tp && std::isfinite(*tp) && *tp > 0.0 && *tp <= 1.0) {
        s.top_p = static_cast<float>(*tp);
    }
    if (const auto tk = file.kv_i64("general.sampling.top_k")) {
        if (*tk > 0) s.top_k = clamp_int(*tk);
        else s.top_k = std::nullopt;
    } else if (const auto tku = file.kv_u64("general.sampling.top_k")) {
        if (*tku > 0) s.top_k = clamp_int(static_cast<int64_t>(std::min<uint64_t>(*tku, INT_MAX)));
        else s.top_k = std::nullopt;
    }
    if (const auto mp = file.kv_f64("general.sampling.min_p");
        mp && std::isfinite(*mp) && *mp >= 0.0 && *mp <= 1.0) {
        s.min_p = static_cast<float>(*mp);
    }
    if (const auto rp = file.kv_f64("general.sampling.penalty_repeat");
        rp && std::isfinite(*rp) && *rp > 0.0 && *rp <= 100.0) {
        const float rpf = static_cast<float>(*rp);
        if (std::isfinite(rpf) && rpf > 0.0f && std::isfinite(1.0f / rpf)) {
            s.repetition_penalty = rpf;
        }
    }
    if (const auto pp = file.kv_f64("general.sampling.penalty_present");
        pp && std::isfinite(*pp) && *pp >= -2.0 && *pp <= 2.0) {
        s.presence_penalty = static_cast<float>(*pp);
    }
    if (const auto fp = file.kv_f64("general.sampling.penalty_freq");
        fp && std::isfinite(*fp) && *fp >= -2.0 && *fp <= 2.0) {
        s.frequency_penalty = static_cast<float>(*fp);
    }
    return s;
}

Sampling sampling_from_generation_config(const std::filesystem::path& model_dir) {
    Sampling s;
    std::ifstream in(model_dir / "generation_config.json");
    if (!in) return s;
    try {
        const auto cfg = nlohmann::json::parse(in);
        if (const auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v >= 0.0 && v <= 2.0) s.temperature = static_cast<float>(v);
        }
        if (const auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v > 0.0 && v <= 1.0) s.top_p = static_cast<float>(v);
        }
        if (const auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) {
            const int k = it->get<int>();
            if (k > 0) s.top_k = k;
            else s.top_k = std::nullopt;
        }
        if (const auto it = cfg.find("min_p"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v >= 0.0 && v <= 1.0) s.min_p = static_cast<float>(v);
        }
        if (const auto it = cfg.find("repetition_penalty"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v > 0.0 && v <= 100.0) {
                const float rpf = static_cast<float>(v);
                if (std::isfinite(rpf) && rpf > 0.0f && std::isfinite(1.0f / rpf)) {
                    s.repetition_penalty = rpf;
                }
            }
        }
        if (const auto it = cfg.find("presence_penalty"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v >= -2.0 && v <= 2.0) s.presence_penalty = static_cast<float>(v);
        }
        if (const auto it = cfg.find("frequency_penalty"); it != cfg.end() && it->is_number()) {
            const double v = it->get<double>();
            if (std::isfinite(v) && v >= -2.0 && v <= 2.0) s.frequency_penalty = static_cast<float>(v);
        }
    } catch (const nlohmann::json::exception&) {
    }
    return s;
}

Sampling qwen4_non_thinking_defaults() noexcept {
    Sampling s;
    s.temperature = 0.7f;
    s.top_p = 0.80f;
    s.top_k = 20;
    s.min_p = 0.0f;
    s.presence_penalty = 1.5f;
    s.frequency_penalty = 0.0f;
    s.repetition_penalty = 1.0f;
    return s;
}

void apply_overrides_to(Sampling& target, const SamplingOverrides& overrides) noexcept {
    if (overrides.temperature.has_value()) target.temperature = *overrides.temperature;
    if (overrides.top_p.has_value()) target.top_p = *overrides.top_p;
    if (overrides.has_top_k) target.top_k = overrides.top_k;
    if (overrides.min_p.has_value()) target.min_p = *overrides.min_p;
    if (overrides.presence_penalty.has_value()) {
        target.presence_penalty = *overrides.presence_penalty;
    }
}

Json tier_usage_json(const std::optional<tier::Usage>& u) {
    if (!u.has_value()) return nullptr;
    return Json{
        {"slots_used", u->slots_used},
        {"used_bytes", u->used_bytes},
        {"budget_bytes", u->budget_bytes},
    };
}

struct RenderedChatPrompt {
    text::RenderedPrompt rendered;
    std::vector<PromptImage> images;
    text::ToolParamTypes tool_param_types;
    bool has_tools = false;
};

std::string_view trim_system_patch_ws(std::string_view text) noexcept {
    const auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!text.empty() && is_ws(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_ws(text.back())) text.remove_suffix(1);
    return text;
}

bool array_has_non_empty_text(const Json& arr) {
    for (const Json& part : arr) {
        if (part.is_string() && !part.get_ref<const std::string&>().empty()) return true;
        if (part.is_object()) {
            const std::string* t = string_at(part, "text");
            if (t && !t->empty()) return true;
        }
    }
    return false;
}

Json apply_system_patch(const Json& messages, std::string_view append_system) {
    Json msgs = messages;
    if (!msgs.is_array() || msgs.empty() || !msgs[0].is_object()) return msgs;
    const std::string* role = string_at(msgs[0], "role");
    if (!role) return msgs;
    if (*role == "system" || *role == "developer") {
        const auto it = msgs[0].find("content");
        if (it == msgs[0].end() || it->is_null()) {
            msgs[0]["content"] = std::string(append_system);
        } else if (it->is_string()) {
            const std::string& existing = it->get_ref<const std::string&>();
            std::string combined =
                existing.empty() ? std::string(append_system)
                                 : (existing + "\n\n" + std::string(append_system));
            *it = std::move(combined);
        } else if (it->is_array()) {
            const bool has_text = array_has_non_empty_text(*it);
            it->push_back(Json{
                {"type", "text"},
                {"text",
                 has_text ? ("\n\n" + std::string(append_system)) : std::string(append_system)},
            });
        }
        return msgs;
    }
    msgs.insert(msgs.begin(),
                Json{{"role", "system"}, {"content", std::string(append_system)}});
    return msgs;
}

RenderedChatPrompt render_chat_prompt(const Json& body, const text::ChatFormat& fmt,
                                      const ImageOptions& image_options,
                                      std::string_view append_system) {
    Json kwargs = Json::object();
    if (const auto it = body.find("chat_template_kwargs"); it != body.end() && truthy(*it)) {
        if (!it->is_object()) {
            throw BadRequest("'chat_template_kwargs' must be an object", "chat_template_kwargs");
        }
        kwargs = *it;
    }

    Json effort = kwargs.contains("reasoning_effort") ? kwargs["reasoning_effort"] : Json();
    kwargs.erase("reasoning_effort");
    if (const auto it = body.find("reasoning_effort"); it != body.end()) effort = *it;

    const Json* et = find_non_null(kwargs, "enable_thinking");
    if (!et) et = find_non_null(body, "enable_thinking");
    bool enable_thinking = true;
    bool enable_thinking_explicit = false;
    if (et) {
        if (!et->is_boolean()) {
            throw BadRequest("'enable_thinking' must be a boolean", "enable_thinking");
        }
        enable_thinking = et->get<bool>();
        enable_thinking_explicit = true;
    }
    kwargs.erase("enable_thinking");

    if (const Json* thinking = find_non_null(body, "thinking")) {
        if (!thinking->is_object()) {
            throw BadRequest("'thinking' must be an object with 'type' equal to 'enabled' or 'disabled'",
                             "thinking");
        }
        const Json* ttype = find_non_null(*thinking, "type");
        if (!ttype || !ttype->is_string() || (*ttype != "enabled" && *ttype != "disabled")) {
            throw BadRequest("'thinking.type' must be 'enabled' or 'disabled'", "thinking");
        }
        if (!enable_thinking_explicit) {
            enable_thinking = (*ttype == "enabled");
            enable_thinking_explicit = true;
        }
    }

    text::ChatOptions chat_opts;
    chat_opts.reasoning_effort = std::move(effort);
    chat_opts.enable_thinking = enable_thinking;
    chat_opts.enable_thinking_explicit = enable_thinking_explicit;
    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        chat_opts.tool_choice = *tc;
    }
    chat_opts.template_kwargs = std::move(kwargs);

    const auto messages = body.find("messages");
    const auto tools = body.find("tools");
    static const Json k_absent;
    const Json& msg_ref = messages == body.end() ? k_absent : *messages;
    const Json& tools_ref = tools == body.end() ? k_absent : *tools;

    std::vector<ImagePart> image_parts = collect_images(msg_ref);
    if (!image_parts.empty() && !image_options.enabled) {
        throw BadRequest("this server does not take images (vision is disabled)", "messages");
    }
    if (!image_parts.empty() && image_options.max_images <= 0) {
        throw BadRequest("the request has " + std::to_string(image_parts.size()) + " images; at most 0 are accepted",
                         "messages");
    }

    Json trimmed_messages;
    const Json* render_messages = &msg_ref;
    if (image_options.max_images > 0 && static_cast<int64_t>(image_parts.size()) > image_options.max_images) {
        trimmed_messages = trim_excess_images(msg_ref, image_options.max_images, image_parts.size());
        image_parts.resize(static_cast<std::size_t>(image_options.max_images));
        render_messages = &trimmed_messages;
    }

    Json patched_messages;
    if (!append_system.empty() && render_messages->is_array() && !render_messages->empty()) {
        patched_messages = apply_system_patch(*render_messages, append_system);
        render_messages = &patched_messages;
    }

    RenderedChatPrompt out;
    out.rendered = fmt.render(*render_messages, tools_ref, chat_opts);
    if (!image_parts.empty()) {
        std::optional<int32_t> ph = fmt.tokenizer().token_id(text::k_image_placeholder);
        if (!ph) ph = fmt.tokenizer().token_id("<|image_pad|>");
        const int32_t placeholder_id = ph.value_or(k_fallback_image_placeholder_id);
        expand_images(image_parts, image_options, placeholder_id, out.rendered.ids, out.images);
    }
    out.tool_param_types = text::extract_tool_param_types(tools_ref);
    out.has_tools = tools_ref.is_array() && !tools_ref.empty();
    return out;
}

}  // namespace

bool truthy(const Json& value) {
    switch (value.type()) {
        case Json::value_t::null:            return false;
        case Json::value_t::boolean:         return value.get<bool>();
        case Json::value_t::number_integer:  return value.get<int64_t>() != 0;
        case Json::value_t::number_unsigned: return value.get<uint64_t>() != 0;
        case Json::value_t::number_float:    return value.get<double>() != 0.0;
        case Json::value_t::string:          return !value.get_ref<const std::string&>().empty();
        case Json::value_t::array:
        case Json::value_t::object:          return !value.empty();
        default:                             return true;
    }
}

Sampling sampling_defaults_from_model(const std::filesystem::path& model_path) {
    if (std::filesystem::is_regular_file(model_path)) {
        try {
            const gguf::File file(model_path);
            return sampling_from_gguf(file);
        } catch (const std::exception&) {
        }
        return Sampling{};
    }
    if (!std::filesystem::is_directory(model_path)) return Sampling{};
    return sampling_from_generation_config(model_path);
}

SamplingDefaults sampling_defaults_for_model(const std::filesystem::path& model_path) {
    SamplingDefaults out;
    if (std::filesystem::is_regular_file(model_path)) {
        try {
            const gguf::File file(model_path);
            out.thinking = sampling_from_gguf(file);
            const std::string_view arch = file.kv_string("general.architecture").value_or("");
            if (models::classify_arch(arch) == models::ArchFamily::qwen4) {
                out.non_thinking = qwen4_non_thinking_defaults();
            }
        } catch (const std::exception&) {
        }
        return out;
    }
    if (!std::filesystem::is_directory(model_path)) return out;
    out.thinking = sampling_from_generation_config(model_path);
    try {
        if (models::detect_model(model_path).family == models::ArchFamily::qwen4) {
            out.non_thinking = qwen4_non_thinking_defaults();
        }
    } catch (const std::exception&) {
    }
    return out;
}

void apply_sampling_overrides(SamplingDefaults& defaults, const SamplingOverrides& overrides) noexcept {
    apply_overrides_to(defaults.thinking, overrides);
    if (defaults.non_thinking.has_value()) {
        apply_overrides_to(*defaults.non_thinking, overrides);
    }
}

std::string load_append_system_file(const std::filesystem::path& path) {
    if (path.empty()) {
        throw std::runtime_error("append-system-file: path is empty");
    }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        throw std::runtime_error("append-system-file '" + path.string() + "': path is a directory");
    }
    if (std::filesystem::is_regular_file(path, ec)) {
        const uintmax_t fsz = std::filesystem::file_size(path, ec);
        if (!ec && fsz > k_max_append_system_bytes) {
            throw std::runtime_error("append-system-file '" + path.string() +
                                     "': file exceeds 1048576 bytes");
        }
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("append-system-file '" + path.string() + "': cannot open file");
    }
    std::string raw;
    char buf[8192];
    while (in) {
        in.read(buf, static_cast<std::streamsize>(sizeof(buf)));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            const std::size_t chunk = static_cast<std::size_t>(got);
            if (chunk > k_max_append_system_bytes - raw.size()) {
                throw std::runtime_error("append-system-file '" + path.string() +
                                         "': file exceeds 1048576 bytes");
            }
            raw.append(buf, chunk);
        }
    }
    if (in.bad()) {
        throw std::runtime_error("append-system-file '" + path.string() + "': read failed");
    }
    if (!text::unicode::is_valid_utf8(raw)) {
        throw std::runtime_error("append-system-file '" + path.string() +
                                 "': file is not valid UTF-8");
    }
    std::string_view view(raw);
    if (view.starts_with(k_utf8_bom)) view.remove_prefix(k_utf8_bom.size());
    const std::string_view trimmed = trim_system_patch_ws(view);
    if (trimmed.empty()) {
        throw std::runtime_error("append-system-file '" + path.string() +
                                 "': file is empty after trimming");
    }
    return std::string(trimmed);
}

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const SamplingDefaults& defaults, const ImageOptions& image_options,
                          std::string_view append_system) {
    if (parse_int_field(body, "n", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
        throw BadRequest("only n=1 is supported", "n");
    }

    RenderedChatPrompt prompt = render_chat_prompt(body, fmt, image_options, append_system);
    ChatRequest req;
    req.images = std::move(prompt.images);

    const int64_t room = static_cast<int64_t>(max_model_len) - static_cast<int64_t>(prompt.rendered.ids.size());
    if (room <= 0) {
        throw BadRequest("prompt has " + std::to_string(prompt.rendered.ids.size()) +
                             " tokens; the model context is " + std::to_string(max_model_len),
                         "messages");
    }

    std::optional<int64_t> max_tokens = parse_int_field(body, "max_completion_tokens", Bound{1, "1"});
    if (!max_tokens) max_tokens = parse_int_field(body, "max_tokens", Bound{1, "1"});

    const Sampling& active_defaults =
        (!prompt.rendered.thinking_enabled && defaults.non_thinking.has_value())
            ? *defaults.non_thinking
            : defaults.thinking;

    req.sampling.temperature = static_cast<float>(
        parse_float_field(body, "temperature", Bound{0.0, "0.0"}, Bound{2.0, "2.0"})
            .value_or(active_defaults.temperature));
    req.sampling.top_p = static_cast<float>(
        parse_float_field(body, "top_p", Bound{0.0, "0.0"}, Bound{1.0, "1.0"})
            .value_or(active_defaults.top_p));
    if (req.sampling.top_p <= 0.0f) throw BadRequest("'top_p' must be in (0, 1]", "top_p");

    if (const auto k = parse_int_field(body, "top_k", Bound{-1, "-1"})) {
        if (*k > 0) req.sampling.top_k = clamp_int(*k);
        else req.sampling.top_k = std::nullopt;
    } else {
        req.sampling.top_k = active_defaults.top_k;
    }
    req.sampling.min_p = static_cast<float>(
        parse_float_field(body, "min_p", Bound{0.0, "0.0"}, Bound{1.0, "1.0"})
            .value_or(active_defaults.min_p));
    req.sampling.presence_penalty = static_cast<float>(
        parse_float_field(body, "presence_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"})
            .value_or(active_defaults.presence_penalty));
    req.sampling.frequency_penalty = static_cast<float>(
        parse_float_field(body, "frequency_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"})
            .value_or(active_defaults.frequency_penalty));
    if (const auto rp =
            parse_float_field(body, "repetition_penalty", std::nullopt, Bound{100.0, "100.0"})) {
        const float rpf = static_cast<float>(*rp);
        if (!std::isfinite(rpf) || rpf <= 0.0f || !std::isfinite(1.0f / rpf)) {
            throw BadRequest("'repetition_penalty' must be in (0.0, 100.0]", "repetition_penalty");
        }
        req.sampling.repetition_penalty = rpf;
    } else {
        req.sampling.repetition_penalty = active_defaults.repetition_penalty;
    }
    if (const auto seed = parse_int_field(body, "seed")) {
        req.sampling.seed = static_cast<uint64_t>(*seed);
    }

    if (const Json* stop = find_non_null(body, "stop")) {
        if (stop->is_string()) {
            req.stop.push_back(stop->get<std::string>());
        } else if (stop->is_array() &&
                   std::all_of(stop->begin(), stop->end(), [](const Json& s) { return s.is_string(); })) {
            for (const Json& s : *stop) req.stop.push_back(s.get<std::string>());
        } else {
            throw BadRequest("'stop' must be a string or a list of strings", "stop");
        }
    }

    if (const Json* st = find_non_null(body, "stream")) {
        if (!st->is_boolean()) throw BadRequest("'stream' must be a boolean", "stream");
        req.stream = st->get<bool>();
    }
    if (const auto it = body.find("stream_options"); it != body.end() && truthy(*it)) {
        if (!it->is_object()) throw BadRequest("'stream_options' must be an object", "stream_options");
        if (const auto u = it->find("include_usage"); u != it->end()) req.include_usage = truthy(*u);
    }

    req.max_new_tokens = static_cast<int>(std::min(max_tokens.value_or(room), room));
    req.prompt_ids = std::move(prompt.rendered.ids);
    req.prefill_ids = std::move(prompt.rendered.prefill_ids);
    req.prompt_text = std::move(prompt.rendered.text);
    req.tool_param_types = std::move(prompt.tool_param_types);
    req.has_tools = prompt.has_tools;
    return req;
}

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const Sampling& defaults, const ImageOptions& image_options,
                          std::string_view append_system) {
    return parse_request(body, fmt, max_model_len, SamplingDefaults{defaults, std::nullopt},
                         image_options, append_system);
}

int64_t count_prompt_tokens(const Json& body, const text::ChatFormat& fmt,
                            const ImageOptions& image_options, std::string_view append_system) {
    const RenderedChatPrompt prompt = render_chat_prompt(body, fmt, image_options, append_system);
    return static_cast<int64_t>(prompt.rendered.ids.size());
}

Json error_body(int status, std::string_view message, const std::optional<std::string>& param) {
    const char* kind = status == 400 ? "invalid_request_error"
                       : status == 404 ? "not_found_error"
                       : status == 503 ? "server_busy"
                       : status == 504 ? "timeout_error"
                                       : "server_error";
    return Json{{"error",
                 {{"message", message},
                  {"type", kind},
                  {"param", param.has_value() ? Json(*param) : Json()},
                  {"code", status}}}};
}

Json delta_json(const text::Delta& d) {
    if (!d.reasoning_content.empty()) return Json{{"reasoning_content", d.reasoning_content}};
    if (!d.content.empty()) return Json{{"content", d.content}};
    const text::ToolCallDelta& tc = *d.tool_call;
    if (tc.id.has_value()) {
        return Json{{"tool_calls",
                     Json::array({Json{{"index", tc.index},
                                       {"id", *tc.id},
                                       {"type", "function"},
                                       {"function",
                                        {{"name", tc.name.has_value() ? Json(*tc.name) : Json()},
                                         {"arguments", tc.arguments}}}}})}};
    }
    return Json{{"tool_calls",
                 Json::array({Json{{"index", tc.index},
                                   {"function", {{"arguments", tc.arguments}}}}})}};
}

Json chunk_json(std::string_view id, int64_t created, std::string_view model_id, Json delta,
                const std::optional<std::string>& finish_reason, bool include_usage,
                std::optional<int> completion_tokens) {
    Json c{{"id", id},
           {"object", "chat.completion.chunk"},
           {"created", created},
           {"model", model_id},
           {"system_fingerprint", nullptr},
           {"choices",
            Json::array({Json{{"index", 0},
                              {"delta", std::move(delta)},
                              {"logprobs", nullptr},
                              {"finish_reason", finish_reason.has_value() ? Json(*finish_reason) : Json()}}})}};
    if (include_usage) {
        c["usage"] = nullptr;
        if (completion_tokens.has_value()) c["x_completion_tokens"] = *completion_tokens;
    }
    return c;
}

Json usage_json(int prompt_tokens, int completion_tokens, int cached_tokens, int reasoning_tokens) {
    const int hit = std::clamp(cached_tokens, 0, std::max(0, prompt_tokens));
    const int miss = std::max(0, prompt_tokens - hit);
    const int thought = std::clamp(reasoning_tokens, 0, std::max(0, completion_tokens));
    return Json{
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + completion_tokens},
        {"prompt_tokens_details", Json{{"cached_tokens", hit}}},
        {"completion_tokens_details", Json{{"reasoning_tokens", thought}}},
        {"prompt_cache_hit_tokens", hit},
        {"prompt_cache_miss_tokens", miss},
    };
}

Json usage_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                      int prompt_tokens, int completion_tokens, int cached_tokens,
                      int reasoning_tokens) {
    return Json{{"id", id},
                {"object", "chat.completion.chunk"},
                {"created", created},
                {"model", model_id},
                {"system_fingerprint", nullptr},
                {"choices", Json::array()},
                {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens,
                                     reasoning_tokens)}};
}

Json completion_json(std::string_view id, int64_t created, std::string_view model_id,
                     const text::Completion& result, int prompt_tokens, int completion_tokens,
                     int cached_tokens, int reasoning_tokens) {
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
        Json calls = Json::array();
        for (const text::ToolCall& tc : result.tool_calls) {
            calls.push_back(Json{{"id", tc.id},
                                 {"type", "function"},
                                 {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
        }
        message["tool_calls"] = std::move(calls);
    }
    return Json{{"id", id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_id},
                {"system_fingerprint", nullptr},
                {"choices",
                 Json::array({Json{{"index", 0},
                                   {"message", std::move(message)},
                                   {"logprobs", nullptr},
                                   {"finish_reason",
                                    result.finish_reason.has_value() ? Json(*result.finish_reason) : Json()}}})},
                {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens,
                                     reasoning_tokens)}};
}

template <class T>
Json opt_json(const std::optional<T>& v) {
    return v.has_value() ? Json(*v) : Json();
}

Json stats_json(const LiveStats& s, const SchedulerStats& q) {
    const GenerateStats& lr = s.last_request;
    const telemetry::Snapshot tel = telemetry::sample(s.gpu_pci_bus_id);
    const int prefilled = std::max(0, lr.prompt_tokens - lr.reused_tokens);
    const double prefill_tok_s = lr.prefill_s > 0.0 ? static_cast<double>(prefilled) / lr.prefill_s : 0.0;
    const double decode_tok_s =
        (lr.decode_s > 0.0 && lr.generated_tokens > 1)
            ? static_cast<double>(lr.generated_tokens - 1) / lr.decode_s
            : 0.0;
    const double spec_tpr =
        lr.spec_rounds > 0
            ? static_cast<double>(lr.spec_accepted_tokens + lr.spec_rounds) / static_cast<double>(lr.spec_rounds)
            : 0.0;

    return Json{
        {"model", s.model_id},
        {"gpu",
         {{"name", s.gpu_name},
          {"cc", s.gpu_cc},
          {"sms", s.gpu_sms},
          {"vram_used_bytes", s.vram_used_bytes},
          {"vram_total_bytes", s.vram_total_bytes},
          {"util_pct", opt_json(tel.gpu.util_pct)},
          {"power_w", opt_json(tel.gpu.power_w)},
          {"power_limit_w", opt_json(tel.gpu.power_limit_w)},
          {"temp_c", opt_json(tel.gpu.temp_c)}}},
        {"system",
         {{"cpu_name", tel.system.cpu_name},
          {"cpu_pct", opt_json(tel.system.cpu_pct)},
          {"ram_used_bytes", tel.system.ram_used_bytes},
          {"ram_total_bytes", tel.system.ram_total_bytes},
          {"swap_used_bytes", tel.system.swap_used_bytes},
          {"swap_total_bytes", tel.system.swap_total_bytes}}},
        {"ready_s", s.ready_s},
        {"precision", s.precision_name},
        {"dense", s.dense_summary},
        {"kv",
         {{"format", std::string(kv::name_of(s.kv_format))},
          {"bytes", s.kv_bytes},
          {"used_tokens", s.used_ctx_tokens},
          {"max_tokens", s.max_ctx_tokens}}},
        {"prefill_chunk_tokens", s.prefill_chunk_tokens},
        {"drafter",
         {{"kind", std::string(draft::name_of(s.drafter))},
          {"min_confidence", s.drafter_min_confidence}}},
        {"edit", std::string(edit::name_of(s.edit_kind))},
        {"has_vision", s.has_vision},
        {"parking",
         {{"host", tier_usage_json(s.parking.host)},
          {"disk", tier_usage_json(s.parking.disk)}}},
        {"queue",
         {{"running", q.running},
          {"waiting", q.waiting},
          {"max_queue", q.max_queue}}},
        {"last_request",
         {{"prompt_tokens", lr.prompt_tokens},
          {"reused_tokens", lr.reused_tokens},
          {"generated_tokens", lr.generated_tokens},
          {"prefill_s", lr.prefill_s},
          {"decode_s", lr.decode_s},
          {"ttft_s", lr.ttft_s},
          {"prefill_tok_s", prefill_tok_s},
          {"decode_tok_s", decode_tok_s},
          {"spec_rounds", lr.spec_rounds},
          {"spec_accepted_tokens", lr.spec_accepted_tokens},
          {"spec_tokens_per_round", spec_tpr},
          {"reuse", std::string(name_of(lr.reuse))},
          {"finish", std::string(name_of(lr.finish))}}},
    };
}

std::string dump(const Json& value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

}  // namespace seppia::serve
