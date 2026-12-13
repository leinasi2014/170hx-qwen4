#include "core/host/os.h"
#include "image/image.h"
#include "serve/anthropic.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve/responses.h"
#include "text/chat.h"
#include "text/unicode.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr const char* k_png_1x1_b64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

struct SseEvent {
    std::string event;
    std::string data;
};

std::vector<SseEvent> parse_sse_events(const std::string& body) {
    std::vector<SseEvent> out;
    std::string cur_event;
    std::string cur_data;
    std::size_t pos = 0;
    while (pos <= body.size()) {
        const std::size_t nl = body.find('\n', pos);
        std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            if (!cur_event.empty() || !cur_data.empty()) {
                out.push_back(SseEvent{std::move(cur_event), std::move(cur_data)});
                cur_event.clear();
                cur_data.clear();
            }
        } else if (line.starts_with("event: ")) {
            cur_event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            if (!cur_data.empty()) cur_data.push_back('\n');
            cur_data.append(line.substr(6));
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (!cur_event.empty() || !cur_data.empty()) {
        out.push_back(SseEvent{std::move(cur_event), std::move(cur_data)});
    }
    return out;
}

text::ChatFormat make_protocol_qwen4_format() {
    Json vocab = Json::object();
    int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        vocab[text::unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
    }
    vocab["un"] = 256;
    vocab["wr"] = 257;
    vocab["ap"] = 258;
    vocab["wrap"] = 259;
    vocab["unwrap"] = 260;

    Json merges = Json::array({"u n", "w r", "a p", "wr ap", "un wrap"});
    const std::vector<std::string> specials = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
        "<|image_pad|>", "<tool_call>",  "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>",       "</think>",
    };
    Json added = Json::array();
    int32_t id = 261;
    for (const std::string& tok : specials) {
        added.push_back(Json{{"id", id++}, {"content", tok}, {"special", true}});
    }

    Json root = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", vocab},
          {"merges", merges}}},
    };

    const std::string tmpl = R"JINJA({%- macro render_content(content) -%}
{%- if content is string -%}{{- content -}}
{%- elif content is iterable and content is not mapping -%}
{%- for item in content -%}
{%- if item is string -%}{{- item -}}
{%- elif item.get('type') == 'text' -%}{{- item.get('text', '') -}}
{%- elif item.get('type') in ('image', 'image_url') -%}{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
{%- if reasoning_effort == 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}
{%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}{{- '\n<tools>\n' -}}{%- for t in tools -%}{{- t | tojson -}}{{- '\n' -}}{%- endfor -%}{{- '</tools>' -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<|im_start|>assistant\n<think>' + (m.reasoning_content or '') + '</think>' + render_content(m.content) -}}
{%- if m.get('tool_calls') -%}
{%- for tc in m.tool_calls -%}
{{- '<tool_call>\n<function=' + tc.function.name + '>\n' -}}
{%- for k, v in tc.function.arguments | items -%}
{{- '<parameter=' + k + '>\n' + (v if v is string else (v | tojson)) + '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- elif m.role == 'tool' -%}
{{- '<|im_start|>tool\n' + render_content(m.content) + '\n<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + render_content(m.content) + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%})JINJA";
    return text::ChatFormat::from_parts(text::Tokenizer::from_json(root.dump()), tmpl);
}

class TitoTestEngine final : public Engine {
  public:
    struct Record {
        std::vector<int32_t> prompt_ids;
        ReuseMode reuse = ReuseMode::none;
        int reused_tokens = 0;
        int image_count = 0;
        std::vector<PromptImage> images;
    };

    using ResponderFn = std::function<std::vector<int32_t>(const Prompt&)>;

    explicit TitoTestEngine(ResponderFn responder, bool has_vision = true, int max_ctx = 4096)
        : responder_(std::move(responder)), has_vision_(has_vision), max_ctx_(max_ctx) {}

    std::string_view model_id() const noexcept override { return "qwen4-35b-a3b"; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    bool has_vision() const noexcept override { return has_vision_; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = "qwen4-35b-a3b";
        st.max_ctx_tokens = max_ctx_;
        st.has_vision = has_vision_;
        return st;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling&,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken, std::atomic<int>* reused_tokens_out) override {
        int reused = 0;
        ReuseMode reuse = ReuseMode::none;
        {
            std::lock_guard lock(mu_);
            if (!last_seq_.empty() && last_seq_.size() < prompt.ids.size() &&
                std::equal(last_seq_.begin(), last_seq_.end(), prompt.ids.begin())) {
                reused = static_cast<int>(last_seq_.size());
                reuse = ReuseMode::extend;
            }
            records_.push_back(Record{
                std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()),
                reuse,
                reused,
                static_cast<int>(prompt.images.size()),
                std::vector<PromptImage>(prompt.images.begin(), prompt.images.end()),
            });
        }
        if (reused_tokens_out != nullptr) {
            reused_tokens_out->store(reused, std::memory_order_release);
        }

        const std::vector<int32_t> out = responder_(prompt);
        const std::unordered_set<int32_t> stops(stop_ids.begin(), stop_ids.end());
        const int cap = std::min(static_cast<int>(out.size()), std::max(0, max_new_tokens));

        std::vector<int32_t> emitted;
        FinishReason finish = FinishReason::stop;
        bool hit_stop = false;
        for (int i = 0; i < cap; ++i) {
            const int32_t tok = out[static_cast<std::size_t>(i)];
            emitted.push_back(tok);
            const bool more =
                on_tokens ? on_tokens(std::span<const int32_t>(&tok, 1)) : true;
            if (stops.contains(tok)) {
                hit_stop = true;
                break;
            }
            if (!more) {
                finish = (i + 1 >= max_new_tokens) ? FinishReason::length : FinishReason::stop;
                break;
            }
        }
        if (!hit_stop && cap == max_new_tokens && max_new_tokens < static_cast<int>(out.size())) {
            finish = FinishReason::length;
        }

        const int materialized =
            hit_stop ? std::max(0, static_cast<int>(emitted.size()) - 1)
                     : static_cast<int>(emitted.size());

        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.reused_tokens = reused;
        st.generated_tokens = static_cast<int>(emitted.size());
        st.materialized_tokens = materialized;
        st.drafter_synced = true;
        st.reuse = reuse;
        st.finish = finish;

        {
            std::lock_guard lock(mu_);
            last_seq_.assign(prompt.ids.begin(), prompt.ids.end());
            last_seq_.insert(last_seq_.end(), emitted.begin(),
                             emitted.begin() + static_cast<std::ptrdiff_t>(materialized));
        }
        return st;
    }

    std::vector<Record> records() const {
        std::lock_guard lock(mu_);
        return records_;
    }

    void reset_session() {
        std::lock_guard lock(mu_);
        last_seq_.clear();
    }

  private:
    ResponderFn responder_;
    bool has_vision_ = true;
    int max_ctx_ = 4096;
    mutable std::mutex mu_;
    std::vector<int32_t> last_seq_;
    std::vector<Record> records_;
};

void test_http_tito_drift_zero_race() {
    const text::ChatFormat fmt = make_protocol_qwen4_format();
    const int32_t tok_un = 256;
    const int32_t tok_wrap = 259;
    const int32_t tok_think_end = *fmt.tokenizer().token_id("</think>");
    const int32_t tok_im_end = *fmt.tokenizer().token_id("<|im_end|>");

    TitoTestEngine engine([&](const Prompt&) {
        return std::vector<int32_t>{tok_think_end, tok_un, tok_wrap, tok_im_end};
    });

    serve::ServerOptions opts;
    opts.model_id = "qwen4-35b-a3b";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json turn1 = {
        {"model", "qwen4-35b-a3b"},
        {"messages", Json::array({{{"role", "user"}, {"content", "say unwrap"}}})},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
    };
    const auto r1 = cli.Post("/v1/chat/completions", turn1.dump(), "application/json");
    SEPPIA_TEST_CHECK(r1 != nullptr);
    SEPPIA_TEST_EQ(r1->status, 200);
    SEPPIA_TEST_CHECK(r1->body.find("[DONE]") != std::string::npos);

    const Json turn2 = {
        {"model", "qwen4-35b-a3b"},
        {"messages",
         Json::array({
             {{"role", "user"}, {"content", "say unwrap"}},
             {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
             {{"role", "user"}, {"content", "again"}},
         })},
        {"stream", false},
    };
    const auto r2 = cli.Post("/v1/chat/completions", turn2.dump(), "application/json");
    SEPPIA_TEST_CHECK(r2 != nullptr);
    SEPPIA_TEST_EQ(r2->status, 200);

    const auto recs = engine.records();
    SEPPIA_TEST_EQ(recs.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(recs[1].reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(recs[1].reused_tokens, static_cast<int>(recs[0].prompt_ids.size()) + 3);

    const Json turn2_edited = {
        {"model", "qwen4-35b-a3b"},
        {"messages",
         Json::array({
             {{"role", "user"}, {"content", "say unwrap"}},
             {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap!"}},
             {{"role", "user"}, {"content", "again"}},
         })},
        {"stream", false},
    };
    const auto r3 = cli.Post("/v1/chat/completions", turn2_edited.dump(), "application/json");
    SEPPIA_TEST_CHECK(r3 != nullptr);
    SEPPIA_TEST_EQ(r3->status, 200);
    const auto recs3 = engine.records();
    SEPPIA_TEST_CHECK(recs3[2].reuse == ReuseMode::none);

    server.stop();
}

void test_anthropic_messages_and_count_tokens() {
    const text::ChatFormat fmt = make_protocol_qwen4_format();
    enum class Mode { full_tool, plain_stop_seq, long_text };
    Mode mode = Mode::full_tool;

    TitoTestEngine engine(
        [&](const Prompt&) {
            std::string reply;
            if (mode == Mode::full_tool) {
                reply =
                    "check city</think>Let me look it up."
                    "<tool_call>\n<function=get_weather>\n"
                    "<parameter=city>\nTokyo\n</parameter>\n"
                    "<parameter=days>\n2\n</parameter>\n"
                    "</function>\n</tool_call><|im_end|>";
            } else if (mode == Mode::plain_stop_seq) {
                reply = "thinking</think>alpha STOP_HERE omega<|im_end|>";
            } else {
                reply = "</think>abcdefghijklmnopqrstuvwxyz0123456789<|im_end|>";
            }
            return fmt.tokenizer().encode(reply, true);
        },
        /*has_vision=*/true, /*max_ctx=*/1024);

    serve::ServerOptions opts;
    opts.model_id = "qwen4-35b-a3b";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json tools = Json::array({
        {{"name", "get_weather"},
         {"description", "Get weather"},
         {"input_schema",
          {{"type", "object"},
           {"properties",
            {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}}}}},
        {{"name", "calc"},
         {"description", "Math"},
         {"input_schema", {{"type", "object"}, {"properties", {{"expr", {{"type", "string"}}}}}}}},
    });

    {
        const Json req = {
            {"model", "claude-sonnet"},
            {"max_tokens", 256},
            {"system", "You are helpful."},
            {"tools", tools},
            {"tool_choice", {{"type", "tool"}, {"name", "get_weather"}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "Weather in Tokyo?"}}})},
        };
        const auto res = cli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_CHECK(j.at("id").get<std::string>().starts_with("msg_"));
        SEPPIA_TEST_EQ(j.at("type").get<std::string>(), std::string("message"));
        SEPPIA_TEST_EQ(j.at("role").get<std::string>(), std::string("assistant"));
        SEPPIA_TEST_EQ(j.at("stop_reason").get<std::string>(), std::string("tool_use"));
        SEPPIA_TEST_CHECK(j.at("stop_sequence").is_null());
        SEPPIA_TEST_EQ(j.at("content").size(), std::size_t{3});
        SEPPIA_TEST_EQ(j["content"][0].at("type").get<std::string>(), std::string("thinking"));
        SEPPIA_TEST_EQ(j["content"][0].at("thinking").get<std::string>(), std::string("check city"));
        SEPPIA_TEST_EQ(j["content"][1].at("type").get<std::string>(), std::string("text"));
        SEPPIA_TEST_EQ(j["content"][1].at("text").get<std::string>(), std::string("Let me look it up."));
        SEPPIA_TEST_EQ(j["content"][2].at("type").get<std::string>(), std::string("tool_use"));
        SEPPIA_TEST_EQ(j["content"][2].at("name").get<std::string>(), std::string("get_weather"));
        SEPPIA_TEST_EQ(j["content"][2].at("input").at("city").get<std::string>(), std::string("Tokyo"));
        SEPPIA_TEST_EQ(j["content"][2].at("input").at("days").get<int>(), 2);
        SEPPIA_TEST_CHECK(j.at("usage").at("output_tokens").get<int>() > 0);

        const std::string prompt_str = fmt.tokenizer().decode(engine.records().back().prompt_ids);
        SEPPIA_TEST_CHECK(prompt_str.find("\"get_weather\"") != std::string::npos);
        SEPPIA_TEST_CHECK(prompt_str.find("\"calc\"") == std::string::npos);
    }

    {
        const Json req = {
            {"model", "claude-sonnet"},
            {"max_tokens", 256},
            {"tools", tools},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "Stream Tokyo weather"}}})},
        };
        const auto res = cli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("[DONE]") == std::string::npos);

        const auto events = parse_sse_events(res->body);
        SEPPIA_TEST_CHECK(events.size() >= 10);
        SEPPIA_TEST_EQ(events.front().event, std::string("message_start"));
        SEPPIA_TEST_EQ(events.back().event, std::string("message_stop"));

        int open_block = -1;
        int last_closed = -1;
        bool saw_sig = false;
        std::string thinking_acc;
        std::string text_acc;
        std::string json_acc;
        std::string final_stop_reason;

        for (const SseEvent& ev : events) {
            const Json d = Json::parse(ev.data);
            SEPPIA_TEST_EQ(d.at("type").get<std::string>(), ev.event);
            if (ev.event == "content_block_start") {
                SEPPIA_TEST_EQ(open_block, -1);
                open_block = d.at("index").get<int>();
                SEPPIA_TEST_EQ(open_block, last_closed + 1);
            } else if (ev.event == "content_block_delta") {
                SEPPIA_TEST_EQ(d.at("index").get<int>(), open_block);
                const std::string dt = d.at("delta").at("type").get<std::string>();
                if (dt == "thinking_delta") thinking_acc += d["delta"].at("thinking").get<std::string>();
                if (dt == "signature_delta") saw_sig = true;
                if (dt == "text_delta") text_acc += d["delta"].at("text").get<std::string>();
                if (dt == "input_json_delta") json_acc += d["delta"].at("partial_json").get<std::string>();
            } else if (ev.event == "content_block_stop") {
                SEPPIA_TEST_EQ(d.at("index").get<int>(), open_block);
                last_closed = open_block;
                open_block = -1;
            } else if (ev.event == "message_delta") {
                SEPPIA_TEST_EQ(open_block, -1);
                final_stop_reason = d.at("delta").at("stop_reason").get<std::string>();
            }
        }
        SEPPIA_TEST_EQ(open_block, -1);
        SEPPIA_TEST_EQ(last_closed, 2);
        SEPPIA_TEST_CHECK(saw_sig);
        SEPPIA_TEST_EQ(thinking_acc, std::string("check city"));
        SEPPIA_TEST_EQ(text_acc, std::string("Let me look it up."));
        const Json parsed_args = Json::parse(json_acc);
        SEPPIA_TEST_EQ(parsed_args.at("city").get<std::string>(), std::string("Tokyo"));
        SEPPIA_TEST_EQ(parsed_args.at("days").get<int>(), 2);
        SEPPIA_TEST_EQ(final_stop_reason, std::string("tool_use"));
    }

    {
        mode = Mode::plain_stop_seq;
        const Json req = {
            {"model", "claude-sonnet"},
            {"max_tokens", 128},
            {"stop_sequences", Json::array({"NEVER", "STOP_HERE"})},
            {"messages", Json::array({{{"role", "user"}, {"content", "stop test"}}})},
        };
        const auto res = cli.Post("/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("stop_reason").get<std::string>(), std::string("stop_sequence"));
        SEPPIA_TEST_EQ(j.at("stop_sequence").get<std::string>(), std::string("STOP_HERE"));
        SEPPIA_TEST_EQ(j.at("content")[1].at("text").get<std::string>(), std::string("alpha "));
    }

    {
        mode = Mode::long_text;
        const Json req = {
            {"model", "claude-sonnet"},
            {"max_tokens", 5},
            {"thinking", {{"type", "disabled"}}},
            {"output_config", {{"effort", "high"}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "short"}}})},
        };
        const auto res = cli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("stop_reason").get<std::string>(), std::string("max_tokens"));
        SEPPIA_TEST_CHECK(j.at("stop_sequence").is_null());
        const std::string decoded_off = fmt.tokenizer().decode(engine.records().back().prompt_ids);
        SEPPIA_TEST_CHECK(decoded_off.find("Reasoning effort is set to off.") != std::string::npos);

        const Json bad_effort = {
            {"model", "claude-sonnet"},
            {"max_tokens", 16},
            {"thinking", {{"type", "disabled"}}},
            {"output_config", {{"effort", "bogus"}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "short"}}})},
        };
        const auto bad_eff_res = cli.Post("/v1/messages", bad_effort.dump(), "application/json");
        SEPPIA_TEST_CHECK(bad_eff_res != nullptr);
        SEPPIA_TEST_EQ(bad_eff_res->status, 400);

        std::string hdr =
            "x-anthropic-billing-header: my_cch=11111; cch=a5145;\nBody line keeps cch=99999;";
        serve::normalize_anthropic_billing_header(hdr);
        SEPPIA_TEST_EQ(
            hdr,
            std::string("x-anthropic-billing-header: my_cch=11111; cch=fffff;\nBody line keeps cch=99999;"));

        std::string hdr_body_only = "x-anthropic-billing-header: cc_version=2.1;\ncch=a5145;";
        serve::normalize_anthropic_billing_header(hdr_body_only);
        SEPPIA_TEST_EQ(hdr_body_only,
                       std::string("x-anthropic-billing-header: cc_version=2.1;\ncch=a5145;"));
    }

    {
        mode = Mode::plain_stop_seq;
        const Json req_a = {
            {"model", "claude-sonnet"},
            {"max_tokens", 64},
            {"system",
             Json::array({
                 {{"type", "text"},
                  {"text", "x-anthropic-billing-header: cc_version=2.1.101; cc_entrypoint=cli; cch=a5145;"}},
                 {{"type", "text"}, {"text", "You are Claude Code."}},
             })},
            {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
        };
        const Json req_b = {
            {"model", "claude-sonnet"},
            {"max_tokens", 64},
            {"system",
             Json::array({
                 {{"type", "text"},
                  {"text", "x-anthropic-billing-header: cc_version=2.1.101; cc_entrypoint=cli; cch=9f02b;"}},
                 {{"type", "text"}, {"text", "You are Claude Code."}},
             })},
            {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
        };
        const auto ra = cli.Post("/v1/messages", req_a.dump(), "application/json");
        const auto rb = cli.Post("/v1/messages", req_b.dump(), "application/json");
        SEPPIA_TEST_CHECK(ra != nullptr && rb != nullptr);
        SEPPIA_TEST_EQ(ra->status, 200);
        SEPPIA_TEST_EQ(rb->status, 200);
        const auto recs = engine.records();
        SEPPIA_TEST_CHECK(recs.size() >= 2);
        const auto& ids_a = recs[recs.size() - 2].prompt_ids;
        const auto& ids_b = recs[recs.size() - 1].prompt_ids;
        SEPPIA_TEST_CHECK(ids_a == ids_b);
        const std::string decoded = fmt.tokenizer().decode(ids_a);
        SEPPIA_TEST_CHECK(decoded.find("cch=fffff;") != std::string::npos);
        SEPPIA_TEST_CHECK(decoded.find("cch=a5145;") == std::string::npos);
    }

    {
        const Json req_tr = {
            {"model", "claude-sonnet"},
            {"max_tokens", 64},
            {"tools", tools},
            {"output_config", {{"effort", "low"}}},
            {"messages",
             Json::array({
                 {{"role", "user"},
                  {"content",
                   Json::array({
                       {{"type", "text"}, {"text", "Inspect"}},
                       {{"type", "image"},
                        {"source",
                         {{"type", "base64"}, {"media_type", "image/png"}, {"data", k_png_1x1_b64}}}},
                   })}},
                 {{"role", "assistant"},
                  {"content",
                   Json::array({
                       {{"type", "redacted_thinking"}, {"data", "opaque"}},
                       {{"type", "thinking"}, {"thinking", "use tool"}},
                       {{"type", "tool_use"},
                        {"id", "toolu_1"},
                        {"name", "get_weather"},
                        {"input", {{"city", "Paris"}}}},
                   })}},
                 {{"role", "user"},
                  {"content",
                   Json::array({
                       {{"type", "text"}, {"text", "Trailing user note"}},
                       {{"type", "tool_result"},
                        {"tool_use_id", "toolu_1"},
                        {"is_error", true},
                        {"content", "timeout"}},
                   })}},
             })},
        };
        const auto res = cli.Post("/v1/messages", req_tr.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const auto rec = engine.records().back();
        SEPPIA_TEST_EQ(rec.image_count, 1);
        const std::string decoded = fmt.tokenizer().decode(rec.prompt_ids);
        const std::size_t tool_pos = decoded.find("<|im_start|>tool\nTool error: timeout");
        const std::size_t user_pos = decoded.find("<|im_start|>user\nTrailing user note");
        SEPPIA_TEST_CHECK(tool_pos != std::string::npos);
        SEPPIA_TEST_CHECK(user_pos != std::string::npos);
        SEPPIA_TEST_CHECK(tool_pos < user_pos);
        SEPPIA_TEST_CHECK(decoded.find("Reasoning effort is set to low.") != std::string::npos);
    }

    {
        const std::size_t calls_before = engine.records().size();
        const Json count_req = {
            {"model", "claude-sonnet"},
            {"system", "Count me"},
            {"messages", Json::array({{{"role", "user"}, {"content", std::string(1200, 'x')}}})},
        };
        const auto res = cli.Post("/v1/messages/count_tokens", count_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_CHECK(j.at("input_tokens").get<int64_t>() > 1200);
        SEPPIA_TEST_EQ(engine.records().size(), calls_before);

        const auto bad = cli.Post("/v1/messages",
                                  Json{{"model", "m"},
                                       {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}}
                                      .dump(),
                                  "application/json");
        SEPPIA_TEST_CHECK(bad != nullptr);
        SEPPIA_TEST_EQ(bad->status, 400);
        const Json bj = Json::parse(bad->body);
        SEPPIA_TEST_EQ(bj.at("type").get<std::string>(), std::string("error"));
        SEPPIA_TEST_EQ(bj.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    server.stop();
}

void test_openai_responses_lifecycle_and_chaining() {
    const text::ChatFormat fmt = make_protocol_qwen4_format();
    const int32_t tok_un = 256;
    const int32_t tok_wrap = 259;
    const int32_t tok_think_end = *fmt.tokenizer().token_id("</think>");
    const int32_t tok_im_end = *fmt.tokenizer().token_id("<|im_end|>");

    enum class Mode { tool_call, drifted_text, long_text, throw_err };
    Mode mode = Mode::tool_call;

    TitoTestEngine engine([&](const Prompt&) -> std::vector<int32_t> {
        if (mode == Mode::throw_err) throw std::runtime_error("synthetic responses failure");
        if (mode == Mode::tool_call) {
            const std::string reply =
                "call tool</think>"
                "<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nTokyo\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>";
            return fmt.tokenizer().encode(reply, true);
        }
        if (mode == Mode::drifted_text) {
            return std::vector<int32_t>{tok_think_end, tok_un, tok_wrap, tok_im_end};
        }
        return fmt.tokenizer().encode("plan</think>abcdefghijklmnopqrstuvwxyz0123456789<|im_end|>", true);
    });

    serve::ServerOptions opts;
    opts.model_id = "qwen4-35b-a3b";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json resp_tools = Json::array({
        {{"type", "function"},
         {"name", "get_weather"},
         {"description", "Weather lookup"},
         {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}},
    });

    std::string resp1_id;
    std::string call1_id;
    {
        mode = Mode::tool_call;
        const Json req = {
            {"model", "qwen4-35b-a3b"},
            {"instructions", "Use tools accurately."},
            {"input", "Weather in Tokyo?"},
            {"tools", resp_tools},
            {"reasoning", {{"effort", "high"}}},
        };
        const auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        resp1_id = j.at("id").get<std::string>();
        SEPPIA_TEST_CHECK(resp1_id.starts_with("resp_"));
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("response"));
        SEPPIA_TEST_EQ(j.at("status").get<std::string>(), std::string("completed"));
        SEPPIA_TEST_EQ(j.at("output").size(), std::size_t{2});
        SEPPIA_TEST_EQ(j["output"][0].at("type").get<std::string>(), std::string("reasoning"));
        SEPPIA_TEST_EQ(j["output"][1].at("type").get<std::string>(), std::string("function_call"));
        const std::string fc_id = j["output"][1].at("id").get<std::string>();
        call1_id = j["output"][1].at("call_id").get<std::string>();
        SEPPIA_TEST_CHECK(fc_id.starts_with("fc_"));
        SEPPIA_TEST_CHECK(call1_id.starts_with("call_"));
        SEPPIA_TEST_CHECK(!call1_id.starts_with("call_call_"));
        SEPPIA_TEST_EQ(j["output"][1].at("name").get<std::string>(), std::string("get_weather"));
        SEPPIA_TEST_CHECK(j.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);

        const auto get_res = cli.Get("/v1/responses/" + resp1_id);
        SEPPIA_TEST_CHECK(get_res != nullptr);
        SEPPIA_TEST_EQ(get_res->status, 200);
        SEPPIA_TEST_EQ(Json::parse(get_res->body).at("id").get<std::string>(), resp1_id);
    }

    std::string resp2_id;
    {
        mode = Mode::drifted_text;
        const Json req2 = {
            {"model", "qwen4-35b-a3b"},
            {"instructions", "Use tools accurately."},
            {"previous_response_id", resp1_id},
            {"tools", resp_tools},
            {"input",
             Json::array({{{"type", "function_call_output"},
                           {"call_id", call1_id},
                           {"output", "Tokyo: 22C"}}})},
        };
        const auto res2 = cli.Post("/v1/responses", req2.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr);
        SEPPIA_TEST_EQ(res2->status, 200);
        const Json j2 = Json::parse(res2->body);
        resp2_id = j2.at("id").get<std::string>();
        SEPPIA_TEST_EQ(j2.at("previous_response_id").get<std::string>(), resp1_id);
        SEPPIA_TEST_EQ(j2.at("output")[0].at("type").get<std::string>(), std::string("message"));
        SEPPIA_TEST_EQ(j2["output"][0].at("content")[0].at("text").get<std::string>(),
                       std::string("unwrap"));
        const std::string p2 = fmt.tokenizer().decode(engine.records().back().prompt_ids);
        SEPPIA_TEST_CHECK(p2.find("<|im_start|>tool\nTokyo: 22C") != std::string::npos);

        const Json req3 = {
            {"model", "qwen4-35b-a3b"},
            {"instructions", "Use tools accurately."},
            {"previous_response_id", resp2_id},
            {"tools", resp_tools},
            {"input", "Confirm"},
        };
        const auto res3 = cli.Post("/v1/responses", req3.dump(), "application/json");
        SEPPIA_TEST_CHECK(res3 != nullptr);
        SEPPIA_TEST_EQ(res3->status, 200);
        const Json j3 = Json::parse(res3->body);
        SEPPIA_TEST_CHECK(engine.records().back().reuse == ReuseMode::extend);
        SEPPIA_TEST_CHECK(j3.at("usage").at("input_tokens_details").at("cached_tokens").get<int>() > 0);
    }

    {
        const std::size_t calls_before = engine.records().size();
        const Json tok_req = {
            {"model", "qwen4-35b-a3b"},
            {"instructions", "Use tools accurately."},
            {"previous_response_id", resp2_id},
            {"input", "Count this turn"},
        };
        const auto res = cli.Post("/v1/responses/input_tokens", tok_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("response.input_tokens"));
        SEPPIA_TEST_CHECK(j.at("input_tokens").get<int64_t>() > 10);
        SEPPIA_TEST_EQ(engine.records().size(), calls_before);

        const Json tok_no_input = {
            {"model", "qwen4-35b-a3b"},
            {"previous_response_id", resp2_id},
        };
        const auto res_no_in =
            cli.Post("/v1/responses/input_tokens", tok_no_input.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_no_in != nullptr);
        SEPPIA_TEST_EQ(res_no_in->status, 200);
        SEPPIA_TEST_CHECK(Json::parse(res_no_in->body).at("input_tokens").get<int64_t>() > 0);
        SEPPIA_TEST_EQ(engine.records().size(), calls_before);

        const auto bad_max = cli.Post(
            "/v1/responses",
            Json{{"model", "qwen4-35b-a3b"}, {"input", "hi"}, {"max_output_tokens", 0}}.dump(),
            "application/json");
        SEPPIA_TEST_CHECK(bad_max != nullptr);
        SEPPIA_TEST_EQ(bad_max->status, 400);
        SEPPIA_TEST_EQ(Json::parse(bad_max->body).at("error").at("param").get<std::string>(),
                       std::string("max_output_tokens"));

        const serve::Json orphan_user = serve::Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "q1"}},
            {{"type", "reasoning"},
             {"content", serve::Json::array({{{"type", "reasoning_text"}, {"text", "half plan"}}})}},
            {{"type", "message"}, {"role", "user"}, {"content", "q2"}},
        });
        const auto m_user = serve::responses_items_to_messages(orphan_user);
        SEPPIA_TEST_EQ(m_user.size(), std::size_t{3});
        SEPPIA_TEST_EQ(m_user[0].at("role").get<std::string>(), std::string("user"));
        SEPPIA_TEST_EQ(m_user[1].at("role").get<std::string>(), std::string("assistant"));
        SEPPIA_TEST_EQ(m_user[1].at("reasoning_content").get<std::string>(),
                       std::string("half plan"));
        SEPPIA_TEST_EQ(m_user[2].at("role").get<std::string>(), std::string("user"));
        SEPPIA_TEST_EQ(m_user[2].at("content").get<std::string>(), std::string("q2"));

        const serve::Json orphan_tool = serve::Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "q1"}},
            {{"type", "reasoning"},
             {"content", serve::Json::array()},
             {"summary", serve::Json::array({{{"type", "summary_text"}, {"text", "sum plan"}}})},
             {"encrypted_content", "opaque_cipher"}},
            {{"type", "function_call_output"}, {"call_id", "call_9"}, {"output", "ok"}},
        });
        const auto m_tool = serve::responses_items_to_messages(orphan_tool);
        SEPPIA_TEST_EQ(m_tool.size(), std::size_t{3});
        SEPPIA_TEST_EQ(m_tool[1].at("role").get<std::string>(), std::string("assistant"));
        SEPPIA_TEST_EQ(m_tool[1].at("reasoning_content").get<std::string>(),
                       std::string("sum plan"));
        SEPPIA_TEST_EQ(m_tool[2].at("role").get<std::string>(), std::string("tool"));
        SEPPIA_TEST_EQ(m_tool[2].at("tool_call_id").get<std::string>(), std::string("call_9"));
    }

    {
        const Json no_store = {
            {"model", "qwen4-35b-a3b"},
            {"input", "ephemeral"},
            {"store", false},
        };
        const auto res = cli.Post("/responses", no_store.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const std::string ephem_id = Json::parse(res->body).at("id").get<std::string>();

        const auto g = cli.Get("/v1/responses/" + ephem_id);
        SEPPIA_TEST_CHECK(g != nullptr);
        SEPPIA_TEST_EQ(g->status, 404);

        const auto chain_404 = cli.Post(
            "/v1/responses",
            Json{{"model", "qwen4-35b-a3b"}, {"previous_response_id", ephem_id}, {"input", "next"}}
                .dump(),
            "application/json");
        SEPPIA_TEST_CHECK(chain_404 != nullptr);
        SEPPIA_TEST_EQ(chain_404->status, 404);
        SEPPIA_TEST_EQ(Json::parse(chain_404->body).at("error").at("type").get<std::string>(),
                       std::string("not_found_error"));
    }

    {
        const auto del1 = cli.Delete("/v1/responses/" + resp1_id);
        SEPPIA_TEST_CHECK(del1 != nullptr);
        SEPPIA_TEST_EQ(del1->status, 200);
        const Json dj = Json::parse(del1->body);
        SEPPIA_TEST_EQ(dj.at("id").get<std::string>(), resp1_id);
        SEPPIA_TEST_EQ(dj.at("object").get<std::string>(), std::string("response.deleted"));
        SEPPIA_TEST_CHECK(dj.at("deleted").get<bool>());

        const auto del2 = cli.Delete("/v1/responses/" + resp1_id);
        SEPPIA_TEST_CHECK(del2 != nullptr);
        SEPPIA_TEST_EQ(del2->status, 404);

        const auto get_after = cli.Get("/v1/responses/" + resp1_id);
        SEPPIA_TEST_CHECK(get_after != nullptr);
        SEPPIA_TEST_EQ(get_after->status, 404);
    }

    {
        mode = Mode::tool_call;
        const Json sreq = {
            {"model", "qwen4-35b-a3b"},
            {"input", "stream with reasoning summary and tool"},
            {"tools", resp_tools},
            {"reasoning", {{"effort", "high"}, {"summary", "auto"}}},
            {"stream", true},
        };
        const auto res = cli.Post("/v1/responses", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("[DONE]") == std::string::npos);

        const auto events = parse_sse_events(res->body);
        SEPPIA_TEST_CHECK(events.size() >= 10);
        SEPPIA_TEST_EQ(events.front().event, std::string("response.created"));
        SEPPIA_TEST_EQ(events.back().event, std::string("response.completed"));

        uint64_t expected_seq = 0;
        bool saw_r_delta = false;
        bool saw_rs_delta = false;
        bool saw_fc_delta = false;
        std::string streamed_call_id;
        for (const SseEvent& ev : events) {
            const Json d = Json::parse(ev.data);
            SEPPIA_TEST_EQ(d.at("type").get<std::string>(), ev.event);
            SEPPIA_TEST_EQ(d.at("sequence_number").get<uint64_t>(), expected_seq++);
            if (ev.event == "response.reasoning_text.delta") saw_r_delta = true;
            if (ev.event == "response.reasoning_summary_text.delta") saw_rs_delta = true;
            if (ev.event == "response.function_call_arguments.delta") saw_fc_delta = true;
            if (ev.event == "response.output_item.done" &&
                d.at("item").at("type").get<std::string>() == "function_call") {
                streamed_call_id = d["item"].at("call_id").get<std::string>();
                SEPPIA_TEST_CHECK(d["item"].at("id").get<std::string>().starts_with("fc_"));
            }
        }
        SEPPIA_TEST_CHECK(saw_r_delta && saw_rs_delta && saw_fc_delta);
        SEPPIA_TEST_CHECK(streamed_call_id.starts_with("call_"));
        SEPPIA_TEST_CHECK(!streamed_call_id.starts_with("call_call_"));
    }

    {
        mode = Mode::long_text;
        const Json inc_req = {
            {"model", "qwen4-35b-a3b"},
            {"input", "cut me off"},
            {"max_output_tokens", 5},
            {"stream", true},
        };
        const auto res = cli.Post("/v1/responses", inc_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const auto events = parse_sse_events(res->body);
        SEPPIA_TEST_CHECK(!events.empty());
        SEPPIA_TEST_EQ(events.back().event, std::string("response.incomplete"));
        const Json last = Json::parse(events.back().data);
        SEPPIA_TEST_EQ(last.at("response").at("status").get<std::string>(), std::string("incomplete"));
        SEPPIA_TEST_EQ(last["response"].at("incomplete_details").at("reason").get<std::string>(),
                       std::string("max_output_tokens"));
    }

    {
        mode = Mode::throw_err;
        const Json fail_req = {
            {"model", "qwen4-35b-a3b"},
            {"input", "boom"},
            {"stream", true},
        };
        const auto res = cli.Post("/v1/responses", fail_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const auto events = parse_sse_events(res->body);
        SEPPIA_TEST_CHECK(!events.empty());
        SEPPIA_TEST_EQ(events.back().event, std::string("response.failed"));
        const Json last = Json::parse(events.back().data);
        SEPPIA_TEST_EQ(last.at("response").at("status").get<std::string>(), std::string("failed"));
        SEPPIA_TEST_CHECK(
            last["response"].at("error").at("message").get<std::string>().find("synthetic responses failure") !=
            std::string::npos);
    }

    server.stop();
}

std::size_t count_occurrences(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return 0;
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

void test_append_system_prompt_and_bypass_header() {
    constexpr std::string_view k_patch = "<cognitive_protocol>\nTestRule\n</cognitive_protocol>";
    constexpr std::string_view k_tag = "<cognitive_protocol>";

    {
        struct Cleanup {
            std::vector<std::filesystem::path> files;
            ~Cleanup() {
                std::error_code ec;
                for (const auto& f : files) std::filesystem::remove(f, ec);
            }
        } cleanup;

        auto make_tmp = [&](const char* tag, std::string_view bytes) {
            const std::filesystem::path p =
                os::unique_temp_path(std::filesystem::temp_directory_path() / tag);
            cleanup.files.push_back(p);
            std::ofstream out(p, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            return p;
        };

        const std::filesystem::path tmp_ok =
            make_tmp("seppia_patch_ok.txt", "\r\n \t" + std::string(k_patch) + "\t \r\n");
        SEPPIA_TEST_EQ(serve::load_append_system_file(tmp_ok), std::string(k_patch));

        const std::filesystem::path tmp_bom_ok = make_tmp(
            "seppia_patch_bom_ok.txt", "\xEF\xBB\xBF\r\n \t" + std::string(k_patch) + "\r\n");
        SEPPIA_TEST_EQ(serve::load_append_system_file(tmp_bom_ok), std::string(k_patch));

        const std::filesystem::path tmp_ws = make_tmp("seppia_patch_ws.txt", " \t\r\n\t ");
        SEPPIA_TEST_THROWS((void)serve::load_append_system_file(tmp_ws), std::runtime_error);

        const std::filesystem::path tmp_bom_ws =
            make_tmp("seppia_patch_bom_ws.txt", "\xEF\xBB\xBF \t\r\n");
        SEPPIA_TEST_THROWS((void)serve::load_append_system_file(tmp_bom_ws), std::runtime_error);

        const std::filesystem::path tmp_bad_utf8 =
            make_tmp("seppia_patch_utf16.txt", std::string_view("\xFF\xFErule", 6));
        bool saw_utf8_err = false;
        try {
            (void)serve::load_append_system_file(tmp_bad_utf8);
        } catch (const std::runtime_error& e) {
            saw_utf8_err = std::string_view(e.what()).find("not valid UTF-8") !=
                           std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(saw_utf8_err);

        const std::string exact_1m(std::size_t{1} << 20, 'a');
        const std::filesystem::path tmp_1m = make_tmp("seppia_patch_1m.txt", exact_1m);
        SEPPIA_TEST_EQ(serve::load_append_system_file(tmp_1m).size(), std::size_t{1} << 20);

        const std::string over_1m((std::size_t{1} << 20) + 1, 'a');
        const std::filesystem::path tmp_over = make_tmp("seppia_patch_over1m.txt", over_1m);
        SEPPIA_TEST_THROWS((void)serve::load_append_system_file(tmp_over), std::runtime_error);

        const std::filesystem::path tmp_missing =
            os::unique_temp_path(std::filesystem::temp_directory_path() / "seppia_patch_none.txt");
        SEPPIA_TEST_THROWS((void)serve::load_append_system_file(tmp_missing), std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)serve::load_append_system_file(std::filesystem::temp_directory_path()),
            std::runtime_error);

        httplib::Request req;
        SEPPIA_TEST_CHECK(!serve::should_skip_system_patch(req));
        req.set_header("X-Seppia-No-System-Patch", "1");
        SEPPIA_TEST_CHECK(serve::should_skip_system_patch(req));
        req.headers.clear();
        req.set_header("x-seppia-no-system-patch", "TRUE");
        SEPPIA_TEST_CHECK(serve::should_skip_system_patch(req));
        req.headers.clear();
        req.headers.emplace("x-seppia-no-system-patch", " TRUE ");
        SEPPIA_TEST_CHECK(serve::should_skip_system_patch(req));
        req.headers.clear();
        req.set_header("X-SEPPIA-NO-SYSTEM-PATCH", "yes");
        SEPPIA_TEST_CHECK(serve::should_skip_system_patch(req));
        req.headers.clear();
        req.set_header("X-Seppia-No-System-Patch", "0");
        SEPPIA_TEST_CHECK(!serve::should_skip_system_patch(req));
        req.headers.clear();
        req.set_header("X-Seppia-No-System-Patch", "false");
        SEPPIA_TEST_CHECK(!serve::should_skip_system_patch(req));
    }

    const text::ChatFormat fmt = make_protocol_qwen4_format();
    const int32_t tok_un = 256;
    const int32_t tok_wrap = 259;
    const int32_t tok_think_end = *fmt.tokenizer().token_id("</think>");
    const int32_t tok_im_end = *fmt.tokenizer().token_id("<|im_end|>");
    const int32_t tok_vision_start = *fmt.tokenizer().token_id("<|vision_start|>");
    const int32_t tok_vision_end = *fmt.tokenizer().token_id("<|vision_end|>");

    TitoTestEngine engine([&](const Prompt&) {
        return std::vector<int32_t>{tok_think_end, tok_un, tok_wrap, tok_im_end};
    });

    serve::ServerOptions opts{.model_id = "qwen4-35b-a3b",
                              .append_system_prompt = std::string(k_patch)};
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        engine.reset_session();
        const Json turn1 = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({{{"role", "user"}, {"content", "say unwrap"}}})},
            {"stream", false},
        };
        const auto r1 = cli.Post("/v1/chat/completions", turn1.dump(), "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
        const auto rec1 = engine.records().back();
        const std::string dec1 = fmt.tokenizer().decode(rec1.prompt_ids);
        SEPPIA_TEST_EQ(count_occurrences(dec1, k_tag), std::size_t{1});
        const std::string expected_injected =
            "<|im_start|>system\n" + std::string(k_patch) + "<|im_end|>\n<|im_start|>user\nsay unwrap";
        SEPPIA_TEST_CHECK(dec1.find(expected_injected) != std::string::npos);

        const Json turn2 = {
            {"model", "qwen4-35b-a3b"},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "say unwrap"}},
                 {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
                 {{"role", "user"}, {"content", "again"}},
             })},
            {"stream", false},
        };
        const auto r2 = cli.Post("/v1/chat/completions", turn2.dump(), "application/json");
        SEPPIA_TEST_CHECK(r2 != nullptr);
        SEPPIA_TEST_EQ(r2->status, 200);
        const auto rec2 = engine.records().back();
        SEPPIA_TEST_CHECK(rec2.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(rec2.reused_tokens, static_cast<int>(rec1.prompt_ids.size()) + 3);
        const std::string dec2 = fmt.tokenizer().decode(rec2.prompt_ids);
        SEPPIA_TEST_EQ(count_occurrences(dec2, k_tag), std::size_t{1});

        const auto empty_msgs = cli.Post(
            "/v1/chat/completions",
            Json{{"model", "qwen4-35b-a3b"}, {"messages", Json::array()}}.dump(),
            "application/json");
        SEPPIA_TEST_CHECK(empty_msgs != nullptr);
        SEPPIA_TEST_EQ(empty_msgs->status, 400);
    }

    {
        const std::string data_uri = std::string("data:image/png;base64,") + k_png_1x1_b64;
        const Json user_mm = {
            {"role", "user"},
            {"content",
             Json::array({
                 {{"type", "text"}, {"text", "Inspect pixel"}},
                 {{"type", "image_url"}, {"image_url", {{"url", data_uri}}}},
             })},
        };

        auto check_image_alignment = [&](const TitoTestEngine::Record& rec) {
            SEPPIA_TEST_EQ(rec.image_count, 1);
            SEPPIA_TEST_EQ(rec.images.size(), std::size_t{1});
            const PromptImage& img = rec.images[0];
            const int span = image::tokens(img.height_px, img.width_px);
            SEPPIA_TEST_CHECK(span > 0);
            SEPPIA_TEST_CHECK(img.token_pos > 0);
            SEPPIA_TEST_CHECK(static_cast<std::size_t>(img.token_pos + span) < rec.prompt_ids.size());
            SEPPIA_TEST_EQ(rec.prompt_ids[static_cast<std::size_t>(img.token_pos - 1)],
                           tok_vision_start);
            SEPPIA_TEST_EQ(rec.prompt_ids[static_cast<std::size_t>(img.token_pos + span)],
                           tok_vision_end);
            for (int k = 0; k < span; ++k) {
                SEPPIA_TEST_CHECK(rec.prompt_ids[static_cast<std::size_t>(img.token_pos + k)] < 0);
            }
        };

        engine.reset_session();
        const Json req_str_sys = {
            {"model", "qwen4-35b-a3b"},
            {"messages",
             Json::array({{{"role", "system"}, {"content", "Client system rule."}}, user_mm})},
        };
        const auto res_str = cli.Post("/v1/chat/completions", req_str_sys.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_str != nullptr);
        SEPPIA_TEST_EQ(res_str->status, 200);
        const auto rec_str = engine.records().back();
        check_image_alignment(rec_str);
        const std::string dec_str = fmt.tokenizer().decode(rec_str.prompt_ids);
        SEPPIA_TEST_CHECK(dec_str.find("<|im_start|>system\nClient system rule.\n\n" +
                                       std::string(k_patch) + "<|im_end|>\n") != std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec_str, k_tag), std::size_t{1});

        engine.reset_session();
        const Json req_arr_sys = {
            {"model", "qwen4-35b-a3b"},
            {"messages",
             Json::array({
                 {{"role", "system"},
                  {"content", Json::array({{{"type", "text"}, {"text", "Client system rule."}}})}},
                 user_mm,
             })},
        };
        const auto res_arr = cli.Post("/v1/chat/completions", req_arr_sys.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_arr != nullptr);
        SEPPIA_TEST_EQ(res_arr->status, 200);
        const auto rec_arr = engine.records().back();
        check_image_alignment(rec_arr);
        SEPPIA_TEST_CHECK(rec_arr.prompt_ids == rec_str.prompt_ids);
        SEPPIA_TEST_EQ(rec_arr.images[0].token_pos, rec_str.images[0].token_pos);

        engine.reset_session();
        const Json req_no_sys_mm = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({user_mm})},
        };
        const auto res_nosys =
            cli.Post("/v1/chat/completions", req_no_sys_mm.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_nosys != nullptr);
        SEPPIA_TEST_EQ(res_nosys->status, 200);
        const auto rec_nosys = engine.records().back();
        check_image_alignment(rec_nosys);
        const std::string dec_nosys = fmt.tokenizer().decode(rec_nosys.prompt_ids);
        SEPPIA_TEST_CHECK(dec_nosys.find("<|im_start|>system\n" + std::string(k_patch) +
                                         "<|im_end|>\n<|im_start|>user\nInspect pixel") !=
                          std::string::npos);

        engine.reset_session();
        const Json req_dev = {
            {"model", "qwen4-35b-a3b"},
            {"messages",
             Json::array({
                 {{"role", "developer"}, {"content", "Developer policy."}},
                 {{"role", "user"}, {"content", "ping"}},
             })},
        };
        const auto res_dev = cli.Post("/v1/chat/completions", req_dev.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_dev != nullptr);
        SEPPIA_TEST_EQ(res_dev->status, 200);
        const std::string dec_dev = fmt.tokenizer().decode(engine.records().back().prompt_ids);
        SEPPIA_TEST_CHECK(dec_dev.find("<|im_start|>system\nDeveloper policy.\n\n" +
                                       std::string(k_patch) + "<|im_end|>\n") != std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec_dev, k_tag), std::size_t{1});
    }

    {
        engine.reset_session();
        const Json anth_turn1 = {
            {"model", "claude-sonnet"},
            {"max_tokens", 128},
            {"system",
             "x-anthropic-billing-header: cc_version=2.1.63; cch=12345;\nYou are Claude Code."},
            {"messages", Json::array({{{"role", "user"}, {"content", "say unwrap"}}})},
        };

        const auto cnt_res =
            cli.Post("/v1/messages/count_tokens", anth_turn1.dump(), "application/json");
        SEPPIA_TEST_CHECK(cnt_res != nullptr);
        SEPPIA_TEST_EQ(cnt_res->status, 200);
        const int counted_t1 = Json::parse(cnt_res->body).at("input_tokens").get<int>();

        const auto m1_res = cli.Post("/v1/messages", anth_turn1.dump(), "application/json");
        SEPPIA_TEST_CHECK(m1_res != nullptr);
        SEPPIA_TEST_EQ(m1_res->status, 200);
        const Json m1_json = Json::parse(m1_res->body);
        const auto rec_m1 = engine.records().back();
        SEPPIA_TEST_EQ(static_cast<int>(rec_m1.prompt_ids.size()), counted_t1);
        SEPPIA_TEST_EQ(m1_json.at("usage").at("input_tokens").get<int>(), counted_t1);

        const std::string dec_m1 = fmt.tokenizer().decode(rec_m1.prompt_ids);
        const std::string expected_sys =
            "<|im_start|>system\n"
            "x-anthropic-billing-header: cc_version=2.1.63; cch=fffff;\n"
            "You are Claude Code.\n\n" +
            std::string(k_patch) + "<|im_end|>\n";
        SEPPIA_TEST_CHECK(dec_m1.find(expected_sys) != std::string::npos);
        SEPPIA_TEST_CHECK(dec_m1.find("cch=12345;") == std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec_m1, k_tag), std::size_t{1});

        const Json anth_turn2 = {
            {"model", "claude-sonnet"},
            {"max_tokens", 128},
            {"system",
             "x-anthropic-billing-header: cc_version=2.1.63; cch=99999;\nYou are Claude Code."},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "say unwrap"}},
                 {{"role", "assistant"}, {"content", "unwrap"}},
                 {{"role", "user"}, {"content", "next turn"}},
             })},
        };
        const auto m2_res = cli.Post("/v1/messages", anth_turn2.dump(), "application/json");
        SEPPIA_TEST_CHECK(m2_res != nullptr);
        SEPPIA_TEST_EQ(m2_res->status, 200);
        const Json m2_json = Json::parse(m2_res->body);
        const auto rec_m2 = engine.records().back();
        SEPPIA_TEST_CHECK(rec_m2.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(rec_m2.reused_tokens, static_cast<int>(rec_m1.prompt_ids.size()) + 3);
        SEPPIA_TEST_EQ(m2_json.at("usage").at("cache_read_input_tokens").get<int>(),
                       rec_m2.reused_tokens);
        const std::string dec_m2 = fmt.tokenizer().decode(rec_m2.prompt_ids);
        SEPPIA_TEST_CHECK(dec_m2.find("cch=99999;") == std::string::npos);
        SEPPIA_TEST_CHECK(dec_m2.find("cch=fffff;") != std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec_m2, k_tag), std::size_t{1});
    }

    {
        engine.reset_session();
        const Json resp_t1_inst = {
            {"model", "qwen4-35b-a3b"},
            {"store", true},
            {"instructions", "Act concisely."},
            {"input", "first question"},
        };
        const auto itok1 =
            cli.Post("/v1/responses/input_tokens", resp_t1_inst.dump(), "application/json");
        SEPPIA_TEST_CHECK(itok1 != nullptr);
        SEPPIA_TEST_EQ(itok1->status, 200);
        const int counted_r1 = Json::parse(itok1->body).at("input_tokens").get<int>();

        const auto r1 = cli.Post("/v1/responses", resp_t1_inst.dump(), "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
        const Json j1 = Json::parse(r1->body);
        const std::string resp1_id = j1.at("id").get<std::string>();
        const auto rec1 = engine.records().back();
        SEPPIA_TEST_EQ(static_cast<int>(rec1.prompt_ids.size()), counted_r1);
        SEPPIA_TEST_EQ(j1.at("usage").at("input_tokens").get<int>(), counted_r1);
        SEPPIA_TEST_EQ(j1.at("instructions").get<std::string>(), std::string("Act concisely."));
        const std::string dec1 = fmt.tokenizer().decode(rec1.prompt_ids);
        SEPPIA_TEST_CHECK(dec1.find("<|im_start|>system\nAct concisely.\n\n" + std::string(k_patch) +
                                    "<|im_end|>\n") != std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec1, k_tag), std::size_t{1});

        const Json resp_t2_inst = {
            {"model", "qwen4-35b-a3b"},
            {"store", true},
            {"instructions", "Act concisely."},
            {"previous_response_id", resp1_id},
            {"input", "second question"},
        };
        const auto r2 = cli.Post("/v1/responses", resp_t2_inst.dump(), "application/json");
        SEPPIA_TEST_CHECK(r2 != nullptr);
        SEPPIA_TEST_EQ(r2->status, 200);
        const Json j2 = Json::parse(r2->body);
        const auto rec2 = engine.records().back();
        SEPPIA_TEST_CHECK(rec2.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(rec2.reused_tokens, static_cast<int>(rec1.prompt_ids.size()) + 3);
        SEPPIA_TEST_EQ(j2.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(),
                       rec2.reused_tokens);
        const std::string dec2 = fmt.tokenizer().decode(rec2.prompt_ids);
        SEPPIA_TEST_EQ(count_occurrences(dec2, k_tag), std::size_t{1});
    }

    {
        engine.reset_session();
        const Json resp_t1_plain = {
            {"model", "qwen4-35b-a3b"},
            {"store", true},
            {"input", "plain turn 1"},
        };
        const auto itok1 =
            cli.Post("/v1/responses/input_tokens", resp_t1_plain.dump(), "application/json");
        SEPPIA_TEST_CHECK(itok1 != nullptr);
        SEPPIA_TEST_EQ(itok1->status, 200);
        const int counted_r1 = Json::parse(itok1->body).at("input_tokens").get<int>();

        const auto r1 = cli.Post("/v1/responses", resp_t1_plain.dump(), "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
        const Json j1 = Json::parse(r1->body);
        const std::string resp1_id = j1.at("id").get<std::string>();
        const auto rec1 = engine.records().back();
        SEPPIA_TEST_EQ(static_cast<int>(rec1.prompt_ids.size()), counted_r1);
        SEPPIA_TEST_EQ(j1.at("usage").at("input_tokens").get<int>(), counted_r1);
        SEPPIA_TEST_CHECK(j1.at("instructions").is_null());
        const std::string dec1 = fmt.tokenizer().decode(rec1.prompt_ids);
        SEPPIA_TEST_CHECK(dec1.find("<|im_start|>system\n" + std::string(k_patch) +
                                    "<|im_end|>\n<|im_start|>user\nplain turn 1") !=
                          std::string::npos);
        SEPPIA_TEST_EQ(count_occurrences(dec1, k_tag), std::size_t{1});

        const Json resp_t2_plain = {
            {"model", "qwen4-35b-a3b"},
            {"store", true},
            {"previous_response_id", resp1_id},
            {"input", "plain turn 2"},
        };
        const auto r2 = cli.Post("/v1/responses", resp_t2_plain.dump(), "application/json");
        SEPPIA_TEST_CHECK(r2 != nullptr);
        SEPPIA_TEST_EQ(r2->status, 200);
        const Json j2 = Json::parse(r2->body);
        const auto rec2 = engine.records().back();
        SEPPIA_TEST_CHECK(rec2.reuse == ReuseMode::extend);
        SEPPIA_TEST_EQ(rec2.reused_tokens, static_cast<int>(rec1.prompt_ids.size()) + 3);
        SEPPIA_TEST_EQ(j2.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(),
                       rec2.reused_tokens);
        const std::string dec2 = fmt.tokenizer().decode(rec2.prompt_ids);
        SEPPIA_TEST_EQ(count_occurrences(dec2, k_tag), std::size_t{1});
    }

    {
        const httplib::Headers bypass = {{"X-Seppia-No-System-Patch", "1"}};
        const httplib::Headers no_bypass = {{"X-Seppia-No-System-Patch", "0"}};

        engine.reset_session();
        const Json oai_req = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({{{"role", "user"}, {"content", "bypass check"}}})},
        };
        const auto oai_patched = cli.Post("/v1/chat/completions", no_bypass, oai_req.dump(),
                                          "application/json");
        SEPPIA_TEST_CHECK(oai_patched != nullptr && oai_patched->status == 200);
        const int oai_patched_toks =
            Json::parse(oai_patched->body).at("usage").at("prompt_tokens").get<int>();
        SEPPIA_TEST_EQ(
            count_occurrences(fmt.tokenizer().decode(engine.records().back().prompt_ids), k_tag),
            std::size_t{1});

        engine.reset_session();
        const auto oai_raw =
            cli.Post("/v1/chat/completions", bypass, oai_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(oai_raw != nullptr && oai_raw->status == 200);
        const int oai_raw_toks =
            Json::parse(oai_raw->body).at("usage").at("prompt_tokens").get<int>();
        SEPPIA_TEST_CHECK(oai_raw_toks < oai_patched_toks);
        SEPPIA_TEST_EQ(
            count_occurrences(fmt.tokenizer().decode(engine.records().back().prompt_ids), k_tag),
            std::size_t{0});

        engine.reset_session();
        const Json anth_req = {
            {"model", "claude-sonnet"},
            {"max_tokens", 64},
            {"system", "Base anthropic."},
            {"messages", Json::array({{{"role", "user"}, {"content", "bypass anthropic"}}})},
        };
        const auto anth_cnt_patched =
            cli.Post("/v1/messages/count_tokens", anth_req.dump(), "application/json");
        const auto anth_cnt_raw =
            cli.Post("/v1/messages/count_tokens", bypass, anth_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(anth_cnt_patched != nullptr && anth_cnt_raw != nullptr);
        SEPPIA_TEST_EQ(anth_cnt_patched->status, 200);
        SEPPIA_TEST_EQ(anth_cnt_raw->status, 200);
        const int anth_patched_toks = Json::parse(anth_cnt_patched->body).at("input_tokens").get<int>();
        const int anth_raw_toks = Json::parse(anth_cnt_raw->body).at("input_tokens").get<int>();
        SEPPIA_TEST_CHECK(anth_raw_toks < anth_patched_toks);

        const auto anth_msg_raw =
            cli.Post("/v1/messages", bypass, anth_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(anth_msg_raw != nullptr && anth_msg_raw->status == 200);
        SEPPIA_TEST_EQ(Json::parse(anth_msg_raw->body).at("usage").at("input_tokens").get<int>(),
                       anth_raw_toks);
        SEPPIA_TEST_EQ(
            count_occurrences(fmt.tokenizer().decode(engine.records().back().prompt_ids), k_tag),
            std::size_t{0});

        engine.reset_session();
        const Json resp_req = {
            {"model", "qwen4-35b-a3b"},
            {"store", false},
            {"instructions", "Base instructions."},
            {"input", "bypass responses"},
        };
        const auto resp_cnt_patched =
            cli.Post("/v1/responses/input_tokens", resp_req.dump(), "application/json");
        const auto resp_cnt_raw =
            cli.Post("/v1/responses/input_tokens", bypass, resp_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(resp_cnt_patched != nullptr && resp_cnt_raw != nullptr);
        SEPPIA_TEST_EQ(resp_cnt_patched->status, 200);
        SEPPIA_TEST_EQ(resp_cnt_raw->status, 200);
        const int resp_patched_toks =
            Json::parse(resp_cnt_patched->body).at("input_tokens").get<int>();
        const int resp_raw_toks = Json::parse(resp_cnt_raw->body).at("input_tokens").get<int>();
        SEPPIA_TEST_CHECK(resp_raw_toks < resp_patched_toks);

        const auto resp_create_raw =
            cli.Post("/v1/responses", bypass, resp_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(resp_create_raw != nullptr && resp_create_raw->status == 200);
        SEPPIA_TEST_EQ(Json::parse(resp_create_raw->body).at("usage").at("input_tokens").get<int>(),
                       resp_raw_toks);
        SEPPIA_TEST_EQ(
            count_occurrences(fmt.tokenizer().decode(engine.records().back().prompt_ids), k_tag),
            std::size_t{0});
    }

    server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_protocols", [] {
        test_http_tito_drift_zero_race();
        test_anthropic_messages_and_count_tokens();
        test_openai_responses_lifecycle_and_chaining();
        test_append_system_prompt_and_bypass_header();
    });
}
