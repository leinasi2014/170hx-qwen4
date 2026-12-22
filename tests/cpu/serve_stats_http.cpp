#include "core/host/log.h"
#include "core/host/math.h"
#include "engine/host/fake.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "text/chat.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

std::string utf8_encode(int cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

text::ChatFormat make_test_chat_format() {
    constexpr const char* k_regex =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    Json vocab = Json::object();
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const int cp = visible ? b : next_cp++;
        vocab[utf8_encode(cp)] = b;
    }

    const std::vector<std::string> specials = {
        std::string(text::k_message_model),
        std::string(text::k_message_user),
        std::string(text::k_message_system),
        std::string(text::k_message_tool),
        std::string(text::k_content_text),
        std::string(text::k_content_thinking),
        std::string(text::k_content_image),
        std::string(text::k_image_placeholder),
        std::string(text::k_content_invoke_tool_json),
        std::string(text::k_content_invoke_tool_text),
        std::string(text::k_content_tool_error),
        std::string(text::k_end_message),
        std::string(text::k_end_sampling),
        std::string(text::k_endoftext),
    };

    Json added = Json::array();
    int id = 256;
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
                {"pattern", {{"Regex", k_regex}}},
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
          {"merges", Json::array()}}},
    };

    text::Tokenizer tok = text::Tokenizer::from_json(root.dump());
    const std::string tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}"
        "<|message_user|>"
        "{%- if m.content is string -%}<|content_text|>{{ m.content }}"
        "{%- else -%}{%- for p in m.content -%}"
        "{%- if p.type == 'text' -%}<|content_text|>{{ p.text }}"
        "{%- elif p.type == 'image_url' -%}<|content_image|><|unused_200054|>"
        "{%- endif -%}{%- endfor -%}{%- endif -%}"
        "<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if not enable_thinking -%}<|message_model|><|content_text|>{%- endif -%}"
        "{%- endif -%}";
    return text::ChatFormat::from_parts(std::move(tok), tmpl);
}

void test_http_endpoints_and_completions() {
    const text::ChatFormat fmt = make_test_chat_format();

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-test";
    cfg.initial_stats.model_id = "inkling-2-mini";
    cfg.max_ctx_tokens = 32768;
    cfg.has_vision = false;
    cfg.initial_stats.gpu_name = "NVIDIA GeForce RTX 4090";
    cfg.initial_stats.gpu_cc = 89;
    cfg.initial_stats.gpu_sms = 128;
    cfg.initial_stats.precision_name = "int8+nvfp4+k8v4";
    cfg.initial_stats.dense_summary = "int8";
    cfg.initial_stats.kv_format = kv::Format::k8v4;
    cfg.initial_stats.drafter = draft::Kind::dspark;
    cfg.initial_stats.drafter_min_confidence = 0.8f;
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(text::k_message_model).append(text::k_content_thinking);
        reply.append("step 1").append(text::k_end_message);
        reply.append(text::k_message_model).append(text::k_content_text);
        reply.append("Hello from seppia!").append(text::k_end_message).append(text::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "Swift-Inkling-2-Mini";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    SEPPIA_TEST_CHECK(server.port() > 0);
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const auto res = cli.Get("/");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/html") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("<title>seppia</title>") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("local inference") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("/v1/stats") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("system-prompt") == std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("DECODE SPEED") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("hud-spark") != std::string::npos);
    }

    {
        const auto res = cli.Get("/health");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("status").get<std::string>(), std::string("ok"));
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("max_queue").get<int>(), 2);
    }

    {
        const auto res = cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("list"));
        SEPPIA_TEST_EQ(j.at("data").size(), std::size_t{1});
        SEPPIA_TEST_EQ(j.at("data")[0].at("id").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
    }

    {
        const auto res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("gpu").at("name").get<std::string>(), std::string("NVIDIA GeForce RTX 4090"));
        SEPPIA_TEST_EQ(j.at("precision").get<std::string>(), std::string("int8+nvfp4+k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("format").get<std::string>(), std::string("k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("max_tokens").get<int>(), 32768);
        SEPPIA_TEST_EQ(j.at("drafter").at("kind").get<std::string>(), std::string("dspark"));
        SEPPIA_TEST_EQ(j.at("queue").at("max_queue").get<int>(), 2);
        SEPPIA_TEST_CHECK(!j.at("has_vision").get<bool>());
        const Json& gpu = j.at("gpu");
        SEPPIA_TEST_CHECK(gpu.contains("util_pct") && (gpu["util_pct"].is_null() || gpu["util_pct"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_w") && (gpu["power_w"].is_null() || gpu["power_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_limit_w") &&
                          (gpu["power_limit_w"].is_null() || gpu["power_limit_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("temp_c") && (gpu["temp_c"].is_null() || gpu["temp_c"].is_number()));
        const Json& sys = j.at("system");
        SEPPIA_TEST_CHECK(sys.at("cpu_name").is_string());
        SEPPIA_TEST_CHECK(sys.contains("cpu_pct") && (sys["cpu_pct"].is_null() || sys["cpu_pct"].is_number()));
        SEPPIA_TEST_CHECK(sys.at("ram_total_bytes").get<uint64_t>() > 0);
        SEPPIA_TEST_CHECK(sys.at("ram_used_bytes").get<uint64_t>() <= sys.at("ram_total_bytes").get<uint64_t>());
        SEPPIA_TEST_CHECK(sys.at("swap_used_bytes").get<uint64_t>() <= sys.at("swap_total_bytes").get<uint64_t>());
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"stream", false},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("chat.completion"));
        const Json& msg = j.at("choices")[0].at("message");
        SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), std::string("step 1"));
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(), std::string("stop"));
        SEPPIA_TEST_CHECK(j.at("usage").at("completion_tokens").get<int>() > 0);

        const auto st_res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st_res != nullptr);
        const Json sj = Json::parse(st_res->body);
        SEPPIA_TEST_CHECK(sj.at("last_request").at("generated_tokens").get<int>() > 0);
        SEPPIA_TEST_CHECK(sj.at("kv").at("used_tokens").get<int>() > 0);
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "stream please"}}})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/event-stream") != std::string::npos);

        std::string reasoning;
        std::string content;
        bool saw_done = false;
        bool saw_usage = false;
        int usage_completion_tokens = 0;
        int last_x_completion_tokens = 0;
        int x_token_chunks = 0;
        std::string finish;

        std::size_t pos = 0;
        while (pos < res->body.size()) {
            const std::size_t nl = res->body.find('\n', pos);
            const std::string line = res->body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            pos = nl == std::string::npos ? res->body.size() : nl + 1;
            if (!line.starts_with("data: ")) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") {
                saw_done = true;
                break;
            }
            const Json chunk = Json::parse(payload);
            if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                saw_usage = true;
                usage_completion_tokens = chunk["usage"].at("completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(!chunk.contains("x_completion_tokens"));
            }
            if (chunk.at("choices").empty()) continue;
            const Json& c0 = chunk.at("choices")[0];
            if (!c0.at("finish_reason").is_null()) finish = c0.at("finish_reason").get<std::string>();
            const Json& d = c0.at("delta");
            if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
                reasoning += d["reasoning_content"].get<std::string>();
            }
            if (d.contains("content") && d["content"].is_string()) {
                content += d["content"].get<std::string>();
            }
            if ((d.contains("reasoning_content") && !d["reasoning_content"].get<std::string>().empty()) || (d.contains("content") && !d["content"].get<std::string>().empty())) {
                SEPPIA_TEST_CHECK(chunk.contains("usage") && chunk["usage"].is_null());
                SEPPIA_TEST_CHECK(chunk.contains("x_completion_tokens"));
                const int xt = chunk.at("x_completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(xt > 0);
                SEPPIA_TEST_CHECK(xt >= last_x_completion_tokens);
                last_x_completion_tokens = xt;
                ++x_token_chunks;
            }
        }
        SEPPIA_TEST_CHECK(saw_done);
        SEPPIA_TEST_CHECK(saw_usage);
        SEPPIA_TEST_CHECK(x_token_chunks > 0);
        SEPPIA_TEST_CHECK(last_x_completion_tokens > x_token_chunks);
        SEPPIA_TEST_EQ(last_x_completion_tokens, usage_completion_tokens);
        SEPPIA_TEST_EQ(reasoning, std::string("step 1"));
        SEPPIA_TEST_EQ(content, std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(finish, std::string("stop"));
    }

    {
        const auto res = cli.Post("/v1/chat/completions", "{bad json", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(), std::string("invalid_request_error"));
    }

    server.stop();
}

void test_queue_full_503() {
    const text::ChatFormat fmt = make_test_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool release = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-busy";
    cfg.responder = [&](const Prompt&) {
        {
            std::unique_lock lk(mu);
            started = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release; });
        }
        std::string reply;
        reply.append(text::k_message_model).append(text::k_content_text);
        reply.append("ok").append(text::k_end_message).append(text::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 0;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    const Json req_body = {
        {"model", "inkling-2-mini-busy"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hold"}}})},
        {"stream", false},
    };
    const std::string payload = req_body.dump();

    std::thread first([&] {
        httplib::Client c1("127.0.0.1", server.port());
        c1.set_read_timeout(5, 0);
        const auto r1 = c1.Post("/v1/chat/completions", payload, "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
    });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return started; });
    }

    httplib::Client c2("127.0.0.1", server.port());
    c2.set_read_timeout(5, 0);
    const auto r2 = c2.Post("/v1/chat/completions", payload, "application/json");
    SEPPIA_TEST_CHECK(r2 != nullptr);
    SEPPIA_TEST_EQ(r2->status, 503);
    SEPPIA_TEST_EQ(r2->get_header_value("Retry-After"), std::string("1"));

    {
        std::lock_guard lk(mu);
        release = true;
    }
    cv.notify_all();
    first.join();
    server.stop();
}

void test_max_images_truncation() {
    const text::ChatFormat fmt = make_test_chat_format();
    constexpr const char* k_png_1x1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    const Json img_part = {{"type", "image_url"}, {"image_url", {{"url", k_png_1x1}}}};
    const Json body = {
        {"model", "test"},
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "text"}, {"text", "describe"}}, img_part, img_part, img_part})}}})},
    };

    serve::ImageOptions img_opts;
    img_opts.enabled = true;
    img_opts.max_images = 2;
    const serve::ChatRequest req = serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    SEPPIA_TEST_EQ(req.images.size(), std::size_t{2});
    const std::string decoded = fmt.tokenizer().decode(req.prompt_ids);
    SEPPIA_TEST_CHECK(decoded.find("[Note: the user attached 3 images, but only up to 2 are supported; "
                                   "the first 2 images were provided and 1 extra were omitted.]") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(decoded.find(text::k_image_placeholder) == std::string::npos);

    img_opts.max_images = 0;
    bool rejected_zero = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_zero = true;
    }
    SEPPIA_TEST_CHECK(rejected_zero);

    img_opts.enabled = false;
    img_opts.max_images = 2;
    bool rejected_disabled = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_disabled = true;
    }
    SEPPIA_TEST_CHECK(rejected_disabled);
}

void test_adversarial_http_and_sse_boundaries() {
    const text::ChatFormat fmt = make_test_chat_format();
    bool throw_on_generate = false;
    bool emit_deep_tool = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-adv";
    cfg.max_ctx_tokens = 64;
    cfg.responder = [&](const Prompt&) -> std::vector<int32_t> {
        if (throw_on_generate) throw std::runtime_error("synthetic engine failure");
        std::string reply;
        if (emit_deep_tool) {
            const std::string deep = std::string(905, '[') + std::string(905, ']');
            reply.append(text::k_message_model)
                .append("fn")
                .append(text::k_content_invoke_tool_json)
                .append(deep)
                .append(text::k_end_message)
                .append(text::k_end_sampling);
        } else {
            reply.append(text::k_message_model)
                .append(text::k_content_text)
                .append("ok")
                .append(text::k_end_message)
                .append(text::k_end_sampling);
        }
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_model_len = 4096;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_EQ(server.max_model_len(), 64);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const Json null_bools = {
            {"model", "inkling-2-mini-adv"},
            {"stream", nullptr},
            {"enable_thinking", nullptr},
            {"chat_template_kwargs", {{"enable_thinking", nullptr}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", null_bools.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                       std::string("ok"));
    }

    {
        const std::string deep = std::string(905, '[') + std::string(905, ']');
        const Json body = {
            {"model", "inkling-2-mini-adv"},
            {"messages",
             Json::array({
                 {{"role", "assistant"},
                  {"content", ""},
                  {"tool_calls",
                   Json::array({{{"id", "c1"},
                                 {"type", "function"},
                                 {"function", {{"name", "fn"}, {"arguments", deep}}}}})}},
                 {{"role", "user"}, {"content", "hi"}},
             })},
        };
        const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        const Json oversized = {
            {"model", "inkling-2-mini-adv"},
            {"messages", Json::array({{{"role", "user"}, {"content", std::string(200, 'a')}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", oversized.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        throw_on_generate = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("synthetic engine failure") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        throw_on_generate = false;
    }

    {
        emit_deep_tool = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") == std::string::npos);
        emit_deep_tool = false;
    }

    {
        const auto health = cli.Get("/health");
        SEPPIA_TEST_CHECK(health != nullptr);
        SEPPIA_TEST_EQ(health->status, 200);
    }

    {
        log::clear_recent();
        log::info("serve_logs_probe_info");
        log::warn("serve_logs_probe_warn");
        const auto logs_res = cli.Get("/v1/logs");
        SEPPIA_TEST_CHECK(logs_res != nullptr);
        SEPPIA_TEST_EQ(logs_res->status, 200);
        const Json body = Json::parse(logs_res->body);
        SEPPIA_TEST_CHECK(body.contains("logs") && body["logs"].is_array());
        bool saw_info = false;
        bool saw_warn = false;
        for (const auto& entry : body["logs"]) {
            if (entry["msg"] == "serve_logs_probe_info" && entry["level"] == "info") saw_info = true;
            if (entry["msg"] == "serve_logs_probe_warn" && entry["level"] == "warn") saw_warn = true;
        }
        SEPPIA_TEST_CHECK(saw_info);
        SEPPIA_TEST_CHECK(saw_warn);
    }

    server.stop();
}

text::ChatFormat make_qwen4_http_format() {
    constexpr const char* k_regex =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    Json vocab = Json::object();
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        vocab[utf8_encode(visible ? b : next_cp++)] = b;
    }
    const std::vector<std::string> specials = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<think>", "</think>",
    };
    Json added = Json::array();
    int id = 256;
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
               {{"type", "Split"}, {"pattern", {{"Regex", k_regex}}}, {"behavior", "Isolated"}, {"invert", false}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model", {{"type", "BPE"}, {"ignore_merges", true}, {"byte_fallback", false}, {"dropout", nullptr}, {"vocab", vocab}, {"merges", Json::array()}}},
    };
    const std::string tmpl = R"JINJA({%- set enable_thinking = enable_thinking | default(none) -%}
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
{%- if tools -%}{{- '\n\n<tools>\n' -}}{%- for t in tools -%}{{- t | tojson -}}{{- '\n' -}}{%- endfor -%}{{- '</tools>' -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' + (m.content or '') + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%})JINJA";
    return text::ChatFormat::from_parts(text::Tokenizer::from_json(root.dump()), tmpl);
}

void write_le32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_le64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& out, float v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_gguf_str(std::ofstream& out, std::string_view s) {
    write_le64(out, s.size());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void test_qwen4_openai_sampling_and_timeout() {
    const text::ChatFormat fmt = make_qwen4_http_format();
    const int reasoning_tokens =
        static_cast<int>(fmt.tokenizer().encode("Check Tokyo and Paris", true).size());
    FakeConfig cfg;
    cfg.model_id = "qwen4-35b-a3b";
    cfg.max_ctx_tokens = 32768;
    cfg.has_vision = false;
    cfg.responder = [&](const Prompt&) {
        const std::string reply =
            "Check Tokyo and Paris</think>\n\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>";
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.model_id = "qwen4-35b-a3b";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json tools = Json::array({
        {{"type", "function"},
         {"function",
          {{"name", "get_weather"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}}}}}}},
    });

    {
        const Json body = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Weather?"}}})},
            {"tools", tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "get_weather"}}}}},
            {"temperature", 0.7},
            {"top_p", 0.9},
            {"top_k", 20},
            {"min_p", 0.05},
            {"presence_penalty", 1.5},
            {"frequency_penalty", 0.25},
            {"repetition_penalty", 1.1},
            {"stream", false},
        };
        const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        const Json& c0 = j.at("choices")[0];
        SEPPIA_TEST_EQ(c0.at("finish_reason").get<std::string>(), std::string("tool_calls"));
        const Json& details = j.at("usage").at("completion_tokens_details");
        SEPPIA_TEST_EQ(details.at("reasoning_tokens").get<int>(), reasoning_tokens);
        const Json& msg = c0.at("message");
        SEPPIA_TEST_CHECK(msg.at("content").is_null());
        SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), std::string("Check Tokyo and Paris"));
        SEPPIA_TEST_EQ(msg.at("tool_calls").size(), std::size_t{2});
        SEPPIA_TEST_EQ(msg.at("tool_calls")[0].at("type").get<std::string>(), std::string("function"));
        SEPPIA_TEST_EQ(msg.at("tool_calls")[0].at("function").at("name").get<std::string>(),
                       std::string("get_weather"));
        const Json a0 = Json::parse(msg.at("tool_calls")[0].at("function").at("arguments").get<std::string>());
        const Json a1 = Json::parse(msg.at("tool_calls")[1].at("function").at("arguments").get<std::string>());
        SEPPIA_TEST_EQ(a0.at("city").get<std::string>(), std::string("Tokyo"));
        SEPPIA_TEST_EQ(a0.at("days").get<int>(), 3);
        SEPPIA_TEST_EQ(a1.at("city").get<std::string>(), std::string("Paris"));
        SEPPIA_TEST_EQ(a1.at("days").get<int>(), 1);

        const auto calls = engine.calls();
        SEPPIA_TEST_CHECK(!calls.empty());
        const Sampling& s = calls.back().sampling;
        SEPPIA_TEST_CHECK(std::fabs(s.min_p - 0.05f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::fabs(s.presence_penalty - 1.5f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::fabs(s.frequency_penalty - 0.25f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::fabs(s.repetition_penalty - 1.1f) < 1e-6f);
    }

    {
        const Json body = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Stream tools"}}})},
            {"tools", tools},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        int saw_tc = 0;
        bool saw_done = false;
        bool saw_usage = false;
        std::string finish;
        std::size_t pos = 0;
        while (pos < res->body.size()) {
            const std::size_t nl = res->body.find('\n', pos);
            const std::string line = res->body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            pos = nl == std::string::npos ? res->body.size() : nl + 1;
            if (!line.starts_with("data: ")) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") { saw_done = true; break; }
            const Json chunk = Json::parse(payload);
            if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                const Json& details = chunk.at("usage").at("completion_tokens_details");
                SEPPIA_TEST_EQ(details.at("reasoning_tokens").get<int>(), reasoning_tokens);
                saw_usage = true;
            }
            if (chunk.at("choices").empty()) continue;
            const Json& c0 = chunk.at("choices")[0];
            if (!c0.at("finish_reason").is_null()) finish = c0.at("finish_reason").get<std::string>();
            const Json& d = c0.at("delta");
            if (d.contains("tool_calls")) {
                for (const Json& tc : d["tool_calls"]) {
                    SEPPIA_TEST_EQ(tc.at("index").get<int>(), saw_tc);
                    SEPPIA_TEST_CHECK(tc.contains("id") && tc.at("type") == "function");
                    const Json a = Json::parse(tc.at("function").at("arguments").get<std::string>());
                    SEPPIA_TEST_CHECK(a.contains("city") && a.contains("days"));
                    ++saw_tc;
                }
            }
        }
        SEPPIA_TEST_CHECK(saw_done && saw_usage);
        SEPPIA_TEST_EQ(saw_tc, 2);
        SEPPIA_TEST_EQ(finish, std::string("tool_calls"));
    }

    {
        const Json req_thinking = {
            {"model", "qwen4-35b-a3b"},
            {"messages", Json::array({{{"role", "user"}, {"content", "no think"}}})},
            {"thinking", {{"type", "disabled"}}},
        };
        const auto res = cli.Post("/v1/chat/completions", req_thinking.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json usage = Json::parse(res->body).at("usage");
        SEPPIA_TEST_EQ(usage.at("completion_tokens_details").at("reasoning_tokens").get<int>(), 0);
        const std::string decoded = fmt.tokenizer().decode(engine.calls().back().prompt_ids);
        SEPPIA_TEST_CHECK(decoded.find("Reasoning effort is set to off.") != std::string::npos);

        const Json bad_cases[] = {
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"tool_choice", "required"}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})},
             {"tools", tools},
             {"tool_choice", {{"type", "function"}, {"function", {{"name", "no_such_fn"}}}}}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"tool_choice", "invalid_mode"}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"thinking", {{"type", "bogus"}}}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"presence_penalty", 2.5}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"frequency_penalty", -2.5}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"repetition_penalty", 0.0}},
            {{"messages", Json::array({{{"role", "user"}, {"content", "x"}}})}, {"min_p", 1.5}},
        };
        for (const Json& bad : bad_cases) {
            const auto br = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
            SEPPIA_TEST_CHECK(br != nullptr);
            SEPPIA_TEST_EQ(br->status, 400);
        }
    }

    server.stop();

    {
        const auto gguf_path = std::filesystem::temp_directory_path() / "seppia_test_sampling_defaults.gguf";
        {
            std::ofstream out(gguf_path, std::ios::binary | std::ios::trunc);
            out.write("GGUF", 4);
            write_le32(out, 3);
            write_le64(out, 0);
            write_le64(out, 7);
            auto kv_f32 = [&](std::string_view k, float v) {
                write_gguf_str(out, k);
                write_le32(out, 6);
                write_f32(out, v);
            };
            auto kv_u32 = [&](std::string_view k, uint32_t v) {
                write_gguf_str(out, k);
                write_le32(out, 4);
                write_le32(out, v);
            };
            kv_f32("general.sampling.temp", 0.7f);
            kv_f32("general.sampling.top_p", 0.95f);
            kv_u32("general.sampling.top_k", 20u);
            kv_f32("general.sampling.min_p", 0.05f);
            kv_f32("general.sampling.penalty_repeat", 1.15f);
            kv_f32("general.sampling.penalty_present", 0.5f);
            kv_f32("general.sampling.penalty_freq", 0.25f);
            const std::streamoff pos = out.tellp();
            const std::streamoff pad = (32 - (pos % 32)) % 32;
            for (std::streamoff i = 0; i < pad; ++i) out.put('\0');
        }
        const Sampling loaded = serve::sampling_defaults_from_model(gguf_path);
        std::error_code ec;
        std::filesystem::remove(gguf_path, ec);
        SEPPIA_TEST_CHECK(std::fabs(loaded.temperature - 0.7f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(loaded.top_p - 0.95f) < 1e-5f);
        SEPPIA_TEST_CHECK(loaded.top_k.has_value() && *loaded.top_k == 20);
        SEPPIA_TEST_CHECK(std::fabs(loaded.min_p - 0.05f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(loaded.repetition_penalty - 1.15f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(loaded.presence_penalty - 0.5f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(loaded.frequency_penalty - 0.25f) < 1e-5f);
    }

    for (const bool stall : {false, true}) {
        FakeConfig timed;
        timed.model_id = "qwen4-idle";
        timed.on_start = [] { std::this_thread::sleep_for(std::chrono::milliseconds(240)); };
        timed.token_delay_s = stall ? 0.30 : 0.035;
        timed.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode("abcdefghij</think>\n\nOK<|im_end|>", true);
        };
        FakeEngine timed_engine(std::move(timed));
        serve::ServerOptions topts;
        topts.decode_idle_timeout_s = 0.15;
        serve::Server tserver(timed_engine, fmt, topts);
        SEPPIA_TEST_CHECK(tserver.bind("127.0.0.1", 0));
        tserver.start();
        httplib::Client tcli("127.0.0.1", tserver.port());
        tcli.set_read_timeout(5, 0);
        for (const bool stream : {false, true}) {
            const Json req = {
                {"model", "qwen4-idle"},
                {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
                {"stream", stream},
            };
            log::clear_recent();
            const auto r = tcli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(r != nullptr);
            SEPPIA_TEST_EQ(r->status, stall && !stream ? 504 : 200);
            SEPPIA_TEST_EQ(r->body.find("decode idle timeout") != std::string::npos, stall);
            if (stream) SEPPIA_TEST_CHECK(r->body.find("data: [DONE]") != std::string::npos);
            bool saw_idle = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("tokens=1 reason=decode_idle_timeout") != std::string::npos)
                    saw_idle = true;
            }
            SEPPIA_TEST_EQ(saw_idle, stall);
        }
        tserver.stop();
    }

    {
        auto make_pattern = [](int len, int salt) {
            std::string s;
            s.reserve(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) {
                const uint32_t h = static_cast<uint32_t>(i + salt * 1000) * 2654435761u;
                s.push_back(static_cast<char>('a' + ((h >> 24) % 10u)));
            }
            return s;
        };
        auto repeat_to = [](const std::string& unit, int total) {
            std::string out;
            out.reserve(static_cast<std::size_t>(total + unit.size()));
            while (static_cast<int>(out.size()) < total) out += unit;
            return out;
        };
        const std::string end = "</think>\n\nOK<|im_end|>";
        const std::string prefix_300 = make_pattern(300, 1);
        const std::string unit_62 = make_pattern(62, 3);
        const std::string unit_180 = make_pattern(180, 5);
        std::string non_looping;
        non_looping.reserve(2200);
        for (int i = 0; i < 2200; ++i) {
            const uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
            non_looping.push_back(static_cast<char>('a' + ((h >> 24) % 10u)));
        }

        struct LoopCase {
            std::string reply;
            std::string expect_reason;
            int expect_period = 0;
        };
        const std::vector<LoopCase> cases{
            {std::string(1100, 'a') + end, "reasoning_loop", 1},
            {std::string(1023, 'a') + "b" + std::string(500, 'a') + end, "", 0},
            {repeat_to("ab", 1100) + end, "reasoning_loop", 2},
            {prefix_300 + repeat_to(unit_62, 1300) + end, "reasoning_loop", 62},
            {prefix_300 + repeat_to(unit_180, 1800) + end, "reasoning_loop", 180},
            {non_looping + end, "", 0},
            {"</think>\n\n" + std::string(4400, 'a') + "OK<|im_end|>", "", 0},
            {"</think>\n\n" + repeat_to(unit_62, 2300) + "<|im_end|>", "repetition_loop", 62},
        };

        for (const bool stream : {false, true}) {
            FakeConfig cfg_loop;
            cfg_loop.model_id = "qwen4-loop";
            cfg_loop.chunk_tokens = 117;
            cfg_loop.responder = [&, index = std::size_t{0}](const Prompt&) mutable {
                return fmt.tokenizer().encode(cases.at(index++).reply, true);
            };
            FakeEngine engine_loop(std::move(cfg_loop));
            serve::ServerOptions abort_opts;
            abort_opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::abort;
            abort_opts.thinking_loop_ngram_tokens = 0;
            serve::Server tserver(engine_loop, fmt, abort_opts);
            SEPPIA_TEST_CHECK(tserver.bind("127.0.0.1", 0));
            tserver.start();
            httplib::Client tcli("127.0.0.1", tserver.port());
            const Json req = {
                {"model", "qwen4-loop"},
                {"stream", stream},
                {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
                {"max_tokens", 5000},
            };
            for (const LoopCase& lc : cases) {
                log::clear_recent();
                const auto r = tcli.Post("/v1/chat/completions", req.dump(), "application/json");
                SEPPIA_TEST_CHECK(r != nullptr);
                const bool should_abort = !lc.expect_reason.empty();
                SEPPIA_TEST_EQ(r->status, should_abort && !stream ? 500 : 200);
                if (should_abort) {
                    SEPPIA_TEST_CHECK(r->body.find(lc.expect_reason) != std::string::npos);
                    SEPPIA_TEST_CHECK(r->body.find("\"stop\"") == std::string::npos);
                } else {
                    SEPPIA_TEST_CHECK(r->body.find("reasoning_loop") == std::string::npos);
                    SEPPIA_TEST_CHECK(r->body.find("repetition_loop") == std::string::npos);
                    SEPPIA_TEST_CHECK(r->body.find("OK") != std::string::npos);
                }
                if (stream) SEPPIA_TEST_CHECK(r->body.find("data: [DONE]") != std::string::npos);
                bool saw_warn = false;
                bool saw_cancel = false;
                const std::string want_warn =
                    lc.expect_reason + " id=";
                const std::string want_period =
                    " period=" + std::to_string(lc.expect_period) + " ";
                const std::string want_cancel = " reason=" + lc.expect_reason + " ";
                for (const auto& entry : log::recent()) {
                    if (should_abort && entry.message.find(want_warn) != std::string::npos &&
                        entry.message.find(want_period) != std::string::npos) {
                        saw_warn = true;
                    }
                    if (should_abort && entry.message.find(want_cancel) != std::string::npos) {
                        saw_cancel = true;
                    }
                }
                SEPPIA_TEST_EQ(saw_warn, should_abort);
                SEPPIA_TEST_EQ(saw_cancel, should_abort);
            }
            tserver.stop();
        }
    }

    {
        FakeConfig slow_cfg;
        slow_cfg.model_id = "qwen4-timeout";
        slow_cfg.token_delay_s = 0.08;
        slow_cfg.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode("abcdefghij<|im_end|>", true);
        };
        FakeEngine slow_engine(std::move(slow_cfg));
        serve::ServerOptions topts;
        topts.request_timeout_s = 0.15;
        serve::Server tserver(slow_engine, fmt, topts);
        SEPPIA_TEST_CHECK(tserver.bind("127.0.0.1", 0));
        tserver.start();
        httplib::Client tcli("127.0.0.1", tserver.port());
        tcli.set_read_timeout(5, 0);

        const Json req = {
            {"model", "qwen4-timeout"},
            {"messages", Json::array({{{"role", "user"}, {"content", "slow"}}})},
            {"stream", false},
        };
        const auto r504 = tcli.Post("/v1/chat/completions", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(r504 != nullptr);
        SEPPIA_TEST_EQ(r504->status, 504);
        const Json ej = Json::parse(r504->body);
        SEPPIA_TEST_EQ(ej.at("error").at("type").get<std::string>(), std::string("timeout_error"));

        const Json sreq = {
            {"model", "qwen4-timeout"},
            {"messages", Json::array({{{"role", "user"}, {"content", "slow stream"}}})},
            {"stream", true},
        };
        const auto sr = tcli.Post("/v1/chat/completions", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sr != nullptr);
        SEPPIA_TEST_EQ(sr->status, 200);
        SEPPIA_TEST_CHECK(sr->body.find("timeout_error") != std::string::npos);
        SEPPIA_TEST_CHECK(sr->body.find("data: [DONE]") != std::string::npos);
        tserver.stop();
    }
}

struct SseResult {
    std::string content;
    std::string finish;
    bool saw_done = false;
    bool saw_usage = false;
    Json usage;
};

SseResult parse_sse_response(const std::string& body) {
    SseResult out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            out.saw_done = true;
            break;
        }
        const Json chunk = Json::parse(payload);
        if (chunk.contains("usage") && !chunk["usage"].is_null()) {
            out.saw_usage = true;
            out.usage = chunk["usage"];
        }
        if (chunk.at("choices").empty()) continue;
        const Json& c0 = chunk.at("choices")[0];
        if (!c0.at("finish_reason").is_null()) out.finish = c0.at("finish_reason").get<std::string>();
        const Json& d = c0.at("delta");
        if (d.contains("content") && d["content"].is_string()) {
            out.content += d["content"].get<std::string>();
        }
    }
    return out;
}

void test_usage_cache_hit_json() {
    auto check_usage = [](const serve::Json& u, int prompt, int completion, int hit, int miss,
                          int reasoning = 0) {
        SEPPIA_TEST_EQ(u.at("prompt_tokens").get<int>(), prompt);
        SEPPIA_TEST_EQ(u.at("completion_tokens").get<int>(), completion);
        SEPPIA_TEST_EQ(u.at("total_tokens").get<int>(), prompt + completion);
        SEPPIA_TEST_CHECK(u.at("prompt_tokens_details").is_object());
        SEPPIA_TEST_EQ(u.at("prompt_tokens_details").at("cached_tokens").get<int>(), hit);
        SEPPIA_TEST_EQ(u.at("completion_tokens_details").at("reasoning_tokens").get<int>(),
                       reasoning);
        SEPPIA_TEST_EQ(u.at("prompt_cache_hit_tokens").get<int>(), hit);
        SEPPIA_TEST_EQ(u.at("prompt_cache_miss_tokens").get<int>(), miss);
    };

    check_usage(serve::usage_json(50, 12), 50, 12, 0, 50);
    check_usage(serve::usage_json(50, 12, 0), 50, 12, 0, 50);
    check_usage(serve::usage_json(100, 25, 64), 100, 25, 64, 36);
    check_usage(serve::usage_json(80, 10, 80), 80, 10, 80, 0);
    check_usage(serve::usage_json(40, 5, -7, -1), 40, 5, 0, 40);
    check_usage(serve::usage_json(40, 5, 999, 9), 40, 5, 40, 0, 5);
    check_usage(serve::usage_json(-5, 3, 10), -5, 3, 0, 0);
    check_usage(serve::usage_json(0, 0, 0), 0, 0, 0, 0);

    text::Completion comp;
    comp.content = "ok";
    comp.finish_reason = "stop";
    const serve::Json full_default =
        serve::completion_json("id-1", 123, "model-x", comp, 100, 20);
    check_usage(full_default.at("usage"), 100, 20, 0, 100);

    const serve::Json full_partial =
        serve::completion_json("id-2", 123, "model-x", comp, 100, 20, 75, 6);
    check_usage(full_partial.at("usage"), 100, 20, 75, 25, 6);

    const serve::Json full_exact =
        serve::completion_json("id-3", 123, "model-x", comp, 100, 20, 100);
    check_usage(full_exact.at("usage"), 100, 20, 100, 0);

    const serve::Json chunk_partial =
        serve::usage_chunk_json("id-4", 123, "model-x", 120, 15, 90, 7);
    SEPPIA_TEST_CHECK(chunk_partial.at("choices").is_array() && chunk_partial.at("choices").empty());
    check_usage(chunk_partial.at("usage"), 120, 15, 90, 30, 7);

    const serve::Json chunk_clamped =
        serve::usage_chunk_json("id-5", 123, "model-x", 120, 15, 500);
    check_usage(chunk_clamped.at("usage"), 120, 15, 120, 0);
}

void test_http_prompt_cache_hit_usage() {
    const text::ChatFormat fmt = make_test_chat_format();

    {
        int turn = 0;
        FakeConfig cfg;
        cfg.model_id = "inkling-cache-sync";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.responder = [&](const Prompt&) {
            const int cur = turn++;
            std::string reply;
            reply.append(text::k_message_model).append(text::k_content_text);
            reply.append(cur == 0 ? "First reply." : "Second reply.").append(text::k_end_message);
            return fmt.tokenizer().encode(reply, true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "inkling-cache-sync";
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json req1 = {
            {"model", "inkling-cache-sync"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Hello cache"}}})},
            {"stream", false},
        };
        const auto res1 = cli.Post("/v1/chat/completions", req1.dump(), "application/json");
        SEPPIA_TEST_CHECK(res1 != nullptr);
        SEPPIA_TEST_EQ(res1->status, 200);
        const Json j1 = Json::parse(res1->body);
        const Json& u1 = j1.at("usage");
        const int p1 = u1.at("prompt_tokens").get<int>();
        const int c1 = u1.at("completion_tokens").get<int>();
        SEPPIA_TEST_CHECK(p1 > 0);
        SEPPIA_TEST_CHECK(c1 > 0);
        SEPPIA_TEST_EQ(u1.at("total_tokens").get<int>(), p1 + c1);
        SEPPIA_TEST_EQ(u1.at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(u1.at("prompt_cache_hit_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(u1.at("prompt_cache_miss_tokens").get<int>(), p1);

        const Json req2 = {
            {"model", "inkling-cache-sync"},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "Hello cache"}},
                 {{"role", "assistant"}, {"content", "First reply."}},
                 {{"role", "user"}, {"content", "Follow up"}},
             })},
            {"stream", false},
        };
        const auto res2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr);
        SEPPIA_TEST_EQ(res2->status, 200);
        const Json j2 = Json::parse(res2->body);
        const Json& u2 = j2.at("usage");
        const int p2 = u2.at("prompt_tokens").get<int>();
        const int c2 = u2.at("completion_tokens").get<int>();
        const int cached2 = u2.at("prompt_tokens_details").at("cached_tokens").get<int>();
        const int hit2 = u2.at("prompt_cache_hit_tokens").get<int>();
        const int miss2 = u2.at("prompt_cache_miss_tokens").get<int>();
        SEPPIA_TEST_CHECK(p2 > p1 + c1);
        SEPPIA_TEST_CHECK(c2 > 0);
        SEPPIA_TEST_EQ(u2.at("total_tokens").get<int>(), p2 + c2);
        SEPPIA_TEST_CHECK(cached2 > 0);
        SEPPIA_TEST_EQ(cached2, p1 + c1);
        SEPPIA_TEST_EQ(hit2, cached2);
        SEPPIA_TEST_EQ(hit2 + miss2, p2);
        SEPPIA_TEST_CHECK(miss2 > 0);

        server.stop();
    }

    {
        int turn = 0;
        FakeConfig cfg;
        cfg.model_id = "inkling-cache-sse";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.responder = [&](const Prompt&) {
            const int cur = turn++;
            std::string reply;
            reply.append(text::k_message_model).append(text::k_content_text);
            reply.append(cur == 0 ? "First stream." : "Second stream.").append(text::k_end_message);
            return fmt.tokenizer().encode(reply, true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "inkling-cache-sse";
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json req1 = {
            {"model", "inkling-cache-sse"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Stream turn one"}}})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res1 = cli.Post("/v1/chat/completions", req1.dump(), "application/json");
        SEPPIA_TEST_CHECK(res1 != nullptr);
        SEPPIA_TEST_EQ(res1->status, 200);
        const SseResult s1 = parse_sse_response(res1->body);
        SEPPIA_TEST_CHECK(s1.saw_done && s1.saw_usage);
        SEPPIA_TEST_EQ(s1.content, std::string("First stream."));
        const int p1 = s1.usage.at("prompt_tokens").get<int>();
        const int c1 = s1.usage.at("completion_tokens").get<int>();
        SEPPIA_TEST_CHECK(p1 > 0);
        SEPPIA_TEST_CHECK(c1 > 0);
        SEPPIA_TEST_EQ(s1.usage.at("total_tokens").get<int>(), p1 + c1);
        SEPPIA_TEST_EQ(s1.usage.at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(s1.usage.at("prompt_cache_hit_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(s1.usage.at("prompt_cache_miss_tokens").get<int>(), p1);

        const Json req2 = {
            {"model", "inkling-cache-sse"},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "Stream turn one"}},
                 {{"role", "assistant"}, {"content", "First stream."}},
                 {{"role", "user"}, {"content", "Stream turn two"}},
             })},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr);
        SEPPIA_TEST_EQ(res2->status, 200);
        const SseResult s2 = parse_sse_response(res2->body);
        SEPPIA_TEST_CHECK(s2.saw_done && s2.saw_usage);
        SEPPIA_TEST_EQ(s2.content, std::string("Second stream."));
        const int p2 = s2.usage.at("prompt_tokens").get<int>();
        const int c2 = s2.usage.at("completion_tokens").get<int>();
        const int cached2 = s2.usage.at("prompt_tokens_details").at("cached_tokens").get<int>();
        const int hit2 = s2.usage.at("prompt_cache_hit_tokens").get<int>();
        const int miss2 = s2.usage.at("prompt_cache_miss_tokens").get<int>();
        SEPPIA_TEST_CHECK(p2 > p1 + c1);
        SEPPIA_TEST_CHECK(c2 > 0);
        SEPPIA_TEST_EQ(s2.usage.at("total_tokens").get<int>(), p2 + c2);
        SEPPIA_TEST_CHECK(cached2 > 0);
        SEPPIA_TEST_EQ(cached2, p1 + c1);
        SEPPIA_TEST_EQ(hit2, cached2);
        SEPPIA_TEST_EQ(hit2 + miss2, p2);
        SEPPIA_TEST_CHECK(miss2 > 0);

        server.stop();
    }

    {
        int turn = 0;
        FakeConfig cfg;
        cfg.model_id = "inkling-cache-stop";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.token_delay_s = 0.01;
        cfg.chunk_tokens = 1;
        cfg.responder = [&](const Prompt&) {
            const int cur = turn++;
            std::string reply;
            reply.append(text::k_message_model).append(text::k_content_text);
            reply.append(cur == 0 ? "Beta" : "OK STOP trailing extra words").append(text::k_end_message);
            return fmt.tokenizer().encode(reply, true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "inkling-cache-stop";
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json req1 = {
            {"model", "inkling-cache-stop"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Alpha"}}})},
            {"stream", false},
        };
        const auto res1 = cli.Post("/v1/chat/completions", req1.dump(), "application/json");
        SEPPIA_TEST_CHECK(res1 != nullptr);
        SEPPIA_TEST_EQ(res1->status, 200);
        const Json u1 = Json::parse(res1->body).at("usage");
        const int p1 = u1.at("prompt_tokens").get<int>();
        const int c1 = u1.at("completion_tokens").get<int>();

        const Json req2 = {
            {"model", "inkling-cache-stop"},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "Alpha"}},
                 {{"role", "assistant"}, {"content", "Beta"}},
                 {{"role", "user"}, {"content", "Gamma"}},
             })},
            {"stop", Json::array({"STOP"})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr);
        SEPPIA_TEST_EQ(res2->status, 200);
        const SseResult s2 = parse_sse_response(res2->body);
        SEPPIA_TEST_CHECK(s2.saw_done && s2.saw_usage);
        SEPPIA_TEST_EQ(s2.finish, std::string("stop"));
        SEPPIA_TEST_EQ(s2.content, std::string("OK "));
        const int p2 = s2.usage.at("prompt_tokens").get<int>();
        const int cached2 = s2.usage.at("prompt_tokens_details").at("cached_tokens").get<int>();
        const int hit2 = s2.usage.at("prompt_cache_hit_tokens").get<int>();
        const int miss2 = s2.usage.at("prompt_cache_miss_tokens").get<int>();
        SEPPIA_TEST_EQ(cached2, p1 + c1);
        SEPPIA_TEST_EQ(hit2, cached2);
        SEPPIA_TEST_EQ(hit2 + miss2, p2);

        server.stop();
    }
}

void wait_until_idle(httplib::Client& cli) {
    for (int i = 0; i < 200; ++i) {
        const auto h = cli.Get("/health");
        if (h != nullptr && h->status == 200) {
            const Json j = Json::parse(h->body);
            if (!j.at("running").get<bool>() && j.at("waiting").get<int>() == 0) return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    SEPPIA_TEST_CHECK(false);
}

void test_stats_last_request_finish_reasons() {
    const text::ChatFormat fmt = make_qwen4_http_format();

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-finish-telemetry";
        cfg.max_ctx_tokens = 32768;
        cfg.token_delay_s = 0.005;
        cfg.chunk_tokens = 1;
        cfg.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode("OK STOP trailing extra words<|im_end|>", true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-finish-telemetry";
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        log::clear_recent();
        const Json eos_req = {
            {"model", "qwen4-finish-telemetry"},
            {"messages", Json::array({{{"role", "user"}, {"content", "eos"}}})},
            {"enable_thinking", false},
            {"stream", false},
        };
        const auto eos_res = cli.Post("/v1/chat/completions", eos_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(eos_res != nullptr && eos_res->status == 200);
        const Json eos_j = Json::parse(eos_res->body);
        SEPPIA_TEST_EQ(eos_j.at("choices")[0].at("finish_reason").get<std::string>(),
                       std::string("stop"));
        SEPPIA_TEST_EQ(eos_j.at("choices")[0].at("message").at("content").get<std::string>(),
                       std::string("OK STOP trailing extra words"));
        wait_until_idle(cli);
        const auto eos_st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(eos_st != nullptr && eos_st->status == 200);
        const Json eos_lr = Json::parse(eos_st->body).at("last_request");
        SEPPIA_TEST_EQ(eos_lr.at("finish").get<std::string>(), std::string("stop"));
        const int full_tokens = eos_lr.at("generated_tokens").get<int>();
        SEPPIA_TEST_CHECK(full_tokens > 10);

        log::clear_recent();
        const Json stop_str_req = {
            {"model", "qwen4-finish-telemetry"},
            {"messages", Json::array({{{"role", "user"}, {"content", "stop string"}}})},
            {"enable_thinking", false},
            {"stop", Json::array({"STOP"})},
            {"stream", true},
        };
        const auto stop_res = cli.Post("/v1/chat/completions", stop_str_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(stop_res != nullptr && stop_res->status == 200);
        const SseResult sse = parse_sse_response(stop_res->body);
        SEPPIA_TEST_CHECK(sse.saw_done);
        SEPPIA_TEST_EQ(sse.finish, std::string("stop"));
        SEPPIA_TEST_EQ(sse.content, std::string("OK "));
        wait_until_idle(cli);
        const auto stop_st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(stop_st != nullptr && stop_st->status == 200);
        const Json stop_lr = Json::parse(stop_st->body).at("last_request");
        SEPPIA_TEST_EQ(stop_lr.at("finish").get<std::string>(), std::string("stop"));
        SEPPIA_TEST_CHECK(stop_lr.at("generated_tokens").get<int>() < full_tokens);
        const auto stop_logs = cli.Get("/v1/logs");
        SEPPIA_TEST_CHECK(stop_logs != nullptr && stop_logs->status == 200);
        const Json stop_logs_j = Json::parse(stop_logs->body);
        bool saw_chat_stop = false;
        bool saw_cancel_log = false;
        for (const auto& entry : stop_logs_j.at("logs")) {
            const std::string msg = entry.at("msg").get<std::string>();
            if (msg.starts_with("chat ") && msg.find("finish=stop") != std::string::npos) {
                SEPPIA_TEST_CHECK(msg.find(" reasoning_tokens=0") != std::string::npos);
                saw_chat_stop = true;
            }
            if (msg.starts_with("cancel ")) saw_cancel_log = true;
        }
        SEPPIA_TEST_CHECK(saw_chat_stop);
        SEPPIA_TEST_CHECK(!saw_cancel_log);

        const Json len_req = {
            {"model", "qwen4-finish-telemetry"},
            {"messages", Json::array({{{"role", "user"}, {"content", "budget"}}})},
            {"enable_thinking", false},
            {"max_tokens", 4},
            {"stream", false},
        };
        const auto len_res = cli.Post("/v1/chat/completions", len_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(len_res != nullptr && len_res->status == 200);
        SEPPIA_TEST_EQ(Json::parse(len_res->body).at("choices")[0].at("finish_reason").get<std::string>(),
                       std::string("length"));
        wait_until_idle(cli);
        const auto len_st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(len_st != nullptr && len_st->status == 200);
        SEPPIA_TEST_EQ(Json::parse(len_st->body).at("last_request").at("finish").get<std::string>(),
                       std::string("length"));

        Json thinking_req = len_req;
        thinking_req["enable_thinking"] = true;
        const auto limited = cli.Post("/v1/chat/completions", thinking_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(limited != nullptr && limited->status == 200);
        const Json partial = Json::parse(limited->body);
        SEPPIA_TEST_EQ(partial.at("choices")[0].at("finish_reason").get<std::string>(),
                       std::string("length"));
        const Json& usage = partial.at("usage");
        SEPPIA_TEST_EQ(usage.at("completion_tokens").get<int>(), 4);
        SEPPIA_TEST_EQ(usage.at("completion_tokens_details").at("reasoning_tokens").get<int>(), 4);
        wait_until_idle(cli);

        server.stop();
    }

    {
        FakeConfig slow_cfg;
        slow_cfg.model_id = "qwen4-cancel-telemetry";
        slow_cfg.token_delay_s = 0.06;
        slow_cfg.chunk_tokens = 1;
        slow_cfg.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode("abcdefghijklmno<|im_end|>", true);
        };
        FakeEngine slow_engine(std::move(slow_cfg));
        serve::ServerOptions topts;
        topts.model_id = "qwen4-cancel-telemetry";
        topts.request_timeout_s = 0.10;
        serve::Server tserver(slow_engine, fmt, topts);
        SEPPIA_TEST_CHECK(tserver.bind("127.0.0.1", 0));
        tserver.start();
        httplib::Client tcli("127.0.0.1", tserver.port());
        tcli.set_read_timeout(5, 0);

        log::clear_recent();
        const Json req = {
            {"model", "qwen4-cancel-telemetry"},
            {"messages", Json::array({{{"role", "user"}, {"content", "timeout"}}})},
            {"stream", false},
        };
        const auto r504 = tcli.Post("/v1/chat/completions", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(r504 != nullptr && r504->status == 504);
        wait_until_idle(tcli);
        const auto cancel_st = tcli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(cancel_st != nullptr && cancel_st->status == 200);
        SEPPIA_TEST_EQ(Json::parse(cancel_st->body).at("last_request").at("finish").get<std::string>(),
                       std::string("cancelled"));
        const auto cancel_logs = tcli.Get("/v1/logs");
        SEPPIA_TEST_CHECK(cancel_logs != nullptr && cancel_logs->status == 200);
        const Json cancel_logs_j = Json::parse(cancel_logs->body);
        bool saw_timeout_cancel = false;
        for (const auto& entry : cancel_logs_j.at("logs")) {
            const std::string msg = entry.at("msg").get<std::string>();
            if (msg.starts_with("cancel ") && msg.find("reason=request_timeout") != std::string::npos) {
                constexpr std::string_view field = " tokens=";
                const std::size_t pos = msg.find(field);
                SEPPIA_TEST_CHECK(pos != std::string::npos);
                const int tokens = std::stoi(msg.substr(pos + field.size()));
                SEPPIA_TEST_CHECK(msg.ends_with(" reasoning_tokens=" + std::to_string(tokens)));
                saw_timeout_cancel = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_timeout_cancel);
        tserver.stop();
    }
}

void write_test_sampling_gguf(const std::filesystem::path& path, std::string_view arch,
                              float temp, float top_p, uint32_t top_k) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("GGUF", 4);
    write_le32(out, 3);
    write_le64(out, 0);
    write_le64(out, arch.empty() ? 7 : 8);
    auto kv_str = [&](std::string_view k, std::string_view v) {
        write_gguf_str(out, k);
        write_le32(out, 8);
        write_gguf_str(out, v);
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        write_gguf_str(out, k);
        write_le32(out, 6);
        write_f32(out, v);
    };
    auto kv_u32 = [&](std::string_view k, uint32_t v) {
        write_gguf_str(out, k);
        write_le32(out, 4);
        write_le32(out, v);
    };
    if (!arch.empty()) kv_str("general.architecture", arch);
    kv_f32("general.sampling.temp", temp);
    kv_f32("general.sampling.top_p", top_p);
    kv_u32("general.sampling.top_k", top_k);
    kv_f32("general.sampling.min_p", 0.0f);
    kv_f32("general.sampling.penalty_repeat", 1.0f);
    kv_f32("general.sampling.penalty_present", 0.0f);
    kv_f32("general.sampling.penalty_freq", 0.0f);
    const std::streamoff pos = out.tellp();
    const std::streamoff pad = (32 - (pos % 32)) % 32;
    for (std::streamoff i = 0; i < pad; ++i) out.put('\0');
}

void check_sampling_eq(const Sampling& s, float temp, float top_p, std::optional<int> top_k,
                       float min_p, float presence, float frequency, float repeat) {
    SEPPIA_TEST_CHECK(std::fabs(s.temperature - temp) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s.top_p - top_p) < 1e-6f);
    SEPPIA_TEST_CHECK(s.top_k == top_k);
    SEPPIA_TEST_CHECK(std::fabs(s.min_p - min_p) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s.presence_penalty - presence) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s.frequency_penalty - frequency) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s.repetition_penalty - repeat) < 1e-6f);
}

void test_qwen4_dual_mode_sampling_defaults() {
    const text::ChatFormat qwen_fmt = make_qwen4_http_format();
    const text::ChatFormat ink_fmt = make_test_chat_format();
    const auto tmp = std::filesystem::temp_directory_path();
    std::error_code ec;

    serve::SamplingDefaults qwen_defaults;
    {
        const auto qwen_gguf = tmp / "seppia_test_qwen4_dual_defaults.gguf";
        write_test_sampling_gguf(qwen_gguf, "qwen4exp", 1.0f, 0.95f, 20u);
        qwen_defaults = serve::sampling_defaults_for_model(qwen_gguf);
        std::filesystem::remove(qwen_gguf, ec);
        check_sampling_eq(qwen_defaults.thinking, 1.0f, 0.95f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(qwen_defaults.non_thinking.has_value());
        check_sampling_eq(*qwen_defaults.non_thinking, 0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
    }

    {
        const auto qwen_dir = tmp / "seppia_test_qwen4_hf_dir";
        std::filesystem::remove_all(qwen_dir, ec);
        std::filesystem::create_directories(qwen_dir);
        {
            std::ofstream cfg_out(qwen_dir / "config.json");
            cfg_out << R"({"model_type":"qwen4_moe"})";
            std::ofstream gen_out(qwen_dir / "generation_config.json");
            gen_out << R"({"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"frequency_penalty":0.0,"repetition_penalty":1.0})";
        }
        const serve::SamplingDefaults dir_defaults = serve::sampling_defaults_for_model(qwen_dir);
        std::filesystem::remove_all(qwen_dir, ec);
        check_sampling_eq(dir_defaults.thinking, 1.0f, 0.95f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(dir_defaults.non_thinking.has_value());
        check_sampling_eq(*dir_defaults.non_thinking, 0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
    }

    {
        const auto ink_gguf = tmp / "seppia_test_inkling_defaults.gguf";
        write_test_sampling_gguf(ink_gguf, "inkling2", 0.9f, 0.92f, 40u);
        const serve::SamplingDefaults ink_defaults = serve::sampling_defaults_for_model(ink_gguf);
        std::filesystem::remove(ink_gguf, ec);
        check_sampling_eq(ink_defaults.thinking, 0.9f, 0.92f, 40, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(!ink_defaults.non_thinking.has_value());

        const auto generic_gguf = tmp / "seppia_test_generic_defaults.gguf";
        write_test_sampling_gguf(generic_gguf, "", 0.8f, 0.90f, 30u);
        const serve::SamplingDefaults generic_defaults = serve::sampling_defaults_for_model(generic_gguf);
        std::filesystem::remove(generic_gguf, ec);
        check_sampling_eq(generic_defaults.thinking, 0.8f, 0.90f, 30, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(!generic_defaults.non_thinking.has_value());

        const auto ink_dir = tmp / "seppia_test_inkling_hf_dir";
        std::filesystem::remove_all(ink_dir, ec);
        std::filesystem::create_directories(ink_dir);
        {
            std::ofstream cfg_out(ink_dir / "config.json");
            cfg_out << R"({"model_type":"inkling2"})";
            std::ofstream gen_out(ink_dir / "generation_config.json");
            gen_out << R"({"temperature":0.9,"top_p":0.92,"top_k":40})";
        }
        const serve::SamplingDefaults ink_dir_defaults = serve::sampling_defaults_for_model(ink_dir);
        std::filesystem::remove_all(ink_dir, ec);
        check_sampling_eq(ink_dir_defaults.thinking, 0.9f, 0.92f, 40, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(!ink_dir_defaults.non_thinking.has_value());
    }

    const serve::Json base_msgs = serve::Json::array({{{"role", "user"}, {"content", "hello"}}});

    {
        const serve::Json thinking_cases[] = {
            {{"messages", base_msgs}},
            {{"messages", base_msgs}, {"enable_thinking", true}},
            {{"messages", base_msgs}, {"thinking", {{"type", "enabled"}}}},
            {{"messages", base_msgs}, {"reasoning_effort", "low"}},
            {{"messages", base_msgs}, {"reasoning_effort", "high"}},
            {{"messages", base_msgs}, {"reasoning_effort", "max"}},
            {{"messages", base_msgs},
             {"temperature", nullptr},
             {"top_p", nullptr},
             {"top_k", nullptr},
             {"min_p", nullptr},
             {"presence_penalty", nullptr},
             {"frequency_penalty", nullptr},
             {"repetition_penalty", nullptr}},
        };
        for (const serve::Json& body : thinking_cases) {
            const serve::ChatRequest req = serve::parse_request(body, qwen_fmt, 4096, qwen_defaults);
            check_sampling_eq(req.sampling, 1.0f, 0.95f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        }

        const serve::Json non_thinking_cases[] = {
            {{"messages", base_msgs}, {"enable_thinking", false}},
            {{"messages", base_msgs}, {"chat_template_kwargs", {{"enable_thinking", false}}}},
            {{"messages", base_msgs}, {"thinking", {{"type", "disabled"}}}},
            {{"messages", base_msgs}, {"reasoning_effort", "none"}},
            {{"messages", base_msgs}, {"reasoning_effort", "off"}},
            {{"messages", base_msgs}, {"reasoning_effort", 0}},
            {{"messages", base_msgs}, {"chat_template_kwargs", {{"reasoning_effort", "none"}}}},
            {{"messages", base_msgs},
             {"enable_thinking", false},
             {"temperature", nullptr},
             {"top_p", nullptr},
             {"top_k", nullptr},
             {"min_p", nullptr},
             {"presence_penalty", nullptr},
             {"frequency_penalty", nullptr},
             {"repetition_penalty", nullptr}},
        };
        for (const serve::Json& body : non_thinking_cases) {
            const serve::ChatRequest req = serve::parse_request(body, qwen_fmt, 4096, qwen_defaults);
            check_sampling_eq(req.sampling, 0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
        }

        const serve::Json partial_override = {
            {"messages", base_msgs},
            {"enable_thinking", false},
            {"temperature", 0.2},
            {"presence_penalty", 0.0},
        };
        check_sampling_eq(serve::parse_request(partial_override, qwen_fmt, 4096, qwen_defaults).sampling,
                          0.2f, 0.80f, 20, 0.0f, 0.0f, 0.0f, 1.0f);

        const serve::Json clear_top_k = {
            {"messages", base_msgs},
            {"reasoning_effort", "none"},
            {"top_k", 0},
            {"min_p", 0.05},
            {"frequency_penalty", 0.4},
            {"repetition_penalty", 1.15},
        };
        check_sampling_eq(serve::parse_request(clear_top_k, qwen_fmt, 4096, qwen_defaults).sampling,
                          0.7f, 0.80f, std::nullopt, 0.05f, 1.5f, 0.4f, 1.15f);

        bool threw_conflict = false;
        try {
            const serve::Json conflict = {
                {"messages", base_msgs},
                {"enable_thinking", true},
                {"reasoning_effort", "none"},
            };
            (void)serve::parse_request(conflict, qwen_fmt, 4096, qwen_defaults);
        } catch (const text::ChatError&) {
            threw_conflict = true;
        }
        SEPPIA_TEST_CHECK(threw_conflict);
    }

    {
        serve::SamplingDefaults overridden = qwen_defaults;
        serve::SamplingOverrides cli_ov;
        cli_ov.temperature = 0.35f;
        cli_ov.top_p = 0.90f;
        cli_ov.has_top_k = true;
        cli_ov.top_k = 40;
        serve::apply_sampling_overrides(overridden, cli_ov);
        check_sampling_eq(overridden.thinking, 0.35f, 0.90f, 40, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(overridden.non_thinking.has_value());
        check_sampling_eq(*overridden.non_thinking, 0.35f, 0.90f, 40, 0.0f, 1.5f, 0.0f, 1.0f);

        serve::SamplingOverrides disable_k;
        disable_k.has_top_k = true;
        disable_k.top_k = std::nullopt;
        serve::apply_sampling_overrides(overridden, disable_k);
        check_sampling_eq(overridden.thinking, 0.35f, 0.90f, std::nullopt, 0.0f, 0.0f, 0.0f, 1.0f);
        check_sampling_eq(*overridden.non_thinking, 0.35f, 0.90f, std::nullopt, 0.0f, 1.5f, 0.0f, 1.0f);

        serve::SamplingDefaults single_mode{qwen_defaults.thinking, std::nullopt};
        serve::apply_sampling_overrides(single_mode, cli_ov);
        check_sampling_eq(single_mode.thinking, 0.35f, 0.90f, 40, 0.0f, 0.0f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(!single_mode.non_thinking.has_value());

        serve::SamplingDefaults pp_mp = qwen_defaults;
        serve::SamplingOverrides pp_mp_ov;
        pp_mp_ov.min_p = 0.05f;
        pp_mp_ov.presence_penalty = 1.25f;
        serve::apply_sampling_overrides(pp_mp, pp_mp_ov);
        check_sampling_eq(pp_mp.thinking, 1.0f, 0.95f, 20, 0.05f, 1.25f, 0.0f, 1.0f);
        SEPPIA_TEST_CHECK(pp_mp.non_thinking.has_value());
        check_sampling_eq(*pp_mp.non_thinking, 0.7f, 0.80f, 20, 0.05f, 1.25f, 0.0f, 1.0f);

        serve::SamplingDefaults untouched = qwen_defaults;
        serve::apply_sampling_overrides(untouched, serve::SamplingOverrides{});
        check_sampling_eq(untouched.thinking, 1.0f, 0.95f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        check_sampling_eq(*untouched.non_thinking, 0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
    }

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-35b-a3b";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.responder = [&](const Prompt&) {
            return qwen_fmt.tokenizer().encode("done<|im_end|>", true);
        };
        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-35b-a3b";
        opts.sampling = qwen_defaults.thinking;
        opts.non_thinking_sampling = qwen_defaults.non_thinking;
        serve::Server server(engine, qwen_fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        auto post_and_last_sampling = [&](const Json& body) -> Sampling {
            const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr);
            SEPPIA_TEST_EQ(res->status, 200);
            const auto calls = engine.calls();
            SEPPIA_TEST_CHECK(!calls.empty());
            return calls.back().sampling;
        };

        const Json msgs = Json::array({{{"role", "user"}, {"content", "ping"}}});
        check_sampling_eq(post_and_last_sampling({{"model", "qwen4-35b-a3b"}, {"messages", msgs}}),
                          1.0f, 0.95f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling({{"model", "qwen4-35b-a3b"}, {"messages", msgs}, {"enable_thinking", false}}),
            0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling({{"model", "qwen4-35b-a3b"},
                                    {"messages", msgs},
                                    {"chat_template_kwargs", {{"enable_thinking", false}}}}),
            0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling(
                {{"model", "qwen4-35b-a3b"}, {"messages", msgs}, {"thinking", {{"type", "disabled"}}}}),
            0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling({{"model", "qwen4-35b-a3b"}, {"messages", msgs}, {"reasoning_effort", "none"}}),
            0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling({{"model", "qwen4-35b-a3b"},
                                    {"messages", msgs},
                                    {"enable_thinking", false},
                                    {"temperature", 0.2},
                                    {"presence_penalty", 0.0}}),
            0.2f, 0.80f, 20, 0.0f, 0.0f, 0.0f, 1.0f);
        check_sampling_eq(
            post_and_last_sampling({{"model", "qwen4-35b-a3b"},
                                    {"messages", msgs},
                                    {"enable_thinking", false},
                                    {"temperature", nullptr},
                                    {"presence_penalty", nullptr}}),
            0.7f, 0.80f, 20, 0.0f, 1.5f, 0.0f, 1.0f);

        server.stop();
    }

    {
        serve::SamplingDefaults cli_defaults = qwen_defaults;
        serve::SamplingOverrides cli_ov;
        cli_ov.temperature = 0.4f;
        cli_ov.top_p = 0.88f;
        cli_ov.has_top_k = true;
        cli_ov.top_k = 12;
        cli_ov.min_p = 0.05f;
        cli_ov.presence_penalty = 1.25f;
        serve::apply_sampling_overrides(cli_defaults, cli_ov);

        FakeConfig cfg;
        cfg.model_id = "qwen4-cli-ov";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.responder = [&](const Prompt&) {
            return qwen_fmt.tokenizer().encode("ok<|im_end|>", true);
        };
        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-cli-ov";
        opts.sampling = cli_defaults.thinking;
        opts.non_thinking_sampling = cli_defaults.non_thinking;
        serve::Server server(engine, qwen_fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json msgs = Json::array({{{"role", "user"}, {"content", "cli"}}});
        {
            const auto r = cli.Post("/v1/chat/completions",
                                    Json({{"model", "qwen4-cli-ov"}, {"messages", msgs}}).dump(),
                                    "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);
            check_sampling_eq(engine.calls().back().sampling, 0.4f, 0.88f, 12, 0.05f, 1.25f, 0.0f,
                              1.0f);
            SEPPIA_TEST_CHECK(!engine.calls().back().sampling.seed.has_value());
        }
        {
            const auto r = cli.Post(
                "/v1/chat/completions",
                Json({{"model", "qwen4-cli-ov"}, {"messages", msgs}, {"enable_thinking", false}})
                    .dump(),
                "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);
            check_sampling_eq(engine.calls().back().sampling, 0.4f, 0.88f, 12, 0.05f, 1.25f, 0.0f,
                              1.0f);
            SEPPIA_TEST_CHECK(!engine.calls().back().sampling.seed.has_value());
        }
        {
            const auto r = cli.Post("/v1/chat/completions",
                                    Json({{"model", "qwen4-cli-ov"},
                                          {"messages", msgs},
                                          {"enable_thinking", false},
                                          {"temperature", 0.25},
                                          {"top_k", 5},
                                          {"min_p", 0.0},
                                          {"presence_penalty", -0.5},
                                          {"seed", 4242}})
                                        .dump(),
                                    "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);
            check_sampling_eq(engine.calls().back().sampling, 0.25f, 0.88f, 5, 0.0f, -0.5f, 0.0f,
                              1.0f);
            SEPPIA_TEST_CHECK(engine.calls().back().sampling.seed.has_value());
            SEPPIA_TEST_EQ(*engine.calls().back().sampling.seed, uint64_t{4242});
        }
        server.stop();
    }

    {
        FakeConfig cfg;
        cfg.model_id = "inkling-2-mini";
        cfg.max_ctx_tokens = 32768;
        cfg.has_vision = false;
        cfg.responder = [&](const Prompt&) {
            std::string reply;
            reply.append(text::k_message_model).append(text::k_content_text);
            reply.append("ok").append(text::k_end_message).append(text::k_end_sampling);
            return ink_fmt.tokenizer().encode(reply, true);
        };
        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "inkling-2-mini";
        opts.sampling.temperature = 0.9f;
        opts.sampling.top_p = 0.95f;
        opts.sampling.top_k = 32;
        serve::Server server(engine, ink_fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json req = {
            {"model", "inkling-2-mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"enable_thinking", false},
        };
        const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        check_sampling_eq(engine.calls().back().sampling, 0.9f, 0.95f, 32, 0.0f, 0.0f, 0.0f, 1.0f);
        server.stop();
    }
}

void test_continuous_batch_http_streaming_and_ssd_stats() {
    const text::ChatFormat fmt = make_qwen4_http_format();

    std::mutex step_mu;
    std::condition_variable step_cv;
    bool all_four_active = false;
    bool release_steps = false;

    FakeConfig cfg;
    cfg.model_id = "qwen4-batch4-http";
    cfg.max_ctx_tokens = 32768;
    cfg.max_batch = 4;
    cfg.continuous_batch = true;
    cfg.chunk_tokens = 1;
    cfg.has_vision = false;

    tier::Usage host_usage{2, 8192, 65536};
    host_usage.bytes_written = 16384;
    host_usage.bytes_read = 4096;
    host_usage.park_ops = 3;
    host_usage.restore_ops = 1;
    host_usage.skipped_parks = 2;
    cfg.initial_stats.parking.host = host_usage;

    tier::Usage disk_usage{5, 1048576, 16777216};
    disk_usage.bytes_written = 4194304;
    disk_usage.bytes_read = 2097152;
    disk_usage.park_ops = 9;
    disk_usage.restore_ops = 4;
    disk_usage.skipped_parks = 7;
    cfg.initial_stats.parking.disk = disk_usage;

    cfg.responder = [&](const Prompt& p) {
        const std::string prompt_str = fmt.tokenizer().decode(p.ids);
        std::string tag = "X";
        for (const char* candidate : {"REQ0", "REQ1", "REQ2", "REQ3"}) {
            if (prompt_str.find(candidate) != std::string::npos) {
                tag = candidate;
                break;
            }
        }
        return fmt.tokenizer().encode("reply-" + tag + "-0123456789abcdef<|im_end|>", true);
    };
    cfg.on_step = [&](std::span<const int> handles) {
        std::unique_lock lk(step_mu);
        if (!all_four_active && handles.size() < 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            return;
        }
        if (handles.size() == 4) {
            all_four_active = true;
            step_cv.notify_all();
        }
        step_cv.wait(lk, [&] { return release_steps; });
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.model_id = "qwen4-batch4-http";
    opts.max_queue = 2;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client probe_cli("127.0.0.1", server.port());
    probe_cli.set_read_timeout(5, 0);

    {
        const auto st_res = probe_cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st_res != nullptr && st_res->status == 200);
        const Json j = Json::parse(st_res->body);
        SEPPIA_TEST_EQ(j.at("active_slots").get<int>(), 0);
        SEPPIA_TEST_EQ(j.at("max_batch").get<int>(), 4);
        const Json& q = j.at("queue");
        SEPPIA_TEST_CHECK(q.at("running").is_boolean());
        SEPPIA_TEST_CHECK(!q.at("running").get<bool>());
        SEPPIA_TEST_EQ(q.at("running_slots").get<int>(), 0);
        SEPPIA_TEST_EQ(q.at("max_batch").get<int>(), 4);
        SEPPIA_TEST_EQ(q.at("max_queue").get<int>(), 2);
        SEPPIA_TEST_EQ(q.at("waiting").get<int>(), 0);

        const Json& host_j = j.at("parking").at("host");
        SEPPIA_TEST_EQ(host_j.at("slots_used").get<int>(), 2);
        SEPPIA_TEST_EQ(host_j.at("bytes_written").get<uint64_t>(), uint64_t{16384});
        SEPPIA_TEST_EQ(host_j.at("bytes_read").get<uint64_t>(), uint64_t{4096});
        SEPPIA_TEST_EQ(host_j.at("park_ops").get<uint64_t>(), uint64_t{3});
        SEPPIA_TEST_EQ(host_j.at("restore_ops").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(host_j.at("skipped_parks").get<uint64_t>(), uint64_t{2});

        const Json& disk_j = j.at("parking").at("disk");
        SEPPIA_TEST_EQ(disk_j.at("slots_used").get<int>(), 5);
        SEPPIA_TEST_EQ(disk_j.at("bytes_written").get<uint64_t>(), uint64_t{4194304});
        SEPPIA_TEST_EQ(disk_j.at("bytes_read").get<uint64_t>(), uint64_t{2097152});
        SEPPIA_TEST_EQ(disk_j.at("park_ops").get<uint64_t>(), uint64_t{9});
        SEPPIA_TEST_EQ(disk_j.at("restore_ops").get<uint64_t>(), uint64_t{4});
        SEPPIA_TEST_EQ(disk_j.at("skipped_parks").get<uint64_t>(), uint64_t{7});
    }

    std::array<SseResult, 4> results;
    std::array<std::thread, 4> clients;
    for (int idx = 0; idx < 4; ++idx) {
        clients[static_cast<std::size_t>(idx)] = std::thread([&, idx] {
            httplib::Client c("127.0.0.1", server.port());
            c.set_read_timeout(5, 0);
            const Json body = {
                {"model", "qwen4-batch4-http"},
                {"messages", Json::array({{{"role", "user"}, {"content", "REQ" + std::to_string(idx)}}})},
                {"enable_thinking", false},
                {"stream", true},
                {"stream_options", {{"include_usage", true}}},
            };
            const auto res = c.Post("/v1/chat/completions", body.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr);
            SEPPIA_TEST_EQ(res->status, 200);
            results[static_cast<std::size_t>(idx)] = parse_sse_response(res->body);
        });
    }

    {
        std::unique_lock lk(step_mu);
        step_cv.wait(lk, [&] { return all_four_active; });
    }

    {
        const auto live_res = probe_cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(live_res != nullptr && live_res->status == 200);
        const Json sj = Json::parse(live_res->body);
        SEPPIA_TEST_EQ(sj.at("active_slots").get<int>(), 4);
        SEPPIA_TEST_EQ(sj.at("max_batch").get<int>(), 4);
        const Json& q = sj.at("queue");
        SEPPIA_TEST_CHECK(q.at("running").is_boolean());
        SEPPIA_TEST_CHECK(q.at("running").get<bool>());
        SEPPIA_TEST_EQ(q.at("running_slots").get<int>(), 4);
        SEPPIA_TEST_EQ(q.at("max_batch").get<int>(), 4);

        const auto h_res = probe_cli.Get("/health");
        SEPPIA_TEST_CHECK(h_res != nullptr && h_res->status == 200);
        const Json hj = Json::parse(h_res->body);
        SEPPIA_TEST_CHECK(hj.at("running").is_boolean() && hj.at("running").get<bool>());
        SEPPIA_TEST_EQ(hj.at("running_slots").get<int>(), 4);
        SEPPIA_TEST_EQ(hj.at("max_batch").get<int>(), 4);
    }

    {
        std::lock_guard lk(step_mu);
        release_steps = true;
    }
    step_cv.notify_all();

    for (auto& t : clients) t.join();
    for (int idx = 0; idx < 4; ++idx) {
        const SseResult& r = results[static_cast<std::size_t>(idx)];
        SEPPIA_TEST_CHECK(r.saw_done && r.saw_usage);
        SEPPIA_TEST_EQ(r.finish, std::string("stop"));
        SEPPIA_TEST_EQ(r.content, "reply-REQ" + std::to_string(idx) + "-0123456789abcdef");
    }

    wait_until_idle(probe_cli);
    {
        const auto idle_res = probe_cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(idle_res != nullptr && idle_res->status == 200);
        const Json ij = Json::parse(idle_res->body);
        SEPPIA_TEST_EQ(ij.at("active_slots").get<int>(), 0);
        SEPPIA_TEST_CHECK(!ij.at("queue").at("running").get<bool>());
        SEPPIA_TEST_EQ(ij.at("queue").at("running_slots").get<int>(), 0);
        SEPPIA_TEST_EQ(ij.at("last_request").at("max_batch").get<int>(), 4);
        SEPPIA_TEST_CHECK(ij.at("last_request").at("avg_active_batch").get<double>() >= 1.0);
    }

    server.stop();
}

void test_surgical_loop_recovery_and_protocols() {
    SEPPIA_TEST_CHECK(serve::parse_reasoning_loop_policy("recover") ==
                      serve::ReasoningLoopPolicy::recover);
    SEPPIA_TEST_CHECK(serve::parse_reasoning_loop_policy(" ABORT ") ==
                      serve::ReasoningLoopPolicy::abort);
    SEPPIA_TEST_CHECK(!serve::parse_reasoning_loop_policy("invalid").has_value());
    SEPPIA_TEST_CHECK(serve::parse_loop_recovery_bridge("adaptive") ==
                      serve::LoopRecoveryBridge::adaptive);
    SEPPIA_TEST_CHECK(serve::parse_loop_recovery_bridge(" NONE ") ==
                      serve::LoopRecoveryBridge::none);
    SEPPIA_TEST_CHECK(!serve::parse_loop_recovery_bridge("other").has_value());

    const text::ChatFormat base_fmt = make_qwen4_http_format();
    const std::string recover_tmpl =
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\n' -}}"
        "{%- if m.role == 'assistant' -%}"
        "{{- '<think>\n' + (m.reasoning_content or '') + '\n</think>\n\n' + (m.content or '') -}}"
        "{%- else -%}"
        "{{- m.content or '' -}}"
        "{%- endif -%}"
        "{{- '<|im_end|>\n' -}}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if enable_thinking is defined and not enable_thinking -%}"
        "{{- '<|im_start|>assistant\n<think></think>' -}}"
        "{%- else -%}"
        "{{- '<|im_start|>assistant\n<think>' -}}"
        "{%- endif -%}"
        "{%- endif -%}";
    const text::ChatFormat fmt = text::ChatFormat::from_parts(base_fmt.tokenizer(), recover_tmpl);
    auto make_pattern = [](int len, int salt) {
        std::string s;
        s.reserve(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) {
            const uint32_t h = static_cast<uint32_t>(i + salt * 1000) * 2654435761u;
            s.push_back(static_cast<char>('a' + ((h >> 24) % 10u)));
        }
        return s;
    };
    auto repeat_to = [](const std::string& unit, int total) {
        std::string out;
        out.reserve(static_cast<std::size_t>(total + unit.size()));
        while (static_cast<int>(out.size()) < total) out += unit;
        return out;
    };
    const std::string unit_62 = make_pattern(62, 7);
    const std::string unit_256 = make_pattern(256, 11);

    {
        for (const bool continuous : {true, false}) {
            FakeConfig cfg;
            cfg.model_id = "qwen4-recover-3apis";
            cfg.max_batch = 1;
            cfg.continuous_batch = continuous;
            cfg.chunk_tokens = 128;
            cfg.token_delay_s = 0.002;
            cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
                if (p.stable_prefix_tokens > 0) {
                    const std::string dec = fmt.tokenizer().decode(p.ids);
                    if (dec.find("TOOL_CASE") != std::string::npos) {
                        return fmt.tokenizer().encode(
                            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n"
                            "</parameter>\n</function>\n</tool_call><|im_end|>",
                            true);
                    }
                    return fmt.tokenizer().encode("Recovered final answer.<|im_end|>", true);
                }
                const std::string dec = fmt.tokenizer().decode(p.ids);
                if (dec.find("FOLLOWUP_AFTER_RECOVERY") != std::string::npos) {
                    return fmt.tokenizer().encode("Clean followup.<|im_end|>", true);
                }
                const std::string loop_body =
                    "Step one verified.\nTrailing partial thought" + repeat_to(unit_62, 4096) +
                    "</think>Should never reach<|im_end|>";
                return fmt.tokenizer().encode(loop_body, true);
            };

            FakeEngine engine(std::move(cfg));
            serve::ServerOptions opts;
            opts.model_id = "qwen4-recover-3apis";
            opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
            opts.loop_recovery_bridge = serve::LoopRecoveryBridge::adaptive;
            serve::Server server(engine, fmt, opts);
            SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
            server.start();
            httplib::Client cli("127.0.0.1", server.port());
            cli.set_read_timeout(10, 0);

            {
                const Json req = {
                    {"model", "qwen4-recover-3apis"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "English question"}}})},
                    {"max_tokens", 4096},
                    {"temperature", 0.65},
                    {"top_p", 0.9},
                    {"presence_penalty", 0.25},
                    {"seed", 123},
                    {"stream", false},
                };
                const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
                SEPPIA_TEST_CHECK(res != nullptr);
                SEPPIA_TEST_EQ(res->status, 200);
                SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
                const Json j = Json::parse(res->body);
                const Json& msg = j.at("choices")[0].at("message");
                SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(),
                               std::string("stop"));
                SEPPIA_TEST_EQ(msg.at("content").get<std::string>(),
                               std::string("Recovered final answer."));
                SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(),
                               std::string("Step one verified.\n"));
                SEPPIA_TEST_CHECK(msg.at("reasoning_content").get<std::string>().find("Considering") ==
                                  std::string::npos);

                const auto calls = engine.calls();
                SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
                SEPPIA_TEST_EQ(calls[0].stable_prefix_tokens, 0);
                SEPPIA_TEST_EQ(calls[1].stable_prefix_tokens,
                               static_cast<int>(calls[0].prompt_ids.size()));
                SEPPIA_TEST_CHECK(std::fabs(calls[1].sampling.temperature - 0.65f) < 1e-5f);
                SEPPIA_TEST_CHECK(std::fabs(calls[1].sampling.presence_penalty - 0.25f) < 1e-5f);
                SEPPIA_TEST_CHECK(std::fabs(calls[1].sampling.repetition_penalty - 1.0f) < 1e-5f);
                SEPPIA_TEST_CHECK(calls[1].sampling.seed.has_value() && *calls[1].sampling.seed == 124);
                const std::string rebase_text = fmt.tokenizer().decode(calls[1].prompt_ids);
                SEPPIA_TEST_CHECK(rebase_text.find("Considering the current verified facts") !=
                                  std::string::npos);
                SEPPIA_TEST_CHECK(rebase_text.find("Trailing partial thought") == std::string::npos);

                const Json& u = j.at("usage");
                SEPPIA_TEST_EQ(u.at("prompt_tokens").get<int>(),
                               static_cast<int>(calls[0].prompt_ids.size()));
                SEPPIA_TEST_EQ(u.at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);
                const int comp = u.at("completion_tokens").get<int>();
                const int reas = u.at("completion_tokens_details").at("reasoning_tokens").get<int>();
                SEPPIA_TEST_CHECK(comp > reas && reas >= 150);
            }

            {
                const Json req = {
                    {"model", "qwen4-recover-3apis"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "Stream chat"}}})},
                    {"max_tokens", 4096},
                    {"stream", true},
                    {"stream_options", {{"include_usage", true}}},
                };
                const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
                SEPPIA_TEST_CHECK(res != nullptr);
                SEPPIA_TEST_EQ(res->status, 200);
                SEPPIA_TEST_CHECK(!res->has_header("X-Seppia-Loop-Recovered"));

                std::string seen_id;
                std::string streamed_reasoning;
                std::string streamed_content;
                int prev_x_comp = 0;
                bool saw_done = false;
                Json final_usage;
                std::size_t pos = 0;
                while (pos < res->body.size()) {
                    const std::size_t nl = res->body.find('\n', pos);
                    const std::string line = res->body.substr(
                        pos, nl == std::string::npos ? std::string::npos : nl - pos);
                    pos = nl == std::string::npos ? res->body.size() : nl + 1;
                    if (!line.starts_with("data: ")) continue;
                    const std::string payload = line.substr(6);
                    if (payload == "[DONE]") {
                        saw_done = true;
                        break;
                    }
                    const Json chunk = Json::parse(payload);
                    if (seen_id.empty()) seen_id = chunk.at("id").get<std::string>();
                    SEPPIA_TEST_EQ(chunk.at("id").get<std::string>(), seen_id);
                    if (chunk.contains("x_completion_tokens")) {
                        const int cur_x = chunk.at("x_completion_tokens").get<int>();
                        SEPPIA_TEST_CHECK(cur_x >= prev_x_comp);
                        prev_x_comp = cur_x;
                    }
                    if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                        final_usage = chunk["usage"];
                    }
                    if (!chunk.at("choices").empty()) {
                        const Json& d = chunk.at("choices")[0].at("delta");
                        if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
                            streamed_reasoning += d["reasoning_content"].get<std::string>();
                        }
                        if (d.contains("content") && d["content"].is_string()) {
                            streamed_content += d["content"].get<std::string>();
                        }
                    }
                }
                SEPPIA_TEST_CHECK(saw_done);
                SEPPIA_TEST_EQ(streamed_content, std::string("Recovered final answer."));
                SEPPIA_TEST_CHECK(streamed_reasoning.find("Considering") == std::string::npos);
                SEPPIA_TEST_CHECK(streamed_reasoning.size() < 450);
                SEPPIA_TEST_CHECK(!final_usage.is_null());
                SEPPIA_TEST_CHECK(final_usage.at("completion_tokens").get<int>() >= prev_x_comp);
                SEPPIA_TEST_CHECK(engine.calls().back().sampling.seed.has_value());
            }

            {
                const Json anth_tools = Json::array({{
                    {"name", "get_weather"},
                    {"description", "weather"},
                    {"input_schema",
                     {{"type", "object"},
                      {"properties", {{"city", {{"type", "string"}}}}}}},
                }});
                const Json anth_ns = {
                    {"model", "qwen4-recover-3apis"},
                    {"max_tokens", 4096},
                    {"tools", anth_tools},
                    {"messages", Json::array({{{"role", "user"}, {"content", "TOOL_CASE"}}})},
                    {"stream", false},
                };
                const auto r_ns = cli.Post("/v1/messages", anth_ns.dump(), "application/json");
                SEPPIA_TEST_CHECK(r_ns != nullptr);
                SEPPIA_TEST_EQ(r_ns->status, 200);
                SEPPIA_TEST_EQ(r_ns->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
                const Json j_ns = Json::parse(r_ns->body);
                SEPPIA_TEST_EQ(j_ns.at("stop_reason").get<std::string>(), std::string("tool_use"));
                bool found_tool = false;
                for (const Json& blk : j_ns.at("content")) {
                    if (blk.at("type") == "thinking") {
                        SEPPIA_TEST_EQ(blk.at("thinking").get<std::string>(),
                                       std::string("Step one verified.\n"));
                    }
                    if (blk.at("type") == "tool_use") {
                        found_tool = true;
                        SEPPIA_TEST_EQ(blk.at("name").get<std::string>(), std::string("get_weather"));
                        SEPPIA_TEST_EQ(blk.at("input").at("city").get<std::string>(),
                                       std::string("Tokyo"));
                    }
                }
                SEPPIA_TEST_CHECK(found_tool);

                const Json anth_s = {
                    {"model", "qwen4-recover-3apis"},
                    {"max_tokens", 4096},
                    {"messages", Json::array({{{"role", "user"}, {"content", "Anthropic SSE"}}})},
                    {"stream", true},
                };
                const auto r_s = cli.Post("/v1/messages", anth_s.dump(), "application/json");
                SEPPIA_TEST_CHECK(r_s != nullptr && r_s->status == 200);
                int msg_start_cnt = 0;
                int thinking_blk_cnt = 0;
                int text_blk_cnt = 0;
                std::size_t p = 0;
                while ((p = r_s->body.find("event: message_start", p)) != std::string::npos) {
                    ++msg_start_cnt;
                    p += 20;
                }
                p = 0;
                while ((p = r_s->body.find("\"type\":\"thinking\"", p)) != std::string::npos) {
                    ++thinking_blk_cnt;
                    p += 17;
                }
                p = 0;
                while ((p = r_s->body.find("\"type\":\"text\"", p)) != std::string::npos) {
                    ++text_blk_cnt;
                    p += 13;
                }
                SEPPIA_TEST_EQ(msg_start_cnt, 1);
                SEPPIA_TEST_EQ(thinking_blk_cnt, 1);
                SEPPIA_TEST_EQ(text_blk_cnt, 1);
                SEPPIA_TEST_CHECK(r_s->body.find("Recovered final answer.") != std::string::npos);
            }

            {
                const Json resp_tools = Json::array({{
                    {"type", "function"},
                    {"name", "get_weather"},
                    {"description", "weather"},
                    {"parameters",
                     {{"type", "object"},
                      {"properties", {{"city", {{"type", "string"}}}}}}},
                }});
                const Json resp_s = {
                    {"model", "qwen4-recover-3apis"},
                    {"store", true},
                    {"max_output_tokens", 4096},
                    {"tools", resp_tools},
                    {"input", "TOOL_CASE Responses stream recover"},
                    {"stream", true},
                };
                const auto r_s = cli.Post("/v1/responses", resp_s.dump(), "application/json");
                SEPPIA_TEST_CHECK(r_s != nullptr && r_s->status == 200);
                SEPPIA_TEST_CHECK(r_s->body.find("event: response.completed") != std::string::npos);

                const std::size_t rdone_pos = r_s->body.find("event: response.reasoning_text.done\ndata: ");
                SEPPIA_TEST_CHECK(rdone_pos != std::string::npos);
                const std::size_t rdone_start = rdone_pos + 42;
                const std::size_t rdone_end = r_s->body.find('\n', rdone_start);
                const Json rdone_json =
                    Json::parse(r_s->body.substr(rdone_start, rdone_end - rdone_start));
                SEPPIA_TEST_EQ(rdone_json.at("text").get<std::string>(),
                               std::string("Step one verified.\n"));

                const std::size_t comp_pos = r_s->body.find("event: response.completed\ndata: ");
                SEPPIA_TEST_CHECK(comp_pos != std::string::npos);
                const std::size_t data_start = comp_pos + 32;
                const std::size_t data_end = r_s->body.find('\n', data_start);
                const Json completed = Json::parse(r_s->body.substr(data_start, data_end - data_start));
                const std::string resp_id = completed.at("response").at("id").get<std::string>();

                const auto fetched = cli.Get(("/v1/responses/" + resp_id).c_str());
                SEPPIA_TEST_CHECK(fetched != nullptr && fetched->status == 200);
                const Json stored = Json::parse(fetched->body);
                bool checked_stored_reasoning = false;
                std::string call_id;
                for (const Json& item : stored.at("output")) {
                    if (item.at("type") == "reasoning") {
                        checked_stored_reasoning = true;
                        SEPPIA_TEST_EQ(item.at("content")[0].at("text").get<std::string>(),
                                       std::string("Step one verified.\n"));
                    }
                    if (item.at("type") == "function_call") {
                        call_id = item.at("call_id").get<std::string>();
                    }
                }
                SEPPIA_TEST_CHECK(checked_stored_reasoning);
                SEPPIA_TEST_CHECK(!call_id.empty());

                const Json resp_next = {
                    {"model", "qwen4-recover-3apis"},
                    {"store", false},
                    {"previous_response_id", resp_id},
                    {"input",
                     Json::array({{
                         {"type", "function_call_output"},
                         {"call_id", call_id},
                         {"output", "FOLLOWUP_AFTER_RECOVERY Tokyo 22C"},
                     }})},
                    {"stream", false},
                };
                const auto r_next = cli.Post("/v1/responses", resp_next.dump(), "application/json");
                SEPPIA_TEST_CHECK(r_next != nullptr && r_next->status == 200);
                const auto last_prompt = fmt.tokenizer().decode(engine.calls().back().prompt_ids);
                SEPPIA_TEST_CHECK(last_prompt.find("Step one verified.") != std::string::npos);
                SEPPIA_TEST_CHECK(last_prompt.find(unit_62) == std::string::npos);
                SEPPIA_TEST_CHECK(last_prompt.find("Considering") == std::string::npos);

                const Json resp_ns = {
                    {"model", "qwen4-recover-3apis"},
                    {"store", false},
                    {"max_output_tokens", 4096},
                    {"input", "Responses non-stream recover"},
                    {"stream", false},
                };
                const auto r_ns = cli.Post("/v1/responses", resp_ns.dump(), "application/json");
                SEPPIA_TEST_CHECK(r_ns != nullptr && r_ns->status == 200);
                SEPPIA_TEST_EQ(r_ns->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            }

            wait_until_idle(cli);
            const auto st_res = cli.Get("/v1/stats");
            SEPPIA_TEST_CHECK(st_res != nullptr && st_res->status == 200);
            const Json lr = Json::parse(st_res->body).at("loop_recovery");
            SEPPIA_TEST_EQ(lr.at("policy").get<std::string>(), std::string("recover"));
            SEPPIA_TEST_EQ(lr.at("bridge").get<std::string>(), std::string("adaptive"));
            SEPPIA_TEST_EQ(lr.at("attempted").get<uint64_t>(), uint64_t{6});
            SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{6});
            SEPPIA_TEST_EQ(lr.at("relapsed").get<uint64_t>(), uint64_t{0});
            SEPPIA_TEST_EQ(lr.at("skipped").get<uint64_t>(), uint64_t{0});
            server.stop();
        }
    }

    {
        struct SnapCase {
            std::string tag;
            std::vector<int32_t> first_reply_ids;
            std::string expect_reasoning;
            bool expect_zh_bridge = false;
        };
        auto enc = [&](std::string_view s) { return fmt.tokenizer().encode(s, true); };
        auto concat_ids = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
            a.insert(a.end(), b.begin(), b.end());
            return a;
        };
        std::vector<int32_t> zh_split_sentence =
            enc("\xE6\xB5\x8B\xE8\xAF\x95\xE5\xAE\x8C\xE6\x88\x90\xE3\x80\x82"
                "\xE4\xB8\xAD\xE6\x96\x87\xE5\x89\x8D\xE7\xBC\x80\xE4\xB8\xAD");
        zh_split_sentence.pop_back();
        std::vector<int32_t> zh_split_no_punct =
            enc("\xE4\xB8\xAD\xE6\x96\x87\xE5\x89\x8D\xE7\xBC\x80\xE4\xB8\xAD");
        zh_split_no_punct.pop_back();

        const std::vector<int32_t> loop_62_ids = enc(repeat_to(unit_62, 3000));
        const std::vector<SnapCase> snap_cases{
            {"ZERO", enc(std::string(3000, 'a')), "", false},
            {"ZH_ZERO_\xE4\xB8\xAD\xE6\x96\x87\xE6\x8F\x90\xE9\x97\xAE", enc(std::string(3000, 'a')), "",
             true},
            {"P256", enc("Clean line.\n" + repeat_to(unit_256, 3000)), "Clean line.\n", false},
            {"UTF8ZH_SENT", concat_ids(zh_split_sentence, loop_62_ids),
             "\xE6\xB5\x8B\xE8\xAF\x95\xE5\xAE\x8C\xE6\x88\x90\xE3\x80\x82", true},
            {"UTF8ZH_BDRY", concat_ids(zh_split_no_punct, loop_62_ids),
             "\xE4\xB8\xAD\xE6\x96\x87\xE5\x89\x8D\xE7\xBC\x80", true},
            {"UNMATCHED_TC",
             enc("Checked state.\nConsider <tool_call> partial" + repeat_to(unit_62, 3000)),
             "Checked state.\n", false},
        };

        for (const serve::LoopRecoveryBridge bridge_mode :
             {serve::LoopRecoveryBridge::adaptive, serve::LoopRecoveryBridge::none}) {
            FakeConfig cfg;
            cfg.model_id = "qwen4-snap";
            cfg.max_batch = 1;
            cfg.continuous_batch = true;
            cfg.chunk_tokens = 128;
            cfg.token_delay_s = 0.002;
            cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
                if (p.stable_prefix_tokens > 0) {
                    return fmt.tokenizer().encode("Snapped OK.<|im_end|>", true);
                }
                const std::string dec = fmt.tokenizer().decode(p.ids);
                for (const SnapCase& sc : snap_cases) {
                    if (dec.find(sc.tag) != std::string::npos) {
                        return sc.first_reply_ids;
                    }
                }
                return fmt.tokenizer().encode(
                    "Start. " + repeat_to(make_pattern(20, 9), 40) + " Then finished.</think>False alarm OK<|im_end|>",
                    true);
            };
            FakeEngine engine(std::move(cfg));
            serve::ServerOptions opts;
            opts.model_id = "qwen4-snap";
            opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
            opts.loop_recovery_bridge = bridge_mode;
            serve::Server server(engine, fmt, opts);
            SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
            server.start();
            httplib::Client cli("127.0.0.1", server.port());
            cli.set_read_timeout(10, 0);

            for (const SnapCase& sc : snap_cases) {
                const Json req = {
                    {"model", "qwen4-snap"},
                    {"messages", Json::array({{{"role", "user"}, {"content", sc.tag}}})},
                    {"max_tokens", 4096},
                    {"stream", false},
                };
                const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
                SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
                SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
                const Json j = Json::parse(res->body);
                const Json& rc_val = j.at("choices")[0].at("message").at("reasoning_content");
                const std::string rc = rc_val.is_string() ? rc_val.get<std::string>() : std::string{};
                SEPPIA_TEST_EQ(rc, sc.expect_reasoning);
                SEPPIA_TEST_CHECK(rc.find("\xEF\xBF\xBD") == std::string::npos);
                const std::string rebase_dec =
                    fmt.tokenizer().decode(engine.calls().back().prompt_ids);
                if (bridge_mode == serve::LoopRecoveryBridge::none) {
                    SEPPIA_TEST_CHECK(rebase_dec.find("Considering") == std::string::npos);
                    SEPPIA_TEST_CHECK(rebase_dec.find("\xE8\x80\x83\xE8\x99\x91\xE5\x88\xB0") ==
                                      std::string::npos);
                } else if (sc.expect_zh_bridge) {
                    SEPPIA_TEST_CHECK(rebase_dec.find("\xE8\x80\x83\xE8\x99\x91\xE5\x88\xB0\xE5\xBD\x93\xE5\x89\x8D\xE4\xBF\xA1\xE6\x81\xAF") !=
                                      std::string::npos);
                    SEPPIA_TEST_CHECK(rebase_dec.find("\xE4\xB8\x8D\xE5\x86\x8D\xE9\x87\x8D\xE5\xA4\x8D") ==
                                      std::string::npos);
                } else {
                    SEPPIA_TEST_CHECK(rebase_dec.find("Considering") != std::string::npos);
                }
            }

            const Json false_alarm = {
                {"model", "qwen4-snap"},
                {"messages", Json::array({{{"role", "user"}, {"content", "FALSE_ALARM"}}})},
                {"max_tokens", 1024},
                {"stream", true},
            };
            const auto r_fa = cli.Post("/v1/chat/completions", false_alarm.dump(), "application/json");
            SEPPIA_TEST_CHECK(r_fa != nullptr && r_fa->status == 200);
            SEPPIA_TEST_CHECK(r_fa->body.find("Then finished.") != std::string::npos);
            SEPPIA_TEST_CHECK(r_fa->body.find("False alarm OK") != std::string::npos);

            server.stop();
        }
    }

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-guards";
        cfg.max_ctx_tokens = 2500;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 128;
        cfg.token_delay_s = 0.002;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                if (dec.find("GUARD_CONTENT_LOOP") != std::string::npos) {
                    return fmt.tokenizer().encode(repeat_to(unit_62, 1024) + "<|im_end|>", true);
                }
                if (dec.find("GUARD_RETHINK") != std::string::npos) {
                    return fmt.tokenizer().encode("<think>loop again<|im_end|>", true);
                }
                if (dec.find("GUARD_EMPTY") != std::string::npos) {
                    return fmt.tokenizer().encode("   \n\n<|im_end|>", true);
                }
                return fmt.tokenizer().encode("OK<|im_end|>", true);
            }
            if (dec.find("GUARD_THINK_OFF") != std::string::npos) {
                return fmt.tokenizer().encode(repeat_to(unit_62, 2300) + "<|im_end|>", true);
            }
            if (dec.find("GUARD_REPLAY_LIMIT") != std::string::npos) {
                return fmt.tokenizer().encode(make_pattern(400, 3) + repeat_to(unit_62, 3000), true);
            }
            return fmt.tokenizer().encode("Prefix.\n" + repeat_to(unit_62, 3000), true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-guards";
        opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
        opts.max_loop_recovery_replay_tokens = 300;
        opts.thinking_answer_reserve_tokens = 0;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(10, 0);

        auto post_err = [&](const std::string& prompt, int max_toks, bool enable_thinking,
                            const std::string& expect_err) {
            const Json req = {
                {"model", "qwen4-guards"},
                {"messages", Json::array({{{"role", "user"}, {"content", prompt}}})},
                {"max_tokens", max_toks},
                {"enable_thinking", enable_thinking},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr);
            SEPPIA_TEST_EQ(res->status, 500);
            SEPPIA_TEST_CHECK(!res->has_header("X-Seppia-Loop-Recovered"));
            SEPPIA_TEST_CHECK(res->body.find(expect_err) != std::string::npos);
        };

        post_err("GUARD_CONTENT_LOOP", 2200, true, "repetition_loop");
        post_err("GUARD_RETHINK", 2200, true, "reasoning_loop");
        post_err("GUARD_EMPTY", 2200, true, "reasoning_loop");
        post_err("GUARD_BUDGET", 380, true, "reasoning_loop");
        {
            log::clear_recent();
            const Json clamped_req = {
                {"model", "qwen4-guards"},
                {"messages", Json::array({{{"role", "user"}, {"content", "GUARD_REPLAY_LIMIT"}}})},
                {"max_tokens", 2200},
                {"enable_thinking", true},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", clamped_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr);
            SEPPIA_TEST_EQ(res->status, 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("OK"));
            SEPPIA_TEST_CHECK(
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>().size() <=
                std::size_t{300});
            bool saw_clamped_log = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("clamped=true") != std::string::npos &&
                    entry.message.find("outcome=recovered") != std::string::npos) {
                    saw_clamped_log = true;
                }
            }
            SEPPIA_TEST_CHECK(saw_clamped_log);
        }
        post_err("GUARD_THINK_OFF", 2400, false, "repetition_loop");

        wait_until_idle(cli);
        const auto st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
        const Json lr = Json::parse(st->body).at("loop_recovery");
        SEPPIA_TEST_EQ(lr.at("attempted").get<uint64_t>(), uint64_t{4});
        SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("relapsed").get<uint64_t>(), uint64_t{3});
        SEPPIA_TEST_EQ(lr.at("abandoned").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(lr.at("skipped").get<uint64_t>(), uint64_t{1});
        server.stop();
    }

    {
        std::string large_prefix;
        large_prefix.reserve(65536);
        for (int i = 0; i < 65500; ++i) {
            const uint64_t h = math::splitmix64(static_cast<uint64_t>(i));
            large_prefix.push_back(static_cast<char>('a' + static_cast<int>(h % 26u)));
        }
        large_prefix += ".\n";
        const std::vector<int32_t> large_loop =
            fmt.tokenizer().encode(large_prefix + repeat_to(unit_62, 262144), true);

        for (const bool allow_64k : {true, false}) {
            FakeConfig cfg;
            cfg.model_id = "qwen4-snap-64k";
            cfg.max_ctx_tokens = 393216;
            cfg.max_batch = 1;
            cfg.continuous_batch = true;
            cfg.chunk_tokens = 4096;
            cfg.token_delay_s = 0.002;
            cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
                if (p.stable_prefix_tokens > 0) {
                    return fmt.tokenizer().encode("Fast 64K snap OK.<|im_end|>", true);
                }
                return large_loop;
            };
            FakeEngine engine(std::move(cfg));
            serve::ServerOptions opts;
            opts.model_id = "qwen4-snap-64k";
            opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
            opts.max_loop_recovery_replay_tokens = allow_64k ? 131072 : 16384;
            opts.thinking_max_tokens = 0;
            serve::Server server(engine, fmt, opts);
            SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
            server.start();
            httplib::Client cli("127.0.0.1", server.port());
            cli.set_read_timeout(10, 0);

            log::clear_recent();
            const Json req = {
                {"model", "qwen4-snap-64k"},
                {"messages", Json::array({{{"role", "user"}, {"content", "64k test"}}})},
                {"max_tokens", 350000},
                {"stream", false},
            };
            const auto t0 = Clock::now();
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            const double wall_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            SEPPIA_TEST_CHECK(res != nullptr);
            SEPPIA_TEST_CHECK(wall_ms < 500.0);
            SEPPIA_TEST_EQ(res->status, 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Fast 64K snap OK."));
            const std::size_t rc_len =
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>().size();
            if (allow_64k) {
                SEPPIA_TEST_EQ(rc_len, large_prefix.size());
            } else {
                SEPPIA_TEST_CHECK(rc_len > 0 && rc_len <= std::size_t{16384});
                wait_until_idle(cli);
                const auto st = cli.Get("/v1/stats");
                SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
                const Json lr = Json::parse(st->body).at("loop_recovery");
                SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{1});
                SEPPIA_TEST_EQ(lr.at("skipped").get<uint64_t>(), uint64_t{0});
                bool saw_clamped = false;
                for (const auto& entry : log::recent()) {
                    if (entry.message.find("clamped=true") != std::string::npos) saw_clamped = true;
                }
                SEPPIA_TEST_CHECK(saw_clamped);
            }
            server.stop();
        }
    }

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-abandon";
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 128;
        cfg.token_delay_s = 0.002;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            if (p.stable_prefix_tokens > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                return fmt.tokenizer().encode("Too late.<|im_end|>", true);
            }
            return fmt.tokenizer().encode("Prefix.\n" + repeat_to(unit_62, 4096), true);
        };
        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-abandon";
        opts.request_timeout_s = 0.12;
        opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const Json req = {
            {"model", "qwen4-abandon"},
            {"messages", Json::array({{{"role", "user"}, {"content", "timeout after rebase"}}})},
            {"max_tokens", 4096},
            {"stream", false},
        };
        const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 504);
        wait_until_idle(cli);
        const auto st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
        const Json lr = Json::parse(st->body).at("loop_recovery");
        SEPPIA_TEST_EQ(lr.at("attempted").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(lr.at("relapsed").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(lr.at("abandoned").get<uint64_t>(), uint64_t{1});
        server.stop();
    }

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-single-batch-resp";
        cfg.max_ctx_tokens = 16384;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 1536;
        cfg.token_delay_s = 0.005;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                if (dec.find("SINGLE_BATCH_PREFIX") != std::string::npos) {
                    return fmt.tokenizer().encode(
                        "<tool_call><function=get_weather><parameter=city>Osaka</parameter>"
                        "</function></tool_call><|im_end|>",
                        true);
                }
                return fmt.tokenizer().encode("Clean zero answer.<|im_end|>", true);
            }
            if (dec.find("SINGLE_BATCH_FOLLOWUP") != std::string::npos) {
                return fmt.tokenizer().encode("ok</think>Followup clean.<|im_end|>", true);
            }
            if (dec.find("SINGLE_BATCH_PREFIX") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Step one verified.\n" + repeat_to(unit_62, 4096), true);
            }
            return fmt.tokenizer().encode(std::string(4096, 'a'), true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-single-batch-resp";
        opts.reasoning_loop_policy = serve::ReasoningLoopPolicy::recover;
        opts.loop_recovery_bridge = serve::LoopRecoveryBridge::adaptive;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(10, 0);

        auto find_sse_event_json = [](const std::string& body, const std::string& event_name,
                                      std::size_t from = 0) -> std::pair<std::size_t, Json> {
            const std::string needle = "event: " + event_name + "\ndata: ";
            const std::size_t pos = body.find(needle, from);
            if (pos == std::string::npos) return {std::string::npos, Json{}};
            const std::size_t start = pos + needle.size();
            const std::size_t end = body.find('\n', start);
            return {end, Json::parse(body.substr(start, end - start))};
        };

        const Json resp_tools = Json::array({{
            {"type", "function"},
            {"name", "get_weather"},
            {"description", "weather"},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"city", {{"type", "string"}}}}}}},
        }});

        {
            const Json req = {
                {"model", "qwen4-single-batch-resp"},
                {"store", true},
                {"max_output_tokens", 4096},
                {"tools", resp_tools},
                {"reasoning", {{"summary", "auto"}}},
                {"input", "SINGLE_BATCH_PREFIX"},
                {"stream", true},
            };
            const auto r = cli.Post("/v1/responses", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);

            const auto [rd_pos, rdone] = find_sse_event_json(r->body, "response.reasoning_text.done");
            SEPPIA_TEST_CHECK(rd_pos != std::string::npos);
            SEPPIA_TEST_EQ(rdone.at("text").get<std::string>(), std::string("Step one verified.\n"));

            const auto [rs_pos, rsdone] =
                find_sse_event_json(r->body, "response.reasoning_summary_text.done");
            SEPPIA_TEST_CHECK(rs_pos != std::string::npos);
            SEPPIA_TEST_EQ(rsdone.at("text").get<std::string>(), std::string("Step one verified.\n"));

            bool saw_reasoning_item_done = false;
            std::size_t scan = 0;
            for (;;) {
                const auto [next_pos, item_done] =
                    find_sse_event_json(r->body, "response.output_item.done", scan);
                if (next_pos == std::string::npos) break;
                scan = next_pos;
                if (item_done.at("item").at("type") == "reasoning") {
                    saw_reasoning_item_done = true;
                    SEPPIA_TEST_EQ(
                        item_done.at("item").at("content")[0].at("text").get<std::string>(),
                        std::string("Step one verified.\n"));
                    SEPPIA_TEST_EQ(
                        item_done.at("item").at("summary")[0].at("text").get<std::string>(),
                        std::string("Step one verified.\n"));
                }
            }
            SEPPIA_TEST_CHECK(saw_reasoning_item_done);

            const auto [cp_pos, completed] = find_sse_event_json(r->body, "response.completed");
            SEPPIA_TEST_CHECK(cp_pos != std::string::npos);
            const std::string resp_id = completed.at("response").at("id").get<std::string>();
            bool checked_comp_reasoning = false;
            std::string call_id;
            for (const Json& item : completed.at("response").at("output")) {
                if (item.at("type") == "reasoning") {
                    checked_comp_reasoning = true;
                    SEPPIA_TEST_EQ(item.at("content")[0].at("text").get<std::string>(),
                                   std::string("Step one verified.\n"));
                    SEPPIA_TEST_EQ(item.at("summary")[0].at("text").get<std::string>(),
                                   std::string("Step one verified.\n"));
                }
                if (item.at("type") == "function_call") {
                    call_id = item.at("call_id").get<std::string>();
                }
            }
            SEPPIA_TEST_CHECK(checked_comp_reasoning);
            SEPPIA_TEST_CHECK(!call_id.empty());

            const auto fetched = cli.Get(("/v1/responses/" + resp_id).c_str());
            SEPPIA_TEST_CHECK(fetched != nullptr && fetched->status == 200);
            const Json stored = Json::parse(fetched->body);
            bool checked_stored = false;
            for (const Json& item : stored.at("output")) {
                if (item.at("type") == "reasoning") {
                    checked_stored = true;
                    SEPPIA_TEST_EQ(item.at("content")[0].at("text").get<std::string>(),
                                   std::string("Step one verified.\n"));
                }
            }
            SEPPIA_TEST_CHECK(checked_stored);

            const Json follow = {
                {"model", "qwen4-single-batch-resp"},
                {"store", false},
                {"previous_response_id", resp_id},
                {"input",
                 Json::array({{
                     {"type", "function_call_output"},
                     {"call_id", call_id},
                     {"output", "SINGLE_BATCH_FOLLOWUP Osaka 19C"},
                 }})},
                {"stream", false},
            };
            const auto rf = cli.Post("/v1/responses", follow.dump(), "application/json");
            SEPPIA_TEST_CHECK(rf != nullptr && rf->status == 200);
            const std::string follow_prompt =
                fmt.tokenizer().decode(engine.calls().back().prompt_ids);
            SEPPIA_TEST_CHECK(follow_prompt.find("Step one verified.") != std::string::npos);
            SEPPIA_TEST_CHECK(follow_prompt.find(unit_62) == std::string::npos);
            SEPPIA_TEST_CHECK(follow_prompt.find("Considering") == std::string::npos);
        }

        {
            const Json req = {
                {"model", "qwen4-single-batch-resp"},
                {"store", true},
                {"max_output_tokens", 4096},
                {"input", "SINGLE_BATCH_ZERO"},
                {"stream", true},
            };
            const auto r = cli.Post("/v1/responses", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);

            const auto [rd_pos, rdone] = find_sse_event_json(r->body, "response.reasoning_text.done");
            SEPPIA_TEST_CHECK(rd_pos != std::string::npos);
            SEPPIA_TEST_EQ(rdone.at("text").get<std::string>(), std::string(""));

            const auto [cp_pos, completed] = find_sse_event_json(r->body, "response.completed");
            SEPPIA_TEST_CHECK(cp_pos != std::string::npos);
            const std::string resp_id = completed.at("response").at("id").get<std::string>();
            bool saw_clean_msg = false;
            for (const Json& item : completed.at("response").at("output")) {
                if (item.at("type") == "reasoning") {
                    SEPPIA_TEST_EQ(item.at("content")[0].at("text").get<std::string>(),
                                   std::string(""));
                }
                if (item.at("type") == "message") {
                    saw_clean_msg =
                        item.at("content")[0].at("text").get<std::string>() == "Clean zero answer.";
                }
            }
            SEPPIA_TEST_CHECK(saw_clean_msg);

            const auto fetched = cli.Get(("/v1/responses/" + resp_id).c_str());
            SEPPIA_TEST_CHECK(fetched != nullptr && fetched->status == 200);
            const Json stored = Json::parse(fetched->body);
            for (const Json& item : stored.at("output")) {
                if (item.at("type") == "reasoning") {
                    SEPPIA_TEST_EQ(item.at("content")[0].at("text").get<std::string>(),
                                   std::string(""));
                }
            }

            const Json follow = {
                {"model", "qwen4-single-batch-resp"},
                {"store", false},
                {"previous_response_id", resp_id},
                {"input", "SINGLE_BATCH_FOLLOWUP next turn"},
                {"stream", false},
            };
            const auto rf = cli.Post("/v1/responses", follow.dump(), "application/json");
            SEPPIA_TEST_CHECK(rf != nullptr && rf->status == 200);
            const std::string follow_prompt =
                fmt.tokenizer().decode(engine.calls().back().prompt_ids);
            SEPPIA_TEST_CHECK(follow_prompt.find("aaaa") == std::string::npos);
            SEPPIA_TEST_CHECK(follow_prompt.find("Considering") == std::string::npos);
        }

        server.stop();
    }
}

void test_thinking_loop_guard_and_budget_soft_landing() {
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("off") == 0);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard(" OFF ") == 0);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("false") == 0);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("0") == 0);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("on") == 32);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard(" TRUE ") == 32);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("8") == 8);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("32") == 32);
    SEPPIA_TEST_CHECK(serve::parse_thinking_loop_guard("128") == 128);
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("").has_value());
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("7").has_value());
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("129").has_value());
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("-1").has_value());
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("abc").has_value());
    SEPPIA_TEST_CHECK(!serve::parse_thinking_loop_guard("32x").has_value());

    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(4096, 512, false), 512);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(4096, 512, true), 1024);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(3072, 512, true), 1024);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(2048, 512, false), 512);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(2048, 512, true), 682);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(256, 512, false), 85);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(4, 512, false), 0);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(4096, 0, false), 0);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(4096, 0, true), 0);
    SEPPIA_TEST_EQ(serve::effective_thinking_answer_reserve(8192, 2048, true), 2048);

    const text::ChatFormat fmt = make_qwen4_http_format();

    auto make_unique_block = [](int len, uint32_t seed) {
        std::string s;
        s.reserve(static_cast<std::size_t>(len));
        uint64_t state = uint64_t{seed} + 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < len; ++i) {
            state = math::splitmix64(state + static_cast<uint64_t>(i));
            s.push_back(static_cast<char>('a' + static_cast<int>(state % 26u)));
        }
        return s;
    };
    auto make_unique_sentences = [](int target_len, uint32_t seed) {
        std::string s;
        s.reserve(static_cast<std::size_t>(target_len + 64));
        int idx = 0;
        uint64_t state = uint64_t{seed} + 0x123456789ABCDEFULL;
        while (static_cast<int>(s.size()) < target_len) {
            state = math::splitmix64(state + static_cast<uint64_t>(idx++));
            char line[48];
            std::snprintf(line, sizeof(line), "S%05d:%016llx.\n", idx,
                          static_cast<unsigned long long>(state));
            s.append(line);
        }
        return s;
    };

    {
        FakeConfig cfg;
        cfg.model_id = "qwen4-invalid-opts";
        FakeEngine eng(std::move(cfg));
        for (const int bad_n : {-1, 7, 129}) {
            serve::ServerOptions bad;
            bad.thinking_loop_ngram_tokens = bad_n;
            SEPPIA_TEST_THROWS(serve::Server(eng, fmt, bad), std::invalid_argument);
        }
        {
            serve::ServerOptions bad;
            bad.thinking_max_tokens = -1;
            SEPPIA_TEST_THROWS(serve::Server(eng, fmt, bad), std::invalid_argument);
        }
        {
            serve::ServerOptions bad;
            bad.thinking_answer_reserve_tokens = -1;
            SEPPIA_TEST_THROWS(serve::Server(eng, fmt, bad), std::invalid_argument);
        }
    }

    {
        const std::string unit_1731 = make_unique_block(1731, 101);
        const std::string unit_2513 = make_unique_block(2513, 202);
        const std::string anchor_32 = make_unique_block(32, 303);
        const std::string para_a = make_unique_block(420, 404);
        const std::string para_b = make_unique_block(680, 505);

        FakeConfig cfg;
        cfg.model_id = "qwen4-ngram-recover";
        cfg.max_ctx_tokens = 32768;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 128;
        cfg.token_delay_s = 0.002;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                return fmt.tokenizer().encode("Macro recovered.<|im_end|>", true);
            }
            if (dec.find("MACRO_1731") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Macro setup verified.\n" + unit_1731 + unit_1731 + unit_1731 +
                        "</think>Unreachable<|im_end|>",
                    true);
            }
            if (dec.find("MACRO_2513") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Deep macro setup.\n" + unit_2513 + unit_2513 + "</think>Unreachable<|im_end|>",
                    true);
            }
            if (dec.find("PARA_3X") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Initial analysis done.\n" + anchor_32 + para_a + anchor_32 + para_b +
                        anchor_32 + make_unique_block(4000, 606) + "</think>Unreachable<|im_end|>",
                    true);
            }
            if (dec.find("FP_DOUBLE_100") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Start.\n" + anchor_32 + make_unique_block(100, 707) + anchor_32 +
                        make_unique_block(120, 708) + "</think>Clean double 100.<|im_end|>",
                    true);
            }
            if (dec.find("FP_DOUBLE_500") != std::string::npos) {
                return fmt.tokenizer().encode(
                    "Start.\n" + anchor_32 + make_unique_block(500, 808) + anchor_32 +
                        make_unique_block(120, 809) + "</think>Clean double 500.<|im_end|>",
                    true);
            }
            if (dec.find("FP_NORMAL_MEDIUM") != std::string::npos) {
                return fmt.tokenizer().encode(
                    make_unique_sentences(3000, 909) + "</think>Normal medium answer.<|im_end|>",
                    true);
            }
            if (dec.find("FP_SHORT") != std::string::npos) {
                return fmt.tokenizer().encode("Quick thought.</think>Short answer.<|im_end|>", true);
            }
            return fmt.tokenizer().encode(
                anchor_32 + make_unique_block(4200, 910) + anchor_32 +
                    make_unique_block(100, 911) + "</think>Clean beyond window.<|im_end|>",
                true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-ngram-recover";
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(10, 0);

        {
            log::clear_recent();
            const Json req = {
                {"model", "qwen4-ngram-recover"},
                {"messages", Json::array({{{"role", "user"}, {"content", "MACRO_1731"}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Macro recovered."));
            SEPPIA_TEST_EQ(
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>(),
                std::string("Macro setup verified.\n"));
            const int reas =
                j.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>();
            SEPPIA_TEST_CHECK(reas >= 1795 && reas < 2500);
            bool saw_macro = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("period=1731") != std::string::npos &&
                    entry.message.find("detector=ngram_macro") != std::string::npos) {
                    saw_macro = true;
                }
            }
            SEPPIA_TEST_CHECK(saw_macro);
        }

        {
            log::clear_recent();
            const Json req = {
                {"model", "qwen4-ngram-recover"},
                {"messages", Json::array({{{"role", "user"}, {"content", "MACRO_2513"}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Macro recovered."));
            SEPPIA_TEST_EQ(
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>(),
                std::string("Deep macro setup.\n"));
            bool saw_2513 = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("period=2513") != std::string::npos &&
                    entry.message.find("detector=ngram_macro") != std::string::npos) {
                    saw_2513 = true;
                }
            }
            SEPPIA_TEST_CHECK(saw_2513);
        }

        {
            log::clear_recent();
            const Json req = {
                {"model", "qwen4-ngram-recover"},
                {"messages", Json::array({{{"role", "user"}, {"content", "PARA_3X"}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Macro recovered."));
            SEPPIA_TEST_EQ(
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>(),
                std::string("Initial analysis done.\n"));
            bool saw_3x = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("detector=ngram_3x") != std::string::npos) saw_3x = true;
            }
            SEPPIA_TEST_CHECK(saw_3x);
        }

        for (const auto& [tag, expect_content] : std::vector<std::pair<std::string, std::string>>{
                 {"FP_SHORT", "Short answer."},
                 {"FP_NORMAL_MEDIUM", "Normal medium answer."},
                 {"FP_DOUBLE_100", "Clean double 100."},
                 {"FP_DOUBLE_500", "Clean double 500."},
                 {"FP_BEYOND_WINDOW", "Clean beyond window."},
             }) {
            const Json req = {
                {"model", "qwen4-ngram-recover"},
                {"messages", Json::array({{{"role", "user"}, {"content", tag}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_CHECK(!res->has_header("X-Seppia-Loop-Recovered"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           expect_content);
        }

        wait_until_idle(cli);
        const auto st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
        const Json lr = Json::parse(st->body).at("loop_recovery");
        SEPPIA_TEST_EQ(lr.at("loop_guard_ngram").get<int>(), 32);
        SEPPIA_TEST_EQ(lr.at("thinking_max_tokens").get<int>(), 49152);
        SEPPIA_TEST_EQ(lr.at("thinking_answer_reserve").get<int>(), 512);
        SEPPIA_TEST_EQ(lr.at("attempted").get<uint64_t>(), uint64_t{3});
        SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{3});
        SEPPIA_TEST_EQ(lr.at("budget_closed").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(lr.at("relapsed").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(lr.at("skipped").get<uint64_t>(), uint64_t{0});
        server.stop();
    }

    {
        const std::vector<int32_t> long_unique_ids =
            fmt.tokenizer().encode(make_unique_sentences(120000, 1111) + "</think>Too late<|im_end|>", true);
        FakeConfig cfg;
        cfg.model_id = "qwen4-max-think";
        cfg.max_ctx_tokens = 262144;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 2048;
        cfg.token_delay_s = 0.002;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                if (dec.find("BUDGET_RETHINK") != std::string::npos) {
                    return fmt.tokenizer().encode("<think>sneak back<|im_end|>", true);
                }
                return fmt.tokenizer().encode("Soft landed cleanly.<|im_end|>", true);
            }
            return long_unique_ids;
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-max-think";
        opts.max_loop_recovery_replay_tokens = 16384;
        opts.thinking_max_tokens = 49152;
        opts.thinking_answer_reserve_tokens = 512;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(15, 0);

        {
            log::clear_recent();
            const Json req = {
                {"model", "qwen4-max-think"},
                {"messages", Json::array({{{"role", "user"}, {"content", "49k spiral"}}})},
                {"max_tokens", 131072},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Soft landed cleanly."));
            const std::string rc =
                j.at("choices")[0].at("message").at("reasoning_content").get<std::string>();
            SEPPIA_TEST_CHECK(!rc.empty() && rc.size() <= std::size_t{16384});
            SEPPIA_TEST_CHECK(rc.back() == '\n');
            const auto calls = engine.calls();
            SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
            const std::size_t replayed =
                calls[1].prompt_ids.size() - calls[0].prompt_ids.size();
            SEPPIA_TEST_CHECK(replayed <= std::size_t{16384});
            bool saw_clamped_budget = false;
            for (const auto& entry : log::recent()) {
                if (entry.message.find("clamped=true") != std::string::npos &&
                    entry.message.find("outcome=budget_close") != std::string::npos) {
                    saw_clamped_budget = true;
                }
            }
            SEPPIA_TEST_CHECK(saw_clamped_budget);
        }

        {
            const Json req = {
                {"model", "qwen4-max-think"},
                {"messages", Json::array({{{"role", "user"}, {"content", "BUDGET_RETHINK"}}})},
                {"max_tokens", 131072},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 500);
            SEPPIA_TEST_CHECK(res->body.find("reasoning_loop") != std::string::npos);
        }

        wait_until_idle(cli);
        const auto st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
        const Json lr = Json::parse(st->body).at("loop_recovery");
        SEPPIA_TEST_EQ(lr.at("attempted").get<uint64_t>(), uint64_t{2});
        SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("budget_closed").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("relapsed").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("skipped").get<uint64_t>(), uint64_t{0});
        server.stop();
    }

    {
        const std::vector<int32_t> thinking_body_ids =
            fmt.tokenizer().encode(make_unique_sentences(5000, 2222) + "</think>Unreachable<|im_end|>", true);
        FakeConfig cfg;
        cfg.model_id = "qwen4-reserve";
        cfg.max_ctx_tokens = 16384;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 64;
        cfg.token_delay_s = 0.004;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                if (dec.find("get_weather") != std::string::npos) {
                    return fmt.tokenizer().encode(
                        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n"
                        "</parameter>\n</function>\n</tool_call><|im_end|>",
                        true);
                }
                return fmt.tokenizer().encode("Reserved answer.<|im_end|>", true);
            }
            return thinking_body_ids;
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-reserve";
        opts.thinking_max_tokens = 0;
        opts.thinking_answer_reserve_tokens = 512;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(10, 0);

        {
            const Json plain_req = {
                {"model", "qwen4-reserve"},
                {"messages", Json::array({{{"role", "user"}, {"content", "plain reserve"}}})},
                {"max_tokens", 4096},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", plain_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                           std::string("Reserved answer."));
            const int reas =
                j.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>();
            SEPPIA_TEST_EQ(reas, 4096 - 512);
            SEPPIA_TEST_EQ(engine.calls().back().max_new_tokens, 512);
        }

        const Json tools = Json::array({{
            {"type", "function"},
            {"function",
             {{"name", "get_weather"},
              {"parameters",
               {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}}},
        }});
        {
            const Json tool_req = {
                {"model", "qwen4-reserve"},
                {"messages", Json::array({{{"role", "user"}, {"content", "tool reserve"}}})},
                {"tools", tools},
                {"max_tokens", 4096},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", tool_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(),
                           std::string("tool_calls"));
            SEPPIA_TEST_EQ(
                j.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").get<std::string>(),
                std::string("get_weather"));
            const int reas =
                j.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>();
            SEPPIA_TEST_EQ(reas, 4096 - 1024);
            SEPPIA_TEST_EQ(engine.calls().back().max_new_tokens, 1024);
        }

        {
            const Json stream_req = {
                {"model", "qwen4-reserve"},
                {"messages", Json::array({{{"role", "user"}, {"content", "stream reserve"}}})},
                {"max_tokens", 4096},
                {"stream", true},
                {"stream_options", {{"include_usage", true}}},
            };
            const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            const SseResult sr = parse_sse_response(res->body);
            SEPPIA_TEST_CHECK(sr.saw_done && sr.saw_usage);
            SEPPIA_TEST_EQ(sr.finish, std::string("stop"));
            SEPPIA_TEST_EQ(sr.content, std::string("Reserved answer."));
            SEPPIA_TEST_EQ(
                sr.usage.at("completion_tokens_details").at("reasoning_tokens").get<int>(),
                4096 - 512);
        }

        {
            const Json anth_tools = Json::array({{
                {"name", "get_weather"},
                {"description", "weather"},
                {"input_schema",
                 {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}},
            }});
            const Json anth_req = {
                {"model", "qwen4-reserve"},
                {"max_tokens", 4096},
                {"tools", anth_tools},
                {"messages", Json::array({{{"role", "user"}, {"content", "anth tool reserve"}}})},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/messages", anth_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            const Json j = Json::parse(res->body);
            SEPPIA_TEST_EQ(j.at("stop_reason").get<std::string>(), std::string("tool_use"));
            SEPPIA_TEST_EQ(engine.calls().back().max_new_tokens, 1024);
        }

        {
            const Json resp_tools = Json::array({{
                {"type", "function"},
                {"name", "get_weather"},
                {"description", "weather"},
                {"parameters",
                 {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}},
            }});
            const Json resp_req = {
                {"model", "qwen4-reserve"},
                {"store", false},
                {"max_output_tokens", 4096},
                {"tools", resp_tools},
                {"input", "resp tool reserve"},
                {"stream", true},
            };
            const auto res = cli.Post("/v1/responses", resp_req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_CHECK(res->body.find("event: response.completed") != std::string::npos);
            SEPPIA_TEST_EQ(engine.calls().back().max_new_tokens, 1024);
        }

        server.stop();
    }

    {
        const std::string unit_1731 = make_unique_block(1731, 3333);
        const std::string anchor_32 = make_unique_block(32, 3334);
        const std::string long_unique = make_unique_sentences(5500, 3335);

        FakeConfig cfg;
        cfg.model_id = "qwen4-disabled";
        cfg.max_ctx_tokens = 16384;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 256;
        cfg.token_delay_s = 0.002;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            const std::string dec = fmt.tokenizer().decode(p.ids);
            if (p.stable_prefix_tokens > 0) {
                return fmt.tokenizer().encode("Periodic still works.<|im_end|>", true);
            }
            if (dec.find("OFF_MACRO") != std::string::npos) {
                return fmt.tokenizer().encode(
                    unit_1731 + unit_1731 + "</think>Macro untouched.<|im_end|>", true);
            }
            if (dec.find("OFF_PARA3X") != std::string::npos) {
                return fmt.tokenizer().encode(
                    anchor_32 + make_unique_block(300, 3336) + anchor_32 +
                        make_unique_block(400, 3337) + anchor_32 +
                        "</think>Para3x untouched.<|im_end|>",
                    true);
            }
            if (dec.find("OFF_LONG") != std::string::npos) {
                return fmt.tokenizer().encode(
                    long_unique + "</think>Unlimited think OK.<|im_end|>", true);
            }
            return fmt.tokenizer().encode(
                "Clean.\n" + std::string(1500, 'z') + "</think>Never<|im_end|>", true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.model_id = "qwen4-disabled";
        opts.thinking_loop_ngram_tokens = 0;
        opts.thinking_max_tokens = 0;
        opts.thinking_answer_reserve_tokens = 0;
        serve::Server server(engine, fmt, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(10, 0);

        for (const auto& [tag, expect] : std::vector<std::pair<std::string, std::string>>{
                 {"OFF_MACRO", "Macro untouched."},
                 {"OFF_PARA3X", "Para3x untouched."},
                 {"OFF_LONG", "Unlimited think OK."},
             }) {
            const Json req = {
                {"model", "qwen4-disabled"},
                {"messages", Json::array({{{"role", "user"}, {"content", tag}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_CHECK(!res->has_header("X-Seppia-Loop-Recovered"));
            SEPPIA_TEST_EQ(
                Json::parse(res->body).at("choices")[0].at("message").at("content").get<std::string>(),
                expect);
        }

        {
            const Json req = {
                {"model", "qwen4-disabled"},
                {"messages", Json::array({{{"role", "user"}, {"content", "STILL_PERIODIC"}}})},
                {"max_tokens", 8192},
                {"stream", false},
            };
            const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
            SEPPIA_TEST_EQ(res->get_header_value("X-Seppia-Loop-Recovered"), std::string("1"));
            SEPPIA_TEST_EQ(
                Json::parse(res->body).at("choices")[0].at("message").at("content").get<std::string>(),
                std::string("Periodic still works."));
        }

        wait_until_idle(cli);
        const auto st = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st != nullptr && st->status == 200);
        const Json lr = Json::parse(st->body).at("loop_recovery");
        SEPPIA_TEST_EQ(lr.at("loop_guard_ngram").get<int>(), 0);
        SEPPIA_TEST_EQ(lr.at("thinking_max_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(lr.at("thinking_answer_reserve").get<int>(), 0);
        SEPPIA_TEST_EQ(lr.at("recovered").get<uint64_t>(), uint64_t{1});
        SEPPIA_TEST_EQ(lr.at("budget_closed").get<uint64_t>(), uint64_t{0});
        server.stop();
    }
}

}

int main() {
    return seppia::test::run("serve_stats_http", [] {
        test_http_endpoints_and_completions();
        test_queue_full_503();
        test_max_images_truncation();
        test_adversarial_http_and_sse_boundaries();
        test_qwen4_openai_sampling_and_timeout();
        test_usage_cache_hit_json();
        test_http_prompt_cache_hit_usage();
        test_stats_last_request_finish_reasons();
        test_qwen4_dual_mode_sampling_defaults();
        test_continuous_batch_http_streaming_and_ssd_stats();
        test_surgical_loop_recovery_and_protocols();
        test_thinking_loop_guard_and_budget_soft_landing();
    });
}
