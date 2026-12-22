#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/parse.h"
#include "image/image.h"
#include "seppia/array.h"
#include "seppia/engine.h"
#include "serve/http.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::cli {
namespace {

#ifdef _WIN32
HANDLE g_stop_event = nullptr;

void on_signal(int) noexcept {
    if (g_stop_event != nullptr) SetEvent(g_stop_event);
}
#else
int g_stop_pipe[2] = {-1, -1};

void on_signal(int) noexcept {
    const char c = 's';
    if (g_stop_pipe[1] >= 0) (void)!::write(g_stop_pipe[1], &c, 1);
}
#endif

constexpr auto k_log_levels = seppia::to_array<std::pair<std::string_view, log::Level>>({
    {"trace", log::Level::trace},
    {"debug", log::Level::debug},
    {"info", log::Level::info},
    {"warn", log::Level::warn},
    {"warning", log::Level::warn},
    {"error", log::Level::error},
    {"off", log::Level::off},
});

std::optional<log::Level> parse_log_level(std::string_view raw) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(raw));
    for (const auto& [name, level] : k_log_levels) {
        if (lower == name) return level;
    }
    return std::nullopt;
}

std::string format_sampling(const Sampling& s) {
    const std::string top_k_str = s.top_k.has_value() ? std::to_string(*s.top_k) : "off";
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "temp=%.2f top_p=%.2f top_k=%s min_p=%.2f presence=%.2f freq=%.2f repeat=%.2f",
                  static_cast<double>(s.temperature), static_cast<double>(s.top_p),
                  top_k_str.c_str(), static_cast<double>(s.min_p),
                  static_cast<double>(s.presence_penalty),
                  static_cast<double>(s.frequency_penalty),
                  static_cast<double>(s.repetition_penalty));
    return buf;
}

}

int serve(int argc, char** argv) {
    EngineFlags ef;
    std::string host = "127.0.0.1";
    std::string model_id;
    std::string append_system_file;
    std::string on_reasoning_loop = "recover";
    std::string loop_recovery_bridge = "adaptive";
    std::string thinking_loop_guard = std::to_string(serve::k_default_thinking_loop_ngram_tokens);
    std::string log_level = "INFO";
    int port = 8003;
    int max_queue = 4;
    int max_model_len = 0;
    int thinking_max_tokens = serve::k_default_thinking_max_tokens;
    int thinking_answer_reserve = serve::k_default_thinking_answer_reserve_tokens;
    double request_timeout_s = 0.0;
    double decode_idle_timeout_s = 0.0;
    int image_max_tokens = 4096;
    int max_images = 16;
    int max_image_tokens = 32768;
    double temperature = -1.0;
    double top_p = -1.0;
    int top_k = -1;
    double min_p = 0.0;
    double presence_penalty = 0.0;
    bool no_banner = false;

    ArgParser ap("seppia serve", "OpenAI-compatible HTTP/SSE server and offline seppia chat UI.");
    add_engine_flags(ap, ef);
    ap.section("serve options");
    ap.option("--host", "ADDR", "address to bind (default: 127.0.0.1)", &host);
    ap.option("--port", "PORT", "port to listen on (default: 8003)", &port);
    ap.option("--max-queue", "N", "waiting requests allowed behind active job (default: 4)", &max_queue);
    ap.option("--request-timeout", "SEC", "max seconds per request including queue wait (0 = unlimited)", &request_timeout_s);
    ap.option("--decode-idle-timeout", "SEC", "max silence between generated tokens (0 = unlimited)",
              &decode_idle_timeout_s);
    ap.option("--max-model-len", "N", "override API context limit", &max_model_len);
    ap.option("--model-id", "NAME", "model name reported by API", &model_id);
    ap.option("--append-system-file", "PATH",
              "append UTF-8 system prompt file to requests (env: SEPPIA_APPEND_SYSTEM_FILE)",
              &append_system_file);
    ap.option("--on-reasoning-loop", "MODE",
              "action on reasoning loop: recover or abort (default: recover; env: SEPPIA_ON_REASONING_LOOP)",
              &on_reasoning_loop);
    ap.option("--loop-recovery-bridge", "MODE",
              "recovery bridge mode: adaptive or none (default: adaptive; env: SEPPIA_LOOP_RECOVERY_BRIDGE)",
              &loop_recovery_bridge);
    ap.option("--thinking-loop-guard", "MODE",
              "thinking N-gram loop guard: off, on (32), 0, or [8, 128] (default: 32; env: SEPPIA_THINKING_LOOP_GUARD)",
              &thinking_loop_guard);
    ap.option("--thinking-max-tokens", "N",
              "max thinking tokens before surgical close (default: 49152, 0 = unlimited; env: SEPPIA_THINKING_MAX_TOKENS)",
              &thinking_max_tokens);
    ap.option("--thinking-answer-reserve", "N",
              "tokens reserved for final answer when thinking; auto-bumped to 1024 with tools (default: 512, 0 = off; env: SEPPIA_THINKING_ANSWER_RESERVE)",
              &thinking_answer_reserve);
    ap.option("--log-level", "LEVEL", "TRACE, DEBUG, INFO, WARN, ERROR, OFF (default: INFO)", &log_level);
    ap.flag("--no-banner", "suppress startup banner", &no_banner);
    ap.option("--temperature", "F", "default sampling temperature [0, 2]", &temperature);
    ap.option("--top-p", "F", "default nucleus sampling top_p (0, 1]", &top_p);
    ap.option("--top-k", "N", "default top_k (0 = off)", &top_k);
    ap.option("--min-p", "F", "default min_p [0, 1]", &min_p);
    ap.option("--presence-penalty", "F", "default presence_penalty [-2, 2]", &presence_penalty);
    ap.option("--image-max-tokens", "N", "max tokens (40x40 tiles) per single image (default: 4096)", &image_max_tokens);
    ap.option("--max-images", "N", "max images per request; extras omitted with a note (default: 16)", &max_images);
    ap.option("--max-image-tokens", "N", "max total image tokens across all images in a request (default: 32768)", &max_image_tokens);
    ap.parse(argc, argv);
    if (!ap.given("--append-system-file")) {
        append_system_file = std::string(parse::trim_ascii(env::str("SEPPIA_APPEND_SYSTEM_FILE")));
    }
    if (!ap.given("--on-reasoning-loop")) {
        const std::string env_raw = env::str("SEPPIA_ON_REASONING_LOOP");
        const std::string_view env_val = parse::trim_ascii(env_raw);
        if (!env_val.empty()) on_reasoning_loop = std::string(env_val);
    }
    if (!ap.given("--loop-recovery-bridge")) {
        const std::string env_raw = env::str("SEPPIA_LOOP_RECOVERY_BRIDGE");
        const std::string_view env_val = parse::trim_ascii(env_raw);
        if (!env_val.empty()) loop_recovery_bridge = std::string(env_val);
    }
    if (!ap.given("--thinking-loop-guard")) {
        const std::string env_raw = env::str("SEPPIA_THINKING_LOOP_GUARD");
        const std::string_view env_val = parse::trim_ascii(env_raw);
        if (!env_val.empty()) thinking_loop_guard = std::string(env_val);
    }
    if (!ap.given("--thinking-max-tokens")) {
        const std::string env_raw = env::str("SEPPIA_THINKING_MAX_TOKENS");
        const std::string_view env_val = parse::trim_ascii(env_raw);
        if (!env_val.empty()) {
            try {
                thinking_max_tokens =
                    parse::number<int>("SEPPIA_THINKING_MAX_TOKENS", env_raw, env_val);
            } catch (const std::invalid_argument& e) {
                std::cerr << "seppia serve: error: " << e.what() << "\n";
                return 2;
            }
        }
    }
    if (!ap.given("--thinking-answer-reserve")) {
        const std::string env_raw = env::str("SEPPIA_THINKING_ANSWER_RESERVE");
        const std::string_view env_val = parse::trim_ascii(env_raw);
        if (!env_val.empty()) {
            try {
                thinking_answer_reserve =
                    parse::number<int>("SEPPIA_THINKING_ANSWER_RESERVE", env_raw, env_val);
            } catch (const std::invalid_argument& e) {
                std::cerr << "seppia serve: error: " << e.what() << "\n";
                return 2;
            }
        }
    }

    const auto parsed_loop_policy = serve::parse_reasoning_loop_policy(on_reasoning_loop);
    if (!parsed_loop_policy.has_value()) {
        std::cerr << "seppia serve: error: unknown --on-reasoning-loop '" << on_reasoning_loop
                  << "' (expected recover or abort)\n";
        return 2;
    }
    const auto parsed_loop_bridge = serve::parse_loop_recovery_bridge(loop_recovery_bridge);
    if (!parsed_loop_bridge.has_value()) {
        std::cerr << "seppia serve: error: unknown --loop-recovery-bridge '" << loop_recovery_bridge
                  << "' (expected adaptive or none)\n";
        return 2;
    }
    const auto parsed_loop_guard = serve::parse_thinking_loop_guard(thinking_loop_guard);
    if (!parsed_loop_guard.has_value()) {
        std::cerr << "seppia serve: error: invalid --thinking-loop-guard '" << thinking_loop_guard
                  << "' (expected off, on, 0, or [8, 128])\n";
        return 2;
    }
    if (thinking_max_tokens < 0) {
        std::cerr << "seppia serve: error: --thinking-max-tokens must be >= 0\n";
        return 2;
    }
    if (thinking_answer_reserve < 0) {
        std::cerr << "seppia serve: error: --thinking-answer-reserve must be >= 0\n";
        return 2;
    }

    if (image_max_tokens < 1 || image_max_tokens > image::k_max_tokens || max_images < 0 || max_image_tokens < 0) {
        std::cerr << "seppia serve: error: invalid image limits\n";
        return 2;
    }
    if (ap.given("--temperature") &&
        (!std::isfinite(temperature) || temperature < 0.0 || temperature > 2.0)) {
        std::cerr << "seppia serve: error: --temperature must be in [0, 2]\n";
        return 2;
    }
    if (ap.given("--top-p") && (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0)) {
        std::cerr << "seppia serve: error: --top-p must be in (0, 1]\n";
        return 2;
    }
    if (ap.given("--min-p") && (!std::isfinite(min_p) || min_p < 0.0 || min_p > 1.0)) {
        std::cerr << "seppia serve: error: --min-p must be in [0, 1]\n";
        return 2;
    }
    if (ap.given("--presence-penalty") &&
        (!std::isfinite(presence_penalty) || presence_penalty < -2.0 || presence_penalty > 2.0)) {
        std::cerr << "seppia serve: error: --presence-penalty must be in [-2, 2]\n";
        return 2;
    }
    if (max_queue < 0 || port < 0 || port > 65535) {
        std::cerr << "seppia serve: error: invalid --port or --max-queue\n";
        return 2;
    }
    if (!std::isfinite(request_timeout_s) || request_timeout_s < 0.0) {
        std::cerr << "seppia serve: error: --request-timeout must be >= 0\n";
        return 2;
    }

    if (!std::isfinite(decode_idle_timeout_s) || decode_idle_timeout_s < 0.0) {
        std::cerr << "seppia serve: error: --decode-idle-timeout must be >= 0\n";
        return 2;
    }

    const auto parsed_level = parse_log_level(log_level);
    if (!parsed_level.has_value()) {
        std::cerr << "seppia serve: error: unknown --log-level '" << log_level << "'\n";
        return 2;
    }
    log::init(*parsed_level);
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif

    try {
        const Options options = build_engine_options(ap, ef);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia serve: error: MODEL path is required\n";
            return 2;
        }

        std::string append_system_prompt;
        if (!append_system_file.empty()) {
            append_system_prompt = serve::load_append_system_file(append_system_file);
            log::info("serve: append_system_file=" + append_system_file +
                      " bytes=" + std::to_string(append_system_prompt.size()) +
                      " fnv1a64=" + os::hex_u64(math::fnv1a64(append_system_prompt)));
        }

        const auto t_start = std::chrono::steady_clock::now();
        const text::ChatFormat fmt = text::ChatFormat::load(options.model_path);
        std::unique_ptr<Engine> engine = open_engine(options);
        if (engine->max_batch() > 1) {
            log::info("serve: continuous batching max_batch=" +
                      std::to_string(engine->max_batch()) +
                      " max_queue=" + std::to_string(max_queue));
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = max_queue;
        srv_opts.max_model_len = max_model_len;
        srv_opts.request_timeout_s = request_timeout_s;
        srv_opts.decode_idle_timeout_s = decode_idle_timeout_s;
        srv_opts.reasoning_loop_policy = *parsed_loop_policy;
        srv_opts.loop_recovery_bridge = *parsed_loop_bridge;
        srv_opts.thinking_loop_ngram_tokens = *parsed_loop_guard;
        srv_opts.thinking_max_tokens = thinking_max_tokens;
        srv_opts.thinking_answer_reserve_tokens = thinking_answer_reserve;
        const auto close_ids = fmt.close_thinking_ids();
        log::info("serve: on_reasoning_loop=" +
                  std::string(serve::name_of(srv_opts.reasoning_loop_policy)) +
                  " loop_recovery_bridge=" +
                  std::string(serve::name_of(srv_opts.loop_recovery_bridge)) +
                  " thinking_loop_guard=" +
                  std::to_string(srv_opts.thinking_loop_ngram_tokens) +
                  " thinking_max_tokens=" +
                  std::to_string(srv_opts.thinking_max_tokens) +
                  " thinking_answer_reserve=" +
                  std::to_string(srv_opts.thinking_answer_reserve_tokens) +
                  " close_thinking_tokens=" + std::to_string(close_ids.size()) +
                  " close_thinking_source=" +
                  (fmt.close_thinking_from_template() ? "template" : "fallback"));
        srv_opts.model_id = model_id;
        srv_opts.append_system_prompt = std::move(append_system_prompt);
        serve::SamplingDefaults sampling_defaults =
            serve::sampling_defaults_for_model(options.model_path);
        serve::SamplingOverrides sampling_overrides;
        if (ap.given("--temperature")) sampling_overrides.temperature = static_cast<float>(temperature);
        if (ap.given("--top-p")) sampling_overrides.top_p = static_cast<float>(top_p);
        if (ap.given("--top-k")) {
            sampling_overrides.has_top_k = true;
            sampling_overrides.top_k = top_k > 0 ? std::optional<int>(top_k) : std::nullopt;
        }
        if (ap.given("--min-p")) sampling_overrides.min_p = static_cast<float>(min_p);
        if (ap.given("--presence-penalty")) {
            sampling_overrides.presence_penalty = static_cast<float>(presence_penalty);
        }
        serve::apply_sampling_overrides(sampling_defaults, sampling_overrides);
        srv_opts.sampling = sampling_defaults.thinking;
        srv_opts.non_thinking_sampling = sampling_defaults.non_thinking;
        if (sampling_defaults.non_thinking.has_value()) {
            log::info("serve: sampling defaults thinking=(" +
                      format_sampling(sampling_defaults.thinking) + ") non_thinking=(" +
                      format_sampling(*sampling_defaults.non_thinking) + ")");
        } else {
            log::info("serve: sampling defaults=(" + format_sampling(sampling_defaults.thinking) + ")");
        }
        srv_opts.images.enabled = engine->has_vision();
        srv_opts.images.limits.max_tokens = image_max_tokens;
        srv_opts.images.limits.tile_px = engine->vision_tile_px();
        srv_opts.images.max_images = max_images;
        srv_opts.images.max_total_tokens = max_image_tokens;

        serve::Server server(*engine, fmt, srv_opts);
        if (!server.bind(host, port)) {
            log::error("cannot bind " + host + ":" + std::to_string(port));
            return 1;
        }

#ifdef _WIN32
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (g_stop_event == nullptr) throw std::runtime_error("CreateEventW() failed");
#else
        if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        LiveStats stats = engine->live_stats();
        if (!server.model_id().empty()) stats.model_id = server.model_id();
        if (stats.ready_s <= 0.0) {
            stats.ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + host + ":" + std::to_string(server.port());
        if (!no_banner) print_banner(stats, url, os::is_tty_stdout());

        bool listened = true;
        std::thread listener([&] {
            listened = server.listen();
            on_signal(0);
        });

#ifdef _WIN32
        (void)WaitForSingleObject(g_stop_event, INFINITE);
        server.stop();
        listener.join();
        CloseHandle(g_stop_event);
        g_stop_event = nullptr;
#else
        char ch = 0;
        while (::read(g_stop_pipe[0], &ch, 1) < 0 && errno == EINTR) {
        }
        server.stop();
        listener.join();
        ::close(g_stop_pipe[0]);
        ::close(g_stop_pipe[1]);
        g_stop_pipe[0] = g_stop_pipe[1] = -1;
#endif

        if (!listened) {
            log::error("listen failed on " + host + ":" + std::to_string(server.port()));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        log::error(e.what());
        return 1;
    }
}

}
