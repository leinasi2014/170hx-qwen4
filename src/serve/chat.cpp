#include "serve/chat.h"

#include "core/host/log.h"
#include "core/host/parse.h"
#include "serve/anthropic.h"
#include "serve/responses.h"

#include <httplib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_poll_interval = std::chrono::milliseconds(50);
constexpr auto k_heartbeat_interval = std::chrono::seconds(5);
constexpr auto k_finish_drain_timeout = std::chrono::milliseconds(500);
constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";
constexpr std::string_view k_anthropic_heartbeat = "event: ping\ndata: {\"type\":\"ping\"}\n\n";

struct ClientDisconnected final : std::exception {
    const char* what() const noexcept override { return "client disconnected"; }
};

struct RequestTimedOut final : std::exception {
    explicit RequestTimedOut(bool idle) : decode_idle(idle) {}
    const char* what() const noexcept override {
        return decode_idle ? "decode idle timeout" : "request timed out";
    }
    const bool decode_idle;
};

class SseTransport final {
  public:
    SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled,
                 std::string_view heartbeat = k_heartbeat_comment)
        : sink_(sink),
          cancelled_(cancelled),
          heartbeat_(heartbeat),
          last_write_(Clock::now()) {}

    void write(std::string_view payload) {
        if (cancelled_.load(std::memory_order_acquire) || !sink_.write(payload.data(), payload.size())) {
            cancelled_.store(true, std::memory_order_release);
            throw ClientDisconnected{};
        }
        last_write_ = Clock::now();
    }

    bool poll() {
        if (cancelled_.load(std::memory_order_acquire)) return true;
        if (sink_.is_writable && !sink_.is_writable()) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        const Clock::time_point now = Clock::now();
        if (now - last_write_ < k_heartbeat_interval) return false;
        if (!sink_.write(heartbeat_.data(), heartbeat_.size())) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        last_write_ = now;
        return false;
    }

  private:
    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    std::string_view heartbeat_;
    Clock::time_point last_write_;
};

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, error_body(status, message, param));
}

void send_anthropic_error(httplib::Response& res, int status, std::string_view message) {
    send_json(res, status, anthropic_error_body(status, message));
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    int64_t created = 0;
    std::optional<std::string> failure;
    std::optional<Clock::time_point> first_token_at;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

class LoopMonitor {
  public:
    static constexpr int k_ring_cap = 2048;
    static constexpr int k_ring_mask = k_ring_cap - 1;
    static constexpr int k_check_stride = 64;
    static constexpr int k_max_period = 256;
    static constexpr int k_reason_short_max_period = 128;
    static constexpr int k_reason_short_window = 1024;
    static constexpr int k_reason_long_window = 1536;
    static constexpr int k_content_min_period = 8;
    static constexpr int k_content_window = 2048;
    static constexpr int k_content_min_distinct = 4;

    std::optional<std::string_view> observe(const Exchange& x, int32_t token, int previous_count) {
        const bool in_reasoning = x.parser.reasoning_tokens() > previous_count;
        if (in_reasoning != in_reasoning_) {
            in_reasoning_ = in_reasoning;
            count_ = 0;
            since_check_ = 0;
        }
        ring_[static_cast<std::size_t>(count_ & k_ring_mask)] = token;
        ++count_;
        ++since_check_;

        const int min_window = in_reasoning_ ? k_reason_short_window : k_content_window;
        if (count_ < min_window || since_check_ < k_check_stride) return std::nullopt;
        since_check_ = 0;

        if (in_reasoning_) {
            if (const int period =
                    detect_period(1, k_reason_short_max_period, k_reason_short_window, 1);
                period > 0) {
                log_loop(x, "reasoning_loop", period, k_reason_short_window);
                return std::string_view{"reasoning_loop"};
            }
            if (count_ >= k_reason_long_window) {
                if (const int period = detect_period(k_reason_short_max_period + 1, k_max_period,
                                                     k_reason_long_window, 1);
                    period > 0) {
                    log_loop(x, "reasoning_loop", period, k_reason_long_window);
                    return std::string_view{"reasoning_loop"};
                }
            }
            return std::nullopt;
        }

        if (const int period = detect_period(k_content_min_period, k_max_period, k_content_window,
                                             k_content_min_distinct);
            period > 0) {
            log_loop(x, "repetition_loop", period, k_content_window);
            return std::string_view{"repetition_loop"};
        }
        return std::nullopt;
    }

  private:
    int32_t at_tail(int offset_from_end) const noexcept {
        return ring_[static_cast<std::size_t>((count_ - 1 - offset_from_end) & k_ring_mask)];
    }

    bool has_distinct_tokens(int period, int min_distinct) const noexcept {
        if (min_distinct <= 1) return true;
        std::array<int32_t, k_content_min_distinct> seen{};
        int found = 0;
        for (int i = 0; i < period; ++i) {
            const int32_t tok = at_tail(i);
            bool dup = false;
            for (int j = 0; j < found; ++j) {
                if (seen[static_cast<std::size_t>(j)] == tok) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                seen[static_cast<std::size_t>(found++)] = tok;
                if (found >= min_distinct) return true;
            }
        }
        return false;
    }

    int detect_period(int min_period, int max_period, int window, int min_distinct) const noexcept {
        if (count_ < window) return 0;
        for (int period = min_period; period <= max_period; ++period) {
            const int check = window - period;
            bool match = true;
            for (int i = 0; i < check; ++i) {
                if (at_tail(i) != at_tail(i + period)) {
                    match = false;
                    break;
                }
            }
            if (match && has_distinct_tokens(period, min_distinct)) return period;
        }
        return 0;
    }

    static void log_loop(const Exchange& x, std::string_view kind, int period, int window) {
        log::warn(std::string(kind) + " id=" + x.job->id + " period=" + std::to_string(period) +
                  " window=" + std::to_string(window) +
                  " prompt=" + std::to_string(x.job->prompt_ids.size()) +
                  " reused=" + std::to_string(x.job->reused_tokens()));
    }

    std::array<int32_t, k_ring_cap> ring_{};
    int count_ = 0;
    int since_check_ = 0;
    bool in_reasoning_ = false;
};

void pump(Exchange& x, const std::function<bool()>& is_gone,
          const std::function<void(std::vector<text::Delta>&)>& emit,
          double request_timeout_s, double decode_idle_timeout_s) {
    const auto timer = [](Clock::time_point start, double seconds) {
        if (!(seconds > 0.0 && seconds < elapsed_s(Clock::time_point::max() - start)))
            return Clock::time_point::max();
        return start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    };
    const auto total_deadline = timer(x.job->submitted_at, request_timeout_s);
    auto idle_deadline = Clock::time_point::max();
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    LoopMonitor monitor;
    bool saw_end = false;
    for (;;) {
        const auto deadline = std::min(total_deadline, idle_deadline);
        const auto remaining = std::max(Clock::duration::zero(), deadline - Clock::now());
        JobBatch batch = x.job->take(std::min<Clock::duration>(k_poll_interval, remaining));
        if (batch.end) saw_end = true;
        const Clock::time_point now = Clock::now();
        if (!batch.end) {
            if (now >= total_deadline) throw RequestTimedOut(false);
            if (batch.empty() && now >= idle_deadline) throw RequestTimedOut(true);
            if (!batch.tokens.empty() && decode_idle_timeout_s > 0.0)
                idle_deadline = timer(now, decode_idle_timeout_s);
            if (now - last_check >= k_poll_interval) {
                last_check = now;
                if (is_gone()) throw ClientDisconnected{};
            }
        }
        if (batch.empty()) continue;

        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            if (x.parser.finished()) continue;
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            const int previous_count = x.parser.reasoning_tokens();
            x.parser.feed(tok, deltas);
            if (const auto loop_reason = monitor.observe(x, tok, previous_count);
                loop_reason.has_value()) {
                x.job->cancel();
                x.failure = std::string(*loop_reason);
                return;
            }
            if (x.parser.finished()) x.job->stop();
        }
        if (batch.failure.has_value()) x.failure = std::move(batch.failure);
        if (x.parser.finished() || batch.end) x.parser.finish(deltas);
        if (!deltas.empty()) emit(deltas);
        if (x.parser.finish_reason().has_value()) break;
    }
    if (!saw_end && !x.failure.has_value()) {
        x.job->stop();
        const auto settle_deadline = std::min(total_deadline, Clock::now() + k_finish_drain_timeout);
        while (!saw_end) {
            const Clock::time_point now = Clock::now();
            if (now >= settle_deadline) break;
            const auto rem =
                std::chrono::duration_cast<std::chrono::milliseconds>(settle_deadline - now);
            const auto slice =
                std::min(k_poll_interval, std::max(std::chrono::milliseconds(1), rem));
            JobBatch tail = x.job->take(slice);
            if (tail.failure.has_value()) x.failure = std::move(tail.failure);
            if (tail.end) saw_end = true;
        }
    }
}

void log_timeout(const Exchange& x, const RequestTimedOut& timeout) {
    char fields[192];
    std::snprintf(fields, sizeof(fields),
                  "id=%s tokens=%d reason=%s reasoning_tokens=%d",
                  x.job->id.c_str(), x.parser.num_tokens(),
                  timeout.decode_idle ? "decode_idle_timeout" : "request_timeout",
                  x.parser.reasoning_tokens());
    log::emit("cancel", fields);
}

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.parser.num_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    if (x.failure == "reasoning_loop" || x.failure == "repetition_loop") {
        log::emit("cancel", "id=" + job.id + " tokens=" + std::to_string(n) +
                                " reason=" + *x.failure + " reasoning_tokens=" +
                                std::to_string(x.parser.reasoning_tokens()) +
                                " prompt=" + std::to_string(job.prompt_ids.size()) +
                                " reused=" + std::to_string(job.reused_tokens()));
        return;
    }
    const std::string finish = x.parser.finish_reason().value_or("none");

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f "
                  "tok_s=%.1f reasoning_tokens=%d",
                  job.id.c_str(), job.prompt_ids.size(), n, finish.c_str(), queued_s, ttft_s, tok_s,
                  x.parser.reasoning_tokens());
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields),
                  "id=%s tokens=%d reason=client_disconnected reasoning_tokens=%d",
                  x.job->id.c_str(), x.parser.num_tokens(), x.parser.reasoning_tokens());
    log::emit("cancel", fields);
}

}

bool should_skip_system_patch(const httplib::Request& req) {
    if (!req.has_header("X-Seppia-No-System-Patch")) return false;
    const std::string val =
        parse::ascii_lower(parse::trim_ascii(req.get_header_value("X-Seppia-No-System-Patch")));
    return val == "1" || val == "true" || val == "yes";
}

ChatService::ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : engine_(engine),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? std::string(engine.model_id()) : std::move(options.model_id)),
      append_system_prompt_(std::move(options.append_system_prompt)),
      max_model_len_(options.max_model_len > 0
                         ? std::min(options.max_model_len, engine.max_ctx_tokens())
                         : engine.max_ctx_tokens()),
      request_timeout_s_(options.request_timeout_s),
      decode_idle_timeout_s_(options.decode_idle_timeout_s),
      sampling_defaults_{options.sampling, options.non_thinking_sampling},
      image_options_([&] {
          ImageOptions img = options.images;
          img.enabled = img.enabled && engine.has_vision();
          return img;
      }()),
      created_(static_cast<int64_t>(std::time(nullptr))),
      scheduler_(engine, fmt.stop_ids(), options.max_queue,
                 [this](const Job& job, const GenerateStats&,
                        std::span<const int32_t> materialized) {
                     fmt_.note_generation(job.prompt_text, job.prompt_ids, materialized);
                 }) {}

ChatService::~ChatService() { close(); }

void ChatService::close() { scheduler_.close(); }

std::string_view ChatService::effective_system_patch(const httplib::Request& req) const {
    if (append_system_prompt_.empty() || should_skip_system_patch(req)) return {};
    return append_system_prompt_;
}

Json ChatService::model_card() const {
    return Json{
        {"id", model_id_},
        {"object", "model"},
        {"created", created_},
        {"owned_by", "seppia"},
        {"max_model_len", max_model_len_},
        {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})},
    };
}

Json ChatService::health_json() const {
    const SchedulerStats st = scheduler_.stats();
    return Json{
        {"status", "ok"},
        {"model", model_id_},
        {"waiting", st.waiting},
        {"running", st.running},
        {"running_slots", st.running_slots},
        {"max_batch", st.max_batch},
        {"max_queue", st.max_queue},
    };
}

Json ChatService::live_stats_json() const {
    LiveStats live = engine_.live_stats();
    if (!model_id_.empty()) live.model_id = model_id_;
    if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = max_model_len_;
    if (live.max_batch <= 0) live.max_batch = std::max(1, engine_.max_batch());
    const SchedulerStats st = scheduler_.stats();
    Json out = stats_json(live, st);
    out["active_slots"] = live.active_slots;
    out["max_batch"] = live.max_batch;
    if (!out.contains("queue") || !out["queue"].is_object()) {
        out["queue"] = Json::object();
    }
    out["queue"]["waiting"] = st.waiting;
    out["queue"]["running"] = st.running;
    out["queue"]["running_slots"] = st.running_slots;
    out["queue"]["max_batch"] = st.max_batch;
    out["queue"]["max_queue"] = st.max_queue;
    if (out.contains("last_request") && out["last_request"].is_object()) {
        out["last_request"]["max_batch"] = live.last_request.max_batch;
        out["last_request"]["avg_active_batch"] = live.last_request.avg_active_batch;
    }
    const auto enrich_tier = [](Json& tier_obj, const tier::Usage& u) {
        tier_obj["bytes_written"] = u.bytes_written;
        tier_obj["bytes_read"] = u.bytes_read;
        tier_obj["park_ops"] = u.park_ops;
        tier_obj["restore_ops"] = u.restore_ops;
        tier_obj["skipped_parks"] = u.skipped_parks;
    };
    if (out.contains("parking") && out["parking"].is_object()) {
        Json& parking = out["parking"];
        if (live.parking.host.has_value() && parking.contains("host") &&
            parking["host"].is_object()) {
            enrich_tier(parking["host"], *live.parking.host);
        }
        if (live.parking.disk.has_value() && parking.contains("disk") &&
            parking["disk"].is_object()) {
            enrich_tier(parking["disk"], *live.parking.disk);
        }
    }
    return out;
}

void ChatService::handle_completions(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }

    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) throw BadRequest("request body must be a JSON object");
        parsed = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_,
                               effective_system_patch(req));
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed));
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     std::move(request.prompt_text));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }

    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tool_param_types = std::move(request.tool_param_types);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage);

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_);
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        } catch (const RequestTimedOut& timeout) {
            scheduler_.withdraw(x->job);
            log_timeout(*x, timeout);
            send_error(res, 504, timeout.what());
            return;
        } catch (...) {
            scheduler_.withdraw(x->job);
            throw;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  completion_json(x->job->id, x->created, model_id_, result,
                                  static_cast<int>(x->job->prompt_ids.size()), x->parser.num_tokens(),
                                  x->job->reused_tokens(), x->parser.reasoning_tokens()));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                try {
                    transport.write(sse_frame(dump(chunk_json(
                        ex.job->id, ex.created, model_id_, Json{{"role", "assistant"}, {"content", ""}},
                        std::nullopt, ex.include_usage))));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 transport.write(sse_frame(dump(chunk_json(
                                     ex.job->id, ex.created, model_id_, delta_json(d), std::nullopt,
                                     ex.include_usage, ex.parser.num_tokens()))));
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_);
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                } catch (const RequestTimedOut& timeout) {
                    scheduler_.withdraw(ex.job);
                    log_timeout(ex, timeout);
                    try {
                        transport.write(sse_frame(dump(error_body(504, timeout.what()))));
                        transport.write(sse_frame("[DONE]"));
                    } catch (const ClientDisconnected&) {
                        return false;
                    }
                    sink.done();
                    return true;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        transport.write(sse_frame(dump(error_body(500, *ex.failure))));
                    } else {
                        transport.write(sse_frame(dump(chunk_json(
                            ex.job->id, ex.created, model_id_, Json::object(), ex.parser.finish_reason(),
                            ex.include_usage, ex.parser.num_tokens()))));
                        if (ex.include_usage) {
                            transport.write(sse_frame(dump(usage_chunk_json(
                                ex.job->id, ex.created, model_id_,
                                static_cast<int>(ex.job->prompt_ids.size()), ex.parser.num_tokens(),
                                ex.job->reused_tokens(), ex.parser.reasoning_tokens()))));
                        }
                    }
                    transport.write(sse_frame("[DONE]"));
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("sse stream error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("sse stream error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

void ChatService::handle_anthropic_messages(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_anthropic_error(res, 411, "Content-Length required");
        return;
    }
    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_anthropic_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        const Json oai = convert_anthropic_to_oai(body, false);
        parsed = parse_request(oai, fmt_, max_model_len_, sampling_defaults_, image_options_,
                               effective_system_patch(req));
    } catch (const BadRequest& e) {
        send_anthropic_error(res, e.status, e.what());
        return;
    } catch (const text::ChatError& e) {
        send_anthropic_error(res, 400, e.what());
        return;
    } catch (const std::exception& e) {
        log::error(std::string("anthropic messages error: ") + e.what());
        send_anthropic_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete_anthropic(req, res, std::move(parsed));
    } catch (const std::exception& e) {
        log::error(std::string("anthropic messages error: ") + e.what());
        send_anthropic_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_anthropic_count_tokens(const httplib::Request& req,
                                                httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_anthropic_error(res, 411, "Content-Length required");
        return;
    }
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_anthropic_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        const Json oai = convert_anthropic_to_oai(body, true);
        const int64_t count =
            count_prompt_tokens(oai, fmt_, image_options_, effective_system_patch(req));
        send_json(res, 200, Json{{"input_tokens", count}});
    } catch (const BadRequest& e) {
        send_anthropic_error(res, e.status, e.what());
    } catch (const text::ChatError& e) {
        send_anthropic_error(res, 400, e.what());
    } catch (const std::exception& e) {
        log::error(std::string("anthropic count_tokens error: ") + e.what());
        send_anthropic_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete_anthropic(const httplib::Request& req, httplib::Response& res,
                                     ChatRequest request) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     std::move(request.prompt_text));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_anthropic_error(res, 503, "server busy: request queue is full");
        return;
    }

    const std::string msg_id = derive_protocol_id("msg_", job->id);
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tool_param_types = std::move(request.tool_param_types);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream, false);

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_);
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_anthropic_error(res, 500, "client disconnected");
            return;
        } catch (const RequestTimedOut& timeout) {
            scheduler_.withdraw(x->job);
            log_timeout(*x, timeout);
            send_anthropic_error(res, 504, timeout.what());
            return;
        } catch (...) {
            scheduler_.withdraw(x->job);
            throw;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_anthropic_error(res, 500, *x->failure);
            return;
        }
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  anthropic_message_json(msg_id, model_id_, result,
                                         static_cast<int>(x->job->prompt_ids.size()),
                                         x->parser.num_tokens(), x->job->reused_tokens()));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state, msg_id](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled, k_anthropic_heartbeat);
                AnthropicStreamWriter writer(
                    msg_id, model_id_, [&](std::string_view frame) { transport.write(frame); });
                try {
                    writer.start(static_cast<int>(ex.job->prompt_ids.size()));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 writer.on_delta(d);
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_);
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                } catch (const RequestTimedOut& timeout) {
                    scheduler_.withdraw(ex.job);
                    log_timeout(ex, timeout);
                    try {
                        writer.fail(504, timeout.what());
                    } catch (const ClientDisconnected&) {
                        return false;
                    }
                    sink.done();
                    return true;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        writer.fail(500, *ex.failure);
                    } else {
                        writer.finish(ex.parser.finish_reason(), ex.parser.stop_sequence(),
                                      static_cast<int>(ex.job->prompt_ids.size()),
                                      ex.parser.num_tokens(), ex.job->reused_tokens());
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("anthropic sse error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("anthropic sse error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

void ChatService::handle_responses_create(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }
    TranslatedResponses translated;
    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        translated = convert_responses_to_oai(body, responses_store_, false);
        parsed = parse_request(translated.oai_body, fmt_, max_model_len_, sampling_defaults_,
                               image_options_, effective_system_patch(req));
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("responses error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete_responses(req, res, std::move(parsed), std::move(translated));
    } catch (const std::exception& e) {
        log::error(std::string("responses error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_responses_input_tokens(const httplib::Request& req,
                                                httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        const TranslatedResponses translated =
            convert_responses_to_oai(body, responses_store_, true);
        const int64_t count = count_prompt_tokens(translated.oai_body, fmt_, image_options_,
                                                  effective_system_patch(req));
        send_json(res, 200, Json{{"object", "response.input_tokens"}, {"input_tokens", count}});
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
    } catch (const std::exception& e) {
        log::error(std::string("responses input_tokens error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_responses_get(const httplib::Request&, httplib::Response& res,
                                       std::string_view id) {
    const auto found = responses_store_.get(id);
    if (!found.has_value()) {
        send_error(res, 404, "No stored response found with id '" + std::string(id) + "'",
                   std::string("response_id"));
        return;
    }
    send_json(res, 200, found->response_json);
}

void ChatService::handle_responses_delete(const httplib::Request&, httplib::Response& res,
                                          std::string_view id) {
    if (!responses_store_.erase(id)) {
        send_error(res, 404, "No stored response found with id '" + std::string(id) + "'",
                   std::string("response_id"));
        return;
    }
    send_json(res, 200, Json{{"id", id}, {"object", "response.deleted"}, {"deleted", true}});
}

void ChatService::complete_responses(const httplib::Request& req, httplib::Response& res,
                                     ChatRequest request, TranslatedResponses translated) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     std::move(request.prompt_text));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }

    const std::string resp_id = derive_protocol_id("resp_", job->id);
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tool_param_types = std::move(request.tool_param_types);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream, false);

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_);
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        } catch (const RequestTimedOut& timeout) {
            scheduler_.withdraw(x->job);
            log_timeout(*x, timeout);
            send_error(res, 504, timeout.what());
            return;
        } catch (...) {
            scheduler_.withdraw(x->job);
            throw;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        ResponsesReply reply(resp_id, model_id_, x->created, translated, false, {});
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  reply.from_completion(result, static_cast<int>(x->job->prompt_ids.size()),
                                        x->parser.num_tokens(), x->job->reused_tokens(),
                                        x->parser.reasoning_tokens(), responses_store_));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    auto shared_tr = std::make_shared<TranslatedResponses>(std::move(translated));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state, shared_tr, resp_id](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                ResponsesReply reply(resp_id, model_id_, ex.created, *shared_tr, true,
                                     [&](std::string_view frame) { transport.write(frame); });
                try {
                    reply.start();
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 reply.on_delta(d);
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_);
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                } catch (const RequestTimedOut& timeout) {
                    scheduler_.withdraw(ex.job);
                    log_timeout(ex, timeout);
                    try {
                        reply.fail("timeout_error", timeout.what());
                    } catch (const ClientDisconnected&) {
                        return false;
                    }
                    sink.done();
                    return true;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        reply.fail("server_error", *ex.failure);
                    } else {
                        (void)reply.finish(ex.parser.finish_reason(),
                                           static_cast<int>(ex.job->prompt_ids.size()),
                                           ex.parser.num_tokens(), ex.job->reused_tokens(),
                                           ex.parser.reasoning_tokens(), responses_store_);
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("responses sse error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("responses sse error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

}
