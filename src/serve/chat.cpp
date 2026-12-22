#include "serve/chat.h"

#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/parse.h"
#include "serve/anthropic.h"
#include "serve/responses.h"

#include <httplib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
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
constexpr int k_min_recovery_answer_tokens = 256;
constexpr std::size_t k_max_snap_back_tokens = 256;
constexpr uint64_t k_recovery_seed_salt = 0x9E3779B97F4A7C15ULL;
constexpr std::string_view k_bridge_en =
    "\nConsidering the current verified facts, I will stop deliberating and provide the direct answer or tool call now.\n";
constexpr std::string_view k_bridge_zh =
    "\n考虑到当前信息与篇幅，下面直接基于已核实事实给出最终结论或调用工具。\n";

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

struct RecoveryRecord {
    int period = 0;
    std::size_t loop_start = 0;
    std::size_t cut = 0;
    std::size_t retained = 0;
    std::string_view bridge = "none";
    bool clamped = false;
    bool budget_close = false;
    bool terminal_logged = false;
};

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in,
             std::vector<int32_t> orig_prefill_ids_in, text::StreamOptions stream_opts_in,
             bool stream_in, bool include_usage_in, bool has_tools_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          orig_prefill_ids(std::move(orig_prefill_ids_in)),
          stream_opts(std::move(stream_opts_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          has_tools(has_tools_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    int total_completion_tokens() const noexcept {
        return usage_base_completion + parser.num_tokens();
    }

    int total_reasoning_tokens() const noexcept {
        return std::min(total_completion_tokens(), usage_base_reasoning + parser.reasoning_tokens());
    }

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    std::vector<int32_t> orig_prefill_ids;
    text::StreamOptions stream_opts;
    std::vector<int32_t> pre_content_tokens;
    std::size_t reasoning_run_begin = 0;
    int usage_base_completion = 0;
    int usage_base_reasoning = 0;
    bool stream = false;
    bool include_usage = false;
    bool has_tools = false;
    bool recovered = false;
    bool saw_pre_recovery_output = false;
    bool post_recovery_has_output = false;
    RecoveryRecord recovery{};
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

enum class LoopKind : uint8_t {
    reasoning,
    content,
    budget,
};

struct LoopHit {
    LoopKind kind = LoopKind::reasoning;
    int period = 0;
    int window = 0;
    std::size_t loop_start_offset = 0;
    std::size_t walk_stride = 0;
    bool has_explicit_offset = false;
};

struct HeldReasoningDelta {
    std::size_t token_index = 0;
    text::Delta delta;
};

bool has_non_ws(std::string_view text) noexcept {
    for (const char c : text) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return true;
    }
    return false;
}

bool has_cjk_tail(std::string_view text) noexcept {
    const std::size_t start = text.size() > 256 ? (text.size() - 256) : 0;
    for (std::size_t i = start; i + 2 < text.size(); ++i) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
        const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
        if ((b0 & 0xF0u) == 0xE0u && (b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                static_cast<uint32_t>(b2 & 0x3Fu);
            if ((cp >= 0x3000u && cp <= 0x303Fu) || (cp >= 0x3400u && cp <= 0x9FFFu) ||
                (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0xFF00u && cp <= 0xFFEFu)) {
                return true;
            }
        }
    }
    return false;
}

std::string_view strip_generation_tail(std::string_view prompt_text) noexcept {
    const std::size_t chatml_pos = prompt_text.rfind("<|im_start|>assistant");
    if (chatml_pos != std::string_view::npos) {
        return prompt_text.substr(0, chatml_pos);
    }
    const std::size_t ink_pos = prompt_text.rfind(text::k_message_model);
    if (ink_pos != std::string_view::npos) {
        return prompt_text.substr(0, ink_pos);
    }
    return prompt_text;
}

bool ends_with_sentence_or_newline(std::string_view text) noexcept {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
        text.remove_suffix(1);
    }
    if (text.empty()) return false;
    const char back = text.back();
    if (back == '\n' || back == '.' || back == '!' || back == '?') return true;
    return text.ends_with("\xE3\x80\x82") || text.ends_with("\xEF\xBC\x81") ||
           text.ends_with("\xEF\xBC\x9F");
}

struct ToolTagTracker {
    static constexpr std::string_view k_open = "<tool_call>";
    static constexpr std::string_view k_close = "</tool_call>";
    std::array<char, 12> buf{};
    std::size_t len = 0;
    int open_depth = 0;

    void feed(std::string_view text) noexcept {
        for (const char c : text) {
            if (len < buf.size()) {
                buf[len++] = c;
            } else {
                std::memmove(buf.data(), buf.data() + 1, buf.size() - 1);
                buf[buf.size() - 1] = c;
            }
            const std::string_view sv(buf.data(), len);
            if (sv.ends_with(k_open)) {
                ++open_depth;
            } else if (sv.ends_with(k_close)) {
                if (open_depth > 0) --open_depth;
            }
        }
    }

    bool has_unmatched_or_partial() const noexcept {
        if (open_depth > 0) return true;
        const std::string_view sv(buf.data(), len);
        for (const std::string_view tag : {k_open, k_close}) {
            const std::size_t max_len = std::min(sv.size(), tag.size() - 1);
            for (std::size_t k = 1; k <= max_len; ++k) {
                if (sv.compare(sv.size() - k, k, tag.data(), k) == 0) return true;
            }
        }
        return false;
    }
};

struct SnapResult {
    std::size_t cut = 0;
    std::string clean_reasoning;
};

SnapResult snap_clean_thinking_prefix(const text::ChatFormat& fmt,
                                      std::span<const int32_t> orig_prefill_ids,
                                      std::span<const int32_t> pre_content_tokens,
                                      std::size_t reasoning_run_begin, std::size_t loop_start) {
    if (loop_start <= reasoning_run_begin) {
        return SnapResult{reasoning_run_begin, {}};
    }
    const std::size_t search_floor = (loop_start > reasoning_run_begin + k_max_snap_back_tokens)
                                         ? (loop_start - k_max_snap_back_tokens)
                                         : reasoning_run_begin;
    text::StreamOptions probe_opts;
    probe_opts.accumulate = false;
    text::StreamParser probe = fmt.parser(orig_prefill_ids, std::move(probe_opts));
    std::vector<text::Delta> tok_deltas;
    std::string acc_reasoning;
    acc_reasoning.reserve(loop_start * 4);
    ToolTagTracker tool_tags;
    std::size_t best_valid_cut = reasoning_run_begin;
    std::size_t best_valid_len = 0;
    std::optional<std::size_t> best_sentence_cut;
    std::size_t best_sentence_len = 0;

    for (std::size_t idx = 0; idx <= loop_start; ++idx) {
        if (idx >= reasoning_run_begin) {
            const bool clean = probe.pending_utf8_bytes() == 0 && probe.pending_tag_bytes() == 0 &&
                               !tool_tags.has_unmatched_or_partial();
            if (clean) {
                best_valid_cut = idx;
                best_valid_len = acc_reasoning.size();
                if (idx >= search_floor && idx > reasoning_run_begin &&
                    ends_with_sentence_or_newline(acc_reasoning)) {
                    best_sentence_cut = idx;
                    best_sentence_len = acc_reasoning.size();
                }
            }
        }
        if (idx < loop_start) {
            tok_deltas.clear();
            probe.feed(pre_content_tokens[idx], tok_deltas);
            for (const text::Delta& d : tok_deltas) {
                if (!d.reasoning_content.empty()) {
                    acc_reasoning.append(d.reasoning_content);
                    tool_tags.feed(d.reasoning_content);
                }
            }
        }
    }

    if (best_sentence_cut.has_value()) {
        return SnapResult{*best_sentence_cut, acc_reasoning.substr(0, best_sentence_len)};
    }
    return SnapResult{best_valid_cut, acc_reasoning.substr(0, best_valid_len)};
}

void emit_loop_log(const Exchange& x, int period, std::size_t loop_start, std::size_t cut,
                   std::size_t retained, std::string_view bridge, bool clamped,
                   std::string_view outcome) {
    char fields[416];
    std::snprintf(fields, sizeof(fields),
                  "id=%s period=%d loop_start=%zu cut=%zu retained=%zu clamped=%s bridge=%.*s outcome=%.*s",
                  x.job->id.c_str(), period, loop_start, cut, retained,
                  clamped ? "true" : "false",
                  static_cast<int>(bridge.size()), bridge.data(),
                  static_cast<int>(outcome.size()), outcome.data());
    log::emit("loop", fields);
}

class LoopMonitor {
  public:
    static constexpr int k_ring_cap = 8192;
    static constexpr int k_ring_mask = k_ring_cap - 1;
    static constexpr int k_hash_buckets = 8192;
    static constexpr int k_hash_bucket_mask = k_hash_buckets - 1;
    static constexpr int k_ngram_window = 4096;
    static constexpr int k_macro_block_tokens = 64;
    static constexpr int k_check_stride = 64;
    static constexpr int k_suspicion_stride = 16;
    static constexpr int k_max_period = 256;
    static constexpr int k_reason_short_max_period = 128;
    static constexpr int k_reason_short_window = 1024;
    static constexpr int k_reason_long_window = 1536;
    static constexpr int k_content_min_period = 8;
    static constexpr int k_content_window = 2048;
    static constexpr int k_recovery_content_window = 512;
    static constexpr int k_content_min_distinct = 4;
    static constexpr uint64_t k_roll_base = 0x9E3779B185EBCA87ULL;

    static_assert(math::is_pow2(k_ring_cap));
    static_assert(math::is_pow2(k_hash_buckets));
    static_assert(k_ring_cap >=
                  k_ngram_window + k_max_thinking_loop_ngram_tokens + k_macro_block_tokens);
    static_assert((k_roll_base & 1ULL) == 1ULL);

    explicit LoopMonitor(int ngram_tokens = k_default_thinking_loop_ngram_tokens)
        : ngram_tokens_(ngram_tokens), ring_(static_cast<std::size_t>(k_ring_cap), 0) {
        if (ngram_tokens_ > 0) {
            ngram_hashes_.resize(static_cast<std::size_t>(k_ring_cap), 0);
            prev_pos_.resize(static_cast<std::size_t>(k_ring_cap), -1);
            bucket_head_.resize(static_cast<std::size_t>(k_hash_buckets), -1);
            uint64_t p = 1;
            for (int i = 1; i < ngram_tokens_; ++i) p *= k_roll_base;
            roll_pow_ = p;
        }
    }

    void enter_recovery_mode() noexcept {
        recovery_mode_ = true;
        in_reasoning_ = false;
        count_ = 0;
        since_check_ = 0;
        since_suspicion_ = 0;
        suspected_ = false;
        reset_ngram();
    }

    bool is_suspected() const noexcept { return suspected_; }

    std::optional<LoopHit> observe(const Exchange& x, int32_t token, int previous_count,
                                   bool track_suspicion) {
        const bool in_reasoning = x.parser.reasoning_tokens() > previous_count;
        if (in_reasoning != in_reasoning_) {
            in_reasoning_ = in_reasoning;
            count_ = 0;
            since_check_ = 0;
            since_suspicion_ = 0;
            suspected_ = false;
            reset_ngram();
        }
        ring_[static_cast<std::size_t>(count_ & k_ring_mask)] = token;
        ++count_;
        ++since_check_;

        if (in_reasoning_ && !recovery_mode_ && ngram_tokens_ > 0) {
            if (auto hit = observe_ngram(x, token); hit.has_value()) {
                return hit;
            }
        }

        if (track_suspicion && in_reasoning_ && !recovery_mode_) {
            ++since_suspicion_;
            if (since_suspicion_ >= k_suspicion_stride) {
                since_suspicion_ = 0;
                suspected_ = detect_suspicion();
            }
        } else {
            suspected_ = false;
        }

        const int content_win = recovery_mode_ ? k_recovery_content_window : k_content_window;
        const int min_window = in_reasoning_ ? k_reason_short_window : content_win;
        if (count_ < min_window || since_check_ < k_check_stride) return std::nullopt;
        since_check_ = 0;

        if (in_reasoning_) {
            if (const int period =
                    detect_period(1, k_reason_short_max_period, k_reason_short_window, 1);
                period > 0) {
                log_loop(x, "reasoning_loop", period, k_reason_short_window);
                return LoopHit{LoopKind::reasoning, period, k_reason_short_window, 0, 0, false};
            }
            if (count_ >= k_reason_long_window) {
                if (const int period = detect_period(k_reason_short_max_period + 1, k_max_period,
                                                     k_reason_long_window, 1);
                    period > 0) {
                    log_loop(x, "reasoning_loop", period, k_reason_long_window);
                    return LoopHit{LoopKind::reasoning, period, k_reason_long_window, 0, 0, false};
                }
            }
            return std::nullopt;
        }

        if (const int period = detect_period(k_content_min_period, k_max_period, content_win,
                                             k_content_min_distinct);
            period > 0) {
            log_loop(x, "repetition_loop", period, content_win);
            return LoopHit{LoopKind::content, period, content_win, 0, 0, false};
        }
        return std::nullopt;
    }

  private:
    static constexpr uint64_t mix_tok(int32_t tok) noexcept {
        return math::splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok)));
    }

    void reset_ngram() noexcept {
        roll_hash_ = 0;
        if (!bucket_head_.empty()) {
            std::fill(bucket_head_.begin(), bucket_head_.end(), -1);
        }
    }

    bool spans_equal(int a, int b, int len) const noexcept {
        for (int i = 0; i < len; ++i) {
            if (ring_[static_cast<std::size_t>((a + i) & k_ring_mask)] !=
                ring_[static_cast<std::size_t>((b + i) & k_ring_mask)]) {
                return false;
            }
        }
        return true;
    }

    std::optional<LoopHit> observe_ngram(const Exchange& x, int32_t token) {
        const int n = ngram_tokens_;
        if (count_ <= n) {
            roll_hash_ = roll_hash_ * k_roll_base + mix_tok(token);
            if (count_ < n) return std::nullopt;
        } else {
            const int32_t dropped =
                ring_[static_cast<std::size_t>((count_ - n - 1) & k_ring_mask)];
            roll_hash_ = (roll_hash_ - mix_tok(dropped) * roll_pow_) * k_roll_base + mix_tok(token);
        }

        const int cur_start = count_ - n;
        const uint64_t cur_hash = roll_hash_;
        const std::size_t bucket = static_cast<std::size_t>(cur_hash & k_hash_bucket_mask);
        const int min_start = std::max(0, cur_start - k_ngram_window);
        const int extra = std::max(0, k_macro_block_tokens - n);

        int prior_matches = 0;
        int nearest_dist = 0;
        for (int q = bucket_head_[bucket]; q >= min_start;
             q = prev_pos_[static_cast<std::size_t>(q & k_ring_mask)]) {
            if (ngram_hashes_[static_cast<std::size_t>(q & k_ring_mask)] != cur_hash) continue;
            if (!spans_equal(q, cur_start, n)) continue;

            const int dist = cur_start - q;
            if (dist <= n) {
                const int win = count_ - q;
                log_loop(x, "reasoning_loop", dist, win, "ngram_adjacent");
                return LoopHit{LoopKind::reasoning, dist, win, static_cast<std::size_t>(q),
                               static_cast<std::size_t>(dist), true};
            }
            if (dist > k_max_period && q >= extra &&
                (extra == 0 || spans_equal(q - extra, cur_start - extra, extra))) {
                const int block_start = q - extra;
                const int win = count_ - block_start;
                log_loop(x, "reasoning_loop", dist, win, "ngram_macro");
                return LoopHit{LoopKind::reasoning, dist, win, static_cast<std::size_t>(block_start),
                               static_cast<std::size_t>(dist), true};
            }
            if (prior_matches == 0) nearest_dist = dist;
            if (++prior_matches >= 2) {
                const int win = count_ - q;
                log_loop(x, "reasoning_loop", nearest_dist, win, "ngram_3x");
                return LoopHit{LoopKind::reasoning, nearest_dist, win, static_cast<std::size_t>(q),
                               static_cast<std::size_t>(cur_start - q), true};
            }
        }

        const std::size_t slot = static_cast<std::size_t>(cur_start & k_ring_mask);
        ngram_hashes_[slot] = cur_hash;
        prev_pos_[slot] = bucket_head_[bucket];
        bucket_head_[bucket] = cur_start;
        return std::nullopt;
    }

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

    bool detect_suspicion() const noexcept {
        for (int period = 1; period <= k_max_period; ++period) {
            const int check = std::max(32, 2 * period);
            if (count_ < check + period) continue;
            bool match = true;
            for (int i = 0; i < check; ++i) {
                if (at_tail(i) != at_tail(i + period)) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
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

    static void log_loop(const Exchange& x, std::string_view kind, int period, int window,
                         std::string_view detector = {}) {
        std::string msg = std::string(kind) + " id=" + x.job->id +
                          " period=" + std::to_string(period) +
                          " window=" + std::to_string(window) +
                          " prompt=" + std::to_string(x.job->prompt_ids.size()) +
                          " reused=" + std::to_string(x.job->reused_tokens());
        if (!detector.empty()) {
            msg.append(" detector=").append(detector);
        }
        log::warn(msg);
    }

    int ngram_tokens_ = 0;
    uint64_t roll_pow_ = 1;
    uint64_t roll_hash_ = 0;
    std::vector<int32_t> ring_;
    std::vector<uint64_t> ngram_hashes_;
    std::vector<int> prev_pos_;
    std::vector<int> bucket_head_;
    int count_ = 0;
    int since_check_ = 0;
    int since_suspicion_ = 0;
    bool in_reasoning_ = false;
    bool suspected_ = false;
    bool recovery_mode_ = false;
};

void flush_held_reasoning(std::vector<HeldReasoningDelta>& held, std::vector<text::Delta>& deltas,
                          std::optional<std::size_t> cut = std::nullopt) {
    for (HeldReasoningDelta& entry : held) {
        if (!cut.has_value() || entry.token_index < *cut) {
            deltas.push_back(std::move(entry.delta));
        }
    }
    held.clear();
}

void record_terminal_outcome(Exchange& x, std::atomic<uint64_t>& counter, std::string_view outcome) {
    if (!x.recovered || x.recovery.terminal_logged) return;
    x.recovery.terminal_logged = true;
    counter.fetch_add(1, std::memory_order_relaxed);
    emit_loop_log(x, x.recovery.period, x.recovery.loop_start, x.recovery.cut, x.recovery.retained,
                  x.recovery.bridge, x.recovery.clamped, outcome);
}

void record_relapse(Exchange& x, RecoveryContext& ctx, std::string_view detail) {
    std::string outcome("relapsed");
    if (!detail.empty()) outcome.append("(").append(detail).append(")");
    record_terminal_outcome(x, ctx.counters.relapsed, outcome);
}

struct RecoveryPlan {
    std::size_t loop_start = 0;
    std::size_t cut = 0;
    std::size_t retained = 0;
    std::vector<int32_t> prompt;
    int budget = 0;
    Sampling sampling{};
    std::string clean_reasoning;
    std::string_view bridge = "none";
    bool clamped = false;
};

struct RecoveryPlanResult {
    std::optional<RecoveryPlan> plan;
    std::string_view skip_reason;
    std::size_t loop_start = 0;
    std::size_t cut = 0;
    std::string_view bridge = "none";
    bool clamped = false;
};

std::optional<std::size_t> resolve_loop_start(const Exchange& x, const LoopHit& hit) noexcept {
    const std::size_t end = x.pre_content_tokens.size();
    if (x.reasoning_run_begin > end) return std::nullopt;
    if (hit.kind == LoopKind::budget) return end;
    if (hit.has_explicit_offset) {
        if (hit.loop_start_offset > end - x.reasoning_run_begin) return std::nullopt;
        std::size_t loop_start = x.reasoning_run_begin + hit.loop_start_offset;
        const std::size_t stride = hit.walk_stride;
        while (stride > 0 && loop_start > x.reasoning_run_begin && loop_start - 1 + stride < end &&
               x.pre_content_tokens[loop_start - 1] ==
                   x.pre_content_tokens[loop_start - 1 + stride]) {
            --loop_start;
        }
        return loop_start;
    }
    const std::size_t win = static_cast<std::size_t>(hit.window);
    const std::size_t per = static_cast<std::size_t>(hit.period);
    if (end < win || x.reasoning_run_begin > end - win) return std::nullopt;
    std::size_t loop_start = end - win;
    while (loop_start > x.reasoning_run_begin &&
           x.pre_content_tokens[loop_start - 1] == x.pre_content_tokens[loop_start - 1 + per]) {
        --loop_start;
    }
    return loop_start;
}

std::pair<std::span<const int32_t>, std::string_view> select_recovery_bridge(
    const Exchange& x, std::string_view clean_reasoning, const RecoveryContext& ctx) {
    if (ctx.bridge != LoopRecoveryBridge::adaptive) return {{}, "none"};
    bool cjk = false;
    if (!clean_reasoning.empty()) {
        cjk = has_cjk_tail(clean_reasoning);
    } else {
        const std::size_t probe_len =
            std::min<std::size_t>(x.pre_content_tokens.size() - x.reasoning_run_begin, 512);
        if (probe_len > 0) {
            const std::span<const int32_t> head(x.pre_content_tokens.data() + x.reasoning_run_begin,
                                                probe_len);
            cjk = has_cjk_tail(ctx.fmt.decode(head));
        }
        if (!cjk) {
            cjk = has_cjk_tail(strip_generation_tail(x.job->prompt_text));
        }
    }
    return cjk ? std::pair{ctx.bridge_zh_ids, std::string_view{"adaptive_zh"}}
               : std::pair{ctx.bridge_en_ids, std::string_view{"adaptive_en"}};
}

Sampling make_recovery_sampling(const Exchange& x) noexcept {
    static std::atomic<uint64_t> seed_seq{1};
    Sampling out = x.job->sampling;
    out.forced = {};
    if (out.seed.has_value()) {
        *out.seed += 1;
    } else {
        const uint64_t seq = seed_seq.fetch_add(1, std::memory_order_relaxed);
        out.seed = math::splitmix64(seq ^ math::fnv1a64(x.job->id) ^ k_recovery_seed_salt);
    }
    return out;
}

RecoveryPlanResult plan_recovery(const Exchange& x, const LoopHit& hit, const RecoveryContext& ctx,
                                 bool saw_end) {
    auto skip = [&](std::string_view reason, std::size_t ls = 0, std::size_t c = 0,
                    std::string_view br = "none", bool clamped = false) {
        return RecoveryPlanResult{std::nullopt, reason, ls, c, br, clamped};
    };

    const bool is_budget = hit.kind == LoopKind::budget;
    if ((!is_budget && ctx.policy != ReasoningLoopPolicy::recover) || x.recovered) return {};
    if (ctx.close_thinking_ids.empty() || !ctx.close_thinking_token.has_value()) {
        return skip("no_close_sequence");
    }
    if (x.saw_pre_recovery_output || x.parser.content_emitted() || x.parser.tool_call_count() > 0) {
        return skip("content_started");
    }
    if (saw_end) return skip("job_ended");

    const std::optional<std::size_t> resolved = resolve_loop_start(x, hit);
    if (!resolved.has_value()) return skip("window_mismatch");
    const std::size_t loop_start = *resolved;

    const int64_t delivered = static_cast<int64_t>(x.total_completion_tokens());
    const int64_t remaining_by_req = static_cast<int64_t>(x.job->max_new_tokens) - delivered;
    const int64_t min_answer = is_budget ? int64_t{1} : int64_t{k_min_recovery_answer_tokens};
    if (remaining_by_req < min_answer) {
        return skip("budget_limit", loop_start, loop_start);
    }

    const std::size_t max_replay = static_cast<std::size_t>(std::max(0, ctx.max_replay_tokens));
    const std::size_t close_len = ctx.close_thinking_ids.size();
    if (x.reasoning_run_begin > max_replay || close_len > max_replay - x.reasoning_run_begin) {
        return skip("replay_limit", loop_start, loop_start);
    }

    const int64_t orig_prompt_len = static_cast<int64_t>(x.job->prompt_ids.size());
    const int64_t ctx_room_for_replay =
        static_cast<int64_t>(ctx.max_ctx_tokens) - orig_prompt_len - min_answer;
    if (ctx_room_for_replay < static_cast<int64_t>(x.reasoning_run_begin + close_len)) {
        return skip("budget_limit", loop_start, loop_start);
    }

    const std::size_t max_replay_eff =
        std::min(max_replay, static_cast<std::size_t>(ctx_room_for_replay));
    const std::size_t max_bridge_len =
        ctx.bridge == LoopRecoveryBridge::adaptive
            ? std::max(ctx.bridge_en_ids.size(), ctx.bridge_zh_ids.size())
            : std::size_t{0};
    const bool allow_bridge =
        x.reasoning_run_begin + max_bridge_len + close_len <= max_replay_eff;
    const std::size_t max_cut =
        allow_bridge ? (max_replay_eff - max_bridge_len - close_len)
                     : (max_replay_eff - close_len);
    const bool clamped = loop_start > max_cut;
    const std::size_t snap_target = clamped ? max_cut : loop_start;

    SnapResult snapped = snap_clean_thinking_prefix(
        ctx.fmt, x.orig_prefill_ids, x.pre_content_tokens, x.reasoning_run_begin, snap_target);
    const std::size_t cut = snapped.cut;
    const auto [bridge_ids, bridge_name] =
        allow_bridge ? select_recovery_bridge(x, snapped.clean_reasoning, ctx)
                     : std::pair<std::span<const int32_t>, std::string_view>{{}, "none"};

    const int64_t replay_tokens = static_cast<int64_t>(cut) +
                                  static_cast<int64_t>(bridge_ids.size()) +
                                  static_cast<int64_t>(close_len);
    if (replay_tokens > static_cast<int64_t>(max_replay)) {
        return skip("replay_limit", loop_start, cut, bridge_name, clamped);
    }
    const int64_t remaining_by_ctx =
        static_cast<int64_t>(ctx.max_ctx_tokens) - (orig_prompt_len + replay_tokens);
    const int64_t remaining_budget = std::min(remaining_by_req, remaining_by_ctx);
    if (remaining_budget < min_answer) {
        return skip("budget_limit", loop_start, cut, bridge_name, clamped);
    }

    std::vector<int32_t> rebase_prompt;
    rebase_prompt.reserve(static_cast<std::size_t>(orig_prompt_len + replay_tokens));
    rebase_prompt.insert(rebase_prompt.end(), x.job->prompt_ids.begin(), x.job->prompt_ids.end());
    rebase_prompt.insert(rebase_prompt.end(), x.pre_content_tokens.begin(),
                         x.pre_content_tokens.begin() + static_cast<std::ptrdiff_t>(cut));
    rebase_prompt.insert(rebase_prompt.end(), bridge_ids.begin(), bridge_ids.end());
    rebase_prompt.insert(rebase_prompt.end(), ctx.close_thinking_ids.begin(),
                         ctx.close_thinking_ids.end());

    RecoveryPlan plan{
        .loop_start = loop_start,
        .cut = cut,
        .retained = cut >= x.reasoning_run_begin ? (cut - x.reasoning_run_begin) : 0,
        .prompt = std::move(rebase_prompt),
        .budget = static_cast<int>(remaining_budget),
        .sampling = make_recovery_sampling(x),
        .clean_reasoning = std::move(snapped.clean_reasoning),
        .bridge = bridge_name,
        .clamped = clamped,
    };
    return RecoveryPlanResult{std::move(plan), {}, loop_start, cut, bridge_name, clamped};
}

std::optional<std::string> apply_recovery(Exchange& x, const LoopHit& hit, RecoveryPlan&& plan,
                                          RecoveryContext& ctx, std::size_t current_tok_idx,
                                          std::vector<text::Delta>& current_tok_deltas,
                                          std::vector<HeldReasoningDelta>& held_reasoning,
                                          std::vector<text::Delta>& deltas, LoopMonitor& monitor,
                                          Clock::time_point& idle_deadline) {
    const bool is_budget = hit.kind == LoopKind::budget;
    Job::Rebase rebase{
        .prompt_ids = std::move(plan.prompt),
        .stable_prefix_tokens = static_cast<int>(x.job->prompt_ids.size()),
        .max_new_tokens = plan.budget,
        .sampling = plan.sampling,
        .fallback_error = is_budget ? "thinking_budget_close" : "reasoning_loop",
    };
    if (!x.job->request_rebase(std::move(rebase))) {
        ctx.counters.skipped.fetch_add(1, std::memory_order_relaxed);
        emit_loop_log(x, hit.period, plan.loop_start, plan.cut, plan.retained, plan.bridge,
                      plan.clamped, "skipped(job_retired)");
        return std::nullopt;
    }

    flush_held_reasoning(held_reasoning, deltas, plan.cut);
    if (x.stream && plan.cut > current_tok_idx) {
        for (text::Delta& d : current_tok_deltas) deltas.push_back(std::move(d));
    }
    x.usage_base_completion += x.parser.num_tokens();
    x.usage_base_reasoning += x.parser.reasoning_tokens();

    std::vector<int32_t> parser_prefill;
    parser_prefill.reserve(x.orig_prefill_ids.size() + plan.cut + 1);
    parser_prefill.insert(parser_prefill.end(), x.orig_prefill_ids.begin(),
                          x.orig_prefill_ids.end());
    parser_prefill.insert(parser_prefill.end(), x.pre_content_tokens.begin(),
                          x.pre_content_tokens.begin() + static_cast<std::ptrdiff_t>(plan.cut));
    parser_prefill.push_back(*ctx.close_thinking_token);
    x.parser = ctx.fmt.parser(parser_prefill, x.stream_opts);

    idle_deadline = Clock::time_point::max();
    monitor.enter_recovery_mode();
    x.recovered = true;
    x.pre_content_tokens.clear();
    x.recovery = RecoveryRecord{
        .period = hit.period,
        .loop_start = plan.loop_start,
        .cut = plan.cut,
        .retained = plan.retained,
        .bridge = plan.bridge,
        .clamped = plan.clamped,
        .budget_close = is_budget,
        .terminal_logged = false,
    };
    ctx.counters.attempted.fetch_add(1, std::memory_order_relaxed);
    return std::move(plan.clean_reasoning);
}

std::optional<std::string> attempt_reasoning_recovery(
    Exchange& x, const LoopHit& hit, RecoveryContext& ctx, bool saw_end,
    std::size_t current_tok_idx, std::vector<text::Delta>& current_tok_deltas,
    std::vector<HeldReasoningDelta>& held_reasoning, std::vector<text::Delta>& deltas,
    LoopMonitor& monitor, Clock::time_point& idle_deadline) {
    RecoveryPlanResult res = plan_recovery(x, hit, ctx, saw_end);
    if (!res.plan.has_value()) {
        if (!res.skip_reason.empty()) {
            ctx.counters.skipped.fetch_add(1, std::memory_order_relaxed);
            const std::size_t retained =
                res.cut >= x.reasoning_run_begin ? (res.cut - x.reasoning_run_begin) : 0;
            std::string outcome("skipped(");
            outcome.append(res.skip_reason).append(")");
            emit_loop_log(x, hit.period, res.loop_start, res.cut, retained, res.bridge,
                          res.clamped, outcome);
        }
        return std::nullopt;
    }
    return apply_recovery(x, hit, std::move(*res.plan), ctx, current_tok_idx, current_tok_deltas,
                          held_reasoning, deltas, monitor, idle_deadline);
}

void pump(Exchange& x, const std::function<bool()>& is_gone,
          const std::function<void(std::vector<text::Delta>&)>& emit,
          double request_timeout_s, double decode_idle_timeout_s, RecoveryContext& recovery) {
    struct AbandonGuard {
        Exchange& ex;
        RecoveryContext& ctx;
        ~AbandonGuard() {
            if (ex.recovered && !ex.recovery.terminal_logged) {
                record_terminal_outcome(ex, ctx.counters.abandoned, "abandoned");
            }
        }
    } abandon_guard{x, recovery};

    const auto timer = [](Clock::time_point start, double seconds) {
        if (!(seconds > 0.0 && seconds < elapsed_s(Clock::time_point::max() - start)))
            return Clock::time_point::max();
        return start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    };
    const auto total_deadline = timer(x.job->submitted_at, request_timeout_s);
    auto idle_deadline = Clock::time_point::max();
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    std::vector<text::Delta> tok_deltas;
    std::vector<HeldReasoningDelta> held_reasoning;
    LoopMonitor monitor(recovery.thinking_loop_ngram_tokens);
    bool saw_end = false;
    bool prev_in_reasoning = false;
    bool reasoning_suspected = false;
    bool budget_close_tried = false;
    const bool can_rebase_reasoning = recovery.policy == ReasoningLoopPolicy::recover ||
                                      recovery.thinking_max_tokens > 0 ||
                                      recovery.effective_answer_reserve > 0;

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

        if (batch.failure.has_value()) {
            x.failure = std::move(batch.failure);
            if (x.recovered) record_relapse(x, recovery, "engine_failure");
            break;
        }

        deltas.clear();
        std::optional<std::string> rebased_clean_reasoning;
        for (const int32_t tok : batch.tokens) {
            if (x.parser.finished()) continue;
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            const int previous_count = x.parser.reasoning_tokens();
            tok_deltas.clear();
            x.parser.feed(tok, tok_deltas);
            const bool is_reasoning_tok = x.parser.reasoning_tokens() > previous_count;

            if (x.recovered) {
                if (is_reasoning_tok || x.parser.in_reasoning()) {
                    x.job->cancel();
                    x.failure = "reasoning_loop";
                    record_relapse(x, recovery, "reentered_reasoning");
                    return;
                }
                for (text::Delta& d : tok_deltas) {
                    if (d.tool_call.has_value() || has_non_ws(d.content)) {
                        x.post_recovery_has_output = true;
                    }
                    deltas.push_back(std::move(d));
                }
                if (const auto hit = monitor.observe(x, tok, previous_count, false);
                    hit.has_value()) {
                    x.job->cancel();
                    x.failure = "repetition_loop";
                    record_relapse(x, recovery, "repetition_loop");
                    return;
                }
                if (x.parser.finished()) x.job->stop();
                continue;
            }

            if (can_rebase_reasoning && !x.saw_pre_recovery_output) {
                x.pre_content_tokens.push_back(tok);
                if (is_reasoning_tok && !prev_in_reasoning) {
                    x.reasoning_run_begin = x.pre_content_tokens.size() - 1;
                }
            }
            prev_in_reasoning = is_reasoning_tok;
            const std::size_t tok_idx =
                x.pre_content_tokens.empty() ? 0 : (x.pre_content_tokens.size() - 1);

            bool has_non_reasoning_delta = false;
            for (const text::Delta& d : tok_deltas) {
                if (!d.content.empty() || d.tool_call.has_value()) {
                    has_non_reasoning_delta = true;
                    x.saw_pre_recovery_output = true;
                    break;
                }
            }

            const bool track_suspicion =
                recovery.policy == ReasoningLoopPolicy::recover && x.stream && !x.saw_pre_recovery_output;
            const auto hit = monitor.observe(x, tok, previous_count, track_suspicion);
            if (hit.has_value()) {
                if (hit->kind == LoopKind::reasoning) {
                    rebased_clean_reasoning = attempt_reasoning_recovery(
                        x, *hit, recovery, saw_end, tok_idx, tok_deltas, held_reasoning, deltas,
                        monitor, idle_deadline);
                    if (rebased_clean_reasoning.has_value()) {
                        reasoning_suspected = false;
                        prev_in_reasoning = false;
                        break;
                    }
                }
                x.job->cancel();
                x.failure = hit->kind == LoopKind::reasoning ? "reasoning_loop" : "repetition_loop";
                return;
            }

            if (!budget_close_tried && !x.saw_pre_recovery_output && x.parser.in_reasoning() &&
                !x.parser.content_emitted() && x.parser.tool_call_count() == 0 &&
                !x.parser.finished()) {
                const int reasoning_toks = x.total_reasoning_tokens();
                const int64_t remaining_req =
                    static_cast<int64_t>(x.job->max_new_tokens) -
                    static_cast<int64_t>(x.total_completion_tokens());
                const bool hit_max_think =
                    recovery.thinking_max_tokens > 0 &&
                    reasoning_toks >= recovery.thinking_max_tokens;
                const bool hit_reserve =
                    recovery.effective_answer_reserve > 0 &&
                    remaining_req <= static_cast<int64_t>(recovery.effective_answer_reserve);
                if (hit_max_think || hit_reserve) {
                    budget_close_tried = true;
                    const std::string_view reason =
                        hit_max_think ? "thinking_max_tokens" : "answer_reserve";
                    log::info("thinking_budget_close id=" + x.job->id +
                              " reasoning_tokens=" + std::to_string(reasoning_toks) +
                              " remaining=" + std::to_string(remaining_req) +
                              " reason=" + std::string(reason));
                    const LoopHit budget_hit{LoopKind::budget, 0, 0, 0, 0, false};
                    rebased_clean_reasoning = attempt_reasoning_recovery(
                        x, budget_hit, recovery, saw_end, tok_idx, tok_deltas, held_reasoning,
                        deltas, monitor, idle_deadline);
                    if (rebased_clean_reasoning.has_value()) {
                        reasoning_suspected = false;
                        prev_in_reasoning = false;
                        break;
                    }
                }
            }

            if (track_suspicion && is_reasoning_tok && !has_non_reasoning_delta) {
                if (monitor.is_suspected()) {
                    reasoning_suspected = true;
                    for (text::Delta& d : tok_deltas) {
                        held_reasoning.push_back(HeldReasoningDelta{tok_idx, std::move(d)});
                    }
                } else {
                    if (reasoning_suspected) {
                        flush_held_reasoning(held_reasoning, deltas);
                        reasoning_suspected = false;
                    }
                    for (text::Delta& d : tok_deltas) deltas.push_back(std::move(d));
                }
            } else {
                if (reasoning_suspected || !held_reasoning.empty()) {
                    flush_held_reasoning(held_reasoning, deltas);
                    reasoning_suspected = false;
                }
                for (text::Delta& d : tok_deltas) deltas.push_back(std::move(d));
            }

            if (x.parser.finished()) x.job->stop();
        }

        if (rebased_clean_reasoning.has_value()) {
            if (!deltas.empty()) emit(deltas);
            if (recovery.on_rebase_reasoning) {
                recovery.on_rebase_reasoning(*rebased_clean_reasoning);
            }
            continue;
        }
        if (x.parser.finished() || batch.end) {
            if (!held_reasoning.empty()) {
                flush_held_reasoning(held_reasoning, deltas);
                reasoning_suspected = false;
            }
            x.parser.finish(deltas);
            if (x.recovered) {
                for (const text::Delta& d : deltas) {
                    if (d.tool_call.has_value() || has_non_ws(d.content)) {
                        x.post_recovery_has_output = true;
                        break;
                    }
                }
                if (!x.failure.has_value() && !x.post_recovery_has_output &&
                    x.parser.tool_call_count() == 0) {
                    x.job->cancel();
                    x.failure = "reasoning_loop";
                    record_relapse(x, recovery, "empty_answer");
                    break;
                }
            }
        }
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
    if (x.recovered) {
        if (!x.failure.has_value()) {
            if (x.recovery.budget_close && !x.recovery.terminal_logged) {
                recovery.counters.budget_closed.fetch_add(1, std::memory_order_relaxed);
            }
            record_terminal_outcome(x, recovery.counters.recovered,
                                    x.recovery.budget_close ? "budget_close" : "recovered");
        } else {
            record_relapse(x, recovery, "failure");
        }
    }
}

void log_timeout(const Exchange& x, const RequestTimedOut& timeout) {
    char fields[192];
    std::snprintf(fields, sizeof(fields),
                  "id=%s tokens=%d reason=%s reasoning_tokens=%d",
                  x.job->id.c_str(), x.total_completion_tokens(),
                  timeout.decode_idle ? "decode_idle_timeout" : "request_timeout",
                  x.total_reasoning_tokens());
    log::emit("cancel", fields);
}

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.total_completion_tokens();
    const int r = x.total_reasoning_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    if (x.failure == "reasoning_loop" || x.failure == "repetition_loop") {
        log::emit("cancel", "id=" + job.id + " tokens=" + std::to_string(n) +
                                " reason=" + *x.failure + " reasoning_tokens=" +
                                std::to_string(r) +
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
                  r);
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields),
                  "id=%s tokens=%d reason=client_disconnected reasoning_tokens=%d",
                  x.job->id.c_str(), x.total_completion_tokens(), x.total_reasoning_tokens());
    log::emit("cancel", fields);
}

int validate_thinking_loop_ngram(int value) {
    if (value != 0 &&
        (value < k_min_thinking_loop_ngram_tokens || value > k_max_thinking_loop_ngram_tokens)) {
        throw std::invalid_argument("thinking_loop_ngram_tokens must be 0 or in [8, 128]");
    }
    return value;
}

int validate_non_negative_option(int value, const char* name) {
    if (value < 0) {
        throw std::invalid_argument(std::string(name) + " must be >= 0");
    }
    return value;
}

}

std::optional<ReasoningLoopPolicy> parse_reasoning_loop_policy(std::string_view raw) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(raw));
    if (lower == "recover") return ReasoningLoopPolicy::recover;
    if (lower == "abort") return ReasoningLoopPolicy::abort;
    return std::nullopt;
}

std::optional<LoopRecoveryBridge> parse_loop_recovery_bridge(std::string_view raw) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(raw));
    if (lower == "adaptive") return LoopRecoveryBridge::adaptive;
    if (lower == "none") return LoopRecoveryBridge::none;
    return std::nullopt;
}

std::optional<int> parse_thinking_loop_guard(std::string_view raw) {
    const std::string_view trimmed = parse::trim_ascii(raw);
    if (trimmed.empty()) return std::nullopt;
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "off" || lower == "false") return 0;
    if (lower == "on" || lower == "true") return k_default_thinking_loop_ngram_tokens;
    int parsed = 0;
    const char* end = trimmed.data() + trimmed.size();
    const auto [stop, err] = std::from_chars(trimmed.data(), end, parsed);
    if (err != std::errc{} || stop != end) return std::nullopt;
    if (parsed == 0) return 0;
    if (parsed < k_min_thinking_loop_ngram_tokens || parsed > k_max_thinking_loop_ngram_tokens) {
        return std::nullopt;
    }
    return parsed;
}

int effective_thinking_answer_reserve(int max_new_tokens, int reserve_tokens,
                                      bool has_tools) noexcept {
    if (reserve_tokens <= 0 || max_new_tokens < 8) return 0;
    const int target_reserve =
        has_tools ? std::max(reserve_tokens,
                             std::min(max_new_tokens / 3, k_tool_thinking_answer_reserve_tokens))
                  : reserve_tokens;
    const int min_res = std::min(64, max_new_tokens / 2);
    return std::min({target_reserve, max_new_tokens - 1, std::max(min_res, max_new_tokens / 3)});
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
      loop_policy_(options.reasoning_loop_policy),
      loop_bridge_(options.loop_recovery_bridge),
      max_loop_recovery_replay_tokens_(std::max(0, options.max_loop_recovery_replay_tokens)),
      thinking_loop_ngram_tokens_(validate_thinking_loop_ngram(options.thinking_loop_ngram_tokens)),
      thinking_max_tokens_(validate_non_negative_option(options.thinking_max_tokens, "thinking_max_tokens")),
      thinking_answer_reserve_tokens_(validate_non_negative_option(
          options.thinking_answer_reserve_tokens, "thinking_answer_reserve_tokens")),
      close_thinking_ids_(fmt.close_thinking_ids()),
      close_thinking_token_(fmt.close_thinking_token()),
      bridge_en_ids_(fmt.tokenizer().encode(k_bridge_en, false)),
      bridge_zh_ids_(fmt.tokenizer().encode(k_bridge_zh, false)),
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

RecoveryContext ChatService::recovery_context(int max_new_tokens, bool has_tools,
                                              std::function<void(const std::string&)> on_rebase) {
    return RecoveryContext{
        .fmt = fmt_,
        .policy = loop_policy_,
        .bridge = loop_bridge_,
        .close_thinking_ids = close_thinking_ids_,
        .close_thinking_token = close_thinking_token_,
        .bridge_en_ids = bridge_en_ids_,
        .bridge_zh_ids = bridge_zh_ids_,
        .max_ctx_tokens = max_model_len_,
        .max_replay_tokens = max_loop_recovery_replay_tokens_,
        .counters = loop_stats_,
        .on_rebase_reasoning = std::move(on_rebase),
        .thinking_loop_ngram_tokens = thinking_loop_ngram_tokens_,
        .thinking_max_tokens = thinking_max_tokens_,
        .effective_answer_reserve = effective_thinking_answer_reserve(
            max_new_tokens, thinking_answer_reserve_tokens_, has_tools),
    };
}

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
    out["loop_recovery"] = Json{
        {"policy", name_of(loop_policy_)},
        {"bridge", name_of(loop_bridge_)},
        {"loop_guard_ngram", thinking_loop_ngram_tokens_},
        {"thinking_max_tokens", thinking_max_tokens_},
        {"thinking_answer_reserve", thinking_answer_reserve_tokens_},
        {"attempted", loop_stats_.attempted.load(std::memory_order_relaxed)},
        {"recovered", loop_stats_.recovered.load(std::memory_order_relaxed)},
        {"budget_closed", loop_stats_.budget_closed.load(std::memory_order_relaxed)},
        {"relapsed", loop_stats_.relapsed.load(std::memory_order_relaxed)},
        {"abandoned", loop_stats_.abandoned.load(std::memory_order_relaxed)},
        {"skipped", loop_stats_.skipped.load(std::memory_order_relaxed)},
    };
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
    text::StreamParser parser = fmt_.parser(request.prefill_ids, stream_opts);
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser),
                                        std::move(request.prefill_ids), std::move(stream_opts),
                                        request.stream, request.include_usage, request.has_tools);

    if (!x->stream) {
        RecoveryContext rec = recovery_context(x->job->max_new_tokens, x->has_tools);
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_, rec);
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
        if (x->recovered) res.set_header("X-Seppia-Loop-Recovered", "1");
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  completion_json(x->job->id, x->created, model_id_, result,
                                  static_cast<int>(x->job->prompt_ids.size()),
                                  x->total_completion_tokens(), x->job->reused_tokens(),
                                  x->total_reasoning_tokens()));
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
                RecoveryContext rec = recovery_context(ex.job->max_new_tokens, ex.has_tools);
                try {
                    transport.write(sse_frame(dump(chunk_json(
                        ex.job->id, ex.created, model_id_, Json{{"role", "assistant"}, {"content", ""}},
                        std::nullopt, ex.include_usage))));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 transport.write(sse_frame(dump(chunk_json(
                                     ex.job->id, ex.created, model_id_, delta_json(d), std::nullopt,
                                     ex.include_usage, ex.total_completion_tokens()))));
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_, rec);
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
                            ex.include_usage, ex.total_completion_tokens()))));
                        if (ex.include_usage) {
                            transport.write(sse_frame(dump(usage_chunk_json(
                                ex.job->id, ex.created, model_id_,
                                static_cast<int>(ex.job->prompt_ids.size()),
                                ex.total_completion_tokens(), ex.job->reused_tokens(),
                                ex.total_reasoning_tokens()))));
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
    text::StreamParser parser = fmt_.parser(request.prefill_ids, stream_opts);
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser),
                                        std::move(request.prefill_ids), std::move(stream_opts),
                                        request.stream, false, request.has_tools);

    if (!x->stream) {
        RecoveryContext rec = recovery_context(x->job->max_new_tokens, x->has_tools);
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_, rec);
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
        if (x->recovered) res.set_header("X-Seppia-Loop-Recovered", "1");
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  anthropic_message_json(msg_id, model_id_, result,
                                         static_cast<int>(x->job->prompt_ids.size()),
                                         x->total_completion_tokens(), x->job->reused_tokens()));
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
                RecoveryContext rec = recovery_context(ex.job->max_new_tokens, ex.has_tools);
                try {
                    writer.start(static_cast<int>(ex.job->prompt_ids.size()));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 writer.on_delta(d);
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_, rec);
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
                                      ex.total_completion_tokens(), ex.job->reused_tokens());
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
    text::StreamParser parser = fmt_.parser(request.prefill_ids, stream_opts);
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser),
                                        std::move(request.prefill_ids), std::move(stream_opts),
                                        request.stream, false, request.has_tools);

    if (!x->stream) {
        RecoveryContext rec = recovery_context(x->job->max_new_tokens, x->has_tools);
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 request_timeout_s_, decode_idle_timeout_s_, rec);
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
        if (x->recovered) res.set_header("X-Seppia-Loop-Recovered", "1");
        ResponsesReply reply(resp_id, model_id_, x->created, translated, false, {});
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  reply.from_completion(result, static_cast<int>(x->job->prompt_ids.size()),
                                        x->total_completion_tokens(), x->job->reused_tokens(),
                                        x->total_reasoning_tokens(), responses_store_));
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
                RecoveryContext rec = recovery_context(
                    ex.job->max_new_tokens, ex.has_tools,
                    [&](const std::string& clean) { reply.replace_reasoning(clean); });
                try {
                    reply.start();
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 reply.on_delta(d);
                             }
                         },
                         request_timeout_s_, decode_idle_timeout_s_, rec);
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
                                           ex.total_completion_tokens(), ex.job->reused_tokens(),
                                           ex.total_reasoning_tokens(), responses_store_);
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
