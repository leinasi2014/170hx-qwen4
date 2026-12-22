#pragma once

#include "seppia/engine.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace seppia {

using Clock = std::chrono::steady_clock;

struct JobBatch {
    std::vector<int32_t> tokens;
    std::optional<std::string> failure;
    bool end = false;

    bool empty() const noexcept { return tokens.empty() && !failure.has_value() && !end; }
};

class Job {
  public:
    struct Rebase {
        std::vector<int32_t> prompt_ids;
        int stable_prefix_tokens = 0;
        int max_new_tokens = 0;
        Sampling sampling{};
        std::string fallback_error;
    };

    Job(std::vector<int32_t>&& prompt_ids, int max_new_tokens, Sampling sampling,
        std::vector<PromptImage>&& images = {}, std::string prompt_text = {});

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    const std::string id;
    const std::vector<int32_t> prompt_ids;
    const std::vector<PromptImage> images;
    const std::string prompt_text;
    const int max_new_tokens;
    const Sampling sampling;
    const Clock::time_point submitted_at;

    void stop() noexcept { stop_.store(true, std::memory_order_release); }
    bool is_stopped() const noexcept { return stop_.load(std::memory_order_acquire); }
    void cancel() noexcept { cancel_.store(true, std::memory_order_release); }
    bool is_cancelled() const noexcept { return cancel_.load(std::memory_order_acquire); }
    CancelToken cancel_token() const noexcept { return CancelToken{&cancel_}; }
    int reused_tokens() const noexcept { return reused_tokens_.load(std::memory_order_acquire); }
    bool request_rebase(Rebase rebase);
    bool rebase_pending() const noexcept { return rebase_pending_.load(std::memory_order_acquire); }

    std::optional<Clock::time_point> started_at() const;
    std::optional<GenerateStats> stats() const;
    JobBatch take(Clock::duration timeout);

  private:
    friend class Scheduler;

    void mark_started();
    void push(const std::vector<int32_t>& tokens);
    std::optional<Rebase> take_rebase();
    bool try_commit_retire();
    void mark_retiring();
    void record_stats(const GenerateStats& stats);
    void record_rebased_stats(const GenerateStats& stats);
    void fail(std::string message);
    void finish();

    std::atomic<bool> stop_{false};
    std::atomic<bool> cancel_{false};
    std::atomic<bool> rebase_pending_{false};
    std::atomic<int> reused_tokens_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int32_t> tokens_;
    std::optional<Rebase> pending_rebase_;
    std::optional<std::string> failure_;
    std::optional<Clock::time_point> started_at_;
    std::optional<GenerateStats> stats_;
    bool retiring_ = false;
    bool end_ = false;
};

struct SchedulerStats {
    int waiting = 0;
    bool running = false;
    int running_slots = 0;
    int max_batch = 1;
    int max_queue = 0;
};

class Scheduler {
  public:
    using FinishCallback =
        std::function<void(const Job&, const GenerateStats&, std::span<const int32_t>)>;

    Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue,
              FinishCallback on_finished = {});
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    bool submit(std::shared_ptr<Job> job);
    void withdraw(const std::shared_ptr<Job>& job);
    SchedulerStats stats() const;
    void close();

  private:
    struct ActiveJob {
        std::shared_ptr<Job> job;
        int slot_handle = -1;
        int prompt_tokens = 0;
        int emitted = 0;
        int budget = 0;
        bool rebased = false;
        std::vector<int32_t> generated;
        GenerateStats last_stats{};
        bool has_stats = false;
    };

    void worker_loop();
    void run_continuous_loop();
    void run_job(Job& job);
    void remove_active_job(const std::shared_ptr<Job>& job);
    void commit_finish(Job& job, const GenerateStats& st, bool rebased,
                       std::span<const int32_t> generated, bool cancelled) const;
    void notify_finished(const Job& job, const GenerateStats& st,
                         std::span<const int32_t> generated) const;
    static void emit_request_log(const Job& job, const GenerateStats& st);

    Engine& engine_;
    const std::vector<int32_t> stop_list_;
    const std::unordered_set<int32_t> stop_set_;
    const int max_queue_;
    FinishCallback on_finished_;
    std::mutex close_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> waiting_;
    std::shared_ptr<Job> active_;
    std::vector<std::shared_ptr<Job>> active_batch_;
    bool closed_ = false;
    std::thread worker_;
};

}
