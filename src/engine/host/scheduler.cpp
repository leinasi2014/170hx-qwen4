#include "engine/host/scheduler.h"

#include "core/host/log.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia {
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

}

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in, std::string prompt_text_in)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      prompt_text(std::move(prompt_text_in)),
      max_new_tokens(max_new_tokens_in),
      sampling(sampling_in),
      submitted_at(Clock::now()) {}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

std::optional<GenerateStats> Job::stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_.has_value() || end_; });
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

bool Job::request_rebase(Rebase rebase) {
    {
        std::lock_guard lock(mu_);
        if (retiring_ || failure_.has_value() || is_cancelled() || is_stopped()) {
            return false;
        }
        tokens_.clear();
        pending_rebase_ = std::move(rebase);
        rebase_pending_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    return true;
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    bool pushed = false;
    {
        std::lock_guard lock(mu_);
        if (!pending_rebase_.has_value()) {
            tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
            pushed = true;
        }
    }
    if (pushed) cv_.notify_all();
}

std::optional<Job::Rebase> Job::take_rebase() {
    std::lock_guard lock(mu_);
    if (!pending_rebase_.has_value()) return std::nullopt;
    std::optional<Rebase> out = std::move(pending_rebase_);
    pending_rebase_.reset();
    rebase_pending_.store(false, std::memory_order_release);
    tokens_.clear();
    return out;
}

bool Job::try_commit_retire() {
    std::lock_guard lock(mu_);
    if (pending_rebase_.has_value()) return false;
    retiring_ = true;
    return true;
}

void Job::mark_retiring() {
    std::lock_guard lock(mu_);
    pending_rebase_.reset();
    rebase_pending_.store(false, std::memory_order_release);
    retiring_ = true;
}

void Job::record_stats(const GenerateStats& stats) {
    reused_tokens_.store(stats.reused_tokens, std::memory_order_release);
    std::lock_guard lock(mu_);
    stats_ = stats;
}

void Job::record_rebased_stats(const GenerateStats& stats) {
    std::lock_guard lock(mu_);
    stats_ = stats;
}

void Job::fail(std::string message) {
    {
        std::lock_guard lock(mu_);
        pending_rebase_.reset();
        rebase_pending_.store(false, std::memory_order_release);
        retiring_ = true;
        failure_ = std::move(message);
    }
    cv_.notify_all();
}

void Job::finish() {
    {
        std::lock_guard lock(mu_);
        pending_rebase_.reset();
        rebase_pending_.store(false, std::memory_order_release);
        retiring_ = true;
        end_ = true;
    }
    cv_.notify_all();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue,
                     FinishCallback on_finished)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_queue_(std::max(0, max_queue)),
      on_finished_(std::move(on_finished)),
      worker_([this] { worker_loop(); }) {}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    const int eff_max_batch = std::max(1, engine_.max_batch());
    {
        std::lock_guard lock(mu_);
        const int running_slots =
            (active_ != nullptr ? 1 : 0) + static_cast<int>(active_batch_.size());
        const int in_flight = static_cast<int>(waiting_.size()) + running_slots;
        if (closed_ || in_flight >= eff_max_batch + max_queue_) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
    cv_.notify_all();
}

SchedulerStats Scheduler::stats() const {
    const int eff_max_batch = std::max(1, engine_.max_batch());
    std::lock_guard lock(mu_);
    const int running_slots =
        (active_ != nullptr ? 1 : 0) + static_cast<int>(active_batch_.size());
    return SchedulerStats{
        static_cast<int>(waiting_.size()),
        running_slots > 0,
        running_slots,
        eff_max_batch,
        max_queue_,
    };
}

void Scheduler::close() {
    std::lock_guard close_lock(close_mu_);
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        for (auto& job : waiting_) {
            job->cancel();
            job->fail("server shutting down");
            job->finish();
        }
        waiting_.clear();
        if (active_) active_->cancel();
        for (auto& job : active_batch_) {
            if (job) job->cancel();
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Scheduler::remove_active_job(const std::shared_ptr<Job>& job) {
    std::lock_guard lock(mu_);
    auto it = std::find(active_batch_.begin(), active_batch_.end(), job);
    if (it != active_batch_.end()) active_batch_.erase(it);
}

void Scheduler::commit_finish(Job& job, const GenerateStats& st, bool rebased,
                              std::span<const int32_t> generated, bool cancelled) const {
    if (rebased) {
        job.record_rebased_stats(st);
    } else {
        job.record_stats(st);
        if (!cancelled) notify_finished(job, st, generated);
    }
    emit_request_log(job, st);
}

void Scheduler::notify_finished(const Job& job, const GenerateStats& st,
                                std::span<const int32_t> generated) const {
    if (on_finished_ && !job.prompt_text.empty() && st.finish == FinishReason::stop &&
        st.drafter_synced && st.materialized_tokens > 0 &&
        static_cast<std::size_t>(st.materialized_tokens) <= generated.size()) {
        on_finished_(job, st,
                     std::span<const int32_t>(generated.data(),
                                              static_cast<std::size_t>(st.materialized_tokens)));
    }
}

void Scheduler::emit_request_log(const Job& job, const GenerateStats& st) {
    char fields[320];
    if (st.max_batch > 1) {
        std::snprintf(
            fields, sizeof(fields),
            "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d batch=%.2f/%d prefill_s=%.3f decode_s=%.3f",
            job.id.c_str(),
            static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
            st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
            st.avg_active_batch, st.max_batch, st.prefill_s, st.decode_s);
    } else {
        std::snprintf(
            fields, sizeof(fields),
            "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
            job.id.c_str(),
            static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
            st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
            st.prefill_s, st.decode_s);
    }
    log::emit("request", fields);
}

void Scheduler::worker_loop() {
    if (engine_.supports_continuous_batch()) {
        run_continuous_loop();
        return;
    }

    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            if (closed_) return;
            job = waiting_.front();
            waiting_.pop_front();
            active_ = job;
        }
        run_job(*job);
        {
            std::lock_guard lock(mu_);
            active_.reset();
        }
        job->finish();
    }
}

void Scheduler::run_continuous_loop() {
    std::vector<ActiveJob> active_jobs;
    std::vector<std::shared_ptr<Job>> newly_admitted;
    std::vector<std::shared_ptr<Job>> skipped_waiting;
    std::vector<int> active_handles;
    std::vector<EngineSlotStep> steps;
    std::vector<int32_t> batch;

    const auto fail_and_drop = [&](std::shared_ptr<Job> failed_job, const std::string& log_msg,
                                   const std::string& job_msg) {
        log::error(log_msg);
        failed_job->fail(job_msg);
        remove_active_job(failed_job);
        failed_job->finish();
    };

    const auto retire_pre_step = [&](ActiveJob& aj) {
        aj.job->mark_retiring();
        const bool cancelled = aj.job->is_cancelled();
        GenerateStats st = aj.last_stats;
        if (!aj.has_stats) {
            st.prompt_tokens = aj.prompt_tokens > 0
                                   ? aj.prompt_tokens
                                   : static_cast<int>(aj.job->prompt_ids.size());
            st.reused_tokens = aj.rebased ? 0 : aj.job->reused_tokens();
            st.max_batch = std::max(1, engine_.max_batch());
        }
        st.generated_tokens = aj.emitted;
        st.finish = cancelled ? FinishReason::cancelled : FinishReason::stop;
        if (cancelled) {
            st.materialized_tokens = 0;
            st.drafter_synced = false;
        } else if (st.materialized_tokens > aj.emitted) {
            st.materialized_tokens = aj.emitted;
        }
        engine_.release_request(aj.slot_handle, cancelled);
        commit_finish(*aj.job, st, aj.rebased, aj.generated, cancelled);
        std::shared_ptr<Job> finished_job = std::move(aj.job);
        remove_active_job(finished_job);
        finished_job->finish();
    };

    for (;;) {
        for (std::size_t i = 0; i < active_jobs.size();) {
            ActiveJob& aj = active_jobs[i];
            if (aj.job->is_cancelled() || aj.job->is_stopped()) {
                retire_pre_step(aj);
                active_jobs.erase(active_jobs.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            if (auto r = aj.job->take_rebase(); r.has_value()) {
                if (aj.has_stats && !aj.rebased) {
                    aj.job->reused_tokens_.store(aj.last_stats.reused_tokens,
                                                 std::memory_order_release);
                }
                if (aj.has_stats) {
                    GenerateStats pre_st = aj.last_stats;
                    pre_st.generated_tokens = aj.emitted;
                    pre_st.finish = FinishReason::cancelled;
                    emit_request_log(*aj.job, pre_st);
                }
                engine_.release_request(aj.slot_handle, true);
                int new_handle = -1;
                try {
                    const Prompt prompt{r->prompt_ids, aj.job->images, r->stable_prefix_tokens};
                    new_handle = engine_.begin_request(prompt, r->max_new_tokens, r->sampling,
                                                       stop_list_, aj.job->cancel_token(),
                                                       nullptr);
                } catch (const std::exception& e) {
                    const std::string err = std::string("generation failed: ") + e.what();
                    std::shared_ptr<Job> failed_job = std::move(aj.job);
                    active_jobs.erase(active_jobs.begin() + static_cast<std::ptrdiff_t>(i));
                    fail_and_drop(std::move(failed_job), err,
                                  r->fallback_error.empty() ? err : r->fallback_error);
                    continue;
                } catch (...) {
                    const std::string err = "generation failed: unknown exception";
                    std::shared_ptr<Job> failed_job = std::move(aj.job);
                    active_jobs.erase(active_jobs.begin() + static_cast<std::ptrdiff_t>(i));
                    fail_and_drop(std::move(failed_job), err,
                                  r->fallback_error.empty() ? err : r->fallback_error);
                    continue;
                }
                aj.slot_handle = new_handle;
                aj.prompt_tokens = static_cast<int>(r->prompt_ids.size());
                aj.emitted = 0;
                aj.budget = r->max_new_tokens;
                aj.rebased = true;
                aj.generated.clear();
                aj.last_stats = GenerateStats{};
                aj.has_stats = false;
                ++i;
                continue;
            }
            ++i;
        }

        newly_admitted.clear();
        skipped_waiting.clear();
        bool should_exit = false;
        {
            std::unique_lock lock(mu_);
            if (active_jobs.empty()) {
                cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            }
            if (closed_) {
                should_exit = true;
                active_batch_.clear();
            } else {
                const int eff_max_batch = std::max(1, engine_.max_batch());
                while (!waiting_.empty() &&
                       static_cast<int>(active_batch_.size()) < eff_max_batch) {
                    std::shared_ptr<Job> next = std::move(waiting_.front());
                    waiting_.pop_front();
                    if (next->is_cancelled() || next->is_stopped()) {
                        skipped_waiting.push_back(std::move(next));
                        continue;
                    }
                    active_batch_.push_back(next);
                    newly_admitted.push_back(std::move(next));
                }
            }
        }

        for (auto& skipped : skipped_waiting) {
            skipped->finish();
        }

        if (should_exit) {
            for (ActiveJob& aj : active_jobs) {
                engine_.release_request(aj.slot_handle, true);
                aj.job->finish();
            }
            active_jobs.clear();
            return;
        }

        for (auto& job : newly_admitted) {
            if (job->is_cancelled() || job->is_stopped()) {
                remove_active_job(job);
                job->finish();
                continue;
            }
            job->mark_started();
            int handle = -1;
            try {
                const Prompt prompt{job->prompt_ids, job->images};
                handle = engine_.begin_request(prompt, job->max_new_tokens, job->sampling,
                                               stop_list_, job->cancel_token(),
                                               &job->reused_tokens_);
            } catch (const std::exception& e) {
                const std::string msg = std::string("generation failed: ") + e.what();
                fail_and_drop(std::move(job), msg, msg);
                continue;
            } catch (...) {
                const std::string msg = "generation failed: unknown exception";
                fail_and_drop(std::move(job), msg, msg);
                continue;
            }

            ActiveJob aj;
            aj.job = std::move(job);
            aj.slot_handle = handle;
            aj.prompt_tokens = static_cast<int>(aj.job->prompt_ids.size());
            aj.budget = aj.job->max_new_tokens;
            if (on_finished_ && !aj.job->prompt_text.empty() && aj.job->max_new_tokens > 0) {
                aj.generated.reserve(
                    static_cast<std::size_t>(std::min(aj.job->max_new_tokens, 4096)));
            }
            active_jobs.push_back(std::move(aj));
        }

        for (std::size_t i = 0; i < active_jobs.size();) {
            if (!active_jobs[i].job->is_cancelled() && !active_jobs[i].job->is_stopped()) {
                ++i;
                continue;
            }
            retire_pre_step(active_jobs[i]);
            active_jobs.erase(active_jobs.begin() + static_cast<std::ptrdiff_t>(i));
        }

        if (active_jobs.empty()) continue;

        active_handles.clear();
        active_handles.reserve(active_jobs.size());
        for (const ActiveJob& aj : active_jobs) {
            active_handles.push_back(aj.slot_handle);
        }
        steps.clear();

        try {
            engine_.step_requests(active_handles, steps);
        } catch (const std::exception& e) {
            const std::string msg = std::string("generation failed: ") + e.what();
            log::error(msg);
            for (ActiveJob& aj : active_jobs) {
                engine_.release_request(aj.slot_handle, true);
                aj.job->fail(msg);
                remove_active_job(aj.job);
                aj.job->finish();
            }
            active_jobs.clear();
            continue;
        } catch (...) {
            log::error("generation failed: unknown exception");
            for (ActiveJob& aj : active_jobs) {
                engine_.release_request(aj.slot_handle, true);
                aj.job->fail("generation failed: unknown exception");
                remove_active_job(aj.job);
                aj.job->finish();
            }
            active_jobs.clear();
            continue;
        }

        for (const EngineSlotStep& step : steps) {
            auto it = std::find_if(
                active_jobs.begin(), active_jobs.end(),
                [&](const ActiveJob& aj) { return aj.slot_handle == step.slot_handle; });
            if (it == active_jobs.end()) continue;
            ActiveJob& aj = *it;
            aj.last_stats = step.stats;
            aj.has_stats = true;

            if (step.failure.has_value()) {
                const std::string msg = step.failure->starts_with("generation failed:")
                                            ? *step.failure
                                            : ("generation failed: " + *step.failure);
                log::error(msg);
                engine_.release_request(aj.slot_handle, true);
                aj.job->fail(msg);
                std::shared_ptr<Job> failed_job = std::move(aj.job);
                active_jobs.erase(it);
                remove_active_job(failed_job);
                failed_job->finish();
                continue;
            }

            if (aj.job->rebase_pending()) continue;

            bool hit_stop_tok = false;
            bool hit_max_tok = false;
            if (!step.tokens.empty()) {
                if (!aj.rebased && on_finished_ && !aj.job->prompt_text.empty()) {
                    aj.generated.insert(aj.generated.end(), step.tokens.begin(), step.tokens.end());
                }
                batch.clear();
                for (int32_t tok : step.tokens) {
                    if (aj.job->is_cancelled() || aj.job->is_stopped() || aj.job->rebase_pending()) {
                        break;
                    }
                    batch.push_back(tok);
                    ++aj.emitted;
                    if (stop_set_.contains(tok)) {
                        hit_stop_tok = true;
                        break;
                    }
                    if (aj.emitted >= aj.budget) {
                        hit_max_tok = true;
                        break;
                    }
                    if (aj.job->is_cancelled() || aj.job->is_stopped() || aj.job->rebase_pending()) {
                        break;
                    }
                }
                aj.job->push(batch);
            }

            if (aj.job->rebase_pending()) continue;

            const bool job_cancelled =
                aj.job->is_cancelled() ||
                (step.finished && step.stats.finish == FinishReason::cancelled);
            const bool job_stopped = !job_cancelled && (hit_stop_tok || aj.job->is_stopped());
            const bool should_retire = step.finished || job_cancelled || job_stopped || hit_max_tok;
            if (!should_retire) continue;

            if (job_cancelled || aj.job->is_stopped()) {
                aj.job->mark_retiring();
            } else if (!aj.job->try_commit_retire()) {
                continue;
            }

            GenerateStats st = step.stats;
            st.generated_tokens = aj.emitted;
            if (job_cancelled) {
                st.finish = FinishReason::cancelled;
                st.materialized_tokens = 0;
                st.drafter_synced = false;
            } else if (job_stopped) {
                st.finish = FinishReason::stop;
                if (st.materialized_tokens > aj.emitted) st.materialized_tokens = aj.emitted;
            } else if (!step.finished && hit_max_tok) {
                st.finish = FinishReason::length;
                if (st.materialized_tokens > aj.emitted) st.materialized_tokens = aj.emitted;
            }

            engine_.release_request(aj.slot_handle, job_cancelled);
            commit_finish(*aj.job, st, aj.rebased, aj.generated, job_cancelled);
            std::shared_ptr<Job> done_job = std::move(aj.job);
            active_jobs.erase(it);
            remove_active_job(done_job);
            done_job->finish();
        }
    }
}

void Scheduler::run_job(Job& job) {
    if (job.is_cancelled() || job.is_stopped()) return;
    job.mark_started();

    bool rebased = false;
    std::vector<int32_t> cur_prompt_ids;
    int cur_stable_prefix = 0;
    int cur_budget = job.max_new_tokens;
    Sampling cur_sampling = job.sampling;
    std::string cur_fallback_error;

    for (;;) {
        int emitted = 0;
        std::vector<int32_t> batch;
        std::vector<int32_t> generated;
        if (!rebased && on_finished_ && !job.prompt_text.empty() && cur_budget > 0) {
            generated.reserve(static_cast<std::size_t>(std::min(cur_budget, 4096)));
        }
        const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
            if (job.rebase_pending()) return false;
            if (!rebased && on_finished_ && !job.prompt_text.empty()) {
                generated.insert(generated.end(), tokens.begin(), tokens.end());
            }
            batch.clear();
            bool keep_going = true;
            for (int32_t tok : tokens) {
                if (job.is_cancelled() || job.is_stopped() || job.rebase_pending()) {
                    keep_going = false;
                    break;
                }
                batch.push_back(tok);
                ++emitted;
                if (stop_set_.contains(tok) || emitted >= cur_budget || job.is_cancelled() ||
                    job.is_stopped() || job.rebase_pending()) {
                    keep_going = false;
                    break;
                }
            }
            job.push(batch);
            return keep_going;
        };

        try {
            const std::span<const int32_t> prompt_span =
                rebased ? std::span<const int32_t>(cur_prompt_ids)
                        : std::span<const int32_t>(job.prompt_ids);
            const Prompt prompt{prompt_span, job.images, cur_stable_prefix};
            std::atomic<int>* reused_out = rebased ? nullptr : &job.reused_tokens_;
            const GenerateStats st = engine_.generate(
                prompt, cur_budget, cur_sampling, stop_list_, on_tokens, job.cancel_token(),
                reused_out);
            if (job.is_cancelled()) {
                job.mark_retiring();
                commit_finish(job, st, rebased, generated, true);
                return;
            }
            auto apply_rebase = [&](Job::Rebase& r) {
                if (!rebased) {
                    job.reused_tokens_.store(st.reused_tokens, std::memory_order_release);
                }
                emit_request_log(job, st);
                cur_prompt_ids = std::move(r.prompt_ids);
                cur_stable_prefix = r.stable_prefix_tokens;
                cur_budget = r.max_new_tokens;
                cur_sampling = r.sampling;
                cur_fallback_error = std::move(r.fallback_error);
                rebased = true;
            };
            if (job.is_stopped()) {
                job.mark_retiring();
                commit_finish(job, st, rebased, generated, false);
                return;
            }
            if (auto r = job.take_rebase(); r.has_value()) {
                apply_rebase(*r);
                continue;
            }
            if (!job.try_commit_retire()) {
                if (auto r = job.take_rebase(); r.has_value()) {
                    apply_rebase(*r);
                    continue;
                }
            }
            commit_finish(job, st, rebased, generated, false);
            return;
        } catch (const std::exception& e) {
            const std::string msg = std::string("generation failed: ") + e.what();
            log::error(msg);
            job.fail((rebased && !cur_fallback_error.empty()) ? cur_fallback_error : msg);
            return;
        } catch (...) {
            log::error("generation failed: unknown exception");
            job.fail((rebased && !cur_fallback_error.empty())
                         ? cur_fallback_error
                         : std::string("generation failed: unknown exception"));
            return;
        }
    }
}

}
