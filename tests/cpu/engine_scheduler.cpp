#include "engine/host/fake.h"
#include "engine/host/scheduler.h"
#include "models/common/model.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> drain_job(Job& job, std::optional<std::string>* out_failure = nullptr) {
    std::vector<int32_t> tokens;
    for (;;) {
        JobBatch b = job.take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        if (b.failure.has_value() && out_failure != nullptr) *out_failure = std::move(b.failure);
        if (b.end) break;
    }
    return tokens;
}

void test_zero_copy_prompt_move() {
    std::vector<int32_t> prompt(65536, 42);
    const int32_t* original_ptr = prompt.data();
    auto job = std::make_shared<Job>(std::move(prompt), 16, Sampling{});
    SEPPIA_TEST_EQ(job->prompt_ids.data(), original_ptr);
    SEPPIA_TEST_EQ(job->prompt_ids.size(), std::size_t{65536});
}

void test_fifo_and_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));

    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{});

    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(!sched.submit(j4));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_CHECK(st.running);
    SEPPIA_TEST_EQ(st.waiting, 2);
    SEPPIA_TEST_EQ(st.max_queue, 2);

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    const auto out1 = drain_job(*j1);
    const auto out2 = drain_job(*j2);
    const auto out3 = drain_job(*j3);

    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(out1[0], 10);
    SEPPIA_TEST_EQ(out2[0], 20);
    SEPPIA_TEST_EQ(out3[0], 30);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 2);
    SEPPIA_TEST_EQ(order[2], 3);
}

void test_mid_run_cancel_token() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.default_tokens.assign(50, 77);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3}, 50, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    int received = 0;
    for (;;) {
        JobBatch b = job->take(std::chrono::milliseconds(100));
        received += static_cast<int>(b.tokens.size());
        if (received >= 2) sched.withdraw(job);
        if (b.end) break;
    }

    SEPPIA_TEST_CHECK(received >= 2);
    SEPPIA_TEST_CHECK(received < 50);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(calls[0].cancelled);
    SEPPIA_TEST_CHECK(calls[0].finish == FinishReason::cancelled);
}

void test_close_fails_waiting_jobs() {
    std::mutex mu;
    std::condition_variable cv;
    bool running = false;

    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(100, 5);
    cfg.on_start = [&] {
        std::lock_guard lk(mu);
        running = true;
        cv.notify_all();
    };
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return running; });
    }
    SEPPIA_TEST_CHECK(sched.submit(j2));
    sched.close();

    std::optional<std::string> err;
    (void)drain_job(*j2, &err);
    SEPPIA_TEST_CHECK(err.has_value());
    SEPPIA_TEST_CHECK(err->find("shutting down") != std::string::npos);
}

struct LegacyReusedEngine final : Engine {
    std::string_view model_id() const noexcept override { return "legacy-reused"; }
    int max_ctx_tokens() const noexcept override { return 1024; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override { return LiveStats{}; }

    GenerateStats generate(
        const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
        std::atomic<int>*) override {
        const int32_t tok = 42;
        if (on_tokens) (void)on_tokens(std::span<const int32_t>(&tok, 1));
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.reused_tokens = 17;
        st.generated_tokens = 1;
        st.reuse = ReuseMode::checkpoint;
        st.finish = FinishReason::stop;
        return st;
    }
};

void test_reused_tokens_atomic_publication() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.chunk_tokens = 1;
    int call_num = 0;
    cfg.responder = [&](const Prompt&) {
        if (call_num++ == 0) return std::vector<int32_t>{10, 20};
        return std::vector<int32_t>(200, 77);
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3, 4}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    const auto out1 = drain_job(*j1);
    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(j1->reused_tokens(), 0);

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3, 4, 10, 20, 30, 40}, 200, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j2));
    bool saw_mid_run_reused = false;
    for (;;) {
        JobBatch b = j2->take(std::chrono::milliseconds(100));
        if (!b.tokens.empty() && !b.end) {
            SEPPIA_TEST_CHECK(!j2->stats().has_value());
            SEPPIA_TEST_EQ(j2->reused_tokens(), 6);
            saw_mid_run_reused = true;
            sched.withdraw(j2);
        }
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(saw_mid_run_reused);
    SEPPIA_TEST_EQ(j2->reused_tokens(), 6);

    LegacyReusedEngine legacy;
    Scheduler legacy_sched(legacy, {}, 1);
    auto j3 = std::make_shared<Job>(std::vector<int32_t>(32, 1), 8, Sampling{});
    SEPPIA_TEST_CHECK(legacy_sched.submit(j3));
    const auto out3 = drain_job(*j3);
    SEPPIA_TEST_EQ(out3.size(), std::size_t{1});
    SEPPIA_TEST_EQ(j3->reused_tokens(), 17);
}

void test_finish_reason_separation() {
    static_assert(models::finish_reason_of(false, false, false, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, true, false, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, true, true, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, false, true, true) == FinishReason::length);
    static_assert(models::finish_reason_of(false, false, true, false) == FinishReason::length);
    static_assert(models::finish_reason_of(false, false, false, false) == FinishReason::ctx_limit);
    static_assert(models::finish_reason_of(true, false, false, true) == FinishReason::cancelled);
    static_assert(models::finish_reason_of(true, true, false, true) == FinishReason::cancelled);
    static_assert(models::finish_reason_of(true, false, true, true) == FinishReason::cancelled);

    FakeConfig direct_cfg;
    direct_cfg.chunk_tokens = 1;
    direct_cfg.default_tokens.assign(20, 42);
    FakeEngine direct_engine(std::move(direct_cfg));
    const std::vector<int32_t> prompt_ids{1, 2, 3};
    const Prompt prompt{prompt_ids, {}};

    int seen = 0;
    const GenerateStats stop_st = direct_engine.generate(
        prompt, 20, Sampling{}, {},
        [&](std::span<const int32_t> chunk) {
            seen += static_cast<int>(chunk.size());
            return seen < 3;
        });
    SEPPIA_TEST_EQ(seen, 3);
    SEPPIA_TEST_CHECK(stop_st.finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(!direct_engine.calls().back().cancelled);

    const GenerateStats len_st = direct_engine.generate(
        prompt, 5, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(len_st.generated_tokens, 5);
    SEPPIA_TEST_CHECK(len_st.finish == FinishReason::length);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::length);

    std::atomic<bool> cancel_flag{false};
    int seen_cancel = 0;
    const GenerateStats cancel_st = direct_engine.generate(
        prompt, 20, Sampling{}, {},
        [&](std::span<const int32_t> chunk) {
            seen_cancel += static_cast<int>(chunk.size());
            if (seen_cancel >= 2) cancel_flag.store(true, std::memory_order_release);
            return !cancel_flag.load(std::memory_order_acquire);
        },
        CancelToken{&cancel_flag});
    SEPPIA_TEST_EQ(seen_cancel, 2);
    SEPPIA_TEST_CHECK(cancel_st.finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(direct_engine.calls().back().cancelled);

    FakeConfig sched_cfg;
    sched_cfg.token_delay_s = 0.005;
    sched_cfg.chunk_tokens = 1;
    sched_cfg.default_tokens.assign(40, 77);
    FakeEngine sched_engine(std::move(sched_cfg));
    Scheduler sched(sched_engine, {999}, 2);

    auto stop_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(stop_job));
    int stop_received = 0;
    for (;;) {
        JobBatch b = stop_job->take(std::chrono::milliseconds(100));
        stop_received += static_cast<int>(b.tokens.size());
        if (stop_received >= 3) stop_job->stop();
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(stop_received >= 3 && stop_received < 40);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(!sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::stop);

    auto len_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 4, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(len_job));
    const auto len_out = drain_job(*len_job);
    SEPPIA_TEST_EQ(len_out.size(), std::size_t{4});
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::length);
    SEPPIA_TEST_CHECK(!sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::length);

    auto cancel_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(cancel_job));
    int cancel_received = 0;
    for (;;) {
        JobBatch b = cancel_job->take(std::chrono::milliseconds(100));
        cancel_received += static_cast<int>(b.tokens.size());
        if (cancel_received >= 2) sched.withdraw(cancel_job);
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(cancel_received >= 2 && cancel_received < 40);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::cancelled);
}

template <class Exception, class Fn>
void expect_throws(Fn&& fn) {
    bool caught = false;
    try {
        fn();
    } catch (const Exception&) {
        caught = true;
    }
    SEPPIA_TEST_CHECK(caught);
}

void test_fake_engine_continuous_contracts() {
    {
        FakeConfig bad_zero;
        bad_zero.max_batch = 0;
        expect_throws<std::invalid_argument>([&] { FakeEngine e(bad_zero); });

        FakeConfig bad_over;
        bad_over.max_batch = k_max_batch_limit + 1;
        expect_throws<std::invalid_argument>([&] { FakeEngine e(bad_over); });
    }

    {
        FakeEngine legacy_engine;
        const std::vector<int32_t> ids{1, 2};
        const Prompt p{ids, {}};
        expect_throws<std::logic_error>([&] { (void)legacy_engine.begin_request(p, 4, Sampling{}, {}); });
        std::vector<EngineSlotStep> steps;
        const int h = 1;
        expect_throws<std::logic_error>(
            [&] { legacy_engine.step_requests(std::span<const int>(&h, 1), steps); });
    }

    FakeConfig cfg;
    cfg.max_batch = 2;
    cfg.continuous_batch = true;
    cfg.default_tokens = {50, 999};
    FakeEngine engine(std::move(cfg));

    const std::vector<int32_t> empty_ids;
    const std::vector<int32_t> valid_ids{7, 8};
    expect_throws<std::invalid_argument>(
        [&] { (void)engine.begin_request(Prompt{empty_ids, {}}, 4, Sampling{}, {}); });
    expect_throws<std::invalid_argument>(
        [&] { (void)engine.begin_request(Prompt{valid_ids, {}}, -1, Sampling{}, {}); });
    const int32_t bad_stop = -5;
    expect_throws<std::invalid_argument>([&] {
        (void)engine.begin_request(Prompt{valid_ids, {}}, 4, Sampling{},
                                   std::span<const int32_t>(&bad_stop, 1));
    });

    const int32_t stop_tok = 999;
    const int h1 = engine.begin_request(Prompt{valid_ids, {}}, 4, Sampling{},
                                        std::span<const int32_t>(&stop_tok, 1));
    const int h2 = engine.begin_request(Prompt{valid_ids, {}}, 4, Sampling{},
                                        std::span<const int32_t>(&stop_tok, 1));
    SEPPIA_TEST_CHECK(h1 > 0 && h2 > 0 && h1 != h2);
    expect_throws<std::logic_error>(
        [&] { (void)engine.begin_request(Prompt{valid_ids, {}}, 4, Sampling{}, {}); });

    std::vector<EngineSlotStep> steps;
    expect_throws<std::invalid_argument>([&] { engine.step_requests({}, steps); });
    const int invalid_h = 9999;
    expect_throws<std::invalid_argument>(
        [&] { engine.step_requests(std::span<const int>(&invalid_h, 1), steps); });
    const int dup_handles[2] = {h1, h1};
    expect_throws<std::invalid_argument>(
        [&] { engine.step_requests(std::span<const int>(dup_handles, 2), steps); });

    const int active_handles[2] = {h1, h2};
    engine.step_requests(std::span<const int>(active_handles, 2), steps);
    SEPPIA_TEST_EQ(steps.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!steps[0].finished);
    engine.step_requests(std::span<const int>(active_handles, 2), steps);
    SEPPIA_TEST_CHECK(steps[0].finished && steps[1].finished);

    expect_throws<std::logic_error>(
        [&] { engine.step_requests(std::span<const int>(&h1, 1), steps); });

    engine.release_request(h1, false);
    engine.release_request(h2, false);
    SEPPIA_TEST_EQ(engine.active_slot_count(), 0);
    SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);
}

void test_continuous_batch_four_slots_interleaved_and_admission() {
    std::mutex step_mu;
    std::condition_variable step_cv;
    bool all_four_submitted = false;
    bool four_active = false;
    int step_budget = 0;
    int completed_four_way_steps = 0;
    bool open_gate = false;

    FakeConfig cfg;
    cfg.max_batch = 4;
    cfg.continuous_batch = true;
    cfg.chunk_tokens = 1;
    cfg.responder = [](const Prompt& p) {
        const int32_t tag = p.ids[0];
        std::vector<int32_t> seq;
        for (int i = 1; i <= 12; ++i) seq.push_back(tag * 100 + i);
        seq.push_back(999);
        return seq;
    };
    cfg.on_step = [&](std::span<const int> handles) {
        std::unique_lock lk(step_mu);
        if (handles.size() < 4 && !four_active) {
            step_cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return all_four_submitted; });
            return;
        }
        if (handles.size() == 4) {
            four_active = true;
            step_cv.notify_all();
        }
        step_cv.wait(lk, [&] { return open_gate || step_budget > 0; });
        if (!open_gate) {
            --step_budget;
            ++completed_four_way_steps;
            step_cv.notify_all();
        }
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 32, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 32, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 32, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 32, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(sched.submit(j4));
    {
        std::lock_guard lk(step_mu);
        all_four_submitted = true;
    }
    step_cv.notify_all();

    {
        std::unique_lock lk(step_mu);
        step_cv.wait(lk, [&] { return four_active; });
    }

    const SchedulerStats st_four = sched.stats();
    SEPPIA_TEST_CHECK(st_four.running);
    SEPPIA_TEST_EQ(st_four.running_slots, 4);
    SEPPIA_TEST_EQ(st_four.max_batch, 4);
    SEPPIA_TEST_EQ(st_four.waiting, 0);
    SEPPIA_TEST_EQ(st_four.max_queue, 2);
    SEPPIA_TEST_EQ(engine.live_stats().active_slots, 4);
    SEPPIA_TEST_EQ(engine.live_stats().max_batch, 4);

    auto j5 = std::make_shared<Job>(std::vector<int32_t>{5}, 32, Sampling{});
    auto j6 = std::make_shared<Job>(std::vector<int32_t>{6}, 32, Sampling{});
    auto j7 = std::make_shared<Job>(std::vector<int32_t>{7}, 32, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j5));
    SEPPIA_TEST_CHECK(sched.submit(j6));
    SEPPIA_TEST_CHECK(!sched.submit(j7));
    SEPPIA_TEST_EQ(sched.stats().waiting, 2);

    std::array<std::vector<int32_t>, 4> collected;
    const std::array<std::shared_ptr<Job>, 4> active_jobs = {j1, j2, j3, j4};
    for (std::size_t idx = 0; idx < 4; ++idx) {
        const JobBatch pre = active_jobs[idx]->take(std::chrono::milliseconds(0));
        SEPPIA_TEST_CHECK(!pre.end);
        collected[idx].insert(collected[idx].end(), pre.tokens.begin(), pre.tokens.end());
    }

    {
        std::lock_guard lk(step_mu);
        step_budget = 1;
    }
    step_cv.notify_all();
    {
        std::unique_lock lk(step_mu);
        step_cv.wait(lk, [&] { return completed_four_way_steps == 1; });
    }

    for (std::size_t idx = 0; idx < 4; ++idx) {
        const JobBatch b = active_jobs[idx]->take(std::chrono::seconds(2));
        SEPPIA_TEST_CHECK(!b.end);
        SEPPIA_TEST_EQ(b.tokens.size(), std::size_t{1});
        collected[idx].push_back(b.tokens[0]);
    }

    {
        std::lock_guard lk(step_mu);
        step_budget = 1;
    }
    step_cv.notify_all();
    {
        std::unique_lock lk(step_mu);
        step_cv.wait(lk, [&] { return completed_four_way_steps == 2; });
    }

    for (std::size_t idx = 0; idx < 4; ++idx) {
        const JobBatch b = active_jobs[idx]->take(std::chrono::seconds(2));
        SEPPIA_TEST_CHECK(!b.end);
        SEPPIA_TEST_EQ(b.tokens.size(), std::size_t{1});
        collected[idx].push_back(b.tokens[0]);
    }

    SEPPIA_TEST_EQ(completed_four_way_steps, 2);

    {
        std::lock_guard lk(step_mu);
        open_gate = true;
    }
    step_cv.notify_all();

    for (std::size_t idx = 0; idx < 4; ++idx) {
        const auto tail = drain_job(*active_jobs[idx]);
        collected[idx].insert(collected[idx].end(), tail.begin(), tail.end());
        SEPPIA_TEST_EQ(collected[idx].size(), std::size_t{13});
        SEPPIA_TEST_EQ(collected[idx].front(), static_cast<int32_t>((idx + 1) * 100 + 1));
        SEPPIA_TEST_EQ(collected[idx].back(), 999);
    }
    const auto out5 = drain_job(*j5);
    const auto out6 = drain_job(*j6);
    SEPPIA_TEST_EQ(out5.size(), std::size_t{13});
    SEPPIA_TEST_EQ(out6.size(), std::size_t{13});
    SEPPIA_TEST_EQ(out5[0], 501);
    SEPPIA_TEST_EQ(out6[0], 601);

    SEPPIA_TEST_EQ(engine.peak_active_slots(), 4);
    SEPPIA_TEST_EQ(engine.active_slot_count(), 0);
    SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);
    SEPPIA_TEST_CHECK(!sched.stats().running);
    SEPPIA_TEST_EQ(sched.stats().running_slots, 0);
    SEPPIA_TEST_EQ(sched.stats().waiting, 0);
}

void test_continuous_batch_mid_run_withdraw_and_failure_isolation() {
    FakeConfig cfg;
    cfg.max_batch = 4;
    cfg.continuous_batch = true;
    cfg.chunk_tokens = 1;
    cfg.token_delay_s = 0.008;
    cfg.responder = [](const Prompt& p) -> std::vector<int32_t> {
        const int32_t tag = p.ids[0];
        if (tag == 99) throw std::runtime_error("synthetic begin_request failure");
        std::vector<int32_t> seq;
        for (int i = 1; i <= 24; ++i) seq.push_back(tag * 100 + i);
        seq.push_back(999);
        return seq;
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 4);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 32, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 32, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 32, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 32, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(sched.submit(j4));

    int j2_received = 0;
    for (;;) {
        const JobBatch b = j2->take(std::chrono::milliseconds(200));
        j2_received += static_cast<int>(b.tokens.size());
        if (j2_received >= 3) sched.withdraw(j2);
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(j2_received >= 3 && j2_received < 25);
    SEPPIA_TEST_CHECK(j2->stats().has_value());
    SEPPIA_TEST_CHECK(j2->stats()->finish == FinishReason::cancelled);

    const auto out1 = drain_job(*j1);
    const auto out3 = drain_job(*j3);
    const auto out4 = drain_job(*j4);
    SEPPIA_TEST_EQ(out1.size(), std::size_t{25});
    SEPPIA_TEST_EQ(out3.size(), std::size_t{25});
    SEPPIA_TEST_EQ(out4.size(), std::size_t{25});
    SEPPIA_TEST_CHECK(j1->stats().has_value() && j1->stats()->finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(j3->stats().has_value() && j3->stats()->finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(j4->stats().has_value() && j4->stats()->finish == FinishReason::stop);

    auto bad_job = std::make_shared<Job>(std::vector<int32_t>{99}, 16, Sampling{});
    auto good_job = std::make_shared<Job>(std::vector<int32_t>{7}, 16, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(bad_job));
    SEPPIA_TEST_CHECK(sched.submit(good_job));

    std::optional<std::string> bad_err;
    const auto bad_out = drain_job(*bad_job, &bad_err);
    SEPPIA_TEST_CHECK(bad_out.empty());
    SEPPIA_TEST_CHECK(bad_err.has_value());
    SEPPIA_TEST_CHECK(bad_err->find("synthetic begin_request failure") != std::string::npos);

    const auto good_out = drain_job(*good_job);
    SEPPIA_TEST_EQ(good_out.size(), std::size_t{16});
    SEPPIA_TEST_CHECK(good_job->stats().has_value() && good_job->stats()->finish == FinishReason::length);
    SEPPIA_TEST_EQ(engine.active_slot_count(), 0);
    SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);
}

void test_rebase_epoch_fence_full_queue_cancel_and_budget() {
    {
        std::mutex step_mu;
        std::condition_variable step_cv;
        int steps_seen = 0;
        bool release_step2 = false;
        std::vector<int32_t> start_tags;

        FakeConfig cfg;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 2;
        cfg.responder = [&](const Prompt& p) -> std::vector<int32_t> {
            {
                std::lock_guard lk(step_mu);
                start_tags.push_back(p.ids[0]);
            }
            if (p.ids[0] == 1 && p.stable_prefix_tokens == 0) {
                return {101, 102, 103, 104, 105, 106, 107, 108, 999};
            }
            if (p.ids[0] == 1 && p.stable_prefix_tokens > 0) {
                return {201, 202, 203, 204, 205, 206, 999};
            }
            return {301, 302, 999};
        };
        cfg.on_step = [&](std::span<const int>) {
            std::unique_lock lk(step_mu);
            ++steps_seen;
            step_cv.notify_all();
            if (steps_seen == 2) {
                step_cv.wait(lk, [&] { return release_step2; });
            }
        };

        std::atomic<int> finished_cb_count{0};
        FakeEngine engine(std::move(cfg));
        Scheduler sched(
            engine, {999}, 1,
            [&](const Job&, const GenerateStats&, std::span<const int32_t>) {
                finished_cb_count.fetch_add(1, std::memory_order_relaxed);
            });

        auto j1 = std::make_shared<Job>(std::vector<int32_t>{1, 10}, 32, Sampling{},
                                        std::vector<PromptImage>{}, "prompt-1");
        auto j2 = std::make_shared<Job>(std::vector<int32_t>{2, 20}, 32, Sampling{},
                                        std::vector<PromptImage>{}, "prompt-2");
        const std::string orig_id = j1->id;
        SEPPIA_TEST_CHECK(sched.submit(j1));
        SEPPIA_TEST_CHECK(sched.submit(j2));
        SEPPIA_TEST_CHECK(!sched.submit(std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{})));

        {
            std::unique_lock lk(step_mu);
            step_cv.wait(lk, [&] { return steps_seen >= 2; });
        }

        const JobBatch first = j1->take(std::chrono::seconds(2));
        SEPPIA_TEST_EQ(first.tokens.size(), std::size_t{2});
        SEPPIA_TEST_EQ(first.tokens[0], 101);
        SEPPIA_TEST_EQ(first.tokens[1], 102);

        Sampling s_rec{};
        s_rec.seed = 42;
        SEPPIA_TEST_CHECK(j1->request_rebase(Job::Rebase{
            .prompt_ids = {1, 10, 101, 777},
            .stable_prefix_tokens = 2,
            .max_new_tokens = 4,
            .sampling = s_rec,
            .fallback_error = "reasoning_loop",
        }));

        {
            std::lock_guard lk(step_mu);
            release_step2 = true;
        }
        step_cv.notify_all();

        std::optional<std::string> err1;
        const auto post_rebase = drain_job(*j1, &err1);
        SEPPIA_TEST_CHECK(!err1.has_value());
        SEPPIA_TEST_EQ(j1->id, orig_id);
        SEPPIA_TEST_EQ(post_rebase.size(), std::size_t{4});
        SEPPIA_TEST_EQ(post_rebase[0], 201);
        SEPPIA_TEST_EQ(post_rebase[1], 202);
        SEPPIA_TEST_EQ(post_rebase[2], 203);
        SEPPIA_TEST_EQ(post_rebase[3], 204);
        SEPPIA_TEST_CHECK(j1->stats().has_value());
        SEPPIA_TEST_CHECK(j1->stats()->finish == FinishReason::length);
        SEPPIA_TEST_EQ(j1->reused_tokens(), 0);

        const auto out2 = drain_job(*j2);
        SEPPIA_TEST_EQ(out2.size(), std::size_t{3});
        SEPPIA_TEST_EQ(out2[0], 301);
        SEPPIA_TEST_EQ(finished_cb_count.load(), 1);

        const auto calls = engine.calls();
        SEPPIA_TEST_EQ(calls.size(), std::size_t{3});
        SEPPIA_TEST_EQ(calls[0].prompt_ids[0], 1);
        SEPPIA_TEST_EQ(calls[0].stable_prefix_tokens, 0);
        SEPPIA_TEST_EQ(calls[1].prompt_ids[0], 1);
        SEPPIA_TEST_EQ(calls[1].stable_prefix_tokens, 2);
        SEPPIA_TEST_EQ(calls[1].max_new_tokens, 4);
        SEPPIA_TEST_EQ(calls[2].prompt_ids[0], 2);
        SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);
    }

    {
        std::mutex step_mu;
        std::condition_variable step_cv;
        bool in_step1 = false;
        bool release_step1 = false;

        FakeConfig cfg;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 1;
        cfg.default_tokens = {10, 11, 12, 13, 14, 999};
        cfg.on_step = [&](std::span<const int>) {
            std::unique_lock lk(step_mu);
            in_step1 = true;
            step_cv.notify_all();
            step_cv.wait(lk, [&] { return release_step1; });
        };

        FakeEngine engine(std::move(cfg));
        Scheduler sched(engine, {999}, 0);
        auto j = std::make_shared<Job>(std::vector<int32_t>{5, 6}, 16, Sampling{});
        SEPPIA_TEST_CHECK(sched.submit(j));

        {
            std::unique_lock lk(step_mu);
            step_cv.wait(lk, [&] { return in_step1; });
        }

        SEPPIA_TEST_CHECK(j->request_rebase(Job::Rebase{
            .prompt_ids = {5, 6, 7},
            .stable_prefix_tokens = 2,
            .max_new_tokens = 8,
            .sampling = Sampling{},
            .fallback_error = "reasoning_loop",
        }));
        sched.withdraw(j);

        {
            std::lock_guard lk(step_mu);
            release_step1 = true;
        }
        step_cv.notify_all();

        (void)drain_job(*j);
        SEPPIA_TEST_EQ(engine.calls().size(), std::size_t{1});
        SEPPIA_TEST_CHECK(j->stats().has_value());
        SEPPIA_TEST_CHECK(j->stats()->finish == FinishReason::cancelled);
    }

    {
        std::mutex step_mu;
        std::condition_variable step_cv;
        bool in_step1 = false;
        bool release_step1 = false;

        FakeConfig cfg;
        cfg.max_batch = 1;
        cfg.continuous_batch = true;
        cfg.chunk_tokens = 1;
        cfg.responder = [](const Prompt& p) -> std::vector<int32_t> {
            if (p.stable_prefix_tokens > 0) throw std::runtime_error("forced rebase engine error");
            return {10, 11, 12, 999};
        };
        cfg.on_step = [&](std::span<const int>) {
            std::unique_lock lk(step_mu);
            in_step1 = true;
            step_cv.notify_all();
            step_cv.wait(lk, [&] { return release_step1; });
        };

        FakeEngine engine(std::move(cfg));
        Scheduler sched(engine, {999}, 0);
        auto j = std::make_shared<Job>(std::vector<int32_t>{7, 8}, 16, Sampling{});
        SEPPIA_TEST_CHECK(sched.submit(j));

        {
            std::unique_lock lk(step_mu);
            step_cv.wait(lk, [&] { return in_step1; });
        }

        SEPPIA_TEST_CHECK(j->request_rebase(Job::Rebase{
            .prompt_ids = {7, 8, 9},
            .stable_prefix_tokens = 2,
            .max_new_tokens = 8,
            .sampling = Sampling{},
            .fallback_error = "reasoning_loop",
        }));
        {
            std::lock_guard lk(step_mu);
            release_step1 = true;
        }
        step_cv.notify_all();

        std::optional<std::string> err;
        const auto toks = drain_job(*j, &err);
        SEPPIA_TEST_CHECK(toks.empty());
        SEPPIA_TEST_CHECK(err.has_value());
        SEPPIA_TEST_EQ(*err, std::string("reasoning_loop"));
        SEPPIA_TEST_EQ(engine.active_slot_count(), 0);
        SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);

        SEPPIA_TEST_CHECK(!j->request_rebase(Job::Rebase{
            .prompt_ids = {7, 8, 9},
            .stable_prefix_tokens = 2,
            .max_new_tokens = 8,
            .sampling = Sampling{},
            .fallback_error = "reasoning_loop",
        }));
    }
}

void test_sequential_run_job_rebase_parity() {
    FakeConfig cfg;
    cfg.max_batch = 1;
    cfg.continuous_batch = false;
    cfg.chunk_tokens = 1;
    cfg.token_delay_s = 0.008;
    cfg.responder = [](const Prompt& p) -> std::vector<int32_t> {
        if (p.stable_prefix_tokens > 0) {
            return {501, 502, 503, 999};
        }
        return {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 999};
    };

    std::atomic<int> finished_cb_count{0};
    FakeEngine engine(std::move(cfg));
    Scheduler sched(
        engine, {999}, 1,
        [&](const Job&, const GenerateStats&, std::span<const int32_t>) {
            finished_cb_count.fetch_add(1, std::memory_order_relaxed);
        });

    auto job = std::make_shared<Job>(std::vector<int32_t>{4, 5}, 32, Sampling{},
                                     std::vector<PromptImage>{}, "seq-prompt");
    SEPPIA_TEST_CHECK(sched.submit(job));

    const JobBatch b1 = job->take(std::chrono::seconds(2));
    SEPPIA_TEST_CHECK(!b1.tokens.empty() && !b1.end);
    SEPPIA_TEST_EQ(b1.tokens[0], 11);

    SEPPIA_TEST_CHECK(job->request_rebase(Job::Rebase{
        .prompt_ids = {4, 5, 11, 888},
        .stable_prefix_tokens = 2,
        .max_new_tokens = 10,
        .sampling = Sampling{},
        .fallback_error = "reasoning_loop",
    }));

    std::optional<std::string> err;
    const auto post = drain_job(*job, &err);
    SEPPIA_TEST_CHECK(!err.has_value());
    SEPPIA_TEST_EQ(post.size(), std::size_t{4});
    SEPPIA_TEST_EQ(post[0], 501);
    SEPPIA_TEST_EQ(post[1], 502);
    SEPPIA_TEST_EQ(post[2], 503);
    SEPPIA_TEST_EQ(post[3], 999);
    SEPPIA_TEST_EQ(finished_cb_count.load(), 0);
    SEPPIA_TEST_EQ(job->reused_tokens(), 0);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    SEPPIA_TEST_EQ(calls[0].stable_prefix_tokens, 0);
    SEPPIA_TEST_EQ(calls[1].stable_prefix_tokens, 2);

    {
        FakeConfig stop_cfg;
        stop_cfg.max_batch = 1;
        stop_cfg.continuous_batch = false;
        stop_cfg.chunk_tokens = 1;
        stop_cfg.token_delay_s = 0.005;
        stop_cfg.default_tokens = {31, 32, 999};

        std::atomic<int> stop_finished_cb{0};
        FakeEngine stop_engine(std::move(stop_cfg));
        Scheduler stop_sched(
            stop_engine, {999}, 1,
            [&](const Job&, const GenerateStats&, std::span<const int32_t>) {
                stop_finished_cb.fetch_add(1, std::memory_order_relaxed);
            });

        auto stop_job = std::make_shared<Job>(std::vector<int32_t>{8, 9}, 16, Sampling{},
                                              std::vector<PromptImage>{}, "seq-stop-prompt");
        SEPPIA_TEST_CHECK(stop_sched.submit(stop_job));

        std::vector<int32_t> seen;
        for (;;) {
            const JobBatch b = stop_job->take(std::chrono::seconds(2));
            for (const int32_t tok : b.tokens) {
                seen.push_back(tok);
                if (tok == 999) stop_job->stop();
            }
            if (b.end) break;
        }
        SEPPIA_TEST_EQ(seen.size(), std::size_t{3});
        SEPPIA_TEST_EQ(seen.back(), 999);
        SEPPIA_TEST_EQ(stop_finished_cb.load(), 1);
    }
}

void test_concurrent_close_race_free() {
    class StartGate {
      public:
        explicit StartGate(int target) : target_(target) {}
        void arrive_and_wait() {
            std::unique_lock lk(mu_);
            if (++arrived_ >= target_) {
                cv_.notify_all();
                return;
            }
            cv_.wait(lk, [&] { return arrived_ >= target_; });
        }

      private:
        const int target_;
        int arrived_ = 0;
        std::mutex mu_;
        std::condition_variable cv_;
    };

    for (const bool continuous : {false, true}) {
        for (int round = 0; round < 8; ++round) {
            FakeConfig cfg;
            cfg.max_batch = continuous ? 4 : 1;
            cfg.continuous_batch = continuous;
            cfg.chunk_tokens = 1;
            cfg.token_delay_s = 0.002;
            cfg.default_tokens.assign(30, 77);
            FakeEngine engine(std::move(cfg));
            Scheduler sched(engine, {}, 8);

            std::vector<std::shared_ptr<Job>> jobs;
            jobs.reserve(6);
            for (int i = 0; i < 6; ++i) {
                auto job = std::make_shared<Job>(std::vector<int32_t>{i + 1, round + 1}, 30,
                                                 Sampling{});
                SEPPIA_TEST_CHECK(sched.submit(job));
                jobs.push_back(std::move(job));
            }

            constexpr int k_closers = 4;
            StartGate gate(k_closers);
            std::vector<std::thread> closers;
            closers.reserve(k_closers);
            for (int c = 0; c < k_closers; ++c) {
                closers.emplace_back([&] {
                    gate.arrive_and_wait();
                    sched.close();
                });
            }
            for (std::thread& th : closers) th.join();

            for (const auto& job : jobs) {
                (void)drain_job(*job);
            }
            SEPPIA_TEST_EQ(engine.active_slot_count(), 0);
            SEPPIA_TEST_EQ(engine.release_contract_violations(), 0);
        }
    }
}

}

int main() {
    return seppia::test::run("engine_scheduler", [] {
        test_zero_copy_prompt_move();
        test_fifo_and_bounded_queue();
        test_mid_run_cancel_token();
        test_close_fails_waiting_jobs();
        test_reused_tokens_atomic_publication();
        test_finish_reason_separation();
        test_fake_engine_continuous_contracts();
        test_continuous_batch_four_slots_interleaved_and_admission();
        test_continuous_batch_mid_run_withdraw_and_failure_isolation();
        test_rebase_epoch_fence_full_queue_cancel_and_budget();
        test_sequential_run_job_rebase_parity();
        test_concurrent_close_race_free();
    });
}
