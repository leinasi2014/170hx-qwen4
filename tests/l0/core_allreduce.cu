#include "core/cuda/allreduce.h"
#include "core/cuda/allreduce_device.cuh"
#include "core/cuda/check.h"
#include "core/cuda/graph.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/convert.h"
#include "core/host/perf.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace seppia;
namespace cu = seppia::cuda;

namespace {

constexpr int k_hidden = 2048;
constexpr uint32_t k_state_words = 16;

struct Args {
    std::string mode = "correct";
    std::string backend = "both";
    int dev_a = 0;
    int dev_b = 1;
    int rows = 1;
    int chain = 80;
    int batch = 50;
    long long min_ars = 200000;
    double min_secs = 0.0;
    bool use_graph = true;
    std::vector<int> sizes;
};

class DeviceScope {
  public:
    explicit DeviceScope(int dev) {
        CUDA_CHECK(cudaGetDevice(&prev_));
        CUDA_CHECK(cudaSetDevice(dev));
    }
    ~DeviceScope() noexcept { (void)cudaSetDevice(prev_); }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

  private:
    int prev_ = 0;
};

double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

__device__ __forceinline__ float pattern(uint32_t rank, uint32_t ep, uint32_t k, uint32_t i) {
    uint32_t h = i * 2654435761u ^ (ep * 40503u + k * 9973u + rank * 7919u + 12345u);
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return static_cast<float>(static_cast<int>(h & 2047u) - 1024) * (1.0f / 128.0f);
}

__global__ void gen_kernel(uint16_t* buf, uint32_t n, uint32_t rank, const uint32_t* state,
                           uint32_t k) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __nv_bfloat16 v = __float2bfloat16_rn(pattern(rank, state[0], k, i));
    buf[i] = *reinterpret_cast<const uint16_t*>(&v);
}

__global__ void verify_kernel(const uint16_t* out, uint32_t n, uint32_t* state, uint32_t k) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t ep = state[0];
    const float a = __bfloat162float(__float2bfloat16_rn(pattern(0, ep, k, i)));
    const float b = __bfloat162float(__float2bfloat16_rn(pattern(1, ep, k, i)));
    const __nv_bfloat16 e = __float2bfloat16_rn(a + b);
    const uint16_t want = *reinterpret_cast<const uint16_t*>(&e);
    if (out[i] != want && atomicAdd(&state[1], 1u) == 0u) {
        state[2] = i;
        state[3] = out[i];
        state[4] = want;
        state[5] = k;
        state[6] = ep;
    }
}

__global__ void bump_kernel(uint32_t* state) { state[0] += 1u; }

template <bool k_volatile_recv>
__global__ void fused_device_allreduce_test_kernel(const cu::AllReduce2RankView v,
                                                   const uint4* __restrict__ in, uint4* out,
                                                   uint32_t rows) {
    __shared__ uint32_t s_code;
    const uint32_t block = blockIdx.x;
    const uint32_t t = threadIdx.x;
    auto* local = cu::allreduce2_local(v);
    if (t == 0) s_code = cu::ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->ctr[block][0] + 1u;
    const uint32_t slot = seq & 1u;
    const std::size_t idx =
        static_cast<std::size_t>(block) * cu::k_allreduce_threads + static_cast<std::size_t>(t);
    const uint4 me = in[idx];
    cu::allreduce2_push_u4(v, slot, idx, me);
    __syncthreads();
    if (t == 0) s_code = cu::allreduce2_signal_and_wait(v, block, slot, seq, rows);
    __syncthreads();
    if (s_code != 0u) return;

    const uint4 peer = cu::allreduce2_pull_u4<k_volatile_recv>(v, slot, idx);
    out[idx] = cu::ar_add_bf16x8(me, peer);
    if (t == 0) local->ctr[block][0] = seq;
}

struct Rank {
    int dev = 0;
    int index = 0;
    cu::OwnedStream stream;
    cu::DeviceBuffer in;
    cu::DeviceBuffer out;
    cu::DeviceBuffer state;

    void init(int device, int rank_index, int max_rows) {
        dev = device;
        index = rank_index;
        DeviceScope scope(dev);
        stream = cu::OwnedStream::create();
        const std::size_t bytes = static_cast<std::size_t>(max_rows) * k_hidden * 2;
        in = cu::DeviceBuffer(bytes);
        out = cu::DeviceBuffer(bytes);
        state = cu::DeviceBuffer(k_state_words * sizeof(uint32_t));
        CUDA_CHECK(cudaMemset(in.data(), 0, bytes));
        CUDA_CHECK(cudaMemset(out.data(), 0, bytes));
        CUDA_CHECK(cudaMemset(state.data(), 0, k_state_words * sizeof(uint32_t)));
        cu::sync_setup(nullptr);
    }

    uint16_t* in_ptr() const { return static_cast<uint16_t*>(in.data()); }
    uint16_t* out_ptr() const { return static_cast<uint16_t*>(out.data()); }
    uint32_t* state_ptr() const { return static_cast<uint32_t*>(state.data()); }

    void upload(const std::vector<uint16_t>& host) {
        DeviceScope scope(dev);
        CUDA_CHECK(cudaMemcpyAsync(in.data(), host.data(), host.size() * 2, cudaMemcpyHostToDevice, stream.get()));
        cu::sync_download(stream.get());
    }

    std::vector<uint16_t> download(std::size_t elems, bool from_in = false) const {
        DeviceScope scope(dev);
        std::vector<uint16_t> host(elems);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), from_in ? in.data() : out.data(), elems * 2,
                                   cudaMemcpyDeviceToHost, stream.get()));
        cu::sync_download(stream.get());
        return host;
    }

    std::vector<uint32_t> read_state() const {
        DeviceScope scope(dev);
        std::vector<uint32_t> s(k_state_words);
        CUDA_CHECK(cudaMemcpy(s.data(), state.data(), s.size() * 4, cudaMemcpyDeviceToHost));
        return s;
    }

    void sync() const {
        DeviceScope scope(dev);
        cu::sync_download(stream.get());
    }
};

std::vector<uint16_t> random_bf16(std::mt19937_64& rng, std::size_t n) {
    std::uniform_real_distribution<float> mant(-10.0f, 10.0f);
    std::uniform_int_distribution<int> ex(-4, 4);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(std::ldexp(mant(rng), ex(rng)));
    return v;
}

std::vector<uint16_t> reference_sum(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    std::vector<uint16_t> r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    return r;
}

std::size_t count_mismatch(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    std::size_t bad = 0;
    std::size_t shown = 0;
    std::vector<std::size_t> per_chunk(64, 0);
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i]) continue;
        ++bad;
        ++per_chunk[std::min<std::size_t>(63, i / 4096)];
        if (shown++ < 4) std::fprintf(stderr, "    mismatch idx=%zu got=0x%04x want=0x%04x\n", i, got[i], want[i]);
    }
    if (bad != 0) {
        for (std::size_t c = 0; c < per_chunk.size(); ++c) {
            if (per_chunk[c] != 0) std::fprintf(stderr, "    chunk(4096 elems) %zu: %zu bad\n", c, per_chunk[c]);
        }
    }
    return bad;
}

std::vector<cu::AllReduceBackend> backends_for(const Args& a) {
    if (a.backend == "p2p") return {cu::AllReduceBackend::direct_p2p};
    if (a.backend == "bounce") return {cu::AllReduceBackend::host_bounce};
    return {cu::AllReduceBackend::direct_p2p, cu::AllReduceBackend::host_bounce};
}

cu::AllReduce2 make_ar(const Args& a, cu::AllReduceBackend backend, int max_rows,
                       uint64_t timeout_ns = cu::k_allreduce_timeout_ns) {
    cu::AllReduceOptions opt;
    opt.max_rows = max_rows;
    opt.hidden = k_hidden;
    opt.backend = backend;
    opt.allow_fallback = false;
    opt.timeout_ns = timeout_ns;
    cu::AllReduce2 ar = cu::AllReduce2::create(a.dev_a, a.dev_b, opt);
    SEPPIA_TEST_EQ(ar.backend(), backend);
    return ar;
}

void launch_pair(const cu::AllReduce2& ar, Rank& r0, Rank& r1, int rows0, int rows1, bool in_place) {
    {
        DeviceScope s(r0.dev);
        ar.enqueue(0, r0.in_ptr(), in_place ? r0.in_ptr() : r0.out_ptr(), rows0, r0.stream.get());
    }
    {
        DeviceScope s(r1.dev);
        ar.enqueue(1, r1.in_ptr(), in_place ? r1.in_ptr() : r1.out_ptr(), rows1, r1.stream.get());
    }
}

void run_correct(const Args& a, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 1024;
    cu::AllReduce2 ar = make_ar(a, backend, k_max_rows);
    Rank r0, r1;
    r0.init(a.dev_a, 0, k_max_rows);
    r1.init(a.dev_b, 1, k_max_rows);
    std::mt19937_64 rng(0x5eed1234ull);
    const int plan[] = {1, 4, 8, 1024, 1, 2, 3, 16, 7, 1024, 8, 1, 1, 64, 512, 4};
    int round = 0;
    for (const int rows : plan) {
        for (const bool in_place : {false, true}) {
            const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
            std::vector<uint16_t> ha = random_bf16(rng, n);
            std::vector<uint16_t> hb = random_bf16(rng, n);
            r0.upload(ha);
            r1.upload(hb);
            launch_pair(ar, r0, r1, rows, rows, in_place);
            r0.sync();
            r1.sync();
            ar.check();
            const std::vector<uint16_t> want = reference_sum(ha, hb);
            const std::size_t bad0 = count_mismatch(r0.download(n, in_place), want);
            const std::size_t bad1 = count_mismatch(r1.download(n, in_place), want);
            if (bad0 != 0) {
                const auto g0 = r0.download(n, in_place);
                int shown = 0;
                for (std::size_t i = 0; i < n && shown < 6; ++i) {
                    if (g0[i] == want[i]) continue;
                    std::fprintf(stderr, "    DBG i=%zu a=%g b=%g got=%g want=%g (got==a? %d)\n", i, bf16_to_f32(ha[i]), bf16_to_f32(hb[i]), bf16_to_f32(g0[i]), bf16_to_f32(want[i]), int(g0[i] == ha[i]));
                    ++shown;
                }
            }
            std::printf("  correct backend=%s rows=%4d bytes=%8zu in_place=%d mismatch r0=%zu r1=%zu\n",
                        cu::name(backend), rows, n * 2, in_place ? 1 : 0, bad0, bad1);
            SEPPIA_TEST_EQ(bad0, std::size_t{0});
            SEPPIA_TEST_EQ(bad1, std::size_t{0});
            ++round;
        }
    }
    std::printf("  correct backend=%s: %d rounds exact vs CPU FP32-accumulate reference\n",
                cu::name(backend), round);
}

void run_device_view_interleave(const Args& a, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 32;
    cu::AllReduce2 ar = make_ar(a, backend, k_max_rows);
    SEPPIA_TEST_EQ(ar.is_p2p(), backend == cu::AllReduceBackend::direct_p2p);
    const cu::AllReduce2RankView v0 = ar.rank_view(0);
    const cu::AllReduce2RankView v1 = ar.rank_view(1);
    SEPPIA_TEST_EQ(v0.rank, 0u);
    SEPPIA_TEST_EQ(v1.rank, 1u);
    SEPPIA_TEST_CHECK(v0.data_me != nullptr && v0.data_peer != nullptr && v0.local != nullptr);
    SEPPIA_TEST_CHECK(v1.data_me != nullptr && v1.data_peer != nullptr && v1.local != nullptr);

    Rank r0, r1;
    r0.init(a.dev_a, 0, k_max_rows);
    r1.init(a.dev_b, 1, k_max_rows);
    std::mt19937_64 rng(0x1234abcdull);
    const bool use_volatile = !ar.is_p2p();
    const int plan[] = {1, 4, 8, 2, 7, 1, 8, 3};
    int step = 0;
    for (const int rows : plan) {
        const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
        const std::vector<uint16_t> ha = random_bf16(rng, n);
        const std::vector<uint16_t> hb = random_bf16(rng, n);
        r0.upload(ha);
        r1.upload(hb);
        const bool use_fused = (step & 1) == 0;
        if (use_fused) {
            auto launch = [&](int rank, const cu::AllReduce2RankView& v, Rank& r) {
                (void)rank;
                DeviceScope s(r.dev);
                if (use_volatile) {
                    fused_device_allreduce_test_kernel<true>
                        <<<static_cast<unsigned>(rows), cu::k_allreduce_threads, 0,
                           r.stream.get()>>>(v, reinterpret_cast<const uint4*>(r.in_ptr()),
                                             reinterpret_cast<uint4*>(r.out_ptr()),
                                             static_cast<uint32_t>(rows));
                } else {
                    fused_device_allreduce_test_kernel<false>
                        <<<static_cast<unsigned>(rows), cu::k_allreduce_threads, 0,
                           r.stream.get()>>>(v, reinterpret_cast<const uint4*>(r.in_ptr()),
                                             reinterpret_cast<uint4*>(r.out_ptr()),
                                             static_cast<uint32_t>(rows));
                }
                CUDA_CHECK(cudaGetLastError());
            };
            launch(0, v0, r0);
            launch(1, v1, r1);
        } else {
            launch_pair(ar, r0, r1, rows, rows, false);
        }
        r0.sync();
        r1.sync();
        ar.check();
        const std::vector<uint16_t> want = reference_sum(ha, hb);
        SEPPIA_TEST_EQ(count_mismatch(r0.download(n, false), want), std::size_t{0});
        SEPPIA_TEST_EQ(count_mismatch(r1.download(n, false), want), std::size_t{0});
        ++step;
    }
    std::printf("  device_view_interleave backend=%s: %d rounds exact\n", cu::name(backend), step);
}

void run_small_mailbox(const Args& a, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 16;
    cu::AllReduce2 ar = make_ar(a, backend, k_max_rows);
    Rank r0, r1;
    r0.init(a.dev_a, 0, k_max_rows);
    r1.init(a.dev_b, 1, k_max_rows);

    cu::DeviceBuffer buf0, buf1;
    {
        DeviceScope s(r0.dev);
        buf0 = cu::DeviceBuffer(cu::k_allreduce_small_max_bytes);
    }
    {
        DeviceScope s(r1.dev);
        buf1 = cu::DeviceBuffer(cu::k_allreduce_small_max_bytes);
    }

    std::mt19937_64 rng(0x7777cafeull);
    const std::size_t sizes[] = {4, 8, 12, 16, 64, 128, 896, 4096, 28672, 65536};
    for (const std::size_t bytes : sizes) {
        const std::size_t n_u32 = bytes / sizeof(uint32_t);
        std::vector<uint32_t> src(n_u32);
        for (uint32_t& x : src) x = static_cast<uint32_t>(rng());
        std::vector<uint32_t> dst(n_u32, 0u);

        {
            DeviceScope s(r0.dev);
            CUDA_CHECK(cudaMemcpyAsync(buf0.data(), src.data(), bytes, cudaMemcpyHostToDevice,
                                       r0.stream.get()));
            ar.broadcast_from_rank0(0, buf0.data(), nullptr, bytes, r0.stream.get());
        }
        {
            DeviceScope s(r1.dev);
            CUDA_CHECK(cudaMemsetAsync(buf1.data(), 0, bytes, r1.stream.get()));
            ar.broadcast_from_rank0(1, nullptr, buf1.data(), bytes, r1.stream.get());
        }
        r0.sync();
        r1.sync();
        ar.check();
        {
            DeviceScope s(r1.dev);
            CUDA_CHECK(cudaMemcpy(dst.data(), buf1.data(), bytes, cudaMemcpyDeviceToHost));
        }
        SEPPIA_TEST_CHECK(dst == src);

        for (uint32_t& x : src) x ^= 0xA5A55A5Au;
        {
            DeviceScope s(r1.dev);
            CUDA_CHECK(cudaMemcpyAsync(buf1.data(), src.data(), bytes, cudaMemcpyHostToDevice,
                                       r1.stream.get()));
            ar.gather_to_rank0(1, buf1.data(), nullptr, bytes, r1.stream.get());
        }
        {
            DeviceScope s(r0.dev);
            CUDA_CHECK(cudaMemsetAsync(buf0.data(), 0, bytes, r0.stream.get()));
            ar.gather_to_rank0(0, nullptr, buf0.data(), bytes, r0.stream.get());
        }
        r0.sync();
        r1.sync();
        ar.check();
        {
            DeviceScope s(r0.dev);
            CUDA_CHECK(cudaMemcpy(dst.data(), buf0.data(), bytes, cudaMemcpyDeviceToHost));
        }
        SEPPIA_TEST_CHECK(dst == src);
    }

    constexpr std::size_t k_burst_bytes = 1024;
    constexpr int k_burst_ops = 12;
    constexpr int k_replays = 100;
    cu::Graph g0, g1;
    {
        DeviceScope s(r0.dev);
        g0.capture(r0.stream.get(), [&] {
            for (int i = 0; i < k_burst_ops; ++i) {
                ar.broadcast_from_rank0(0, buf0.data(), nullptr, k_burst_bytes, r0.stream.get());
                ar.gather_to_rank0(0, nullptr, buf0.data(), k_burst_bytes, r0.stream.get());
            }
        });
        g0.instantiate(r0.stream.get());
    }
    {
        DeviceScope s(r1.dev);
        g1.capture(r1.stream.get(), [&] {
            for (int i = 0; i < k_burst_ops; ++i) {
                ar.broadcast_from_rank0(1, nullptr, buf1.data(), k_burst_bytes, r1.stream.get());
                ar.gather_to_rank0(1, buf1.data(), nullptr, k_burst_bytes, r1.stream.get());
            }
        });
        g1.instantiate(r1.stream.get());
    }
    std::vector<uint32_t> pattern(k_burst_bytes / sizeof(uint32_t));
    for (uint32_t& x : pattern) x = static_cast<uint32_t>(rng());
    {
        DeviceScope s(r0.dev);
        CUDA_CHECK(cudaMemcpy(buf0.data(), pattern.data(), k_burst_bytes, cudaMemcpyHostToDevice));
    }
    for (int rep = 0; rep < k_replays; ++rep) {
        {
            DeviceScope s(r0.dev);
            g0.launch(r0.stream.get());
        }
        {
            DeviceScope s(r1.dev);
            g1.launch(r1.stream.get());
        }
    }
    r0.sync();
    r1.sync();
    ar.check();
    std::vector<uint32_t> got(pattern.size(), 0u);
    {
        DeviceScope s(r0.dev);
        CUDA_CHECK(cudaMemcpy(got.data(), buf0.data(), k_burst_bytes, cudaMemcpyDeviceToHost));
    }
    SEPPIA_TEST_CHECK(got == pattern);
    std::printf("  small_mailbox backend=%s: 10 sizes + %d graph roundtrips exact\n",
                cu::name(backend), k_burst_ops * k_replays);
}

void run_jitter(const Args& a, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 64;
    constexpr int k_rounds = 200;
    cu::AllReduce2 ar = make_ar(a, backend, k_max_rows);
    Rank rank[2];
    rank[0].init(a.dev_a, 0, k_max_rows);
    rank[1].init(a.dev_b, 1, k_max_rows);
    std::atomic<long long> bad{0};
    std::barrier sync_point(2);
    auto body = [&](int r) {
        std::mt19937_64 rng(777 + r);
        std::mt19937_64 shared(4242);
        DeviceScope scope(rank[r].dev);
        for (int k = 0; k < k_rounds; ++k) {
            const int rows = 1 + static_cast<int>(shared() % 8);
            const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
            std::mt19937_64 data_a(1000 + k), data_b(2000 + k);
            const std::vector<uint16_t> ha = random_bf16(data_a, n);
            const std::vector<uint16_t> hb = random_bf16(data_b, n);
            rank[r].upload((r == 0 ? ha : hb));
            sync_point.arrive_and_wait();
            if (rng() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
            ar.enqueue(r, rank[r].in_ptr(), rank[r].out_ptr(), rows, rank[r].stream.get());
            cu::sync_download(rank[r].stream.get());
            const std::vector<uint16_t> got = rank[r].download(n);
            bad += static_cast<long long>(count_mismatch(got, reference_sum(ha, hb)));
            sync_point.arrive_and_wait();
        }
    };
    std::thread t0(body, 0), t1(body, 1);
    t0.join();
    t1.join();
    ar.check();
    std::printf("  jitter backend=%s: %d rounds with random per-rank host launch skew, mismatches=%lld\n",
                cu::name(backend), k_rounds, bad.load());
    SEPPIA_TEST_EQ(bad.load(), 0ll);
}

void run_notes() {
    perf::state().reset();
    Args a;
    cu::AllReduceOptions opt;
    opt.max_rows = 1;
    opt.backend = cu::AllReduceBackend::host_bounce;
    cu::AllReduce2 ar = cu::AllReduce2::create(a.dev_a, a.dev_b, opt);
    SEPPIA_TEST_EQ(ar.backend(), cu::AllReduceBackend::host_bounce);
    std::lock_guard<std::mutex> lock(perf::state().notes_mu);
    SEPPIA_TEST_EQ(perf::state().notes.count("allreduce_host_bounce"), std::size_t{1});
}

void run_validation(const Args& a) {
    cu::AllReduceOptions opt;
    opt.max_rows = 8;
    SEPPIA_TEST_THROWS(cu::AllReduce2::create(a.dev_a, a.dev_a, opt), std::invalid_argument);
    SEPPIA_TEST_THROWS(cu::AllReduce2::create(a.dev_a, 99, opt), std::invalid_argument);
    opt.max_rows = 0;
    SEPPIA_TEST_THROWS(cu::AllReduce2::create(a.dev_a, a.dev_b, opt), std::invalid_argument);
    opt.max_rows = 8;
    opt.hidden = 12;
    SEPPIA_TEST_THROWS(cu::AllReduce2::create(a.dev_a, a.dev_b, opt), std::invalid_argument);
    opt.hidden = k_hidden;
    cu::AllReduce2 ar = cu::AllReduce2::create(a.dev_a, a.dev_b, opt);
    Rank r0;
    r0.init(a.dev_a, 0, 8);
    DeviceScope s(a.dev_a);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 9, r0.stream.get()), std::invalid_argument);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 0, r0.stream.get()), std::invalid_argument);
    SEPPIA_TEST_THROWS(ar.enqueue(2, r0.in_ptr(), r0.out_ptr(), 1, r0.stream.get()), std::out_of_range);
    SEPPIA_TEST_THROWS(ar.enqueue(0, nullptr, r0.out_ptr(), 1, r0.stream.get()), std::invalid_argument);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr() + 1, r0.out_ptr(), 1, r0.stream.get()), std::invalid_argument);
    std::printf("  validation: invalid arguments rejected\n");
}

void expect_fault(const cu::AllReduce2& ar, cu::AllReduceFault want, const char* what) {
    const cu::AllReduceReport r = ar.poll();
    std::printf("  %s: poll -> %s rank=%d block=%d want_seq=%u seen=%u rows=%u\n", what,
                cu::name(r.code), r.rank, r.block, r.want_seq, r.seen_seq, r.rows);
    SEPPIA_TEST_EQ(r.code, want);
    SEPPIA_TEST_THROWS(ar.check(), std::runtime_error);
}

void run_timeout(const Args& a, cu::AllReduceBackend backend) {
    constexpr uint64_t k_timeout_ns = 150'000'000ull;
    constexpr double k_bound_s = 3.0;
    cu::AllReduce2 ar = make_ar(a, backend, 16, k_timeout_ns);
    Rank r0, r1;
    r0.init(a.dev_a, 0, 16);
    r1.init(a.dev_b, 1, 16);

    const double t0 = now_us();
    {
        DeviceScope s(r0.dev);
        ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 1, r0.stream.get());
    }
    r0.sync();
    const double hang_s = (now_us() - t0) / 1e6;
    std::printf("  timeout backend=%s: peer never launched; rank0 stream returned after %.3fs\n",
                cu::name(backend), hang_s);
    SEPPIA_TEST_CHECK(hang_s < k_bound_s);
    SEPPIA_TEST_CHECK(hang_s >= 0.1);
    expect_fault(ar, cu::AllReduceFault::timeout, "missing peer flag");
    SEPPIA_TEST_EQ(ar.poll().rank, 0);

    const double t1 = now_us();
    {
        DeviceScope s(r0.dev);
        ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 1, r0.stream.get());
    }
    r0.sync();
    const double fast_ms = (now_us() - t1) / 1e3;
    std::printf("  timeout backend=%s: queued AR after fault bails out in %.3f ms\n", cu::name(backend), fast_ms);
    SEPPIA_TEST_CHECK(fast_ms < 50.0);

    {
        DeviceScope s(r1.dev);
        ar.enqueue(1, r1.in_ptr(), r1.out_ptr(), 1, r1.stream.get());
    }
    const double t2 = now_us();
    r1.sync();
    const double abort_ms = (now_us() - t2) / 1e3;
    std::printf("  timeout backend=%s: late peer observes abort in %.3f ms\n", cu::name(backend), abort_ms);
    SEPPIA_TEST_CHECK(abort_ms < 100.0);
    SEPPIA_TEST_EQ(ar.poll().code, cu::AllReduceFault::timeout);

    ar.recover();
    SEPPIA_TEST_CHECK(ar.poll().ok());
    std::mt19937_64 rng(99);
    const std::size_t n = k_hidden;
    const auto ha = random_bf16(rng, n);
    const auto hb = random_bf16(rng, n);
    r0.upload(ha);
    r1.upload(hb);
    launch_pair(ar, r0, r1, 1, 1, false);
    r0.sync();
    r1.sync();
    ar.check();
    SEPPIA_TEST_EQ(count_mismatch(r0.download(n), reference_sum(ha, hb)), std::size_t{0});
    std::printf("  timeout backend=%s: recover() restores a correct all-reduce\n", cu::name(backend));

    launch_pair(ar, r0, r1, 4, 8, false);
    r0.sync();
    r1.sync();
    expect_fault(ar, cu::AllReduceFault::shape_mismatch, "rows 4 vs 8");
    ar.recover();
    launch_pair(ar, r0, r1, 1, 1, false);
    r0.sync();
    r1.sync();
    ar.check();
    std::printf("  timeout backend=%s: shape mismatch detected, recovered\n", cu::name(backend));
}

struct StabResult {
    long long ars = 0;
    double secs = 0.0;
    long long errors = 0;
    bool fault = false;
};

void issue_chain(const cu::AllReduce2& ar, Rank& r, int rows, int chain) {
    const uint32_t n = static_cast<uint32_t>(rows) * k_hidden;
    const unsigned blocks = (n + 255) / 256;
    for (int k = 0; k < chain; ++k) {
        gen_kernel<<<blocks, 256, 0, r.stream.get()>>>(r.in_ptr(), n, static_cast<uint32_t>(r.index), r.state_ptr(), static_cast<uint32_t>(k));
        ar.enqueue(r.index, r.in_ptr(), r.out_ptr(), rows, r.stream.get());
        verify_kernel<<<blocks, 256, 0, r.stream.get()>>>(r.out_ptr(), n, r.state_ptr(), static_cast<uint32_t>(k));
    }
    bump_kernel<<<1, 1, 0, r.stream.get()>>>(r.state_ptr());
    CUDA_CHECK(cudaGetLastError());
}

StabResult run_stab(const Args& a, cu::AllReduceBackend backend) {
    cu::AllReduce2 ar = make_ar(a, backend, std::max(a.rows, 1));
    Rank rank[2];
    rank[0].init(a.dev_a, 0, a.rows);
    rank[1].init(a.dev_b, 1, a.rows);
    const long long ars_per_batch = static_cast<long long>(a.batch) * a.chain;
    std::atomic<long long> total{0};
    std::atomic<bool> stop{false};
    std::atomic<long long> errors{0};
    const double t_start = now_us();
    double t_progress = t_start;
    auto decide = [&]() noexcept {
        total += ars_per_batch;
        const double el = (now_us() - t_start) / 1e6;
        if (!ar.poll().ok() || errors.load() != 0) stop = true;
        if (total.load() >= a.min_ars && el >= a.min_secs) stop = true;
        if (now_us() - t_progress > 10e6) {
            t_progress = now_us();
            std::printf("  [progress] t=%.0fs ARs=%lld (%.2f us/AR) errors=%lld\n", el, total.load(),
                        el * 1e6 / static_cast<double>(total.load()), errors.load());
            std::fflush(stdout);
        }
    };
    std::barrier batch_barrier(2, decide);
    auto body = [&](int r) {
        Rank& me = rank[r];
        DeviceScope scope(me.dev);
        cu::Graph graph;
        if (a.use_graph) {
            graph.capture(me.stream.get(), [&] { issue_chain(ar, me, a.rows, a.chain); });
            graph.instantiate();
        }
        while (!stop.load()) {
            for (int b = 0; b < a.batch; ++b) {
                if (a.use_graph) graph.launch(me.stream.get());
                else issue_chain(ar, me, a.rows, a.chain);
            }
            cu::sync_download(me.stream.get());
            const std::vector<uint32_t> st = me.read_state();
            if (st[1] != 0) {
                errors += st[1];
                std::fprintf(stderr, "  rank %d MISMATCH count=%u first idx=%u got=0x%04x want=0x%04x k=%u ep=%u\n", r, st[1], st[2], st[3], st[4], st[5], st[6]);
            }
            batch_barrier.arrive_and_wait();
        }
    };
    std::thread t0(body, 0), t1(body, 1);
    t0.join();
    t1.join();
    StabResult res;
    res.ars = total.load();
    res.secs = (now_us() - t_start) / 1e6;
    res.errors = errors.load();
    res.fault = !ar.poll().ok();
    const cu::AllReduceReport rep = ar.poll();
    std::printf("  STAB backend=%s mode=%s rows=%d chain=%d: ARs=%lld in %.1fs (%.2f us/AR incl. gen+verify) mismatches=%lld fault=%s\n",
                cu::name(backend), a.use_graph ? "graph" : "per-AR-launch", a.rows, a.chain, res.ars,
                res.secs, res.secs * 1e6 / static_cast<double>(res.ars), res.errors, cu::name(rep.code));
    return res;
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(static_cast<double>(v.size()) * q))];
}

void run_bench(const Args& a, cu::AllReduceBackend backend) {
    constexpr int k_samples = 400;
    const std::vector<int> row_set =
        a.sizes.empty() ? std::vector<int>{1, 4, 8, 64, 1024} : a.sizes;
    for (const int rows : row_set) {
        cu::AllReduce2 ar = make_ar(a, backend, 1024);
        Rank rank[2];
        rank[0].init(a.dev_a, 0, 1024);
        rank[1].init(a.dev_b, 1, 1024);
        std::barrier sync_point(2);
        std::vector<double> chain_us, single_us;
        auto body = [&](int r) {
            Rank& me = rank[r];
            DeviceScope scope(me.dev);
            cu::Graph one, chain;
            one.capture(me.stream.get(), [&] { ar.enqueue(r, me.in_ptr(), me.out_ptr(), rows, me.stream.get()); });
            one.instantiate();
            chain.capture(me.stream.get(), [&] {
                for (int k = 0; k < a.chain; ++k) ar.enqueue(r, me.in_ptr(), me.out_ptr(), rows, me.stream.get());
            });
            chain.instantiate();
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            auto sample = [&](const cu::Graph& g, int reps, std::vector<double>& sink) {
                for (int s = 0; s < k_samples; ++s) {
                    sync_point.arrive_and_wait();
                    CUDA_CHECK(cudaEventRecord(e0, me.stream.get()));
                    for (int i = 0; i < reps; ++i) g.launch(me.stream.get());
                    CUDA_CHECK(cudaEventRecord(e1, me.stream.get()));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    if (r == 0) sink.push_back(static_cast<double>(ms) * 1e3 / reps);
                }
            };
            sample(one, 20, single_us);
            sample(chain, 1, chain_us);
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        };
        std::thread t0(body, 0), t1(body, 1);
        t0.join();
        t1.join();
        ar.check();
        const double bytes = static_cast<double>(rows) * k_hidden * 2;
        std::printf("BENCH backend=%s rows=%4d bytes=%8.0f single_AR_us p50=%8.2f p99=%8.2f | %d-chain graph us p50=%9.2f p99=%9.2f per_AR_us p50=%7.2f\n",
                    cu::name(backend), rows, bytes, percentile(single_us, 0.5), percentile(single_us, 0.99),
                    a.chain, percentile(chain_us, 0.5), percentile(chain_us, 0.99),
                    percentile(chain_us, 0.5) / a.chain);
        std::fflush(stdout);
    }
}

bool parse(int argc, char** argv, Args& a) {
    if (argc >= 2) a.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "--backend") a.backend = val();
        else if (k == "--rows") a.rows = std::atoi(val());
        else if (k == "--chain") a.chain = std::atoi(val());
        else if (k == "--batch") a.batch = std::atoi(val());
        else if (k == "--min-ars") a.min_ars = std::atoll(val());
        else if (k == "--min-secs") a.min_secs = std::atof(val());
        else if (k == "--dev-a") a.dev_a = std::atoi(val());
        else if (k == "--dev-b") a.dev_b = std::atoi(val());
        else if (k == "--launch") a.use_graph = false;
        else if (k == "--sizes") {
            const std::string s = val();
            for (std::size_t p = 0; p < s.size();) {
                const std::size_t q = s.find(',', p);
                a.sizes.push_back(std::atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str()));
                p = q == std::string::npos ? s.size() : q + 1;
            }
        }
        else return false;
    }
    return a.rows >= 1 && a.chain >= 1 && a.batch >= 1;
}

bool skip_without_pair(const Args& a) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2 || a.dev_b >= count) {
        (void)cudaGetLastError();
        std::printf("SKIP: need two CUDA devices\n");
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        std::fprintf(stderr, "usage: %s correct|timeout|stab|bench [--backend p2p|bounce|both] [--rows N] [--chain K] [--batch B] [--min-ars N] [--min-secs S] [--launch] [--dev-a A] [--dev-b B]\n", argv[0]);
        return 2;
    }
    if (skip_without_pair(a)) return seppia::test::k_skip_code;
    return seppia::test::run(("core_allreduce_" + a.mode).c_str(), [&] {
        for (const auto backend : backends_for(a)) {
            if (a.mode == "correct") {
                run_validation(a);
                run_notes();
                run_correct(a, backend);
                run_device_view_interleave(a, backend);
                run_small_mailbox(a, backend);
                run_jitter(a, backend);
            } else if (a.mode == "timeout") {
                run_timeout(a, backend);
            } else if (a.mode == "stab") {
                const StabResult r = run_stab(a, backend);
                SEPPIA_TEST_EQ(r.errors, 0ll);
                SEPPIA_TEST_CHECK(!r.fault);
                SEPPIA_TEST_CHECK(r.ars >= a.min_ars);
            } else if (a.mode == "bench") {
                run_bench(a, backend);
            } else {
                throw std::invalid_argument("unknown mode " + a.mode);
            }
        }
    });
}
