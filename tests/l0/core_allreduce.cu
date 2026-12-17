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
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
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
    std::vector<int> devs;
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

template <int Ranks>
__global__ void verify_kernel(const uint16_t* out, uint32_t n, uint32_t* state, uint32_t k) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t ep = state[0];
    const float r0 = __bfloat162float(__float2bfloat16_rn(pattern(0, ep, k, i)));
    const float r1 = __bfloat162float(__float2bfloat16_rn(pattern(1, ep, k, i)));
    float sum = __fadd_rn(r0, r1);
    if constexpr (Ranks == 4) {
        const float r2 = __bfloat162float(__float2bfloat16_rn(pattern(2, ep, k, i)));
        const float r3 = __bfloat162float(__float2bfloat16_rn(pattern(3, ep, k, i)));
        sum = __fadd_rn(sum, __fadd_rn(r2, r3));
    }
    const __nv_bfloat16 e = __float2bfloat16_rn(sum);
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

template <int Ranks, bool k_volatile_recv>
__global__ void fused_device_allreduce_test_kernel(const cu::AllReduceRankView v,
                                                   const uint4* __restrict__ in, uint4* out,
                                                   uint32_t rows) {
    __shared__ uint32_t s_code;
    const uint32_t block = blockIdx.x;
    const uint32_t t = threadIdx.x;
    auto* local = cu::allreduce_local(v);
    if (t == 0) s_code = cu::ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->ctr[block][0] + 1u;
    const uint32_t slot = seq & 1u;
    const std::size_t idx =
        static_cast<std::size_t>(block) * cu::k_allreduce_threads + static_cast<std::size_t>(t);
    const uint4 me = in[idx];
    cu::allreduce_push_u4<Ranks>(v, slot, idx, me);
    __syncthreads();
    if (t == 0) s_code = cu::allreduce_signal_and_wait<Ranks>(v, block, slot, seq, rows);
    __syncthreads();
    if (s_code != 0u) return;

    out[idx] = cu::allreduce_pull_and_sum_u4<Ranks, k_volatile_recv>(v, slot, idx, me);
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
        CUDA_CHECK(cudaMemcpyAsync(in.data(), host.data(), host.size() * 2, cudaMemcpyHostToDevice,
                                   stream.get()));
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

std::vector<uint16_t> reference_sum(const std::vector<std::vector<uint16_t>>& inputs) {
    const std::size_t n = inputs[0].size();
    std::vector<uint16_t> r(n);
    if (inputs.size() == 2) {
        for (std::size_t i = 0; i < n; ++i) {
            r[i] = f32_to_bf16(bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]));
        }
        return r;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const float lo = bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]);
        const float hi = bf16_to_f32(inputs[2][i]) + bf16_to_f32(inputs[3][i]);
        r[i] = f32_to_bf16(lo + hi);
    }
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
        if (shown++ < 4) {
            std::fprintf(stderr, "    mismatch idx=%zu got=0x%04x want=0x%04x\n", i, got[i],
                         want[i]);
        }
    }
    if (bad != 0) {
        for (std::size_t c = 0; c < per_chunk.size(); ++c) {
            if (per_chunk[c] != 0) {
                std::fprintf(stderr, "    chunk(4096 elems) %zu: %zu bad\n", c, per_chunk[c]);
            }
        }
    }
    return bad;
}

bool all_pairs_p2p(std::span<const int> devs) {
    for (std::size_t i = 0; i < devs.size(); ++i) {
        for (std::size_t j = i + 1; j < devs.size(); ++j) {
            int ab = 0;
            int ba = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, devs[i], devs[j]));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, devs[j], devs[i]));
            if (ab == 0 || ba == 0) return false;
        }
    }
    return true;
}

std::vector<cu::AllReduceBackend> backends_for(const Args& a, std::span<const int> devs) {
    if (a.backend == "p2p") return {cu::AllReduceBackend::direct_p2p};
    if (a.backend == "bounce") return {cu::AllReduceBackend::host_bounce};
    if (!all_pairs_p2p(devs)) {
        std::printf("  note: N=%zu devices lack full pairwise P2P; testing host_bounce only\n",
                    devs.size());
        return {cu::AllReduceBackend::host_bounce};
    }
    return {cu::AllReduceBackend::direct_p2p, cu::AllReduceBackend::host_bounce};
}

cu::AllReduce make_ar(std::span<const int> devs, cu::AllReduceBackend backend, int max_rows,
                      uint64_t timeout_ns = cu::k_allreduce_timeout_ns) {
    cu::AllReduceOptions opt;
    opt.max_rows = max_rows;
    opt.hidden = k_hidden;
    opt.backend = backend;
    opt.allow_fallback = false;
    opt.timeout_ns = timeout_ns;
    cu::AllReduce ar = cu::AllReduce::create(devs, opt);
    SEPPIA_TEST_EQ(ar.backend(), backend);
    SEPPIA_TEST_EQ(ar.num_ranks(), static_cast<int>(devs.size()));
    return ar;
}

void launch_all(const cu::AllReduce& ar, std::vector<Rank>& ranks, std::span<const int> rows,
                bool in_place) {
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        DeviceScope s(ranks[r].dev);
        ar.enqueue(static_cast<int>(r), ranks[r].in_ptr(),
                   in_place ? ranks[r].in_ptr() : ranks[r].out_ptr(), rows[r],
                   ranks[r].stream.get());
    }
}

void run_correct(std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 1024;
    const std::size_t n_ranks = devs.size();
    cu::AllReduce ar = make_ar(devs, backend, k_max_rows);
    std::vector<Rank> ranks(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        ranks[r].init(devs[r], static_cast<int>(r), k_max_rows);
    }
    std::mt19937_64 rng(0x5eed1234ull + n_ranks);
    const int plan[] = {1, 4, 8, 1024, 1, 2, 3, 16, 7, 1024, 8, 1, 1, 64, 512, 4};
    int round = 0;
    for (const int rows : plan) {
        for (const bool in_place : {false, true}) {
            const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
            std::vector<std::vector<uint16_t>> inputs(n_ranks);
            std::vector<int> row_vec(n_ranks, rows);
            for (std::size_t r = 0; r < n_ranks; ++r) {
                inputs[r] = random_bf16(rng, n);
                ranks[r].upload(inputs[r]);
            }
            launch_all(ar, ranks, row_vec, in_place);
            for (const Rank& rk : ranks) rk.sync();
            ar.check();
            const std::vector<uint16_t> want = reference_sum(inputs);
            for (std::size_t r = 0; r < n_ranks; ++r) {
                const std::size_t bad = count_mismatch(ranks[r].download(n, in_place), want);
                SEPPIA_TEST_EQ(bad, std::size_t{0});
            }
            ++round;
        }
    }
    std::printf("  correct N=%zu backend=%s: %d rounds exact vs CPU FP32-accumulate reference\n",
                n_ranks, cu::name(backend), round);
}

void run_device_view_interleave(std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 32;
    const std::size_t n_ranks = devs.size();
    cu::AllReduce ar = make_ar(devs, backend, k_max_rows);
    SEPPIA_TEST_EQ(ar.is_p2p(), backend == cu::AllReduceBackend::direct_p2p);

    std::vector<cu::AllReduceRankView> views(n_ranks);
    std::vector<Rank> ranks(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        views[r] = ar.rank_view(static_cast<int>(r));
        SEPPIA_TEST_EQ(views[r].rank, static_cast<uint32_t>(r));
        SEPPIA_TEST_EQ(views[r].num_ranks, static_cast<uint32_t>(n_ranks));
        SEPPIA_TEST_CHECK(views[r].local != nullptr);
        for (std::size_t p = 0; p + 1 < n_ranks; ++p) {
            SEPPIA_TEST_CHECK(views[r].data_me[p] != nullptr && views[r].data_peer[p] != nullptr);
        }
        ranks[r].init(devs[r], static_cast<int>(r), k_max_rows);
    }

    std::mt19937_64 rng(0x1234abcdull + n_ranks);
    const bool use_volatile = !ar.is_p2p();
    const int plan[] = {1, 4, 8, 2, 7, 1, 8, 3};
    int step = 0;
    for (const int rows : plan) {
        const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
        std::vector<std::vector<uint16_t>> inputs(n_ranks);
        std::vector<int> row_vec(n_ranks, rows);
        for (std::size_t r = 0; r < n_ranks; ++r) {
            inputs[r] = random_bf16(rng, n);
            ranks[r].upload(inputs[r]);
        }
        const bool use_fused = (step & 1) == 0;
        if (use_fused) {
            for (std::size_t r = 0; r < n_ranks; ++r) {
                DeviceScope s(ranks[r].dev);
                const auto* in_u4 = reinterpret_cast<const uint4*>(ranks[r].in_ptr());
                auto* out_u4 = reinterpret_cast<uint4*>(ranks[r].out_ptr());
                const unsigned grid = static_cast<unsigned>(rows);
                const uint32_t rows_u32 = static_cast<uint32_t>(rows);
                if (n_ranks == 4) {
                    if (use_volatile) {
                        fused_device_allreduce_test_kernel<4, true>
                            <<<grid, cu::k_allreduce_threads, 0, ranks[r].stream.get()>>>(
                                views[r], in_u4, out_u4, rows_u32);
                    } else {
                        fused_device_allreduce_test_kernel<4, false>
                            <<<grid, cu::k_allreduce_threads, 0, ranks[r].stream.get()>>>(
                                views[r], in_u4, out_u4, rows_u32);
                    }
                } else if (use_volatile) {
                    fused_device_allreduce_test_kernel<2, true>
                        <<<grid, cu::k_allreduce_threads, 0, ranks[r].stream.get()>>>(
                            views[r], in_u4, out_u4, rows_u32);
                } else {
                    fused_device_allreduce_test_kernel<2, false>
                        <<<grid, cu::k_allreduce_threads, 0, ranks[r].stream.get()>>>(
                            views[r], in_u4, out_u4, rows_u32);
                }
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            launch_all(ar, ranks, row_vec, false);
        }
        for (const Rank& rk : ranks) rk.sync();
        ar.check();
        const std::vector<uint16_t> want = reference_sum(inputs);
        for (std::size_t r = 0; r < n_ranks; ++r) {
            SEPPIA_TEST_EQ(count_mismatch(ranks[r].download(n, false), want), std::size_t{0});
        }
        ++step;
    }
    std::printf("  device_view_interleave N=%zu backend=%s: %d rounds exact\n", n_ranks,
                cu::name(backend), step);
}

void run_small_mailbox(std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 16;
    const std::size_t n_ranks = devs.size();
    const std::size_t n_peers = n_ranks - 1;
    cu::AllReduce ar = make_ar(devs, backend, k_max_rows);
    std::vector<Rank> ranks(n_ranks);
    std::vector<cu::DeviceBuffer> bufs(n_ranks);
    cu::DeviceBuffer gather_buf0;
    for (std::size_t r = 0; r < n_ranks; ++r) {
        ranks[r].init(devs[r], static_cast<int>(r), k_max_rows);
        DeviceScope s(ranks[r].dev);
        bufs[r] = cu::DeviceBuffer(cu::k_allreduce_small_max_bytes);
        if (r == 0) gather_buf0 = cu::DeviceBuffer(n_peers * cu::k_allreduce_small_max_bytes);
    }

    std::mt19937_64 rng(0x7777cafeull + n_ranks);
    const std::size_t sizes[] = {4, 8, 12, 16, 64, 128, 896, 4096, 28672, 65536};
    for (const std::size_t bytes : sizes) {
        const std::size_t n_u32 = bytes / sizeof(uint32_t);
        std::vector<uint32_t> src(n_u32);
        for (uint32_t& x : src) x = static_cast<uint32_t>(rng());

        {
            DeviceScope s(ranks[0].dev);
            CUDA_CHECK(cudaMemcpyAsync(bufs[0].data(), src.data(), bytes, cudaMemcpyHostToDevice,
                                       ranks[0].stream.get()));
            ar.broadcast_from_rank0(0, bufs[0].data(), nullptr, bytes, ranks[0].stream.get());
        }
        for (std::size_t r = 1; r < n_ranks; ++r) {
            DeviceScope s(ranks[r].dev);
            CUDA_CHECK(cudaMemsetAsync(bufs[r].data(), 0, bytes, ranks[r].stream.get()));
            ar.broadcast_from_rank0(static_cast<int>(r), nullptr, bufs[r].data(), bytes,
                                    ranks[r].stream.get());
        }
        for (const Rank& rk : ranks) rk.sync();
        ar.check();
        for (std::size_t r = 1; r < n_ranks; ++r) {
            std::vector<uint32_t> dst(n_u32, 0u);
            DeviceScope s(ranks[r].dev);
            CUDA_CHECK(cudaMemcpy(dst.data(), bufs[r].data(), bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(dst == src);
        }

        std::vector<std::vector<uint32_t>> peer_srcs(n_peers, std::vector<uint32_t>(n_u32));
        for (std::size_t r = 1; r < n_ranks; ++r) {
            const uint32_t mask = 0xA5A55A5Au * static_cast<uint32_t>(r);
            for (std::size_t i = 0; i < n_u32; ++i) peer_srcs[r - 1][i] = src[i] ^ mask;
            DeviceScope s(ranks[r].dev);
            CUDA_CHECK(cudaMemcpyAsync(bufs[r].data(), peer_srcs[r - 1].data(), bytes,
                                       cudaMemcpyHostToDevice, ranks[r].stream.get()));
            ar.gather_to_rank0(static_cast<int>(r), bufs[r].data(), nullptr, bytes,
                               ranks[r].stream.get());
        }
        {
            DeviceScope s(ranks[0].dev);
            CUDA_CHECK(
                cudaMemsetAsync(gather_buf0.data(), 0, n_peers * bytes, ranks[0].stream.get()));
            ar.gather_to_rank0(0, nullptr, gather_buf0.data(), bytes, ranks[0].stream.get());
        }
        for (const Rank& rk : ranks) rk.sync();
        ar.check();
        std::vector<uint32_t> gathered(n_peers * n_u32, 0u);
        {
            DeviceScope s(ranks[0].dev);
            CUDA_CHECK(cudaMemcpy(gathered.data(), gather_buf0.data(), n_peers * bytes,
                                  cudaMemcpyDeviceToHost));
        }
        for (std::size_t p = 0; p < n_peers; ++p) {
            for (std::size_t i = 0; i < n_u32; ++i) {
                SEPPIA_TEST_EQ(gathered[p * n_u32 + i], peer_srcs[p][i]);
            }
        }
    }

    constexpr std::size_t k_burst_bytes = 1024;
    constexpr int k_burst_ops = 12;
    constexpr int k_replays = 100;
    std::vector<cu::Graph> graphs(n_ranks);
    {
        DeviceScope s(ranks[0].dev);
        graphs[0].capture(ranks[0].stream.get(), [&] {
            for (int i = 0; i < k_burst_ops; ++i) {
                ar.broadcast_from_rank0(0, bufs[0].data(), nullptr, k_burst_bytes,
                                        ranks[0].stream.get());
                ar.gather_to_rank0(0, nullptr, gather_buf0.data(), k_burst_bytes,
                                   ranks[0].stream.get());
            }
        });
        graphs[0].instantiate(ranks[0].stream.get());
    }
    for (std::size_t r = 1; r < n_ranks; ++r) {
        DeviceScope s(ranks[r].dev);
        graphs[r].capture(ranks[r].stream.get(), [&] {
            for (int i = 0; i < k_burst_ops; ++i) {
                ar.broadcast_from_rank0(static_cast<int>(r), nullptr, bufs[r].data(), k_burst_bytes,
                                        ranks[r].stream.get());
                ar.gather_to_rank0(static_cast<int>(r), bufs[r].data(), nullptr, k_burst_bytes,
                                   ranks[r].stream.get());
            }
        });
        graphs[r].instantiate(ranks[r].stream.get());
    }

    const std::size_t burst_u32 = k_burst_bytes / sizeof(uint32_t);
    std::vector<uint32_t> pat(burst_u32);
    for (uint32_t& x : pat) x = static_cast<uint32_t>(rng());
    {
        DeviceScope s(ranks[0].dev);
        CUDA_CHECK(cudaMemcpy(bufs[0].data(), pat.data(), k_burst_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(gather_buf0.data(), 0, n_peers * k_burst_bytes));
    }
    for (int rep = 0; rep < k_replays; ++rep) {
        for (std::size_t r = 0; r < n_ranks; ++r) {
            DeviceScope s(ranks[r].dev);
            graphs[r].launch(ranks[r].stream.get());
        }
    }
    for (const Rank& rk : ranks) rk.sync();
    ar.check();
    std::vector<uint32_t> got(n_peers * burst_u32, 0u);
    {
        DeviceScope s(ranks[0].dev);
        CUDA_CHECK(cudaMemcpy(got.data(), gather_buf0.data(), n_peers * k_burst_bytes,
                              cudaMemcpyDeviceToHost));
    }
    for (std::size_t p = 0; p < n_peers; ++p) {
        for (std::size_t i = 0; i < burst_u32; ++i) {
            SEPPIA_TEST_EQ(got[p * burst_u32 + i], pat[i]);
        }
    }
    std::printf("  small_mailbox N=%zu backend=%s: 10 sizes + %d graph roundtrips exact\n", n_ranks,
                cu::name(backend), k_burst_ops * k_replays);
}

void run_jitter(std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr int k_max_rows = 64;
    constexpr int k_rounds = 200;
    const std::size_t n_ranks = devs.size();
    cu::AllReduce ar = make_ar(devs, backend, k_max_rows);
    std::vector<Rank> ranks(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        ranks[r].init(devs[r], static_cast<int>(r), k_max_rows);
    }
    std::atomic<long long> bad{0};
    std::barrier sync_point(static_cast<std::ptrdiff_t>(n_ranks));
    auto body = [&](int r) {
        const auto ru = static_cast<std::size_t>(r);
        std::mt19937_64 rng(777 + ru);
        std::mt19937_64 shared(4242);
        DeviceScope scope(ranks[ru].dev);
        for (int k = 0; k < k_rounds; ++k) {
            const int rows = 1 + static_cast<int>(shared() % 8);
            const std::size_t n = static_cast<std::size_t>(rows) * k_hidden;
            std::vector<std::vector<uint16_t>> inputs(n_ranks);
            for (std::size_t q = 0; q < n_ranks; ++q) {
                std::mt19937_64 data_rng(1000 * (q + 1) + static_cast<std::size_t>(k));
                inputs[q] = random_bf16(data_rng, n);
            }
            ranks[ru].upload(inputs[ru]);
            sync_point.arrive_and_wait();
            if (rng() % 4 == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
            }
            ar.enqueue(r, ranks[ru].in_ptr(), ranks[ru].out_ptr(), rows, ranks[ru].stream.get());
            cu::sync_download(ranks[ru].stream.get());
            const std::vector<uint16_t> got = ranks[ru].download(n);
            bad += static_cast<long long>(count_mismatch(got, reference_sum(inputs)));
            sync_point.arrive_and_wait();
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) threads.emplace_back(body, static_cast<int>(r));
    for (std::thread& th : threads) th.join();
    ar.check();
    std::printf(
        "  jitter N=%zu backend=%s: %d rounds with random per-rank host launch skew, mismatches=%lld\n",
        n_ranks, cu::name(backend), k_rounds, bad.load());
    SEPPIA_TEST_EQ(bad.load(), 0ll);
}

void run_notes(std::span<const int> devs) {
    perf::state().reset();
    cu::AllReduceOptions opt;
    opt.max_rows = 1;
    opt.backend = cu::AllReduceBackend::host_bounce;
    cu::AllReduce ar = cu::AllReduce::create(devs, opt);
    SEPPIA_TEST_EQ(ar.backend(), cu::AllReduceBackend::host_bounce);
    std::lock_guard<std::mutex> lock(perf::state().notes_mu);
    SEPPIA_TEST_EQ(perf::state().notes.count("allreduce_host_bounce"), std::size_t{1});
}

void run_validation(std::span<const int> devs) {
    cu::AllReduceOptions opt;
    opt.max_rows = 8;
    const std::array<int, 1> one{devs[0]};
    const std::array<int, 3> three{devs[0], devs[1], devs[0]};
    const std::array<int, 2> dup2{devs[0], devs[0]};
    const std::array<int, 2> bad_dev{devs[0], 99};
    SEPPIA_TEST_THROWS(cu::AllReduce::create(std::span<const int>{}, opt), std::invalid_argument);
    SEPPIA_TEST_THROWS(cu::AllReduce::create(one, opt), std::invalid_argument);
    SEPPIA_TEST_THROWS(cu::AllReduce::create(three, opt), std::invalid_argument);
    SEPPIA_TEST_THROWS(cu::AllReduce::create(dup2, opt), std::invalid_argument);
    SEPPIA_TEST_THROWS(cu::AllReduce::create(bad_dev, opt), std::invalid_argument);
    if (devs.size() == 4) {
        const std::array<int, 4> dup4{devs[0], devs[1], devs[2], devs[0]};
        SEPPIA_TEST_THROWS(cu::AllReduce::create(dup4, opt), std::invalid_argument);
    }
    opt.max_rows = 0;
    SEPPIA_TEST_THROWS(cu::AllReduce::create(devs, opt), std::invalid_argument);
    opt.max_rows = 8;
    opt.hidden = 12;
    SEPPIA_TEST_THROWS(cu::AllReduce::create(devs, opt), std::invalid_argument);
    opt.hidden = k_hidden;
    cu::AllReduce ar = cu::AllReduce::create(devs, opt);
    Rank r0;
    r0.init(devs[0], 0, 8);
    DeviceScope s(devs[0]);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 9, r0.stream.get()),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr(), r0.out_ptr(), 0, r0.stream.get()),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(
        ar.enqueue(static_cast<int>(devs.size()), r0.in_ptr(), r0.out_ptr(), 1, r0.stream.get()),
        std::out_of_range);
    SEPPIA_TEST_THROWS(ar.enqueue(0, nullptr, r0.out_ptr(), 1, r0.stream.get()),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(ar.enqueue(0, r0.in_ptr() + 1, r0.out_ptr(), 1, r0.stream.get()),
                       std::invalid_argument);
    std::printf("  validation N=%zu: invalid arguments rejected\n", devs.size());
}

void expect_fault(const cu::AllReduce& ar, cu::AllReduceFault want, const char* what) {
    const cu::AllReduceReport r = ar.poll();
    std::printf("  %s: poll -> %s rank=%d block=%d want_seq=%u seen=%u rows=%u\n", what,
                cu::name(r.code), r.rank, r.block, r.want_seq, r.seen_seq, r.rows);
    SEPPIA_TEST_EQ(r.code, want);
    SEPPIA_TEST_THROWS(ar.check(), std::runtime_error);
}

void run_timeout(std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr uint64_t k_timeout_ns = 150'000'000ull;
    constexpr double k_bound_s = 3.0;
    const std::size_t n_ranks = devs.size();
    cu::AllReduce ar = make_ar(devs, backend, 16, k_timeout_ns);
    std::vector<Rank> ranks(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        ranks[r].init(devs[r], static_cast<int>(r), 16);
    }

    const double t0 = now_us();
    {
        DeviceScope s(ranks[0].dev);
        ar.enqueue(0, ranks[0].in_ptr(), ranks[0].out_ptr(), 1, ranks[0].stream.get());
    }
    ranks[0].sync();
    const double hang_s = (now_us() - t0) / 1e6;
    std::printf("  timeout N=%zu backend=%s: peers never launched; rank0 returned after %.3fs\n",
                n_ranks, cu::name(backend), hang_s);
    SEPPIA_TEST_CHECK(hang_s < k_bound_s);
    SEPPIA_TEST_CHECK(hang_s >= 0.1);
    expect_fault(ar, cu::AllReduceFault::timeout, "missing peer flag");
    SEPPIA_TEST_EQ(ar.poll().rank, 0);

    const double t1 = now_us();
    {
        DeviceScope s(ranks[0].dev);
        ar.enqueue(0, ranks[0].in_ptr(), ranks[0].out_ptr(), 1, ranks[0].stream.get());
    }
    ranks[0].sync();
    const double fast_ms = (now_us() - t1) / 1e3;
    std::printf("  timeout N=%zu backend=%s: queued AR after fault bails out in %.3f ms\n", n_ranks,
                cu::name(backend), fast_ms);
    SEPPIA_TEST_CHECK(fast_ms < 50.0);

    for (std::size_t r = 1; r < n_ranks; ++r) {
        DeviceScope s(ranks[r].dev);
        ar.enqueue(static_cast<int>(r), ranks[r].in_ptr(), ranks[r].out_ptr(), 1,
                   ranks[r].stream.get());
    }
    const double t2 = now_us();
    for (std::size_t r = 1; r < n_ranks; ++r) ranks[r].sync();
    const double abort_ms = (now_us() - t2) / 1e3;
    std::printf("  timeout N=%zu backend=%s: late peers observe abort in %.3f ms\n", n_ranks,
                cu::name(backend), abort_ms);
    SEPPIA_TEST_CHECK(abort_ms < 100.0);
    SEPPIA_TEST_EQ(ar.poll().code, cu::AllReduceFault::timeout);

    ar.recover();
    SEPPIA_TEST_CHECK(ar.poll().ok());
    std::mt19937_64 rng(99 + n_ranks);
    const std::size_t n = k_hidden;
    std::vector<std::vector<uint16_t>> inputs(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        inputs[r] = random_bf16(rng, n);
        ranks[r].upload(inputs[r]);
    }
    std::vector<int> ones(n_ranks, 1);
    launch_all(ar, ranks, ones, false);
    for (const Rank& rk : ranks) rk.sync();
    ar.check();
    SEPPIA_TEST_EQ(count_mismatch(ranks[0].download(n), reference_sum(inputs)), std::size_t{0});
    std::printf("  timeout N=%zu backend=%s: recover() restores a correct all-reduce\n", n_ranks,
                cu::name(backend));

    std::vector<int> bad_rows(n_ranks, 8);
    bad_rows[0] = 4;
    launch_all(ar, ranks, bad_rows, false);
    for (const Rank& rk : ranks) rk.sync();
    expect_fault(ar, cu::AllReduceFault::shape_mismatch, "rows 4 vs 8");
    ar.recover();
    launch_all(ar, ranks, ones, false);
    for (const Rank& rk : ranks) rk.sync();
    ar.check();
    std::printf("  timeout N=%zu backend=%s: shape mismatch detected, recovered\n", n_ranks,
                cu::name(backend));
}

struct StabResult {
    long long ars = 0;
    double secs = 0.0;
    long long errors = 0;
    bool fault = false;
};

void issue_chain(const cu::AllReduce& ar, Rank& r, int rows, int chain) {
    const uint32_t n = static_cast<uint32_t>(rows) * k_hidden;
    const unsigned blocks = (n + 255) / 256;
    const int n_ranks = ar.num_ranks();
    for (int k = 0; k < chain; ++k) {
        gen_kernel<<<blocks, 256, 0, r.stream.get()>>>(
            r.in_ptr(), n, static_cast<uint32_t>(r.index), r.state_ptr(), static_cast<uint32_t>(k));
        ar.enqueue(r.index, r.in_ptr(), r.out_ptr(), rows, r.stream.get());
        if (n_ranks == 4) {
            verify_kernel<4><<<blocks, 256, 0, r.stream.get()>>>(r.out_ptr(), n, r.state_ptr(),
                                                                 static_cast<uint32_t>(k));
        } else {
            verify_kernel<2><<<blocks, 256, 0, r.stream.get()>>>(r.out_ptr(), n, r.state_ptr(),
                                                                 static_cast<uint32_t>(k));
        }
    }
    bump_kernel<<<1, 1, 0, r.stream.get()>>>(r.state_ptr());
    CUDA_CHECK(cudaGetLastError());
}

StabResult run_stab(const Args& a, std::span<const int> devs, cu::AllReduceBackend backend) {
    const std::size_t n_ranks = devs.size();
    cu::AllReduce ar = make_ar(devs, backend, std::max(a.rows, 1));
    std::vector<Rank> ranks(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) {
        ranks[r].init(devs[r], static_cast<int>(r), a.rows);
    }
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
            std::printf("  [progress] N=%zu t=%.0fs ARs=%lld (%.2f us/AR) errors=%lld\n", n_ranks,
                        el, total.load(), el * 1e6 / static_cast<double>(total.load()),
                        errors.load());
            std::fflush(stdout);
        }
    };
    std::barrier batch_barrier(static_cast<std::ptrdiff_t>(n_ranks), decide);
    auto body = [&](int r) {
        Rank& me = ranks[static_cast<std::size_t>(r)];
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
                std::fprintf(
                    stderr,
                    "  rank %d MISMATCH count=%u first idx=%u got=0x%04x want=0x%04x k=%u ep=%u\n",
                    r, st[1], st[2], st[3], st[4], st[5], st[6]);
            }
            batch_barrier.arrive_and_wait();
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n_ranks);
    for (std::size_t r = 0; r < n_ranks; ++r) threads.emplace_back(body, static_cast<int>(r));
    for (std::thread& th : threads) th.join();
    StabResult res;
    res.ars = total.load();
    res.secs = (now_us() - t_start) / 1e6;
    res.errors = errors.load();
    res.fault = !ar.poll().ok();
    const cu::AllReduceReport rep = ar.poll();
    std::printf(
        "  STAB N=%zu backend=%s mode=%s rows=%d chain=%d: ARs=%lld in %.1fs (%.2f us/AR incl. gen+verify) mismatches=%lld fault=%s\n",
        n_ranks, cu::name(backend), a.use_graph ? "graph" : "per-AR-launch", a.rows, a.chain,
        res.ars, res.secs, res.secs * 1e6 / static_cast<double>(res.ars), res.errors,
        cu::name(rep.code));
    return res;
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(static_cast<double>(v.size()) * q))];
}

void run_bench(const Args& a, std::span<const int> devs, cu::AllReduceBackend backend) {
    constexpr int k_samples = 400;
    const std::size_t n_ranks = devs.size();
    const std::vector<int> row_set =
        a.sizes.empty() ? std::vector<int>{1, 4, 8, 64, 1024} : a.sizes;
    for (const int rows : row_set) {
        cu::AllReduce ar = make_ar(devs, backend, 1024);
        std::vector<Rank> ranks(n_ranks);
        for (std::size_t r = 0; r < n_ranks; ++r) {
            ranks[r].init(devs[r], static_cast<int>(r), 1024);
        }
        std::barrier sync_point(static_cast<std::ptrdiff_t>(n_ranks));
        std::vector<double> chain_us, single_us;
        auto body = [&](int r) {
            Rank& me = ranks[static_cast<std::size_t>(r)];
            DeviceScope scope(me.dev);
            cu::Graph one, chain;
            one.capture(me.stream.get(),
                        [&] { ar.enqueue(r, me.in_ptr(), me.out_ptr(), rows, me.stream.get()); });
            one.instantiate();
            chain.capture(me.stream.get(), [&] {
                for (int k = 0; k < a.chain; ++k) {
                    ar.enqueue(r, me.in_ptr(), me.out_ptr(), rows, me.stream.get());
                }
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
        std::vector<std::thread> threads;
        threads.reserve(n_ranks);
        for (std::size_t r = 0; r < n_ranks; ++r) threads.emplace_back(body, static_cast<int>(r));
        for (std::thread& th : threads) th.join();
        ar.check();
        const double bytes = static_cast<double>(rows) * k_hidden * 2;
        std::printf(
            "BENCH N=%zu backend=%s rows=%4d bytes=%8.0f single_AR_us p50=%8.2f p99=%8.2f | %d-chain graph us p50=%9.2f p99=%9.2f per_AR_us p50=%7.2f\n",
            n_ranks, cu::name(backend), rows, bytes, percentile(single_us, 0.5),
            percentile(single_us, 0.99), a.chain, percentile(chain_us, 0.5),
            percentile(chain_us, 0.99), percentile(chain_us, 0.5) / a.chain);
        std::fflush(stdout);
    }
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    for (std::size_t p = 0; p < s.size();) {
        const std::size_t q = s.find(',', p);
        out.push_back(std::atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str()));
        p = q == std::string::npos ? s.size() : q + 1;
    }
    return out;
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
        else if (k == "--devs") a.devs = parse_csv_ints(val());
        else if (k == "--launch") a.use_graph = false;
        else if (k == "--sizes") a.sizes = parse_csv_ints(val());
        else return false;
    }
    return a.rows >= 1 && a.chain >= 1 && a.batch >= 1;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        std::fprintf(
            stderr,
            "usage: %s correct|timeout|stab|bench [--backend p2p|bounce|both] [--rows N] [--chain K] [--batch B] [--min-ars N] [--min-secs S] [--launch] [--dev-a A] [--dev-b B] [--devs 0,1[,2,3]]\n",
            argv[0]);
        return 2;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        (void)cudaGetLastError();
        std::printf("SKIP: need two CUDA devices\n");
        return seppia::test::k_skip_code;
    }

    std::vector<std::vector<int>> configs;
    if (!a.devs.empty()) {
        for (int d : a.devs) {
            if (d < 0 || d >= count) {
                std::printf("SKIP: requested device %d unavailable (count=%d)\n", d, count);
                return seppia::test::k_skip_code;
            }
        }
        configs.push_back(a.devs);
    } else {
        if (a.dev_a < 0 || a.dev_b < 0 || a.dev_a >= count || a.dev_b >= count) {
            std::printf("SKIP: requested devices (%d,%d) unavailable (count=%d)\n", a.dev_a, a.dev_b,
                        count);
            return seppia::test::k_skip_code;
        }
        configs.push_back({a.dev_a, a.dev_b});
        if (count >= 4) configs.push_back({0, 1, 2, 3});
    }

    return seppia::test::run(("core_allreduce_" + a.mode).c_str(), [&] {
        for (const std::vector<int>& devs : configs) {
            const std::span<const int> dev_span(devs);
            if (a.mode == "correct") {
                run_validation(dev_span);
                run_notes(dev_span);
            }
            for (const auto backend : backends_for(a, dev_span)) {
                if (a.mode == "correct") {
                    run_correct(dev_span, backend);
                    run_device_view_interleave(dev_span, backend);
                    run_small_mailbox(dev_span, backend);
                    run_jitter(dev_span, backend);
                } else if (a.mode == "timeout") {
                    run_timeout(dev_span, backend);
                } else if (a.mode == "stab") {
                    const StabResult r = run_stab(a, dev_span, backend);
                    SEPPIA_TEST_EQ(r.errors, 0ll);
                    SEPPIA_TEST_CHECK(!r.fault);
                    SEPPIA_TEST_CHECK(r.ars >= a.min_ars);
                } else if (a.mode == "bench") {
                    run_bench(a, dev_span, backend);
                } else {
                    throw std::invalid_argument("unknown mode " + a.mode);
                }
            }
        }
    });
}
