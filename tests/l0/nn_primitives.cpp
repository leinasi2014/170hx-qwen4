#include "core/cuda/arena.h"
#include "core/cuda/memory.h"
#include "kernels/norm/norm.h"
#include "l0_common.h"
#include "models/common/graph.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "nn/rope.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

double to_f64(float v) noexcept { return static_cast<double>(v); }
double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(__bfloat162float(v)); }
double to_f64(__half v) noexcept { return static_cast<double>(__half2float(v)); }

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 0.5) {
  std::vector<__nv_bfloat16> out(n);
  for (auto& v : out) v = __float2bfloat16_rn(static_cast<float>(scale * rng.normal()));
  return out;
}

std::vector<__half> rand_f16(Rng& rng, std::size_t n, double scale = 0.5) {
  std::vector<__half> out(n);
  for (auto& v : out) v = __float2half_rn(static_cast<float>(scale * rng.normal()));
  return out;
}

std::vector<float> rand_f32(Rng& rng, std::size_t n, double scale = 0.5) {
  std::vector<float> out(n);
  for (auto& v : out) v = static_cast<float>(scale * rng.normal());
  return out;
}

template <class X, class W = float>
std::vector<double> cpu_norm_ref(const std::vector<X>& x, int rows, int cols, float eps,
                                 bool center_mean, const std::vector<W>* w = nullptr,
                                 const std::vector<W>* b = nullptr) {
  std::vector<double> ref(std::size_t(rows) * std::size_t(cols));
  for (int r = 0; r < rows; ++r) {
    const std::size_t base = std::size_t(r) * std::size_t(cols);
    double mean = 0.0;
    if (center_mean) {
      for (int c = 0; c < cols; ++c) mean += to_f64(x[base + std::size_t(c)]);
      mean /= static_cast<double>(cols);
    }
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = to_f64(x[base + std::size_t(c)]) - mean;
      ss += d * d;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps));
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = base + std::size_t(c);
      double v = (to_f64(x[idx]) - mean) * inv * (w ? to_f64((*w)[std::size_t(c)]) : 1.0);
      if (b) v += to_f64((*b)[std::size_t(c)]);
      ref[idx] = v;
    }
  }
  return ref;
}

std::vector<double> cpu_gemm_ref(const std::vector<__nv_bfloat16>& x,
                                 const std::vector<__nv_bfloat16>& w, int m, int n, int k,
                                 const std::vector<__nv_bfloat16>* bias = nullptr) {
  std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = bias ? to_f64((*bias)[std::size_t(c)]) : 0.0;
      for (int j = 0; j < k; ++j) {
        acc += to_f64(x[std::size_t(r) * k + std::size_t(j)]) *
               to_f64(w[std::size_t(c) * k + std::size_t(j)]);
      }
      out[std::size_t(r) * n + std::size_t(c)] = acc;
    }
  }
  return out;
}

double ref_gelu_tanh(double x) {
  constexpr double k = 0.7978845608028654;
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}

double ref_gelu_exact(double x) {
  constexpr double inv_sqrt2 = 0.7071067811865475;
  return 0.5 * x * (1.0 + std::erf(x * inv_sqrt2));
}

double ref_silu(double x) { return x / (1.0 + std::exp(-x)); }

template <class T>
double max_abs_diff(const std::vector<T>& got, const std::vector<double>& ref) {
  SEPPIA_TEST_EQ(got.size(), ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(to_f64(got[i]) - ref[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

template <class T>
double rel_l2_diff(const std::vector<T>& got, const std::vector<double>& ref) {
  SEPPIA_TEST_EQ(got.size(), ref.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = to_f64(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-12));
}

void test_rms_and_layer_norm(Rng& rng, const GpuContext& gpu) {
  constexpr int k_rows = 17;
  constexpr int k_cols = 313;
  constexpr float k_eps = 1e-5f;

  const auto x_bf = rand_bf16(rng, std::size_t(k_rows) * k_cols);
  const auto x_f16 = rand_f16(rng, std::size_t(k_rows) * k_cols);
  const auto x_f32 = rand_f32(rng, std::size_t(k_rows) * k_cols);
  const auto w_bf = rand_bf16(rng, k_cols, 1.0);
  const auto b_bf = rand_bf16(rng, k_cols, 0.2);
  const auto w_f16 = rand_f16(rng, k_cols, 1.0);
  const auto b_f16 = rand_f16(rng, k_cols, 0.2);
  const auto w_f32 = rand_f32(rng, k_cols, 1.0);
  const auto b_f32 = rand_f32(rng, k_cols, 0.2);

  DeviceArray<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf);
  DeviceArray<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
  DeviceArray<float> d_x_f32(x_f32), d_w_f32(w_f32), d_b_f32(b_f32);

  cuda::Arena scratch(std::size_t{4} << 20);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

  auto run_rms = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, double tol) {
    auto s = c.scope();
    using ActT = std::remove_pointer_t<decltype(d_x.get())>;
    const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
    gpu.sync();
    std::vector<ActT> got(y.numel());
    CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
    const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, false, h_w);
    SEPPIA_TEST_CHECK(max_abs_diff(got, ref) < tol);
  };

  run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), k_eps}, d_x_bf, x_bf, &w_bf, 3e-2);
  run_rms(nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.get(), k_eps}, d_x_bf, x_bf, &w_f32, 3e-2);
  run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{nullptr, k_eps}, d_x_bf, x_bf,
          static_cast<const std::vector<__nv_bfloat16>*>(nullptr), 3e-2);
  run_rms(nn::RmsNorm<__half, __half>{d_w_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16, 1e-2);
  run_rms(nn::RmsNorm<__half, float>{d_w_f32.get(), k_eps}, d_x_f16, x_f16, &w_f32, 1e-2);

  auto run_ln = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, const auto* h_b,
                    double tol) {
    auto s = c.scope();
    using ActT = std::remove_pointer_t<decltype(d_x.get())>;
    const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
    gpu.sync();
    std::vector<ActT> got(y.numel());
    CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
    const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, true, h_w, h_b);
    SEPPIA_TEST_CHECK(max_abs_diff(got, ref) < tol);
  };

  run_ln(nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_bf,
         x_bf, &w_bf, &b_bf, 4e-2);
  run_ln(nn::LayerNorm<__nv_bfloat16, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_bf, x_bf,
         &w_f32, &b_f32, 4e-2);
  run_ln(nn::LayerNorm<__half, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16,
         &b_f16, 1e-2);
  run_ln(nn::LayerNorm<float, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_f32, x_f32,
         &w_bf, &b_bf, 2e-5);
  run_ln(nn::LayerNorm<float, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_f32, x_f32, &w_f32,
         &b_f32, 2e-5);
}

void test_add_inplace_and_activations(Rng& rng, const GpuContext& gpu) {
  for (const int count : {512, 513}) {
    const auto a = rand_bf16(rng, count);
    const auto b = rand_bf16(rng, count);
    DeviceArray<__nv_bfloat16> d_a(a), d_b(b);
    cuda::Arena scratch(4096);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
    nn::add_inplace(c, {d_a.get(), 1, count}, {d_b.get(), 1, count});
    gpu.sync();
    std::vector<double> ref(count);
    for (int i = 0; i < count; ++i) ref[i] = to_f64(a[i]) + to_f64(b[i]);
    SEPPIA_TEST_CHECK(max_abs_diff(d_a.download(), ref) < 3e-2);
  }

  constexpr int k_n = 1029;
  const auto x_f32 = rand_f32(rng, k_n, 2.0);
  const auto x_bf = rand_bf16(rng, k_n, 2.0);

  auto check_act = [&](auto gpu_f32, auto gpu_bf16, auto cpu_fn, double tol_f32, double tol_bf) {
    DeviceArray<float> d_f32(x_f32);
    DeviceArray<__nv_bfloat16> d_bf(x_bf);
    gpu_f32(d_f32.get(), k_n, gpu.stream.get());
    gpu_bf16(d_bf.get(), k_n, gpu.stream.get());
    gpu.sync();
    std::vector<double> ref_f32(k_n), ref_bf(k_n);
    for (int i = 0; i < k_n; ++i) {
      ref_f32[i] = cpu_fn(to_f64(x_f32[i]));
      ref_bf[i] = cpu_fn(to_f64(x_bf[i]));
    }
    SEPPIA_TEST_CHECK(max_abs_diff(d_f32.download(), ref_f32) < tol_f32);
    SEPPIA_TEST_CHECK(max_abs_diff(d_bf.download(), ref_bf) < tol_bf);
  };

  check_act(
      [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
      [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
      ref_gelu_tanh, 1e-5, 6e-2);
  check_act(
      [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
      [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
      ref_gelu_exact, 1e-5, 6e-2);
  check_act(
      [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
      [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
      ref_silu, 1e-5, 6e-2);

  constexpr int k_sw_rows = 11;
  constexpr int k_sw_cols = 137;
  const auto sw_f32 = rand_f32(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
  const auto sw_bf = rand_bf16(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
  DeviceArray<float> d_sw_in_f32(sw_f32), d_sw_out_f32(std::size_t(k_sw_rows) * k_sw_cols);
  DeviceArray<__nv_bfloat16> d_sw_in_bf(sw_bf), d_sw_out_bf(std::size_t(k_sw_rows) * k_sw_cols);
  kernels::norm::swiglu(d_sw_in_f32.get(), d_sw_out_f32.get(), k_sw_rows, k_sw_cols,
                        gpu.stream.get());
  kernels::norm::swiglu(d_sw_in_bf.get(), d_sw_out_bf.get(), k_sw_rows, k_sw_cols,
                        gpu.stream.get());
  gpu.sync();

  std::vector<double> ref_sw_f32(std::size_t(k_sw_rows) * k_sw_cols);
  std::vector<double> ref_sw_bf(std::size_t(k_sw_rows) * k_sw_cols);
  for (int r = 0; r < k_sw_rows; ++r) {
    for (int col = 0; col < k_sw_cols; ++col) {
      const std::size_t dst = std::size_t(r) * k_sw_cols + std::size_t(col);
      const std::size_t base = std::size_t(r) * 2 * k_sw_cols + std::size_t(col);
      ref_sw_f32[dst] = ref_silu(to_f64(sw_f32[base])) * to_f64(sw_f32[base + k_sw_cols]);
      ref_sw_bf[dst] = ref_silu(to_f64(sw_bf[base])) * to_f64(sw_bf[base + k_sw_cols]);
    }
  }
  SEPPIA_TEST_CHECK(max_abs_diff(d_sw_out_f32.download(), ref_sw_f32) < 1e-5);
  SEPPIA_TEST_CHECK(max_abs_diff(d_sw_out_bf.download(), ref_sw_bf) < 8e-2);
}

void test_linear(Rng& rng, const GpuContext& gpu) {
  {
    constexpr int k_m = 19;
    constexpr int k_n = 128;
    constexpr int k_k = 96;
    const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.35);
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.25);
    const auto bias = rand_bf16(rng, k_n, 0.15);
    const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.3);

    DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_bias(bias), d_y(std::size_t(k_m) * k_n), d_h(h0);
    nn::Linear lin{};
    lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
    lin.bias = d_bias.get();
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    nn::Ctx mc = nn::Ctx::measure();
    lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
    lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
    cuda::Arena scratch(mc.total_bytes());
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

    lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
    lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
    gpu.sync();

    const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k, &bias);
    SEPPIA_TEST_CHECK(rel_l2_diff(d_y.download(), ref) < 1e-2);
    std::vector<double> ref_h(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
    SEPPIA_TEST_CHECK(rel_l2_diff(d_h.download(), ref_h) < 1e-2);
  }

  {
    constexpr int k_m = 4;
    constexpr int k_n = 64;
    constexpr int k_k = 2304;
    const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.15);
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
    const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.25);

    DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_y(std::size_t(k_m) * k_n), d_h(h0);
    nn::Linear lin{};
    lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;

    nn::Ctx mc = nn::Ctx::measure();
    lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
    lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
    SEPPIA_TEST_CHECK(mc.total_bytes() < (std::size_t{1} << 20));
    cuda::Arena scratch(mc.total_bytes());
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

    lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
    lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
    gpu.sync();

    const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k);
    SEPPIA_TEST_CHECK(rel_l2_diff(d_y.download(), ref) < 1e-2);
    std::vector<double> ref_h(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
    SEPPIA_TEST_CHECK(rel_l2_diff(d_h.download(), ref_h) < 1e-2);
  }
}

void test_mlp(Rng& rng, const GpuContext& gpu) {
  constexpr int k_m = 16;
  constexpr int k_in = 64;
  constexpr int k_hid = 96;
  constexpr int k_out = 64;

  const auto x = rand_bf16(rng, std::size_t(k_m) * k_in, 0.35);
  const auto w_gate = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
  const auto w_up = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
  const auto w_down = rand_bf16(rng, std::size_t(k_out) * k_hid, 0.25);
  std::vector<__nv_bfloat16> w_fc1_fused;
  w_fc1_fused.reserve(w_gate.size() + w_up.size());
  w_fc1_fused.insert(w_fc1_fused.end(), w_gate.begin(), w_gate.end());
  w_fc1_fused.insert(w_fc1_fused.end(), w_up.begin(), w_up.end());

  DeviceArray<__nv_bfloat16> d_x(x), d_w_gate(w_gate), d_w_up(w_up), d_w_fused(w_fc1_fused),
      d_w_down(w_down);

  auto make_lin = [&](const __nv_bfloat16* w_ptr, int out_f, int in_f) {
    nn::Linear l{};
    l.w = {.data = w_ptr, .rows = out_f, .cols = in_f, .format = weights::DenseFormat::bf16};
    l.facts = &gpu.facts;
    l.paths = &gpu.paths;
    l.blas_workspace_bytes = std::size_t{4} << 20;
    return l;
  };

  const nn::Mlp fused_swiglu{
      .fc1 = make_lin(d_w_fused.get(), 2 * k_hid, k_in),
      .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
      .act = nn::Activation::swiglu,
  };
  const nn::Mlp split_swiglu{
      .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
      .up = make_lin(d_w_up.get(), k_hid, k_in),
      .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
      .act = nn::Activation::swiglu,
  };
  const nn::Mlp gelu_mlp{
      .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
      .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
      .act = nn::Activation::gelu_tanh,
  };

  nn::Ctx mc = nn::Ctx::measure();
  (void)fused_swiglu(mc, {nullptr, k_m, k_in});
  (void)split_swiglu(mc, {nullptr, k_m, k_in});
  (void)gelu_mlp(mc, {nullptr, k_m, k_in});
  cuda::Arena scratch(mc.total_bytes());

  DeviceArray<__nv_bfloat16> d_y_fused(std::size_t(k_m) * k_out);
  DeviceArray<__nv_bfloat16> d_y_split(std::size_t(k_m) * k_out);
  DeviceArray<__nv_bfloat16> d_y_gelu(std::size_t(k_m) * k_out);
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
    fused_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_fused.get(), k_m, k_out});
    split_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_split.get(), k_m, k_out});
    gelu_mlp.forward(c, {d_x.get(), k_m, k_in}, {d_y_gelu.get(), k_m, k_out});
  }
  gpu.sync();

  const auto g_ref = cpu_gemm_ref(x, w_gate, k_m, k_hid, k_in);
  const auto u_ref = cpu_gemm_ref(x, w_up, k_m, k_hid, k_in);
  std::vector<__nv_bfloat16> sw_act_bf(std::size_t(k_m) * k_hid);
  std::vector<__nv_bfloat16> ge_act_bf(std::size_t(k_m) * k_hid);
  for (std::size_t i = 0; i < sw_act_bf.size(); ++i) {
    sw_act_bf[i] = __float2bfloat16_rn(static_cast<float>(ref_silu(g_ref[i]) * u_ref[i]));
    ge_act_bf[i] = __float2bfloat16_rn(static_cast<float>(ref_gelu_tanh(g_ref[i])));
  }
  const auto ref_swiglu = cpu_gemm_ref(sw_act_bf, w_down, k_m, k_out, k_hid);
  const auto ref_gelu = cpu_gemm_ref(ge_act_bf, w_down, k_m, k_out, k_hid);

  SEPPIA_TEST_CHECK(rel_l2_diff(d_y_fused.download(), ref_swiglu) < 2e-2);
  SEPPIA_TEST_CHECK(rel_l2_diff(d_y_split.download(), ref_swiglu) < 2e-2);
  SEPPIA_TEST_CHECK(rel_l2_diff(d_y_gelu.download(), ref_gelu) < 2e-2);
}

std::vector<double> cpu_rope_ref(const std::vector<__nv_bfloat16>& x, int tokens, int heads,
                                 int head_dim, int row_stride, int head_offset,
                                 const std::vector<std::int64_t>& pos,
                                 const kernels::rope::Params& p) {
  const int rdim = p.rotary_dim > 0 ? p.rotary_dim : head_dim;
  const int half = rdim / 2;
  std::vector<double> ref(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) ref[i] = to_f64(x[i]);

  double lo = 0.0;
  double hi = 0.0;
  const bool yarn = p.orig_max_pos > 0 && p.scale > 1.0f;
  if (yarn) {
    constexpr double k_two_pi = 6.283185307179586476925286766559;
    const double log_t = std::log(static_cast<double>(p.theta));
    auto corr = [&](double n_rot) {
      return (static_cast<double>(rdim) *
              std::log(static_cast<double>(p.orig_max_pos) / (n_rot * k_two_pi))) /
             (2.0 * log_t);
    };
    lo = std::max(0.0, std::floor(corr(static_cast<double>(p.yarn_beta_fast))));
    hi = std::min(static_cast<double>(half - 1),
                  std::ceil(corr(static_cast<double>(p.yarn_beta_slow))));
  }
  const double span = (hi > lo) ? (hi - lo) : 1e-3;

  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t base =
          std::size_t(t) * std::size_t(row_stride) + std::size_t(head_offset + h) * head_dim;
      for (int i = 0; i < half; ++i) {
        const double base_inv =
            std::pow(static_cast<double>(p.theta), -2.0 * static_cast<double>(i) / rdim);
        double inv = base_inv / static_cast<double>(p.scale);
        if (yarn) {
          const double ramp = 1.0 - std::clamp((static_cast<double>(i) - lo) / span, 0.0, 1.0);
          inv = base_inv * ((1.0 - ramp) / static_cast<double>(p.scale) + ramp);
        }
        const double ang = static_cast<double>(pos[static_cast<std::size_t>(t)]) * inv;
        const double ce = std::cos(ang) * static_cast<double>(p.yarn_attn_scale);
        const double se = std::sin(ang) * static_cast<double>(p.yarn_attn_scale);
        const double x0 = to_f64(x[base + std::size_t(i)]);
        const double x1 = to_f64(x[base + std::size_t(i + half)]);
        ref[base + std::size_t(i)] = x0 * ce - x1 * se;
        ref[base + std::size_t(i + half)] = x0 * se + x1 * ce;
      }
    }
  }
  return ref;
}

void test_rope(Rng& rng, const GpuContext& gpu) {
  cuda::Arena scratch(4096);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

  constexpr int k_tokens = 7;
  constexpr int k_qh = 4;
  constexpr int k_kvh = 2;
  constexpr int k_hd = 128;

  {
    const auto q = rand_bf16(rng, std::size_t(k_tokens) * k_qh * k_hd);
    const auto k = rand_bf16(rng, std::size_t(k_tokens) * k_kvh * k_hd);
    DeviceArray<__nv_bfloat16> d_q(q), d_k(k);
    const kernels::rope::Params p{
        .theta = 500000.0f,
        .head_dim = k_hd,
        .rotary_dim = 64,
        .scale = 4.0f,
        .yarn_attn_scale = 1.1386f,
        .yarn_beta_fast = 32.0f,
        .yarn_beta_slow = 1.0f,
        .orig_max_pos = 4096,
    };
    const std::vector<std::int64_t> pos{0, 17, 1023, 4096, 8191, 32768, 131071};
    DeviceArray<std::int64_t> d_pos(pos);

    const nn::RoPE rope{.params = p};
    rope.apply(c, {d_q.get(), k_tokens, k_qh * k_hd}, {d_k.get(), k_tokens, k_kvh * k_hd}, k_qh,
               k_kvh, d_pos.get(), 1, 0);
    gpu.sync();

    const auto ref_q = cpu_rope_ref(q, k_tokens, k_qh, k_hd, k_qh * k_hd, 0, pos, p);
    const auto ref_k = cpu_rope_ref(k, k_tokens, k_kvh, k_hd, k_kvh * k_hd, 0, pos, p);
    SEPPIA_TEST_CHECK(max_abs_diff(d_q.download(), ref_q) < 4e-2);
    SEPPIA_TEST_CHECK(max_abs_diff(d_k.download(), ref_k) < 4e-2);
  }

  {
    const int qkv_cols = (k_qh + 2 * k_kvh) * k_hd;
    const auto qkv = rand_bf16(rng, std::size_t(k_tokens) * qkv_cols);
    DeviceArray<__nv_bfloat16> d_qkv(qkv);
    const kernels::rope::Params p{.theta = 10000.0f, .head_dim = k_hd, .rotary_dim = k_hd};
    const std::vector<std::int64_t> base_pos_dev{256};
    DeviceArray<std::int64_t> d_base(base_pos_dev);
    std::vector<std::int64_t> pos(k_tokens);
    for (int t = 0; t < k_tokens; ++t) pos[static_cast<std::size_t>(t)] = 256 + t;

    const nn::RoPE rope{.params = p};
    rope.apply_qkv(c, {d_qkv.get(), k_tokens, qkv_cols}, k_qh, k_kvh, d_base.get(), 0, 0);
    gpu.sync();

    auto ref = cpu_rope_ref(qkv, k_tokens, k_qh, k_hd, qkv_cols, 0, pos, p);
    const auto ref_k = cpu_rope_ref(qkv, k_tokens, k_kvh, k_hd, qkv_cols, k_qh, pos, p);
    for (int t = 0; t < k_tokens; ++t) {
      const std::size_t row = std::size_t(t) * qkv_cols;
      const std::size_t k_off = std::size_t(k_qh) * k_hd;
      const std::size_t k_len = std::size_t(k_kvh) * k_hd;
      for (std::size_t j = 0; j < k_len; ++j) ref[row + k_off + j] = ref_k[row + k_off + j];
    }
    SEPPIA_TEST_CHECK(max_abs_diff(d_qkv.download(), ref) < 3e-2);
  }
}

void test_embedding(Rng& rng, const GpuContext& gpu) {
  constexpr int k_vocab = 64;
  constexpr int k_dim = 128;
  const auto table = rand_bf16(rng, std::size_t(k_vocab) * k_dim, 0.8);
  const auto norm_w = rand_f32(rng, k_dim, 1.0);
  const std::vector<std::int32_t> ids{5, 0, 63, 17, 5};
  const int tokens = static_cast<int>(ids.size());

  DeviceArray<__nv_bfloat16> d_table(table);
  DeviceArray<float> d_norm_w(norm_w);
  DeviceArray<std::int32_t> d_ids(ids);
  DeviceArray<__nv_bfloat16> d_out_dev(std::size_t(tokens) * k_dim);
  DeviceArray<__nv_bfloat16> d_out_host(std::size_t(tokens) * k_dim);

  cuda::Arena scratch(4096);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

  nn::Embedding emb_dev{};
  emb_dev.table = {.data = d_table.get(), .rows = k_vocab, .cols = k_dim,
                   .format = weights::DenseFormat::bf16};
  emb_dev.forward(c, d_ids.get(), tokens, {d_out_dev.get(), tokens, k_dim});

  nn::Embedding emb_host{};
  emb_host.table = {.data = table.data(), .rows = k_vocab, .cols = k_dim,
                    .format = weights::DenseFormat::bf16};
  emb_host.norm_w = d_norm_w.get();
  emb_host.forward_host(c, ids, {d_out_host.get(), tokens, k_dim});
  gpu.sync();

  std::vector<__nv_bfloat16> gathered(std::size_t(tokens) * k_dim);
  std::vector<double> ref_plain(std::size_t(tokens) * k_dim);
  for (int t = 0; t < tokens; ++t) {
    const int id = ids[static_cast<std::size_t>(t)];
    for (int j = 0; j < k_dim; ++j) {
      const __nv_bfloat16 v = table[std::size_t(id) * k_dim + std::size_t(j)];
      gathered[std::size_t(t) * k_dim + std::size_t(j)] = v;
      ref_plain[std::size_t(t) * k_dim + std::size_t(j)] = to_f64(v);
    }
  }
  SEPPIA_TEST_CHECK(max_abs_diff(d_out_dev.download(), ref_plain) == 0.0);

  const auto ref_norm = cpu_norm_ref(gathered, tokens, k_dim, 1e-6f, false, &norm_w);
  SEPPIA_TEST_CHECK(max_abs_diff(d_out_host.download(), ref_norm) < 3e-2);
}

void test_ctx_and_graph_cache(Rng& rng, const GpuContext& gpu) {
  constexpr int k_rows = 32;
  constexpr int k_cols = 256;
  constexpr float k_eps = 1e-5f;

  const auto h_init = rand_bf16(rng, std::size_t(k_rows) * k_cols, 0.7);
  const auto w1 = rand_bf16(rng, k_cols, 0.9);
  const auto w2 = rand_bf16(rng, k_cols, 0.9);
  const auto b2 = rand_bf16(rng, k_cols, 0.1);

  DeviceArray<__nv_bfloat16> d_w1(w1), d_w2(w2), d_b2(b2);
  const nn::RmsNorm<__nv_bfloat16> rms{d_w1.get(), k_eps};
  const nn::LayerNorm<__nv_bfloat16> ln{d_w2.get(), d_b2.get(), k_eps};

  auto run_body = [&](nn::Ctx& c, __nv_bfloat16* h_ptr) {
    nn::Tensor<__nv_bfloat16> h{h_ptr, k_rows, k_cols};
    {
      auto s = c.scope();
      const auto y = rms(c, h);
      nn::add_inplace(c, h, y);
    }
    {
      auto s = c.scope();
      const auto y = ln(c, h);
      nn::add_inplace(c, h, y);
    }
  };

  nn::Ctx mc = nn::Ctx::measure();
  run_body(mc, nullptr);
  const std::size_t ws_bytes = mc.total_bytes();
  SEPPIA_TEST_CHECK(ws_bytes >= std::size_t(k_rows) * k_cols * sizeof(__nv_bfloat16));

  cuda::Arena scratch(ws_bytes);
  DeviceArray<__nv_bfloat16> d_eager(h_init), d_graph(h_init);
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
    run_body(c, d_eager.get());
  }
  gpu.sync();
  const auto eager_out = d_eager.download();

  model::GraphCache<int, int, 2> cache;
  const auto r1 = model::capture_or_replay(
      cache, 1, gpu.stream.get(),
      [&] {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        run_body(c, d_graph.get());
      },
      [] { return 42; });
  SEPPIA_TEST_EQ(r1.status, model::GraphReplay::captured);
  SEPPIA_TEST_CHECK(cache.contains(1));
  gpu.sync();
  const auto graph_out_1 = d_graph.download();

  for (std::size_t i = 0; i < eager_out.size(); ++i) {
    SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_1[i]));
  }

  d_graph.upload(h_init);
  const auto r2 = model::capture_or_replay(
      cache, 1, gpu.stream.get(), [&] { throw std::logic_error("must hit cache"); },
      [] { return 99; });
  SEPPIA_TEST_EQ(r2.status, model::GraphReplay::hit);
  gpu.sync();
  const auto graph_out_2 = d_graph.download();
  for (std::size_t i = 0; i < eager_out.size(); ++i) {
    SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_2[i]));
  }

  for (const int key : {2, 3}) {
    const auto res = model::capture_or_replay(cache, key, gpu.stream.get(), [&] {
      nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
      run_body(c, d_graph.get());
    });
    SEPPIA_TEST_EQ(res.status, model::GraphReplay::captured);
  }
  gpu.sync();
  SEPPIA_TEST_CHECK(!cache.contains(1));
  SEPPIA_TEST_CHECK(cache.contains(2));
  SEPPIA_TEST_CHECK(cache.contains(3));

  cache.evict_if([](const auto& e) { return e.key == 2; });
  SEPPIA_TEST_CHECK(!cache.contains(2));
  SEPPIA_TEST_CHECK(cache.contains(3));
  cache.clear();
  SEPPIA_TEST_CHECK(cache.entries.empty());
}

void make_split_q8_0(Rng& rng, std::size_t rows, int cols, double scale,
                     std::vector<std::int8_t>& qs, std::vector<std::uint16_t>& ds) {
  const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
  qs.resize(rows * static_cast<std::size_t>(cols));
  ds.resize(rows * blocks_per_row);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
      float vals[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        vals[j] = static_cast<float>(scale * rng.normal());
        amax = std::max(amax, std::fabs(vals[j]));
      }
      const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const __half dh = __float2half_rn(d);
      const float d_q = __half2float(dh);
      const float inv = d_q > 0.0f ? (1.0f / d_q) : 0.0f;
      ds[r * blocks_per_row + b] = static_cast<std::uint16_t>(__half_as_ushort(dh));
      for (int j = 0; j < 32; ++j) {
        const int q = std::clamp(static_cast<int>(std::lrint(vals[j] * inv)), -127, 127);
        qs[r * static_cast<std::size_t>(cols) + b * 32 + static_cast<std::size_t>(j)] =
            static_cast<std::int8_t>(q);
      }
    }
  }
}

void test_moe_prefill_routed(Rng& rng, const GpuContext& gpu) {
  constexpr int k_hidden = 2048;
  constexpr int k_inter = 512;
  constexpr int k_experts = 16;
  constexpr int k_top_k = 8;

  const kernels::moe::Shape shape{
      .hidden = k_hidden,
      .inter = k_inter,
      .experts = k_experts,
      .top_k = k_top_k,
      .softcap_act = false,
  };

  std::vector<std::int8_t> w13_qs, w2_qs;
  std::vector<std::uint16_t> w13_ds, w2_ds;
  make_split_q8_0(rng, static_cast<std::size_t>(k_experts) * (2 * k_inter), k_hidden, 0.04, w13_qs,
                  w13_ds);
  make_split_q8_0(rng, static_cast<std::size_t>(k_experts) * k_hidden, k_inter, 0.04, w2_qs, w2_ds);
  const auto router_w = rand_bf16(rng, static_cast<std::size_t>(k_experts) * k_hidden, 0.05);

  DeviceArray<std::int8_t> d_w13_qs(w13_qs), d_w2_qs(w2_qs);
  DeviceArray<std::uint16_t> d_w13_ds(w13_ds), d_w2_ds(w2_ds);
  DeviceArray<__nv_bfloat16> d_router_w(router_w);

  nn::MoE moe{};
  moe.experts = weights::Expert{
      .w13 = d_w13_qs.get(),
      .w13_scale = d_w13_ds.get(),
      .w2 = d_w2_qs.get(),
      .w2_scale = d_w2_ds.get(),
      .w13_format = weights::ExpertFormat::q8_0,
      .w2_format = weights::ExpertFormat::q8_0,
      .gate_up = weights::GateUpLayout::split,
  };
  moe.router_w = d_router_w.get();
  moe.facts = &gpu.facts;
  moe.paths = &gpu.paths;
  moe.shape = shape;
  moe.blas_workspace_bytes = std::size_t{4} << 20;

  SEPPIA_TEST_CHECK(!moe.can_prefill_routed(0));
  SEPPIA_TEST_CHECK(moe.can_prefill_routed(64));

  for (const int tokens : {1, 17, 64}) {
    const auto x = rand_bf16(rng, static_cast<std::size_t>(tokens) * k_hidden, 0.25);
    const auto logits = rand_f32(rng, static_cast<std::size_t>(tokens) * k_experts, 1.0);
    DeviceArray<__nv_bfloat16> d_x(x);
    DeviceArray<float> d_logits(logits);
    DeviceArray<__nv_bfloat16> d_y_prefill(static_cast<std::size_t>(tokens) * k_hidden);
    DeviceArray<__nv_bfloat16> d_y_routed(static_cast<std::size_t>(tokens) * k_hidden);
    DeviceArray<__nv_bfloat16> d_down(static_cast<std::size_t>(tokens) * k_top_k * k_hidden);
    DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * k_top_k);

    for (const bool use_softmax : {true, false}) {
      for (const bool pass_logits : {true, false}) {
        const float* const rl = pass_logits ? d_logits.get() : nullptr;

        nn::Ctx mc = nn::Ctx::measure();
        moe.prefill(mc, {nullptr, tokens, k_hidden}, rl, {nullptr, tokens, k_hidden}, {},
                    use_softmax);
        moe.prefill_routed(mc, {nullptr, tokens, k_hidden}, rl,
                           {nullptr, tokens * k_top_k, k_hidden}, {nullptr, tokens, k_top_k}, {},
                           use_softmax);
        cuda::Arena scratch(mc.total_bytes());

        {
          nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
          moe.prefill(c, {d_x.get(), tokens, k_hidden}, rl, {d_y_prefill.get(), tokens, k_hidden},
                      {}, use_softmax);
          moe.prefill_routed(c, {d_x.get(), tokens, k_hidden}, rl,
                             {d_down.get(), tokens * k_top_k, k_hidden},
                             {d_wts.get(), tokens, k_top_k}, {}, use_softmax);
        }
        kernels::moe::combine(reinterpret_cast<const std::uint16_t*>(d_down.get()), d_wts.get(),
                              tokens, reinterpret_cast<std::uint16_t*>(d_y_routed.get()),
                              gpu.stream.get(), shape);
        gpu.sync();

        const auto got_pf = d_y_prefill.download();
        const auto got_rt = d_y_routed.download();
        std::vector<double> ref_pf(got_pf.size());
        for (std::size_t i = 0; i < got_pf.size(); ++i) ref_pf[i] = to_f64(got_pf[i]);
        SEPPIA_TEST_CHECK(rel_l2_diff(got_rt, ref_pf) < 1e-6);
      }
    }
  }

  constexpr int k_bf_tokens = 13;
  constexpr int k_bf_inter = 128;
  constexpr int k_bf_experts = 256;
  const kernels::moe::Shape bf_shape{
      .hidden = k_hidden,
      .inter = k_bf_inter,
      .experts = k_bf_experts,
      .top_k = k_top_k,
      .softcap_act = false,
  };
  const auto w13_bf =
      rand_bf16(rng, static_cast<std::size_t>(k_bf_experts) * (2 * k_bf_inter) * k_hidden, 0.04);
  const auto w2_bf =
      rand_bf16(rng, static_cast<std::size_t>(k_bf_experts) * k_hidden * k_bf_inter, 0.04);
  const auto x_bf = rand_bf16(rng, static_cast<std::size_t>(k_bf_tokens) * k_hidden, 0.25);
  const auto logits_bf = rand_f32(rng, static_cast<std::size_t>(k_bf_tokens) * k_bf_experts, 1.0);
  DeviceArray<__nv_bfloat16> d_w13_bf(w13_bf), d_w2_bf(w2_bf), d_x_bf(x_bf);
  DeviceArray<float> d_logits_bf(logits_bf);
  DeviceArray<__nv_bfloat16> d_y_bf_pf(static_cast<std::size_t>(k_bf_tokens) * k_hidden);
  DeviceArray<__nv_bfloat16> d_y_bf_rt(static_cast<std::size_t>(k_bf_tokens) * k_hidden);
  DeviceArray<__nv_bfloat16> d_down_bf(static_cast<std::size_t>(k_bf_tokens) * k_top_k * k_hidden);
  DeviceArray<float> d_wts_bf(static_cast<std::size_t>(k_bf_tokens) * k_top_k);

  nn::MoE moe_bf = moe;
  moe_bf.shape = bf_shape;
  moe_bf.experts = weights::Expert{
      .w13 = d_w13_bf.get(),
      .w2 = d_w2_bf.get(),
      .w13_format = weights::ExpertFormat::bf16,
      .w2_format = weights::ExpertFormat::bf16,
      .gate_up = weights::GateUpLayout::split,
  };
  nn::Ctx mc_bf = nn::Ctx::measure();
  moe_bf.prefill(mc_bf, {nullptr, k_bf_tokens, k_hidden}, d_logits_bf.get(),
                 {nullptr, k_bf_tokens, k_hidden}, {}, true);
  moe_bf.prefill_routed(mc_bf, {nullptr, k_bf_tokens, k_hidden}, d_logits_bf.get(),
                        {nullptr, k_bf_tokens * k_top_k, k_hidden},
                        {nullptr, k_bf_tokens, k_top_k}, {}, true);
  cuda::Arena scratch_bf(mc_bf.total_bytes());
  {
    nn::Ctx c = nn::Ctx::over(scratch_bf.at(0), scratch_bf.capacity_bytes(), gpu.stream.get());
    moe_bf.prefill(c, {d_x_bf.get(), k_bf_tokens, k_hidden}, d_logits_bf.get(),
                   {d_y_bf_pf.get(), k_bf_tokens, k_hidden}, {}, true);
    moe_bf.prefill_routed(c, {d_x_bf.get(), k_bf_tokens, k_hidden}, d_logits_bf.get(),
                          {d_down_bf.get(), k_bf_tokens * k_top_k, k_hidden},
                          {d_wts_bf.get(), k_bf_tokens, k_top_k}, {}, true);
  }
  kernels::moe::combine(reinterpret_cast<const std::uint16_t*>(d_down_bf.get()), d_wts_bf.get(),
                        k_bf_tokens, reinterpret_cast<std::uint16_t*>(d_y_bf_rt.get()),
                        gpu.stream.get(), bf_shape);
  gpu.sync();
  const auto got_bf_pf = d_y_bf_pf.download();
  const auto got_bf_rt = d_y_bf_rt.download();
  std::vector<double> ref_bf_pf(got_bf_pf.size());
  for (std::size_t i = 0; i < got_bf_pf.size(); ++i) ref_bf_pf[i] = to_f64(got_bf_pf[i]);
  SEPPIA_TEST_CHECK(rel_l2_diff(got_bf_rt, ref_bf_pf) < 1e-6);
}

}

int main() {
  if (skip_without_gpu()) return seppia::test::k_skip_code;
  return seppia::test::run("nn_primitives", [] {
    Rng rng{20261204};
    GpuContext gpu;
    test_rms_and_layer_norm(rng, gpu);
    test_add_inplace_and_activations(rng, gpu);
    test_linear(rng, gpu);
    test_mlp(rng, gpu);
    test_rope(rng, gpu);
    test_embedding(rng, gpu);
    test_ctx_and_graph_cache(rng, gpu);
    test_moe_prefill_routed(rng, gpu);
  });
}
