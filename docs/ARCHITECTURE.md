# `170hx-qwen4` 系统架构规范

> 配套文档：[README.md](../README.md) · [简体中文 README](../README.zh-CN.md) · [BENCHMARKS.md](BENCHMARKS.md) · [sealkv.md](sealkv.md) · [PERF_ENGINEERING.md](PERF_ENGINEERING.md) · [CODING_STYLE.md](CODING_STYLE.md)

本文说明 `seppia`（纯 C++20 / CUDA 12.8 单二进制推理引擎）与 `tools/seppia-router`（零外部依赖 Go 多槽前缀亲和路由器）的当前生产架构。重点覆盖六层无环依赖底座、`Qwen4-35B-A3B` 混合执行流、`SealKV (seal4)` + `MFlashKV (QSA)` 内存模型、`INT8` Dense + `M=1..8` 融合 `Q8_0_split` MoE 与 `TP=1` 融合 Argmax、Direct-P2P `TP=2/TP=4` `< 2 KB` 分布式采样，以及单卡 `{1, 2, 3, 4, 8}` 连续批处理、图化批处理 `DFlash2` 和协作前缀分叉机制。

---

## 目录

1. [六层无环依赖 DAG 与零溢出工程底座](#1-六层无环依赖-dag-与零溢出工程底座)
2. [`Qwen4-35B-A3B` 混合执行架构与延迟融合 GDN 提交](#2-qwen4-35b-a3b-混合执行架构与延迟融合-gdn-提交)
3. [`SealKV (seal4)` 无损格型 KV 缓存、`MFlashKV (QSA)` 与三级 Direct-I/O 存储](#3-sealkv-seal4-无损格型-kv-缓存mflashkv-qsa-与三级-direct-io-存储)
4. [`INT8` Dense、`M=1..8` 融合 `Q8_0_split` MoE 与 `TP=1` 融合 Argmax (`TP=1/2/4` 通用加速)](#4-int8-densem18-融合-q8_0_split-moe-与-tp1-融合-argmax-tp124-通用加速)
5. [Direct-P2P 多卡张量并行 (`TP=2` / `TP=4`) 与 `< 2 KB` 零 Logit 聚合分布式采样](#5-direct-p2p-多卡张量并行-tp2--tp4-与--2-kb-零-logit-聚合分布式采样)
6. [单卡 `{1, 2, 3, 4, 8}` 连续批处理、图化批处理 `DFlash2`、协作前缀分叉 (`H4 + H6`) 与多槽集群路由](#6-单卡-1-2-3-4-8-连续批处理图化批处理-dflash2协作前缀分叉-h4--h6-与多槽集群路由)

---

## 1. 六层无环依赖 DAG 与零溢出工程底座

### 1.1 单向依赖拓扑

`src/` 严格维护六层无环依赖关系，对外通过无 NVCC 污染的公共契约头文件 `include/seppia/` 暴露接口，并在 `CMakeLists.txt` 中显式声明每个目标（对 `src/nn/` 与 `src/models/` 禁用 `GLOB`）：

```text
core/ -> kernels/ -> nn/ -> models/{common,qwen4}/ -> engine/ -> serve/ -> cli/
```

```mermaid
flowchart TD
    Router["tools/seppia-router (Go 前缀亲和 HTTP/SSE 集群路由)"] --> CLI["src/cli/ (seppia serve / bench / validate)"]
    CLI --> Serve["src/serve/ (OpenAI / Responses / Anthropic 协议 · 双模采样)"]
    Serve --> Engine["src/engine/ (SlotPool · 协作前缀分叉 · SRPF 调度 · Options)"]
    Engine --> Tier["src/tier/ (L2 Pinned Host + L3 O_DIRECT NVMe KV 池)"]
    Engine --> Models["src/models/qwen4/ + src/models/common/ (Qwen4Runtime · DFlash2 · GraphCache)"]
    Models --> NN["src/nn/ (Ctx 单源显存测算 · Linear · Norm · Attn · MoE · Head)"]
    NN --> Kernels["src/kernels/ (attn · blas · dense · gdn · head · moe · norm · rope)"]
    Kernels --> Core["src/core/cuda/ (AllReduce TP=2/4 · Arena · Heap · Graph · Peer · Stream)"]
    Core --> Host["src/core/host/ (GGUF/Safetensors · mmap · perf 遥测 · log)"]
```

### 1.2 `nn::Ctx` 单源显存测算与零分配热路径

- **单源显存测算（[src/nn/ctx.h](../src/nn/ctx.h)）**：前向执行路径同时承担 `measure()` 干跑测算与 `run()` 实跑执行。`nn::Ctx` 在测算阶段精确追踪每一段临时张量生命周期（包含辅助流 `aux_stream` 的独立暂存区），一次性向 `cuda::Arena` 申请固定显存；在 CUDA Graph 捕获与解码热路径中完全杜绝动态分配。
- **静态热路径门禁（[scripts/perf_lint.py](../scripts/perf_lint.py)）**：`python3 scripts/perf_lint.py --strict` 以零基线、零豁免方式拦截以下违规：
  - `src/` 与 `include/` 中任意 `cudaDeviceSynchronize()`；
  - 算子、模型与解码热路径中的 `cudaStreamSynchronize()`、`cudaMalloc()`、`cudaFree()`、`cudaMallocAsync()`、`cudaMallocManaged()`；
  - `src/kernels/blas/blas.cpp` 之外未缓存的 `cublasLtMatmulAlgoGetHeuristic()`；
  - `src/cli/` 与 `src/engine/host/options.cpp` 之外未缓存的 `getenv()` / `std::getenv()`；
  - `src/kernels/` 中可变 `__device__` 全局邮箱变量（必须显式传递调用方拥有的 `Arena` 工作区指针）；
  - 未校验主机可用内存预算的无界锁页内存分配。
- **SM80 零寄存器溢出纪律**：所有修改的 CUDA 核函数均按生产张量形态接受 `cuobjdump` 静态审计，强制要求 `0 B` 栈帧（`STACK`）、`0 B` 本地显存（`LOCAL`）与 `0` 条 SASS `STL`/`LDL` 指令；任何快路径回退都必须通过 `perf::state().note(...)` 显式写入 `[seppia:perf:warn]` 遥测，禁止静默降级。

---

## 2. `Qwen4-35B-A3B` 混合执行架构与延迟融合 GDN 提交

### 2.1 模型结构参数（[src/models/qwen4/arch.h](../src/models/qwen4/arch.h)）

| 结构维度 | 参数值 | 架构说明 |
| :--- | :--- | :--- |
| **总层数与混合比例** | `40` 层 = `30` 层 `GDN` + `10` 层 `QSA` | 每 `4` 层插入 `1` 层全注意力稀疏检索层（`k_full_interval = 4`） |
| **残差流拓扑** | `4`-Stream `mHC`（`hc_count = 4`, `hidden = 2048`, `hc_dim = 8192`） | 低秩瓶颈 `hc_lowrank = 256`，每子块前混合 `4 -> 1`、后回注 `1 -> 4` |
| **全注意力 `QSA` 层** | `q_heads = 16`, `kv_heads = 2`, `head_dim = 256`, `rotary_dim = 64` | 配合 `4:1` `FP8` 索引器（`idx_q_heads = 4`, `idx_kv_heads = 1`, `idx_head_dim = 128`, Top-`512` 块 = `2,048` 活跃 token） |
| **门控线性层 `GDN`** | `gdn_k_heads = 16`, `gdn_v_heads = 32`, `gdn_head_dim = 128`, `conv_k = 4` | `FP32` 递推状态 `[32, 128, 128]` + 卷积历史状态，30 层固定 `62.81 MiB` |
| **专家混合 `MoE`** | `experts = 256`, `top_k = 8`, `moe_inter = 512`, `shared_inter = 512` | 门控共享专家与路由专家并行执行，权重格式为 `Q8_0_split` |
| **词表与 `PLE` 层** | `vocab_size = 248,320`；Layer 1 挂载 `20.5B` 3-gram `PLE` 表 | `PLE` 词表宿主机只读 `mmap`（`0 GiB` VRAM），双缓冲锁页环 + 后台 `PlePretouchWorker` 与 Layer 0 计算重叠 |

### 2.2 单层前向数据流（CUDA Graph 内融合执行）

```mermaid
flowchart LR
    HCIn["4-Stream HC 状态 (8192 BF16)"] --> PreAttn["hc_down_inject_silu_int8 + hc_up_pre_mix_int8"]
    PreAttn --> BranchAttn{"GDN 层 (30) 或 QSA 层 (10)"}
    BranchAttn -->|"GDN"| GDN["QKVZ/BA GEMV -> conv1d -> FP32 递推 -> 门控 RMSNorm -> O 投影"]
    BranchAttn -->|"QSA"| QSA["QKV + Idx 投影 -> QSA FP8 Top-512 召回 -> SealKV seal4 解码 -> O 投影"]
    GDN --> PostAttn["allreduce_hc_post_combine (TP=2/4 融合 AR + HC 合并 + 下层分组 RMSNorm)"]
    QSA --> PostAttn
    PostAttn --> PreMLP["hc_up_pre_mix_int8 (同步输出 BF16 x 与预量化 x_q8)"]
    PreMLP --> MainStream["主 stream: Router + moe_up_q8_split_*_preq + moe_down (Q8_0_split)"]
    PreMLP --> AuxStream["aux_stream (SharedAuxMode): shared_gate + shared_up + SwiGLU + shared_down"]
    MainStream --> PostMLP["aux_join_event -> allreduce_hc_post_combine (加权共享 MLP + AR + HC 合并 + 下层 RMSNorm)"]
    AuxStream --> PostMLP
```

### 2.3 延迟融合 GDN 提交 (`H5`)

在 `DFlash2` 投机解码的一轮 `M` 宽（如 `M=8`）前向验证中，30 层 `GDN` 与 Layer 1 `PLE` 卷积状态只能保留被接受前缀 `accepted_idx` 对应的中间快照。若在每层结束后立即执行独立设备拷贝，会产生数十次高开销 HBM 拷贝与流调度开销。

当前架构在验证前向阶段将状态快照写入连续快照区，并将所有待提交描述符预打包为 `SnapCopyDesc` 数组（[src/models/qwen4/qwen4_kernels.h](../src/models/qwen4/qwen4_kernels.h)）。当采样器在 GPU 端确定 `accepted_idx_dev` 后，仅通过单次融合内核 `commit_snap_states_batched` 与 `ReplayCommitParams` 延迟完成全模型 GDN/PLE 状态提交，彻底消除逐层快照拷贝停顿。

---

## 3. `SealKV (seal4)` 无损格型 KV 缓存、`MFlashKV (QSA)` 与三级 Direct-I/O 存储

### 3.1 为什么默认使用 `seal4`

[src/gpu/host/profile.cpp](../src/gpu/host/profile.cpp) 在识别到 `Qwen4` 架构后默认选中 `kv::Format::seal4`（`4-bit K / 4-bit V` 维特比格型量化 CPTC，详见 [sealkv.md](sealkv.md)）。相较更激进的低比特 V 压缩格式，`seal4` 在保持 K 与 V 同为 4-bit 格型精度的同时，避免长程多 Agent 推理、结构化 JSON 生成和复杂代码上下文中出现 V 通道精度退化，在全词表 `248,320` Logit 校验中达到 `100%` Top-1 一致率（`TP=1` / `TP=4`）。

### 3.2 `seal4` 精确字节布局与显存占用（[include/seppia/kv.h](../include/seppia/kv.h)）

`10` 层全注意力各维持三段结构：
1. **无损 `BF16` 保护区（固定 `7.50 MiB`）**：前 `128` token Prefix Sink + 最近 `240` token 环形尾窗（`256` 物理槽），不经任何量化；
2. **`seal4` 16-token 格型压缩池**：每 `16` token 对 `head_dim = 256`（`h = 2` 组 `128` 维）做沃尔什-阿达玛旋转与 `FP32` 均值剥离，每块每 KV 头占用 `2,112 B (K) + 2,112 B (V) + 288 B (aux) = 4,512 B`（折合 `5,640 B/token`，相对 `BF16` 的 `20,480 B/token` 压缩 **`3.63×`**）；
3. **`MFlashKV (QSA)` `4:1` `FP8` 稀疏块索引**：每 `4` token 压缩为 `1` 个 `128` 维 `FP8` 块描述符，解码期按 Top-`512` 块（`2,048` 活跃 token）稀疏召回并解包。

| 序列状态组件 (`Qwen4-35B-A3B`, `TP=1`) | `256K` (`262,144` tok) | `1M` (`1,048,576` tok) | 对比 `BF16` `1M` |
| :--- | ---: | ---: | ---: |
| `10` 层 `seal4` 主 KV 压缩池 | `1.38 GiB` | `5.51 GiB` | `20.00 GiB` (**节省 `14.49 GiB`**) |
| `10` 层 `BF16` Sink (`128`) + 尾窗 (`256`) | `7.50 MiB` | `7.50 MiB` | `0 MiB` |
| `10` 层 `QSA` `4:1` `FP8` 稀疏块索引 | `80.02 MiB` (`0.08 GiB`) | `320.02 MiB` (`0.31 GiB`) | `320.02 MiB` |
| `30` 层 `FP32` `GDN` 递推与卷积状态 | `62.81 MiB` (`0.06 GiB`) | `62.81 MiB` (`0.06 GiB`) | `62.81 MiB` |
| **单槽完整序列总显存** | **`1.52 GiB`** | **`5.89 GiB`** | `20.38 GiB` (**总压缩 `3.46×`**) |

### 3.3 `TP=4` QSA KV 头复制与精确 `device_shares()` 预算

`Qwen4-35B-A3B` 全注意力仅有 `kv_heads = 2`，而 `TP=4` 有 `4` 个计算 rank。引擎在 [src/models/qwen4/qwen4.cpp](../src/models/qwen4/qwen4.cpp) 中执行 KV 头配对复制：
- `rank 0`、`rank 1` 各持 `4` 个 Q 头并复制 `kv0`；
- `rank 2`、`rank 3` 各持 `4` 个 Q 头并复制 `kv1`；
- `local_model_.kv_heads = 1`，`Qwen4Runtime::device_shares()` 向上层显存规划器精确上报每卡 `kv_share = local_kv_heads / full_kv_heads = 0.50`（而非按 `1/tp = 0.25` 低估），保证 `fit_ctx_or_throw()` 在所有上下文长度下零显存超售。

### 3.4 三级 `O_DIRECT` KV 驻留池与主机 `mmap` PLE 隔离

- **三级存储（[src/tier/](../src/tier/)）**：`L1 GPU VRAM <-> L2 Pinned Host RAM <-> L3 O_DIRECT NVMe SSD`。L3 使用锁页双缓冲流式直接 I/O 绕过操作系统页缓存，防止冷会话换入换出挤出宿主机 DDR4 中只读 `mmap` 驻留的 `20.5B` PLE 词表。
- **SSD 寿命保护**：通过 `SlotPool` 脏位追踪（`checkpoint_dirty`）、`--min-park-tokens 4096` 与 `--min-park-delta-tokens 4096` 拦截短前缀与小增量重复落盘。

---

## 4. `INT8` Dense、`M=1..8` 融合 `Q8_0_split` MoE 与 `TP=1` 融合 Argmax (`TP=1/2/4` 通用加速)

`Qwen4-35B-A3B` 解码期单 token 仅激活 `8 / 256` 专家（`~3B` 活跃参数），性能由 HBM2e 带宽、内核启动次数与重复量化开销共同决定。Wave 2 与 Wave 3 对 `INT8` Dense、`Q8_0_split` MoE 与 `lm_head` 实施全路径协同重构：

### 4.1 预量化 `x_q8` 融合与 `M=1..8` 全路径 `up -> act_q8 -> down` 融合 MoE

1. **融合输出 `x_q8`**：`hc_up_pre_mix_int8`（[src/models/qwen4/qwen4_kernels.cu](../src/models/qwen4/qwen4_kernels.cu)）在生成 4 流混合激活 `mixed (BF16)` 的同时，直接将量化后的 `Q8_1` 码字 `q8_qs` 与块缩放 `q8_ds` 写入工作区，零额外内存读写。
2. **`M=1` 融合 `up -> act_q8 -> down`**：`moe_up_q8_split_m1_preq_kernel`（[src/kernels/moe/moe_device.cuh](../src/kernels/moe/moe_device.cuh)）直接读取 `x_q8`，在完成门控 SwiGLU 激活后直接输出 `act_q8` 到工作区（`supports_q8_fused_up_down`），由 `moe::down` 直接消费 `act_q8_ready = true`，彻底绕开 `BF16` 中间张量回写与重读。
3. **`M=2..8` 投机验证与批处理融合 `up -> act_q8 -> down` (Wave-3B)**：`moe_up_q8_split_multi_preq_kernel<..., k_emit_q8 = true>`（[src/kernels/moe/moe_device.cuh](../src/kernels/moe/moe_device.cuh)、[src/kernels/moe/up.cu](../src/kernels/moe/up.cu)）复用预量化 `x_q8`，在共享内存 `s_act` 内直接量化 SwiGLU 结果并写出 `Q8Block` 供 `moe_down_q8_split_multi_preq_kernel`（[src/kernels/moe/down.cu](../src/kernels/moe/down.cu)）直接消费（`act_q8_ready = true`，[src/models/qwen4/qwen4_forward.cpp](../src/models/qwen4/qwen4_forward.cpp)）。这在 `M=2..8` 投机校验与连续批处理解码中彻底省去 `BF16` 中间激活往返及二次 `quantize_q8_1_global_kernel` 启动，在 `sm_80` 上经 `cuobjdump` 验证 `0 B` 栈帧、`0 B` 本地显存与 `0` 条 SASS `STL`/`LDL`。

### 4.2 双流并发：`SharedAuxMode` 将共享 MLP 与 MoE 在 CUDA Graph 内重叠

在 [src/models/qwen4/qwen4_forward.cpp](../src/models/qwen4/qwen4_forward.cpp) 中，每层 MLP 的共享专家分支与路由专家分支无数据依赖。引擎通过 `SharedAuxMode::{q8_swiglu, native_gemv}` 在单张 CUDA Graph 内部创建分支并发：
- 主 `stream` 记录 `aux_fork_event` 后继续执行 `router + moe_up + moe_down`；
- 独立 `aux_stream` 等待 `aux_fork_event`，在每流专属的 `Q8StreamScratchSlot`（[src/kernels/dense/gemv.cu](../src/kernels/dense/gemv.cu)）上并行执行 `shared_gate + shared_up + swiglu + shared_down`；
- `aux_stream` 记录 `aux_join_event`，主 `stream` 等待汇合后进入 `hc_post_combine` / `allreduce_hc_post_combine`；
- `nn::Ctx::measure()` 与运行路径严格对称，确保双流暂存区绝无地址别名冲突。

### 4.3 内联小 K 算子与 `TP=4` 专用 MoE 核函数（零 `dequant_fallback`）

在 `TP=4` 下，中间维度切分为 `inter = 128`（`TP=2` 为 `256`，`TP=1` 为 `512`），此前因小 K 形态缺失原生核函数会触发 `4,432` 次 `dequant_fallback`。当前版本补齐全部专用路径：
- **内联小 K `Q8_0_split` MMA**：`supports_inline_small_k_q8_split` 覆盖 `K in {128, 256, 512}`；
- **原生 `BF16/FP8/INT8` `GEMV`**：补齐 `K in {128, 1024}` 原生核函数，覆盖 `TP=4` 的 `shared_down` 与注意力输出投影；
- **`TP=4` MoE 下投影核**：新增 `TileSpec::h2048_i128_e256`、`Q8Split4RowsDown<128>`（每线程仅 `1 uint4/lane` 向量化加载）以及 `combine_ybuf_to_sbuf` 跨步归约，将 `TP=4` 运行期 `dequant_fallback` 降至 **`0`**。

### 4.4 `TP=1` / 非切分贪婪 `HeadMode::fused_argmax` (Wave-3A)

对于未切分词表的 `TP=1`（及 `PP=2` 尾段 `st.head`），Wave-3A 在 [src/models/qwen4/qwen4_internal.h](../src/models/qwen4/qwen4_internal.h)、[src/models/qwen4/qwen4_forward.cpp](../src/models/qwen4/qwen4_forward.cpp)、[src/models/qwen4/qwen4_spec.cpp](../src/models/qwen4/qwen4_spec.cpp) 与 [src/models/qwen4/qwen4_kernels.cu](../src/models/qwen4/qwen4_kernels.cu) 中引入 `HeadMode::fused_argmax`：
- 当处于贪婪解码（`temperature <= 0`，或非投机单步 `top_k == 1`）、无 forced token 且 `can_fuse_unsharded_argmax(m)`（即 `kernels::dense::supports_gemv_topk(lm_head, m, 1)`）成立时，`emit_decode_segment` 直接调用 `kernels::dense::gemv_topk(..., top_k = 1)` 与 `kernels_q4::reduce_topk1_argmax`，将最终 `argmax` token ID 直接写入 `state_->dev_argmax`，彻底省去 `[m, 248320]` FP32 Logits 显存写回与再次读取。
- 当重复/频率/存在惩罚（repetition/frequency/presence）激活时，通过 `kernels::dense::GemvTopkPenalty`（结合 `st.dev_penalty_state`、`st.dev_pen_cfg` 与 `GraphKey::with_penalty`）直接在 `gemv_topk` 核内施加惩罚；非贪婪采样、forced token、批处理异构采样或不支持 `supports_gemv_topk` 的词表形态自动走 `HeadMode::full_logits`。

---

## 5. Direct-P2P 多卡张量并行 (`TP=2` / `TP=4`) 与 `< 2 KB` 零 Logit 聚合分布式采样

### 5.1 张量切分几何表（`Qwen4-35B-A3B`）

| 切分维度 | `TP=1` | `TP=2` | `TP=4` | 说明 |
| :--- | ---: | ---: | ---: | :--- |
| 注意力 Q 头 (`q_heads`) | `16` | `8` / 卡 | `4` / 卡 | 按头列切分，`O` 投影行切分后 AllReduce |
| 注意力 KV 头 (`kv_heads`) | `2` | `1` / 卡 | `1` / 卡 *(复制)* | `TP=4` 按 `{0,1}->kv0, {2,3}->kv1` 复制，`kv_share = 0.50` |
| `GDN` K / V 头 | `16 / 32` | `8 / 16` | `4 / 8` | 递推状态按头完全切分，无跨卡状态通信 |
| `MoE` / 共享专家中间维 | `512 / 512` | `256 / 256` | `128 / 128` | `down` 投影行切分后单次融合 AllReduce |
| `lm_head` 局部词表 (`vocab_loc`) | `248,320` | `124,160` | `62,080` | 全词表行切分，零全词表 FP32 聚合 |

### 5.2 1-Shot Direct-P2P `AllReduce` 与融合 `allreduce_hc_post_combine`

- **1-Shot Direct-P2P All-to-All（[src/core/cuda/allreduce.h](../src/core/cuda/allreduce.h), `allreduce.cu`）**：支持 `N in {2, 4}`，无 NCCL 依赖，适配 PCIe Gen2/3/4/5 与 NVLink。各 rank 在寄存器中通过 `uint4` 向量直拉对端分片，采用双缓冲信用序列协议免除额外全局栅栏；内建硬件 `timeout_ns` 检测、`AllReduceFault` 故障上报、`recover()` 恢复以及 `AllReduceBackend::host_bounce` 自动回退。四卡归约强制按固定 IEEE-754 树状次序 `(r0 + r1) + (r2 + r3)` 累加，保证所有 rank 获得逐比特完全一致的结果。
- **融合 `allreduce_hc_post_combine`（`N in {2, 4}`）**：将 `add_gated_shared_bf16`、跨卡 `AllReduce`、`4`-stream `mHC` 后合并以及下一层的分组 `RMSNorm` 合并为单个 CUDA 内核。在每层 Attention 出口与 MoE 出口（共 80 处边界）各省去 `2` 次内核启动与 `2` 次 HBM 往返。
- **`TpPool`（[src/models/qwen4/qwen4.cpp](../src/models/qwen4/qwen4.cpp)）**：零堆分配多卡工作线程池，结合短自旋（`4,000` 次）与 Dekker `std::memory_order_seq_cst` 睡眠/唤醒协议，实现亚微秒级多 rank CUDA Graph 并发派发。

### 5.3 `< 2 KB` 零 Logit 聚合分布式采样与切分 `DFlash2` 反嵌入

传统张量并行在每轮投机验证（`M=8`）时将 `[8, 248320]` FP32 Logits 跨 PCIe 汇总到 rank 0，单轮传输高达 `7.95 MB`（`M=4` 为 `4 MB`），在 PCIe Gen2 x16 上成为硬瓶颈。Seppia 在所有采样模式下彻底消除了全词表聚合：

```mermaid
flowchart LR
    subgraph Naive["传统方案 (已淘汰)"]
        N1["各 Rank 局部 Logits"] -->|"4~8 MB FP32 Gather"| N2["Rank 0 全词表 Softmax / 采样"]
    end
    subgraph Seppia["Seppia 分布式采样 (现行方案)"]
        S1["各 Rank 局部 lm_head (vocab / tp)"] -->|"T=0: gemv_mma_q8_split_topk -> 64 B ValId"| S2["reduce_sharded_argmax"]
        S1 -->|"temp>0 无截断: 128 B ShardedVerifyStats"| S3["sharded_verify_decide + sharded_gumbel_max (< 256 B)"]
        S1 -->|"top_k<=32 + min_p + top_p: <= 2 KB ValId"| S4["sharded_topk_from_logits -> sharded_topk_sample_step1 / verify_decide"]
    end
```

1. **贪婪解码 (`T = 0.0`)**：各 rank 执行融合 `gemv_mma_q8_split_topk_kernel` 计算局部 `ValId{val, id}`，仅向 rank 0 聚合 `M × 8 B`（`M=8` 仅 **`64 B`**），由 `reduce_sharded_argmax` 产出全局最优 token。
2. **无截断随机采样 (`T > 0`, 无 `top_k/top_p/min_p`)**：各 rank 独立计算局部 `row_max`、`row_sum` 与草稿 token 局部 Logit（`ShardedVerifyStats`, `128 B`），经 `sharded_verify_decide` + 分布式 `sharded_gumbel_max` + `sharded_verify_finalize_next` 完成严格等价的投机校验与残差重采样，总 P2P 传输 **`< 256 B`**。
3. **带过滤采样 (`top_k <= 32` + `min_p` + `top_p`)**：各 rank 执行 `sharded_topk_from_logits` 仅提取局部 Top-K `ValId` 对（`M × top_k × 8 B`，例如 `M=8, top_k=32` 仅 **`2 KB`**，`top_k=20` 仅 **`1.28 KB`**），聚合到 rank 0 后由 `sharded_topk_sample_step1`（单步采样）或 `sharded_topk_verify_decide`（投机校验）完成精确过滤与采样。该路径直接复用既有 `HeadMode::sharded_logits` 计算图，**新增 `0` 个 CUDA Graph 键**。
4. **切分 `DFlash2` 草稿反嵌入（`top_k = 16`）**：通过 `draft::ShardedUnembedTopk` 回调（[include/seppia/draft.h](../include/seppia/draft.h)）与成对多卡图（`SlotState::draft_graph -> ShardedUnembedState::graphs -> SlotState::draft_post_graph`），草稿器隐藏态在各 rank 局部 `lm_head` 并行提取 Top-16 候选后仅聚合轻量 `ValId` 块回 rank 0，避免在 rank 0 冗余保存一份完整词表权重。

---

## 6. 单卡 `{1, 2, 3, 4, 8}` 连续批处理、图化批处理 `DFlash2`、协作前缀分叉 (`H4 + H6`) 与多槽集群路由

### 6.1 `{1, 2, 3, 4, 8}` 精确分桶 CUDA Graph 与图化批处理 `DFlash2` (Wave-3A)

- **五档静态图桶（[src/models/qwen4/arch.h](../src/models/qwen4/arch.h)）**：`bucket_batch_size` 将活跃槽数精确映射至 `{1, 2, 3, 4, 8}`，`batch_draft_cap` 按 `k_qwen4_batch_m_budget = 8` 分配每槽投机草稿上限（`B=1 -> 7`, `B=2 -> 3`, `B=3 -> 2`, `B=4 -> 1`, `B=8 -> 0`），由设备端描述表 `Qwen4BatchLaneDesc` 驱动各槽独立位置、KV 指针与惩罚状态。新增精确 `B=3` 桶消除了此前 3 路 `1M seal4` 槽位向上取整到 `B=4` 带来的 25% 空闲填充计算浪费。
- **全图化批处理 `DFlash2`（[src/models/common/dflash2.h](../src/models/common/dflash2.h), [dflash2.cpp](../src/models/common/dflash2.cpp), [dflash2_kernels.cu](../src/models/common/dflash2_kernels.cu)）**：
  - `BF16` 5 层块扩散草稿器（默认 `k_default_min_confidence = 0.40f`）通过 `model::GraphCache` + `model::capture_or_replay` 将多槽批提交（`batch_commit_graphs_`，键 `BatchCommitKey{total_rows, stream}`）、批草稿前向波次（`batch_draft_graphs_`，键 `BatchDraftKey{wave_n, pred_k, stream}`）以及切分反嵌入后处理（`batch_draft_post_graphs_`）全部纳入 CUDA Graph 回放。
  - `Qwen4Runtime::step_decode_batch`（[src/models/qwen4/qwen4_batch.cpp](../src/models/qwen4/qwen4_batch.cpp)）经 `draft::BatchAdvanceReq::max_draft_tokens`（[include/seppia/draft.h](../include/seppia/draft.h)）向草稿器透传当前桶的 `draft_cap`；`DFlash2` 在因果模式下按 `eff_blk = min(block_size, shift_label ? num_pred : num_pred + 1)` 收缩块长减少冗余注意力与 MLP 计算，并在设备端通过 `BatchDraftWaveDesc::slot_cap` 对每槽提议长度做精确截断。
  - 批描述表采用 16 槽锁页环（`k_batch_desc_ring = 16`，`BatchCommitDevDesc` / `BatchDraftWaveDesc`）配合每槽 `cuda::Event` 同步，在析构与重配置路径由 `drain_desc_rings()` 保障生命周期安全；lm_head Top-K 或图捕获回退通过 `perf::state().note("draft_topk_fallback", ...)` 与 `dflash2_batch_graph_fallback` 显式遥测，并同步删除了全部 6 个旧版非 `_dev` 批包装核（`pack_commit_taps_batched`、`fused_kv_norm_rope_store_batched`、`set_batch_draft_params`、`fused_qkv_norm_rope_batched`、`block_attention_batched`、`selector_walk_batched`，净删约 350 LOC）。

### 6.2 SRPF 切片抢占与协作共享前缀分叉 (`H4 + H6`)

多 Agent 并发场景下常出现 `4-8` 个请求携带完全相同的 `16K+` 系统/仓库前缀同时到达。若逐路冷预填充，会产生 `C×` 重复计算与数十秒的队头阻塞。

[src/engine/cuda/slot_pool.h](../src/engine/cuda/slot_pool.h) 实现了 `H4 + H6` 协作前缀分叉与 SRPF 抢占调度：
1. **前缀对齐识别**：`shared_fork_prefix_tokens` 检测排队与预填充中的请求间最长公共前缀，按 `k_seal_block_tokens = 16` 向下对齐（最小触发长度 `k_min_shared_prefix_fork_tokens = 512`）。
2. **先导槽唯一冷预填充**：`plan_cooperative_prefill` 选定单个先导槽优先推进至 `target_fork_pos`，其余共享相同前缀的从属槽暂缓重复预填充（同时用 `starvation_slices` 防止异构非共享短请求饥饿）。
3. **卡内 HBM2e 零重算分叉**：先导槽到达 `target_fork_pos` 时调用 `save_shared_prefix_checkpoint`，随后通过 `clone_shared_prefix_to_slot` 在 GPU HBM2e 内部异步复制 `seal4` KV 池、`QSA` 索引、`GDN`/`PLE` 状态及 `DFlash2` 环形状态到各从属槽；各从属槽仅需预填充各自独有的尾部后缀即可进入连续批处理解码。
4. **SRPF 可重入预填充切片**：长上下文预填充按 `--prefill-slice`（默认 `4096` token）切片执行，每片间隙穿插活跃解码轮次与短请求，消除长文预填充造成的交互卡顿。

### 6.3 协议兼容层与多槽前缀亲和集群路由 (`0ac4f77`)

- **协议层与低延迟传输（[src/serve/](../src/serve/)）**：单端口原生支持 OpenAI `/v1/chat/completions`、有状态 `/v1/responses`（`previous_response_id` 链式上下文）、Anthropic `/v1/messages` 与 `/v1/messages/count_tokens`，内置 `Qwen4` Thinking ON/OFF 双模默认采样和推理循环守护。`src/serve/http.cpp` 的 `configure_socket` 在全平台（Linux 与 Windows）对服务套接字启用 `TCP_NODELAY`（Linux 同时配置 TCP keep-alive 与 `TCP_USER_TIMEOUT`），避免 SSE 流式 token 触发 Nagle 聚合停顿。
- **多槽集群路由层（[tools/seppia-router/](../tools/seppia-router/)）**：零外部依赖 Go HTTP/SSE 路由器针对多卡连续批处理集群完成全面重构（`0ac4f77`）：
  - **多槽容量感知与 `vramSlots` LRU**：通过 `/health` 实时采集各卡 `max_batch` 与 `running_slots`，在每个 Worker 上维护与 `--max-batch`（`1..8`，生产 `1M` 甜点为 `3`）对齐的多槽 `vramSlots` LRU 表（追踪 `leafHash` 与 `persisted` 状态）。
  - **`inflightPrefixes` 并发 `H4+H6` 共享前缀归并**：当多路携带相同长前缀的冷请求同时到达时，路由器将它们归并至同一张仍有空闲批槽位的 GPU，触发卡内 HBM2e `clone_slot_checkpoint` 零重算分叉，避免多卡各自重复冷预填充。
  - **高可靠连接治理与热路径零分配**：限制上游保活连接池（`MaxIdleConns=32`, `MaxIdleConnsPerHost=4`, `IdleConnTimeout=3s`）防止耗尽 `cpp-httplib` 工作线程；实施 2-strike 健康探测迟滞（`healthFailThreshold=2`）、`<250 ms`（`staleConnRetryWindow`）安全陈旧保活连接单次重试、按后端宿主机隔离的 `ssdRestoreSems` 并发信号量、`toolsCanonCache` v1 比特精确 SHA-256 工具定义缓存、零分配流式 JSON 字符串解转义（`unescapeJSONStringToBuf` / `streamUnescapeJSONString`），以及紧凑型 `affinity.json` 原子持久化。
