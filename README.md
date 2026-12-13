<h1 align="center">170HX-Seppia-MFlashKV-Qwen4</h1>

<h4 align="center">
面向 <code>NVIDIA CMP 170HX 64GB</code> / <code>A100</code> (<code>SM80</code>) 的纯 C++20 / CUDA 12.8 百万上下文 <code>Qwen4-35B-A3B</code> 生产推理引擎<br>
<code>SealKV (seal42)</code> + <code>MFlashKV (QSA)</code> 亚字节 KV 压缩 · <code>O_DIRECT</code> <code>2 × 8 MiB</code> 锁页双缓冲 NVMe 三级 KV 存储 · <code>DFlash2</code> <code>BF16</code> 投机解码 · <code>1..8</code> 动态连续批处理 · <code>seppia-router</code> 多卡前缀亲和集群
</h4>

<p align="center">
  <a href="#核心架构与生产实测亮点"><b>架构亮点</b></a> ·
  <a href="#1-精确模型与权重清单防乱码黄金组合--sha-256-校验"><b>黄金模型清单</b></a> ·
  <a href="#2-编译安装说明seppia-cuda-引擎--seppia-router-前缀亲和路由"><b>编译安装</b></a> ·
  <a href="#3-完整启动参数与认知补丁配置单卡直跑--3-卡集群-systemd-生产模板"><b>启动与集群配置</b></a> ·
  <a href="#4-官方双模采样参数与客户端接入codex-desktop--openai-sdk"><b>采样与客户端接入</b></a> ·
  <a href="#5-seal42-精度对比与-3--cmp-170hx-64gb-实测性能基准"><b>精度与性能基准</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>架构白皮书</b></a> ·
  <a href="docs/BENCHMARKS.md"><b>完整评测档案</b></a>
</p>

---

## 核心架构与生产实测亮点

**`170HX-Seppia-MFlashKV-Qwen4`** 是纯 C++20 / CUDA 12.8 原生零 Python 依赖的百万上下文推理与多 Agent 并发服务栈（单二进制 `seppia` + 零外部依赖 Go 前缀亲和路由器 `seppia-router`），专为 **`NVIDIA CMP 170HX 64GB` (`GA100 SM80`)** 多卡无 NVLink 服务器打造：

- **纯 C++20 / CUDA 12.8 零寄存器溢出底座**：严格遵循 6 层无环依赖（`core → kernels → nn → models → engine → serve → cli`），热路径 **0** `cudaMalloc` / **0** `cudaDeviceSynchronize`（由 `scripts/perf_lint.py --strict` CI 门禁强制拦截），跨 **`16,884` 个编译算子实例**（`14.1M` 条 SASS 指令）完成 `cuobjdump` 静态审计，达成 **`0 B` 栈帧、`0` `STL`、`0` `LDL` 零寄存器溢出**。
- **单卡 `64GB CMP 170HX` 跑满 `1M` (`1,048,576`) 上下文 (`4.64 GiB` 全序列状态)**：融合 **`SealKV` (`seal42` 4-bit K / 2-bit V `L=10` 维特比格型量化，10 层主 KV 仅 `4.26 GiB`)** 与 **`MFlashKV` (`QSA` 4:1 `FP8` 稀疏块检索 + `256 MiB` 8 波次 `1`-bit 稀疏并集按需解包)**，加上 30 层 `FP32` GDN 线性状态（恒定 `62.81 MiB`）与 `7.50 MiB` `BF16` Sink/滑窗，**`1M` 完整序列状态仅占 `4.64 GiB`（纯 KV + QSA 索引 `4.58 GiB`）**。单卡运行 `Qwen4-35B-A3B-Uncensored-Q8_0` + `DFlash2`（`20.5B` PLE 词表宿主机 `mmap` `0.00 GiB` 显存），`16K` 代码解码峰值 **`430.5 tok/s`**（冷预填充 **`8,783.9 tok/s`**），在 **`1,042,969` token** 百万深度下仍稳定输出 **`333.3 tok/s`**（相比 `4K` 保持 **`79.5%`** 速度），峰值显存恒定 **`40.88 GiB` (`41,860 MiB`)**，留有 **`23.12 GiB`** HBM2e 空闲余量。
- **`O_DIRECT` `2 × 8 MiB` 锁页双缓冲 NVMe SSD 三级 KV 存储（`1.94–2.76 GB/s` 恢复 + 5 重 SSD 寿命保护）**：`L1 GPU VRAM ↔ L2 Pinned DDR4 HostRam ↔ L3 O_DIRECT NVMe SSD` 通过 `2 × 8 MiB` 锁页双缓冲流式异步 DMA 换入换出，实测 NVMe 冷会话恢复吞吐达 **`1.94–2.76 GB/s`**（完全绕过 Linux 页缓存，`200+ GB` KV 换入换出绝不挤出宿主机 `30 GiB` DDR4 中 `mmap` 驻留的 `20.5B` PLE 词表）。配合 `checkpoint_dirty` 脏位追踪、`HostRam` L2 脏页合并、`--min-park-tokens 4096`、`--min-park-delta-tokens 4096` 与 `300 s` 惰性 `mtime` 节流，真机实测解码期 **`0 B/tok`** SSD 写入。
- **动态连续批处理 (`--max-batch 1..8`) + `40 ms` HBM2e 前缀分叉 + `16.25×` SRPF 切片抢占 + 3 卡前缀亲和集群**：权重驻留 INT8 `m16n8k32` 批算子每步仅流式读取 `1.0×` 权重，`{1, 2, 4, 8}` CUDA Graph 分桶在 `B=1` 单流下 **0.0% 性能回退**；单卡扩至 `8 × 64K` 并发槽仅增 **`+3.51 GiB`** 显存（`~514 MiB/槽`），`C=8` 多 Agent `TTFT` 缩短 **`4.38×`**（`3,841 → 876 ms`）；`22.7K` 共享仓库前缀 4 路显存内 `clone_slot_checkpoint` 首分支 **`TTFT` 仅 `40 ms`**（提速 `14.76×`）；SRPF 切片可重入预填充（`--prefill-slice`）在后台 `55.7K` 冷预填充期间将前台交互请求 `TTFT` 从 `7,028.6 ms` 压至 **`432.6 ms`（提速 `16.25×`）**。在 **`3 × CMP 170HX 64GB`** 线上集群（`seppia-router` `:8099`）上，多轮 `vram_hot` 命中 **`TTFT` 仅 `0.035 s` (`35 ms`)**，`ssd_parked` 恢复后解码峰值达 **`465.6 tok/s`**。
- **全协议 Agent 原生兼容**：单端口同时支持 OpenAI `/v1/chat/completions`、有状态 `/v1/responses`（`previous_response_id` 会话链）、Anthropic `/v1/messages` & `/v1/messages/count_tokens`、零重分词漂移的 TITO `DriftMap`、Qwen4 双模自动采样以及内置离线 Web UI。

<p align="center">
  <img src="docs/assets/fig_cmp170hx_qwen4_1m_4domain.png" alt="NVIDIA CMP 170HX 64GB SM80 x Qwen4-35B-A3B-Q8_0 1K to 1M 4-Domain Benchmark" width="100%">
  <br>
  <sub><b>单张 <code>CMP 170HX 64GB</code> (<code>SM80</code>) <code>1K → 1M</code> (<code>1,043,726</code> tokens) 四领域实测</b>：<code>1,042,969</code> token 深度下保持 <code>333.3 tok/s</code> 代码解码（相比 <code>4K</code> 速度保持率 <code>79.5%</code>），<code>16K</code> 峰值解码 <code>430.5 tok/s</code>、冷预填充 <code>8,783.9 → 5,213.0 tok/s</code>，全程峰值显存恒定 <code>40.88 GiB</code>。</sub>
</p>

<p align="center">
  <img src="docs/assets/fig_cmp170hx_qwen4_concurrency.png" alt="Dynamic Continuous Batching (Batch = 1..8) x Concurrency (C = 1..8), SRPF Preemption, 40 ms HBM2e Fork, and NVMe SSD Endurance on CMP 170HX 64GB" width="100%">
  <br>
  <sub><b>单张 <code>CMP 170HX 64GB</code> (<code>SM80</code>) 动态连续批处理 (<code>Batch = 1..8</code> × <code>Concurrency = 1..8</code>) 实测</b>：<code>C=8</code> 平均 <code>TTFT</code> 加速 <code>4.38×</code>（<code>3,841 → 876 ms</code>），单卡聚合解码窗口吞吐 <code>254.7 tok/s</code>（墙钟 <code>238.7 tok/s</code>），SRPF 长预填充抢占交互 <code>TTFT</code> 加速 <code>16.25×</code>（<code>7,028.6 → 432.6 ms</code>），<code>22.7K</code> 4 路 HBM2e 分叉首分支 <code>40 ms</code>，以及解码期 <code>0 B/tok</code> 5 重 NVMe 寿命保护。</sub>
</p>

---

## 1. 精确模型与权重清单（防乱码黄金组合 + SHA-256 校验）

### 为什么这套权重组合在 `10,972+` 次生产请求中实现 `0` 乱码？

`Qwen4-35B-A3B` 采用 **4 流超连接 (`mHC`) + 30 层门控线性注意力 (`GDN`) + 10 层稀疏全注意力 (`QSA`) + 20.5B 3-gram 词表层 (`PLE`)** 的高动态混合架构。社区早期通用量化包与内置单层 MTP 头在长上下文或高并发多轮工具调用下极易因敏感门控截断而产生中英文夹杂、代码块崩坏或无限复读。本仓库锁定的生产黄金组合从根源上消除了所有精度退化点：

1. **主干遵循 `ggml-org` 敏感张量全精度保护配方 (`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`)**：编译导出时剥离不稳定的内置 MTP 头（`--no-mtp` 纯净主干），将数值最敏感的 **4 流超连接混合矩阵 (`hc_*`)**、**门控 DeltaNet 衰减与更新门 (`ssm_alpha`、`ssm_beta`)** 以及 **Layer 1 空洞卷积 (`ple_conv1d`)** 全部保留为 **`BF16` 全精度**；同时将占参数大头但仅走宿主机只读 `mmap` 查表的 **`20.5B` N-gram `PLE` 表保持在 `Q8_0`**（`0.00 GiB` 显存占用）。
2. **外挂独立 5 层 `BF16` 块扩散投机草稿模型 (`RadixArk/Qwen4-35B-A3B-Dflash2`)**：彻底弃用内置 MTP，改用独立训练的 5 层 **`BF16`** 非自回归块草稿器（`--drafter dflash2`，每轮单次前向并行生成 `7` 个候选 token，由主模型 `8`-wide CUDA Graph 严格按目标分布一次性校验接受），保证输出分布与非投机主模型 `100%` 数学等价，长程 `1M` 上下文零漂移、零乱码。

### 标准生产权重清单与 SHA-256 校验表

| 组件角色 | HuggingFace 仓库 | 精确文件名 | 体积 | 精度 / 适用显卡 | SHA-256 完整校验值 |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **主模型（`64GB` 显卡主力）** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) | `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` | `59.4 GB` | `Q8_0` 主干+PLE / `BF16` 敏感层<br>(`CMP 170HX 64GB` / `A100 80GB`) | `5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f` |
| **多模态视觉投影 (`--mmproj`)** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) | `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` | `903 MB` | `BF16` 原生 ViT + 3D M-RoPE | `b655d0bee61dd8c7832840d775fc184bf264d606412f1bf19967b5fd2416fead` |
| **投机草稿模型 (`--drafter dflash2`)** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `model.safetensors` *(含同目录 `config.json`)* | `790 MB` | `BF16` 5 层块扩散草稿器 | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

> **同源低显存显卡备选（同一 `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` 仓库、同样保留 `hc_*` / `ssm_*` / `ple_conv1d` `BF16` 保护）**：
> - **`48GB` 显卡（如 `RTX 6000 Ada` / `A40` / `L40S`）**：选用同仓库 **`Q6_K`**（约 `51.0 GB`，其中 `20.5B` PLE 仍走宿主机 `mmap` 零显存驻留）；
> - **`32GB` 显卡（如 `RTX 5090 32GB` / `V100 32GB`）**：选用同仓库带 `imatrix` 重要性矩阵校准的 **`Q4_K_M`**（约 `36.0 GB`），或搭配 `--embed-host` 进一步释放约 `970 MiB` 词嵌入显存。

### 一键下载与 SHA-256 完整性核验命令

```bash
mkdir -p /data/models/qwen4 && cd /data/models/qwen4

# 1. 下载 Q8_0 主模型 + BF16 视觉投影器
hf download OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-Q8_0.gguf \
  mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf \
  --local-dir /data/models/qwen4

# 2. 下载 BF16 独立 5 层 DFlash2 投机草稿器（含 model.safetensors 与 config.json）
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir /data/models/qwen4/Qwen4-35B-A3B-Dflash2

# 3. 强校验全部三个核心权重文件的 SHA-256（必须全部输出 OK）
sha256sum -c <<'EOF'
5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f  /data/models/qwen4/Qwen4-35B-A3B-Uncensored-Q8_0.gguf
b655d0bee61dd8c7832840d775fc184bf264d606412f1bf19967b5fd2416fead  /data/models/qwen4/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  /data/models/qwen4/Qwen4-35B-A3B-Dflash2/model.safetensors
EOF
```

---

## 2. 编译安装说明（Seppia CUDA 引擎 + `seppia-router` 前缀亲和路由）

### 环境依赖

- **构建工具与编译器**：`CMake >= 3.28`、`Ninja`、支持 C++20 的编译器（Linux `GCC 13+`，Windows `MSVC 2022`）
- **CUDA 工具链**：**`CUDA Toolkit 12.8+`**（`sm_80` / `sm_86` / `sm_89` 兼容 `12.4+`；Blackwell `sm_120a` 需 `12.8+`）
- **集群路由器（多卡可选）**：**`Go >= 1.21`**（仅使用 Go 标准库，零第三方依赖）

### 编译 `seppia` CUDA 推理引擎与 `seppia-router`

所有编译架构预设均已固化在 [`CMakePresets.json`](CMakePresets.json) 中：

```bash
git clone https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4.git
cd 170hx-seppia-mflashkv-qwen4

# [主力推荐] NVIDIA CMP 170HX 64GB / A100 专属单架构极速编译 (CMAKE_CUDA_ARCHITECTURES=80)
cmake --preset sm80 && cmake --build --preset sm80 -j
# 产物路径: ./build/sm80/seppia

# [其他显卡架构可选预设]
# RTX 30 / 40 / 50 组合构建 (sm_86;89;120):
#   cmake --preset dev && cmake --build --preset dev -j
# 单架构构建: sm86 (RTX 30系) / sm89 (RTX 40系) / sm120 (RTX 50系 Blackwell)
# 全架构便携发行版 fatbin (sm_80;86;89;120，关闭测试目标):
#   cmake --preset release && cmake --build --preset release -j

# 编译零依赖 Go 多卡前缀亲和路由器 (位于 tools/seppia-router)
(cd tools/seppia-router && go test ./... && go build -trimpath -ldflags="-s -w" -o ../../build/seppia-router .)

# 可选：静态热路径性能门禁与零 GPU 主机单元测试校验
python3 scripts/perf_lint.py --strict
cmake --workflow --preset cpu-tests

# 安装二进制与认知协议补丁到系统标准生产目录
sudo install -m 0755 ./build/sm80/seppia /usr/local/bin/seppia
sudo install -m 0755 ./build/seppia-router /usr/local/bin/seppia-router
sudo install -d -m 0755 /etc/seppia
sudo install -m 0644 ./configs/qwen4-cognitive-patch.txt /etc/seppia/qwen4-cognitive-patch.txt
```

---

## 3. 完整启动参数与认知补丁配置（单卡直跑 & 3 卡集群 `systemd` 生产模板）

### 3.1 服务端认知协议补丁（[`configs/qwen4-cognitive-patch.txt`](configs/qwen4-cognitive-patch.txt)）

仓库已在 [`configs/qwen4-cognitive-patch.txt`](configs/qwen4-cognitive-patch.txt) 内置线上验证的精简认知协议补丁。通过 `--append-system-file` 在服务端统一挂载至 `messages[0]` 尾部，可在彻底抑制 `<think>` 内“逐行默写全文草稿”与大日志反刍膨胀的同时，保证同一会话跨轮次拥有 **`100%` 恒定的前缀哈希**（稳命 `reuse=extend` `35 ms` TTFT；客户端请勿重复注入同类协议，单次请求如需临时跳过可携带请求头 `X-Seppia-No-System-Patch: 1`）：

```xml
<cognitive_protocol>
- Think decisively, never ghost-draft: Use internal reasoning strictly for key decisions, edge cases, and root causes. Once a next step is clear, act or respond immediately—never draft full files line-by-line or loop over minor wording choices in thought.
- Triage large inputs: When given long logs, files, or context, extract only task-relevant signals and anomalies instead of mentally summarizing the whole dump.
- Parallelize & pivot fast: Batch independent read/search tool calls in one turn. If an approach or command fails twice consecutively, stop retrying it—verify assumptions, switch strategy, or report the blocker.
- Ground contracts & fail closed: Never guess unseen APIs, fields, or return types. Enforce fail-closed handling on missing/invalid/unauthorized states and verify upstream caller contracts.
- Direct clarity: Keep your direct, zero-fluff tone, surface critical ambiguities explicitly, and always reply in the user's language.
</cognitive_protocol>
```

### 3.2 单卡 `64GB CMP 170HX` 直跑生产命令

以下命令的所有标志均与 [`src/cli/args.cpp`](src/cli/args.cpp) 和 [`src/cli/serve.cpp`](src/cli/serve.cpp) 逐行严格对齐：

```bash
mkdir -p /data/seppia-kv/gpu0

/usr/local/bin/seppia serve /data/models/qwen4/Qwen4-35B-A3B-Uncensored-Q8_0.gguf \
  --model-id qwen4-35b-a3b \
  --mmproj /data/models/qwen4/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf \
  --max-image-tokens 262144 \
  --max-images 64 \
  --drafter dflash2 \
  --drafter-path /data/models/qwen4/Qwen4-35B-A3B-Dflash2 \
  --draft-tokens 7 \
  --min-confidence 0.80 \
  --quant kv=seal42 \
  --ctx 1048576 \
  --prefill-chunk 2048 \
  --prefill-slice 4096 \
  --kv-host-budget auto \
  --kv-disk-dir /data/seppia-kv/gpu0 \
  --kv-disk-budget 50G \
  --min-park-tokens 4096 \
  --min-park-delta-tokens 4096 \
  --append-system-file ./configs/qwen4-cognitive-patch.txt \
  --max-batch 4 \
  --max-queue 7 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 0.0.0.0 \
  --port 18090
```

> **单卡与小内存多卡调优提示**：
> - **单卡多 Agent 并发 vs 多卡单流极致低延迟**：单卡独立对外服务时推荐 `--max-batch 4`（`64GB` 显存可同时驻留 **`4 × 1M` 满配百万上下文槽位**，总显存约 `55.3 GiB`；若 `--ctx 65536` 则可开满 `--max-batch 8`，总显存仅 `40.7 GiB`）。在下方 3 卡 `seppia-router` 集群模式下，推荐每卡设为 `--max-batch 1` 跑满单流极致速度，由路由器按会话前缀在 3 张物理 GPU 间零锁并发分发。
> - **宿主机内存保护 (`--kv-host-budget`)**：若宿主机物理内存为 `30–32 GiB` 且同时运行 3 卡实例，由于 `20.5B` `Q8_0` PLE 词表需占用约 `21.8 GiB` 共享只读 `mmap` 页缓存，请将每卡设为 **`--kv-host-budget off`**，直接由 `O_DIRECT` `2 × 8 MiB` 锁页双缓冲 NVMe SSD 层接管 KV 换出，可确保宿主机常驻空闲内存 `>= 18 GiB`、PLE 零缺页抖动；若宿主机内存 `>= 64 GiB`，保持 `--kv-host-budget auto`（或显式如 `8G`）即可启用 L2 DDR4 脏页合并。

### 3.3 3 卡 `CMP 170HX 64GB` 前缀亲和集群 `systemd` 生产模板

在无 NVLink（甚至 PCIe Gen2/Gen3 矿机底板）的 3 卡 `CMP 170HX 64GB` 服务器上，每张 GPU 独立绑定回环端口 `127.0.0.1:18090..18092` 与独立 NVMe KV 目录，前端由 `seppia-router` 统一监听 `0.0.0.0:8099`。

#### (1) 单卡 Worker 模板单元：`/etc/systemd/system/seppia-qwen4-gpu@.service`

```ini
[Unit]
Description=Seppia Qwen4-35B-A3B 1M Worker on GPU %i
After=network.target

[Service]
Type=simple
User=root
Environment="CUDA_VISIBLE_DEVICES=%i"
ExecStartPre=/usr/bin/install -d -m 0755 /data/seppia-kv/gpu%i
ExecStart=/usr/local/bin/seppia serve /data/models/qwen4/Qwen4-35B-A3B-Uncensored-Q8_0.gguf \
  --device 0 \
  --model-id qwen4-35b-a3b \
  --mmproj /data/models/qwen4/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf \
  --max-image-tokens 262144 \
  --max-images 64 \
  --drafter dflash2 \
  --drafter-path /data/models/qwen4/Qwen4-35B-A3B-Dflash2 \
  --draft-tokens 7 \
  --min-confidence 0.80 \
  --quant kv=seal42 \
  --ctx 1048576 \
  --prefill-chunk 2048 \
  --prefill-slice 4096 \
  --kv-host-budget off \
  --kv-disk-dir /data/seppia-kv/gpu%i \
  --kv-disk-budget 50G \
  --min-park-tokens 4096 \
  --min-park-delta-tokens 4096 \
  --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
  --max-batch 1 \
  --max-queue 7 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 127.0.0.1 \
  --port 1809%i
Restart=always
RestartSec=3
LimitNOFILE=65535
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

#### (2) 前缀亲和集群路由单元：`/etc/systemd/system/seppia-router.service`

所有参数均与 [`tools/seppia-router/main.go`](tools/seppia-router/main.go) 严格对齐（注意 `--backends` 采用 `name=url` 键值格式）：

```ini
[Unit]
Description=Seppia Multi-GPU Prefix-Affinity HTTP/SSE Router (:8099)
After=network.target seppia-qwen4-gpu@0.service seppia-qwen4-gpu@1.service seppia-qwen4-gpu@2.service
Wants=seppia-qwen4-gpu@0.service seppia-qwen4-gpu@1.service seppia-qwen4-gpu@2.service

[Service]
Type=simple
User=root
ExecStartPre=/usr/bin/install -d -m 0755 /var/lib/seppia-router
ExecStart=/usr/local/bin/seppia-router \
  --listen 0.0.0.0:8099 \
  --backends gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091,gpu2=http://127.0.0.1:18092 \
  --state-file /var/lib/seppia-router/affinity.json \
  --short-spill-tokens 8192 \
  --long-affinity-tokens 16384 \
  --max-affinity-queue 2 \
  --max-concurrent-ssd-restores 2 \
  --max-body-mb 256 \
  --health-interval 1s \
  --request-timeout 0
Restart=always
RestartSec=2
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

#### (3) 启动集群与健康巡检

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now seppia-qwen4-gpu@0 seppia-qwen4-gpu@1 seppia-qwen4-gpu@2 seppia-router

# 核验 3 卡健康状态、路由命中率与 NVMe 写入寿命计数器
curl -s http://127.0.0.1:8099/health | jq .
curl -s http://127.0.0.1:8099/v1/stats | jq '{router: .router, gpu0_parking: .workers.gpu0.parking}'
```

> **单进程双卡并行补充**：若需将超大单请求跨两张 PCIe 显卡协同切分计算，`seppia` 亦原生支持无 NCCL 的 PCIe P2P 张量并行或流水线并行：`seppia serve ... --devices 0,1 --parallel tp`（或 `--parallel pp`）。

### 3.4 完整 CLI 参数与引擎内部精度保护参考表

#### A. `seppia serve` 核心命令行参数参考（[`src/cli/args.cpp`](src/cli/args.cpp) / [`src/cli/serve.cpp`](src/cli/serve.cpp)）

| CLI 参数 | 对应环境变量 | 代码默认值 | 黄金生产设定与作用说明 |
| :--- | :--- | :--- | :--- |
| `MODEL` *(位置参数)* | `SEPPIA_MODEL` | *(必填)* | 主模型 `.gguf` 文件路径（或 Safetensors 目录） |
| `--ctx N\|auto[:CAP]` | `SEPPIA_CTX` | `auto` (`512000`) | **`1048576`**（单槽位 `1M` 百万上下文上限；亦支持 `2097152` 即 `2M`） |
| `--quant kv=FMT[,...]` | `SEPPIA_KV` / `SEPPIA_DENSE` | profile `auto` | **`kv=seal42`**（4-bit K / 2-bit V `L=10` 维特比格型量化；密文逐字复读场景可选 `kv=seal4`） |
| `--drafter KIND` | `SEPPIA_DRAFTER` | profile `auto` | **`dflash2`**（启用外挂 5 层 `BF16` 块扩散投机草稿器；支持 `none,dflash2,mtp,dspark,suffix,hybrid`） |
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | — | 指向 `RadixArk/Qwen4-35B-A3B-Dflash2` 目录 |
| `--draft-tokens N` | `SEPPIA_DRAFT_TOKENS` | `7` | **`7`**（每轮投机提议 token 数 `[1..16]`，匹配 `m_stride = 8` 宽度的主模型校验 CUDA Graph） |
| `--min-confidence F` | `SEPPIA_MIN_CONFIDENCE` | `0.80` | **`0.80`**（草稿 token 最小置信度截断阈值 `[0, 1]`） |
| `--prefill-chunk N` | `SEPPIA_PREFILL_CHUNK` | `2048` (`auto`) | **`2048`**（内部 FlashAttention / cuBLASLt 预填充分块大小） |
| `--prefill-slice N` | `SEPPIA_PREFILL_SLICE` | `4096` | **`4096`**（SRPF 可重入预填充时间片 `>= 256`，长文预填充期间自动穿插活跃解码轮次与短请求） |
| `--mmproj PATH` | `SEPPIA_VISION_PATH` | — | 指向 `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`（`--vision-path` 的等价别名） |
| `--image-max-tokens N` | — | `4096` | 单张输入图像最大视觉 tile token 上限（范围 `[1..10609]`，`40×40` 像素/tile） |
| `--max-image-tokens N` | — | `32768` | **`262144`**（单次多图请求跨所有图像允许的总视觉 token 上限） |
| `--max-images N` | — | `16` | **`64`**（单次请求最大附图张数，超出部分自动附注裁剪而不报错中断） |
| `--kv-host-budget SPEC` | `SEPPIA_KV_HOST_BUDGET` | `auto` | **`off`（`30G` 内存 3 卡主机保 PLE）或 `auto` / `8G`（大内存主机）**：L2 锁页 DDR4 KV 缓存池预算 |
| `--kv-disk-dir DIR` | `SEPPIA_KV_DISK_DIR` | disabled | **`/data/seppia-kv/gpuN`**：L3 `O_DIRECT` NVMe SSD `.kv` 快照持久化目录（每卡独立目录） |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | 无上限 | **`50G`–`80G`**：单卡 NVMe KV 快照池容量上限，超限按 LRU 自动淘汰旧 `.kv` |
| `--min-park-tokens N` | `SEPPIA_MIN_PARK_TOKENS` | `4096` | **`4096`**：触发 L2/L3 KV 换出驻留的最小序列长度（短于 4K 直接重算比刷盘更快且零写盘） |
| `--min-park-delta-tokens N` | `SEPPIA_MIN_PARK_DELTA_TOKENS` | `4096` | **`4096`**：覆盖磁盘已有前缀快照所需的最小新增 token 数（拦截短对话增量重复刷盘，保护 SSD 寿命） |
| `--append-system-file PATH` | `SEPPIA_APPEND_SYSTEM_FILE` | — | **`configs/qwen4-cognitive-patch.txt`**：服务端统一注入 UTF-8 系统认知补丁（上限 `1 MiB`） |
| `--model-id NAME` | — | 自动推导 | **`qwen4-35b-a3b`**：`/v1/models` 与响应体对外暴露的标准模型 ID |
| `--max-batch N` | `SEPPIA_MAX_BATCH` | `1` | **`1`（多卡路由每卡单流）或 `4..8`（单卡多 Agent 批处理）**：并发驻留 GPU 槽位数 `[1..8]` |
| `--max-queue N` | — | `4` | **`7`**：GPU 活跃槽位满载后允许排队的等待 HTTP 请求数（3 卡集群合计 `3 × 7 = 21` 队列深度） |
| `--request-timeout SEC` | — | `0` (无限制) | **`0`** 适合长任务。正数限制从提交开始的总时长，包含排队和预填充，生成 token 不会续期 |
| `--decode-idle-timeout SEC` | — | `0` (无限制) | **`120`** 从首个生成 token 起计时，每次收到生成 token（含推理 token）重新计时。排队、预填充不计入，SSE 心跳不会续期 |
| `--embed-host` / `--ple-path` | `SEPPIA_EMBED_HOST` / `SEPPIA_PLE_PATH` | 自动按需 | `24GB/32GB` 小显存卡可用 `--embed-host` 将 `BF16` Embedding 放主机内存；分片 PLE 可显式指定 `--ple-path` |

#### B. 引擎内部自动生效的精度保护与零显存/零页缓存污染机制（无需额外传参）

| 内部子系统 | 硬编码精度与架构不变量 | 工程收益 |
| :--- | :--- | :--- |
| **`30` 层 `GDN` 线性记忆层** | 全程 **`FP32` 递归状态 `[32, 128, 128]`** + `conv1d` 状态（30 层固定 **`62.81 MiB`**），GGUF 内 `hc_*`、`ssm_alpha`、`ssm_beta` 保持 **`BF16`** | 全模型 `75%` 层无任何 KV 量化误差，随上下文增长显存严格 $O(1)$ 恒定 |
| **`10` 层全注意力 (`SealKV` + `QSA`)** | ① `SealKV` 首部 **`128` token Prefix Sink + 最近 `240` token 环形尾窗**（`256` 槽）保持 **`BF16` 无损（固定 `7.50 MiB`）**，中段采用 `128` 维沃尔什-阿达玛旋转消峰 + `16`-token `FP32` 均值剥离 + `seal42` 编码；<br>② `QSA` `4:1` `FP8` 稀疏索引器（`1M` 仅 `0.31 GiB`）常驻保护首部 **4 个 Sink 块**与尾部 **32..63 token 动态滑窗**，中段精准召回 Top-512 块（`2,048` 活跃 token） | `1M` 主 KV 从 `20.00 GiB` 压至 **`4.26 GiB`**（全序列总状态 **`4.64 GiB`**），贪婪 Top-1 一致率 `100.00%` |
| **`DFlash2` 5 层草稿器** | `draft::Settings::weight_format` 默认 **`BF16` 全精度加载**（`790 MB`），多槽位独立 `SlotState` 隔离 | 彻底告别内置 MTP 退化，代码与数学推理投机接受率稳定高企 |
| **`20.5B` N-gram `PLE` 词表** | 宿主机只读 **`mmap` 零显存驻留 (`0.00 GiB` VRAM)**；GPU 权重上传完毕后自动对非 PLE 页调用 `MADV_DONTNEED` 释放内存，后台预触线程 + 双缓冲锁页环与 Layer 0 计算异步重叠 | 单张 `64GB` 卡在 `1M` 满上下文下仍余 `23.12 GiB` 空闲显存 |
| **`O_DIRECT` 双缓冲 NVMe KV** | `tier::CudaDisk` 采用 **`2 × 8 MiB` 锁页双缓冲 (`PinnedHost`)** + Linux `O_DIRECT` / `POSIX_FADV_DONTNEED`（Windows `FILE_FLAG_NO_BUFFERING`）流式传输 | `1M` 快照（`4.63–4.64 GiB`）实测恢复速度 **`1.94–2.76 GB/s`**，宿主机页缓存零污染 |

---

## 4. 官方双模采样参数与客户端接入（Codex Desktop / OpenAI SDK）

### 4.1 Qwen4 官方双模自动采样参数（引擎已内置自动切换）

`seppia serve`（[`src/serve/openai.cpp`](src/serve/openai.cpp) `sampling_defaults_for_model`）在识别到 `Qwen4` 架构后，会根据请求是否开启思考模式（默认开启思考；传 `enable_thinking: false` 或 `reasoning_effort: "none"` 切换非思考模式），在客户端未显式覆盖采样参数时**自动套用对应的官方最佳双模采样超参**：

| 采样模式 | 触发条件 | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` | 适用场景 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Thinking ON（思考模式）** | 默认启用，或 `reasoning_effort: "low"\|"medium"\|"high"` | **`1.0`** | **`0.95`** | **`20`** | **`0.0`** | **`0.0`** | **`1.0`** | 复杂代码工程、架构推演、多步工具调用与根因排障 |
| **Thinking OFF（非思考直答）** | `reasoning_effort: "none"` 或 `chat_template_kwargs.enable_thinking: false` | **`0.7`** | **`0.80`** | **`20`** | **`0.0`** | **`1.5`** | **`1.0`** | 低延迟直接问答、高吞吐结构化 JSON 提取、长文精确检索 |

> **重要提示**：客户端接入 Thinking 模式时，**请勿盲目照搬旧模型的 `temperature = 0.0` 或 `0.2`**（低温会导致 Qwen4 长链 `<think>` 推理多样性坍缩或陷入局部循环），保持服务端默认或显式传 `temperature = 1.0, top_p = 0.95, top_k = 20` 即可获得最佳代码与推理质量。

### 4.2 Codex Desktop / Codex CLI 标准接入配置 (`~/.codex/config.toml`)

`seppia` 与 `seppia-router` 原生实现了有状态 OpenAI **`/v1/responses`** 协议（`seppia-router` 自动通过 `resp_pin` 将携带 `previous_response_id` 的续接请求硬钉死到持有对应内存会话链与热 KV 的物理 GPU 上）：

```toml
model_provider = "seppia-qwen4"
model = "qwen4-35b-a3b"
model_reasoning_effort = "high"

[model_providers.seppia-qwen4]
name = "Seppia Qwen4-35B-A3B 1M Cluster"
base_url = "http://192.168.3.206:8099/v1"   # 单机本地直连可填 http://127.0.0.1:8099/v1 或 :18090/v1
wire_api = "responses"
env_key = "SEPPIA_API_KEY"                  # 本地免鉴权可导出任意非空值: export SEPPIA_API_KEY="local"
```

### 4.3 OpenAI Python SDK / `curl` 标准调用示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8099/v1",
    api_key="local",
)

# 1. Thinking ON（深度思考模式 + Responses API 有状态多轮续接，自动命中 vram_hot 35ms TTFT）
resp1 = client.responses.create(
    model="qwen4-35b-a3b",
    reasoning={"effort": "high"},
    input="审查高并发连接池的锁粒度边界，并给出无死锁重构方案。",
)
print(resp1.output_text)

resp2 = client.responses.create(
    model="qwen4-35b-a3b",
    previous_response_id=resp1.id,
    reasoning={"effort": "high"},
    input="将上述方案实现为现代 C++20 RAII 类并附上边界单元测试。",
)
print(resp2.output_text)

# 2. Thinking OFF（非思考直答模式，引擎自动切换至 temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5）
fast = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "将以下日志提取为包含 timestamp、level、error_code 的严格 JSON 数组。"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(fast.choices[0].message.content)
```

### 4.4 长任务与推理用量

Chat Completions 的 `usage.completion_tokens_details.reasoning_tokens` 给出解析器计入推理的 token 数，已包含在 `completion_tokens` 内。流式请求请设置 `stream_options.include_usage=true`，从末尾的用量块读取。

`--request-timeout` 和 `--decode-idle-timeout` 适用于 Chat Completions、Messages 和 Responses 接口。总时长、解码空闲和客户端断连在日志中分别记为 `request_timeout`、`decode_idle_timeout` 和 `client_disconnected`。关闭总时限后，首个 token 前没有服务端计时上限，仍可由客户端取消。上下文长度和请求的 token 上限仍然生效。

服务按 4096 个推理 token 分块检查周期为 1～128 的完全重复序列，每个请求最多告警一次。仅当输出至今全是推理，且同一 token 连续出现 4352 次时，服务取消该请求，向客户端返回 `reasoning_loop` 错误。多 token 周期只告警。重复检测日志不保存 token 内容。

### 4.5 Qwen4 短预填充重复输出修复

从 `245cab5` 起，Qwen4 的 INT8 HC 算子可在预填充时处理最多 64 行。旧版按解码槽数分配缓冲区，单槽实例只为 8 行预留空间。一次处理 9～64 个 token 时可能越界写入，导致模型重复输出同一 token，直至耗尽生成额度。短追加和长提示的最后一小块都可能触发，即使关闭思考也会发生。

修复后按算子上限分配分块累加缓冲区和计数器，保留 `extend` 缓存复用。升级不会修复旧版已保存的异常状态。若仅恢复旧缓存时复现，请用相同输入冷启动对照，确认损坏后再重建对应缓存。

在空闲的单槽实例上运行[四轮回归测试](scripts/check_qwen4_short_prefill.py)，将地址替换为直连的推理服务地址。脚本会发送合成请求，校验每轮的数字列表和结束原因，并检查后三轮各自只预填充 9～64 个 token。

```bash
python3 scripts/check_qwen4_short_prefill.py http://127.0.0.1:18090
```

同一张 CMP 170HX 上，初始合成提示为 37,156 个 token，关闭思考并设定温度为 0。旧版两次在追加 33 个 token 后重复输出，均达到 200 个 token 的上限。修复后连续两组共 8 轮全部答对并以 `stop` 结束，后三轮的 `prefilled` 分别为 33、36、39。追加 33 个 token 时，草稿接受量从每轮 0 恢复到 6.77。

---

## 5. `seal42` 精度对比与 `3 × CMP 170HX 64GB` 实测性能基准

完整测试平台硬件参数、复现脚本、`106` 波次 `O_DIRECT` NVMe 冷换出压力日志及 `16,884` 算子 SASS 零溢出寄存器审计清单详见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

### 5.1 `seal42` vs 无损 `bf16` KV 缓存精度与显存对比

**一句话结论**：`seal42`（`4-bit K / 2-bit V` `L = 10` 维特比格型量化 CPTC）将 `Qwen4-35B-A3B` 的 **`1M`（百万 token）KV 缓存压缩 `4.69×`（立省 `15.73 GiB` / `-78.65%`：`20.00 GiB → 4.27 GiB`；计入 `0.31 GiB` FP8 QSA 索引为 `20.31 GiB → 4.58 GiB` 即 `-77.45%`；再计入 `62.81 MiB` FP32 GDN 全序列状态为 `20.37 GiB → 4.64 GiB` 即 `-77.22%`）**，同时端到端输出 Logit 偏移控制在 **`0.024%–0.35%`** 以内，贪婪解码 **Top-1 一致率 `100.00%`**，`32K–128K` 32 项高熵多针精确召回 **`32 / 32`（`100.00%`）**。

| 评估维度 | `seal42` (`4-bit K / 2-bit V` CPTC) | 无损 `bf16` (`16-bit K / 16-bit V`) | 精度差异 / 显存收益 |
| :--- | :---: | :---: | :--- |
| **`1M` Token KV 显存占用** *(含 `0.31 GiB` FP8 QSA)* | **`4.27 GiB`** *(`4.58 GiB`；纯压缩池 `4.26 GiB`)* | `20.00 GiB` *(`20.31 GiB`)* | **缩小 `4.69×`（直省 `15.73 GiB` / KV `-78.65%`；含 QSA `-77.45%`）** |
| **贪婪解码一致率 (`4K` Top-1 Match)** | **`100.00%`** | `100.00%` | **`0.00%` 差距** *(优于标量 6-bit `k8v4` 的 `94.12%`)* |
| **输出 Logit 余弦相似度 (Cosine)** | **`0.999761`** | `1.000000` | **仅 `0.024%` 偏差** *(单层注意力余弦 `> 0.9999`)* |
| **输出概率分布偏移 (Mean KL 散度)** | **`0.003492` nats** | `0.000000` | **`< 0.01` 人类无感无损区** *(约 `0.35%` 概率偏移，`0` 投机违例)* |
| **长上下文高熵多针精确召回 (`32K–128K`, 32 针)** | **`32 / 32` (`100.00%`)** | `100.00%` | **`0%` 掉点** *(16 位十六进制/IPv6:端口/9 位小数/中文编号/状态覆盖与算术，纯 `reuse=extend` 关闭思考)* |
| **`4K → 1M` 投机解码附加接受率 (`DFlash2`)** | **`1.58 → 2.08` bonus tok/rnd** | 无损基准流形 | **`1,043,726` token 全程零分布漂移** |

### 5.2 单张 `64GB NVIDIA CMP 170HX` (`GA100 SM80`, 74 SMs) × `Qwen4-35B-A3B-Q8_0` (`1K → 1M`) 实测矩阵

全冷态测量（`reused = 0`，`kv=seal42`，`DFlash2`，`--ctx 1048576`，`CUDA Graph = ON`，全程峰值显存恒定 **`41,860 MiB` / `40.88 GiB`**）。单元格格式为 **`1728 MHz HBM2e`（高频 VBIOS）/ `1458 MHz HBM2e`（标准 VBIOS）**：

| 上下文深度 | 代码解码 (`tok/s`) | 代码冷预填充 (`tok/s`) | 逻辑推理解码 (`tok/s`) | JSON/文档解码 (`tok/s`) | JSON/文档冷预填充 (`tok/s`) | 中文长文解码 (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1K`** (`~1,030`) | `388.4 / 356.7` | `6,860.0 / 5,959.5` | `300.9 / 327.3` | `388.4 / 335.1` | `7,518.2 / 6,535.0` | `128.4 / 118.4` |
| **`4K`** (`~4,108`) | `419.1 / 370.3` | `8,416.0 / 7,828.6` | `319.9 / 292.6` | `408.4 / 416.4` | `8,446.5 / 7,864.0` | `139.2 / 121.2` |
| **`16K`** (`~16,390`) | **`430.5 / 353.8`** | `8,674.1 / 8,055.5` | `232.6 / 215.6` | `340.5 / 208.2` | **`8,783.9 / 8,167.0`** | `135.0 / 114.1` |
| **`64K`** (`~65,550`) | `372.4 / 332.5` | `8,424.4 / 7,892.7` | `263.5 / 237.8` | `256.6 / 187.9` | `8,561.1 / 7,947.0` | `135.7 / 126.4` |
| **`128K`** (`~130,600`) | `373.5 / 351.8` | `8,347.2 / 7,762.1` | `285.4 / 291.9` | `217.1 / 211.3` | `8,358.6 / 7,752.4` | `112.1 / 106.3` |
| **`256K`** (`~262,200`) | `388.4 / 325.6` | `7,693.1 / 7,134.4` | `319.9 / 252.0` | `184.3 / 167.1` | `7,650.6 / 7,097.6` | `116.4 / 108.2` |
| **`512K`** (`~530,000`) | `386.0 / 300.2` | `6,623.3 / 6,141.2` | `291.3 / 253.5` | `269.6 / 234.8` | `6,601.5 / 6,117.3` | `125.7 / 104.1` |
| **`1M`** (`1,042,969–1,043,726`) | **`333.3 / 331.6`** | **`5,185.0 / 4,800.8`** | **`295.4 / 186.2`** | **`258.7 / 203.8`** | **`5,213.0 / 4,826.6`** | `112.5 / 96.8` |

### 5.3 动态连续批处理 (`--max-batch 1..8`)、HBM2e 分叉、SRPF 抢占与 3 卡集群实测

| 验收维度 / 真机门禁 (`CMP 170HX 64GB`, `Qwen4-35B-A3B-Q8_0 + DFlash2 + seal42`) | 单流基线 (`--max-batch 1`) | 动态批处理 / 3 卡集群表现 | 实测收益与遥测回执 |
| :--- | :--- | :--- | :--- |
| **8 槽并发显存占用 (`8 × 64K = 512K` 总上下文)** | `37,086 MiB` (`1 × 64K`) | **`40,682 MiB`**（余 `24,140 MiB` 空闲 HBM2e） | **仅增 `+3.51 GiB`**（每新增 `64K` 槽位 `~514 MiB`） |
| **单流快路径零回退 (`C = 1`)** | `192.7 tok/s` (`373 ms` TTFT) | **`240.7 – 247.2 tok/s`** (`172 ms` TTFT) | **`0.0%` 回退**（`b_bucket = 1` 原生单流图重放） |
| **4 Agent 并发冷突发 (`C = 4`)** | `137.9 tok/s` 墙钟 · `1,787 ms` TTFT | **`238.7 tok/s` 墙钟 (`254.7` 解码) · `445 ms` TTFT** | **`TTFT` 提速 `4.02×`**，墙钟吞吐 `+73.1%` |
| **8 Agent 并发冷突发 (`C = 8`)** | `167.1` *(131.7 冷)* `tok/s` · `2,893–3,841 ms` TTFT | **`234.5 tok/s` 墙钟 (`240.4` 解码) · `876 ms` TTFT** | **`TTFT` 提速 `3.30×–4.38×`**，单卡墙钟吞吐 `+40.3% / +78.1%` |
| **4 路共享前缀 HBM2e 分叉 (`22,748` tok `clone_slot_checkpoint`)** | `2,818.0 ms` 单路冷 TTFT | **首分支 `40 ms` / 均值 `190.9 ms` TTFT · `230.7 tok/s`** | **比单路冷填充快 `14.76×`**（比 4 路串行冷填充快 **`59.0×`**） |
| **SRPF 长预填充抢占 (`55,665` tok 后台 + `1,002` tok 前台)** | `7,028.6 ms` 前台队头阻塞 | **`432.6 ms` 前台 TTFT** (`--prefill-slice 2048`) | **交互 `TTFT` 提速 `16.25×`**（`27.9K` 后台下提速 `9.39×`） |
| **3 卡 `seppia-router` 前缀亲和集群 (`:8099` → `:18090..18092`)** | 单卡串行排队 | **`vram_hot` `0.035 s` TTFT · `ssd_parked` `465.6 tok/s`** | **3 卡聚合吞吐 `~704–764 tok/s`**，`kill -9` 故障 `0.2 s` 透明切换 |
| **5 重 NVMe SSD 寿命与 `O_DIRECT` 带宽 (`/v1/stats`)** | 每轮全量重写 `.kv` | **`1.94–2.76 GB/s` 恢复 · `0 B/tok` 解码 I/O · `<4K` 增量 `+0 B`** | **`100%` 硬件写保护**（`30 GiB` 主机内存常驻 `18 GiB` 可用，PLE 零驱逐） |

---

## 6. 仓库技术文档导航

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 六层无环架构、`Qwen4-35B-A3B` 混合 `GDN + QSA + mHC + 20.5B PLE` 执行流、`Batch = 1..8` 权重驻留批处理、`~2 ms` HBM2e 分叉、SRPF 抢占、三级 Direct-I/O KV 存储与 TITO `DriftMap` 详解。
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — 完整真机评测档案（`[Real-Hardware Measurements]` 与 `[Static / Unit / Kernel Gate Audits]` 严格分栏）、`SM80` `1K→1M` 四领域矩阵、`Batch = 1..8` 并发矩阵、`O_DIRECT` NVMe 106 波次压力实测与 `16,884` 算子零寄存器溢出审计。
- **[tools/seppia-router/README.md](tools/seppia-router/README.md)** — 零外部依赖 Go 多卡前缀亲和 HTTP/SSE 集群路由器设计、5 级亲和分流策略与 `/v1/stats` 聚合指标说明。
- **[configs/qwen4-cognitive-patch.txt](configs/qwen4-cognitive-patch.txt)** — 服务端 `--append-system-file` 标准 `<cognitive_protocol>` 认知补丁原文。
- **[docs/sealkv.md](docs/sealkv.md)** — `SealKV` CPTC `L=10` 尾咬合维特比格型量化算法与 `256 MiB` 多波次稀疏并集解包规格。
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** & **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — `[seppia:perf]` 运行时遥测契约、`scripts/perf_lint.py --strict` 静态门禁规则、Nsight Systems 剖析与 C++20/CUDA 编码规范。

---

## 双许可证与开源溯源 (Dual-License & Provenance)

本仓库严格维护清晰的两类版权与许可证边界（完整组件矩阵详见 **[NOTICE.md](NOTICE.md)**）：

- **上游基础引擎与衍生 C++20/CUDA 核心代码 ([LICENSE](LICENSE))**：`include/`、`src/`、`tests/` 与 `web/` 下的全部 C++20/CUDA 引擎、算子、模型运行时、三级存储、CLI 与测试代码（含 `SM80` 64 GB 多卡 `PP=2`/`TP=2`、`1..8` 动态连续批处理、`MFlashKV`/`SealKV` Direct-I/O NVMe 寿命保护扩展）均衍生自上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)`），整体受 **[LICENSE](LICENSE)** 中的 **Business Source License 1.1 (BSL-1.1)** 约束（允许个人、学术/非营利研究及总融资额 `< USD $1,000,000` 且非竞争性独立托管推理 API 的商业实体免费用于生产环境，并于 **`2030-12-07` 自动转换为 Apache-2.0**）；同时 `leinasi2014` 对自身可分离的原创作者贡献在不抵触上游 BSL-1.1 条款的前提下额外授予宽松的 **MIT ([LICENSE-MIT](LICENSE-MIT))** 许可。
- **独立原创工具、配置、评测档案与图表 ([LICENSE-MIT](LICENSE-MIT))**：`tools/seppia-router/`（100% 独立零外部依赖 Go 前缀亲和路由器）、`configs/qwen4-cognitive-patch.txt`、独立架构与真机评测档案及图表（`docs/ARCHITECTURE.md`、`docs/BENCHMARKS.md`、`docs/assets/fig_cmp170hx_*`、`docs/HOUSE/FIRST_TRY_BUILDER.md`）以及仓库治理/CI 配置（`CONTRIBUTING.md`、`SECURITY.md`、`CODE_OF_CONDUCT.md`、`CHANGELOG.md`、`.github/`）均为 `leinasi2014` 的独立原创作品，纯按 OSI 认证的 **MIT License** 授权。
- **内置第三方开源库 ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))**：`nlohmann/json`、`cpp-httplib`、`utf8proc`、`spdlog`、`llama-jinja`、`stb_image` 与 `libwebp` 均遵循其各自的 MIT / BSD-3-Clause / Public Domain 宽松许可。
