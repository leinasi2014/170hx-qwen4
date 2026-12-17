# `170hx-seppia-mflashkv-qwen4` 真机性能与核函数验证档案

> 配套文档：[README.md](../README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PERF_ENGINEERING.md](PERF_ENGINEERING.md)

本档案记录当前架构在物理 GPU 上的全套实测性能、精度回归门禁、屋顶线归因以及编译期与核函数静态审计。所有证据严格按来源分为两栏：

- **第一部分（§1–§5）`[真机实测]` (`[Real-Hardware Measurements]`)**：在真实 `NVIDIA CMP 170HX 64GB`（`GA100 SM80`）物理集群上使用完整权重与 CUDA Graph 实测采集，涵盖 `seppia serve`、`seppia bench`、`seppia validate --compare-logits` 与 `test_core_allreduce bench`。
- **第二部分（§6）`[静态与核函数门禁]` (`[Static / Unit / Kernel Gate Audits]`)**：`scripts/perf_lint.py --strict` 热路径静态门禁、`cuobjdump` SM80 SASS 零寄存器溢出审计，以及自动化 CPU / L0 / L1 测试套件结果。

---

## 测试平台与严格同口径工作负载规格

### 物理测试平台

| 项目 | 规格参数 |
| :--- | :--- |
| **GPU 芯片与算力** | `NVIDIA CMP 170HX 64GB`（Ampere `GA100 SM80`，`74` SMs） |
| **显存与带宽** | `64 GiB` HBM2e @ `1728 MHz`（理论带宽 `1.77 TB/s`） |
| **卡间互连** | PCIe Gen2 x16（实测单向 P2P 带宽约 `~6.4 GB/s`，无 NVLink） |
| **主模型权重** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF)（`UD-Q8_K_XL`，`INT8` Dense + `Q8_0_split` MoE + `Q8_0` 宿主机 `mmap` PLE） |
| **投机草稿器** | [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent)（`BF16` 5 层块扩散，`--drafter dflash2`，默认 `min_confidence=0.40`） |
| **运行配置** | `--quant kv=seal4 --ctx 262144 --max-batch 8`（CUDA Graph 全开） |

### 统一基准工作负载 (`Hillclimb Suite`)

每次端到端服务评测固定运行全部 5 组工作负载，单轮累计处理 **`1,149,316` 提示 token** 与 **`12,544` 生成 token**，所有记录轮次均验证 **`0` HTTP/服务端错误**且输出完整：

| 负载代号 | 场景描述 | 上下文深度 | 采样设置 | 关键考察目标 |
| :--- | :--- | ---: | :--- | :--- |
| **`W1`** | 代码工程生成 | `4K` | `T=0.0`（贪婪） | 单流满窗投机解码、融合 `x_q8` + 双流重叠、贪婪分布式 argmax (`64 B` P2P) |
| **`W2`** | 中文问答 + 结构化 JSON | `4K` | `T=0.7, top_k=20, top_p=0.80` | 非贪婪过滤采样、`TP=2/4` `< 2 KB` 分布式 `top_k/top_p` 校验与草稿接受 |
| **`W3 Cold`** | 长文档冷启生成 | `139K` | `T=0.0` | `SealKV (seal4)` + `QSA` 稀疏召回冷态吞吐与预填充延迟 |
| **`W3 Extend`** | 长文档多轮续写 | `139K` | `T=0.0` | `reuse=extend` 增量复用与长程注意力稳态解码速率 |
| **`W4_C4`** | `4`-Agent 异构并发 | 异构多长 | 并发突发 | `TP=1` 动态批处理调度 vs `TP=2/4` 单槽突发最低轮次延迟 |
| **`W4_C8`** | `8`-Agent 共享前缀分叉 | `16K` 共享前缀 | `C=8` 同时到达 | `H4 + H6` 协作共享前缀分叉消除 `C=8` 冷预填充惊群效应 |

---

# 第一部分：`[真机实测]`

## 1. 端到端 `seppia serve` 演进对比 (`ccb2c07 -> Wave 1 -> Wave 2`)

### 1.1 全工作负载吞吐与轮次延迟总表

| 指标 / 负载 | 原始基线 `ccb2c07` (`TP=1`) | Wave 1 `ab3fc27` (`TP=1`) | Wave 2 Final (`TP=1`) | Wave 2 Final (`TP=2`) | Wave 2 Final (`TP=4`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`W1` 4K 代码 (`T=0.0`)** | `270.7 tok/s`<br>峰 `296.9` · `11.08 ms/rnd`<br>acc `2.00` | `310.6 tok/s` (`+14.7%`)<br>峰 `318.4` · `9.05 ms/rnd` | `311.7 tok/s`<br>峰 **`347.9`** · `8.82 ms/rnd`<br>(`-20.4% ms/rnd` vs `ccb2c07`) | **`372.3 tok/s`** (`+37.5%`)<br>峰 `384.0` · `7.71 ms/rnd`<br>(`+19.9%` vs W1 `TP=1`, `+10.5%` vs W1 `TP=2` `336.9`) | `358.1 tok/s` (`+32.3%`)<br>峰 **`384.6`** · **`7.70 ms/rnd`**<br>(`+12.3%` vs 修复前 `TP=4` `318.8`) |
| **`W2` 4K 中文+JSON (`T=0.7, k=20, p=0.80`)** | `191.3 tok/s`<br>峰 `197.1` · `10.99 ms/rnd`<br>acc `1.12` | `218.7 tok/s` (`+14.3%`)<br>峰 `236.1` · `8.80 ms/rnd` | `231.0 tok/s` (`+20.8%`)<br>峰 `243.6` · `8.62 ms/rnd`<br>(`+5.6%` vs Wave 1) | `253.7 tok/s` (`+32.6%`)<br>峰 **`290.8`** · `7.84 ms/rnd`<br>(`+16.0%` vs Wave 1 `TP=1`) | **`255.3 tok/s`** (`+33.5%`)<br>峰 `262.6` · **`7.77 ms/rnd`**<br>(`+21.1%` vs 修复前 `TP=4` `210.9`) |
| **`W3` 139K 冷启 (`T=0.0`)** | `239.9 tok/s`<br>`11.80 ms/rnd` | `278.1 tok/s` (`+15.9%`)<br>`9.85 ms/rnd` | `281.8 tok/s` (`+17.5%`)<br>`9.94 ms/rnd` | **`288.1 tok/s`** (`+20.1%`)<br>**`9.41 ms/rnd`** | `229.3 tok/s`<br>`11.12 ms/rnd` *(PCIe Gen2 4-way 预填充受限)* |
| **`W3` 139K 续写 (`T=0.0`)** | `321.6 tok/s`<br>峰 `361.7` · `11.85 ms/rnd` | `373.9 tok/s` (`+16.3%`)<br>峰 `381.2` · `10.13 ms/rnd` | `372.3 tok/s`<br>峰 `376.1` · `9.64 ms/rnd`<br>(`-18.6% ms/rnd` vs `ccb2c07`, `-4.8%` vs W1) | **`387.5 tok/s`** (`+20.5%`)<br>峰 **`406.1`** · **`8.33 ms/rnd`**<br>(`-29.7% ms/rnd` vs `ccb2c07`) | `377.8 tok/s` (`+12.1%` vs 修复前 `TP=4`)<br>峰 `385.8` · `8.37 ms/rnd` |
| **`W4_C4` 4-Agent 异构并发** | `128.8` 聚合 / `47.5` 单流<br>`47.30 ms/rnd` | `146.7` 聚合 / `55.3` 单流<br>`30.71 ms/rnd` | `143.6` 聚合 / **`56.0`** 单流<br>`30.61 ms/rnd` | `281.5 tok/s` 单请求突发*<br>峰 **`416.0`** · `7.42 ms/rnd` | **`302.6 tok/s`** 单请求突发*<br>峰 `396.6` · **`7.35 ms/rnd`** |
| **`W4_C8` 8-Agent 16K 共享前缀分叉** | `53.2` 聚合 / `56.0` 单流<br>`54.29 ms/rnd`<br>TTFT `32,008 ms` | **`477.8`** 聚合 (`8.98×`)<br>`78.1` 单流 · `12.92 ms/rnd`<br>TTFT **`889 ms`** (`36×` 快) | `427.3` 聚合 / **`80.9`** 单流<br>峰 **`84.9`** · `12.49 ms/rnd`<br>(`+44.5%` 单流 vs `ccb2c07`, `+3.5%` vs W1) | `368.2 tok/s` 单请求突发*<br>峰 `401.6` · `7.97 ms/rnd` | `360.9 tok/s` 单请求突发*<br>峰 `392.3` · `7.83 ms/rnd` |
| **长文冷预填充速率** | — | — | — | **`7,461 tok/s`** | `4,046 tok/s` *(PCIe Gen2 4-way AR 瓶颈)* |
| **错误与遥测回退** | `0` 错误 | `0` 错误 | **`0` 错误 / `0` 告警** | **`0` 错误 / `0` `dequant_fallback`** *(仅预期 `tp_park_disabled` 提示)* | **`0` 错误 / `0` `dequant_fallback`** *(修复前 `4,432` 次)* |

> \*`TP=1` 启用 `--max-batch 8` 动态连续批处理并发推进多路活跃槽位；`TP=2` 与 `TP=4` 当前为单槽顺序服务模式，因此 `W4_C4` / `W4_C8` 列展示的是其单请求突发解码速率与轮次延迟，不与 `TP=1` 的多路聚合速率直接混淆。

### 1.2 关键技术贡献拆解

- **Wave 1 (`ccb2c07 -> ab3fc27`, `TP=1`)**：通过 `H4 + H6` 协作共享前缀分叉消除 `W4_C8` 8 路 16K 重复冷预填充，聚合吞吐暴涨 **`8.98×`**（`53.2 -> 477.8 tok/s`），TTFT 缩短 **`36×`**（`32,008 -> 889 ms`）；同时延迟融合 GDN 提交（`H5`）与 `DFlash2` 优化将 `W1` / `W2` / `W3` 轮次延迟统一压降 `15%–20%`。
- **Wave 2 (`ab3fc27 -> Final`, `TP=1/2/4` 通用提速)**：
  - `hc_up_pre_mix_int8` 预量化 `x_q8` + `SharedAuxMode` 双流共享 MLP 重叠将 `TP=1` 的 `W2` 推升 `+5.6%`（`218.7 -> 231.0 tok/s`），`W3 Extend` 轮次延迟再降 `-4.8%`（`10.13 -> 9.64 ms/rnd`），`W4_C8` 单流解码再增 `+3.5%`（`78.1 -> 80.9 tok/s`，峰 `84.9 tok/s`）。
  - `< 2 KB` 分布式 `top_k/min_p/top_p` 采样消除 `4 MB` 全词表 PCIe 聚合，使 `TP=2` `W1` 达 `372.3 tok/s`（比 Wave 1 `TP=2` `336.9 tok/s` 快 `+10.5%`），`W2` 达 `253.7 tok/s`（峰 `290.8`），`W3 Extend` 达 `387.5 tok/s`（峰 `406.1`）。
  - `TileSpec::h2048_i128_e256`、`Q8Split4RowsDown<128>` 与原生 `K in {128, 1024}` GEMV 彻底清零 `TP=4` 的 `4,432` 次 `dequant_fallback`，将 `TP=4` `W1` 推升 `+12.3%`（`318.8 -> 358.1 tok/s`），`W2` 推升 **`+21.1%`**（`210.9 -> 255.3 tok/s`），`W3 Extend` 推升 `+12.1%`（`377.8 tok/s`），并在 `W4_C4` 取得全拓扑最低轮次延迟 **`7.35 ms/rnd`**。

---

## 2. 非投机 `M=1` 与固定 `M=8` 投机纯解码基准 (`8.6K` 代码提示, `T=0.0`)

为剥离投机接受率波动，固定在 `8.6K` 代码提示下分别测试非投机 `M=1`（`--drafter none`）与强制满窗 `M=8` 投机（`--draft-tokens 7 --min-confidence 0`）：

### 2.1 非投机 `M=1` 纯解码（`--drafter none`）

| 版本与拓扑 | 解码速度 (`tok/s`) | 单 token 延迟 (`ms/tok`) | 对比提升 | 备注 |
| :--- | ---: | ---: | :--- | :--- |
| Wave 1 基线 `ab3fc27` (`TP=1`) | `162.0` | `6.12` | 基线 | — |
| **Wave 2 Final (`TP=1`)** | **`182.8`** | **`5.43`** | **`+12.8%`** vs Wave 1 `TP=1` | `x_q8` + `M=1` 融合 `up->down` + 双流重叠 |
| Wave 1 基线 `ab3fc27` (`TP=2`) | `178.2` | `5.57` | `+10.0%` vs Wave 1 `TP=1` | — |
| **Wave 2 Final (`TP=2`)** | **`197.8`** | **`5.02`** | **`+22.1%`** vs W1 `TP=1` / **`+11.0%`** vs W1 `TP=2` | PCIe Gen2 单流非投机最快 |
| 修复前 `TP=4` | `166.7` | — | — | 存在 `4,432` 次 `dequant_fallback` |
| **Wave 2 Final (`TP=4`)** | **`194.8`** | **`5.09`** | **`+16.9%`** vs 修复前 `TP=4` | `0` 次 `dequant_fallback` |

### 2.2 固定 `M=8` 满窗投机解码（`--draft-tokens 7 --min-confidence 0`）

| 拓扑 | 优化前 | Wave 2 Final | 轮次延迟变化 | 吞吐变化 |
| :--- | :--- | :--- | ---: | ---: |
| **`TP=1`** | — | `239.0 tok/s` (`11.17 ms/rnd`) | — | — |
| **`TP=2`** | `224.8 tok/s` (`12.76 ms/rnd`) | **`253.8 tok/s`** (**`10.42 ms/rnd`**) | **`-2.34 ms/rnd`** | **`+12.9%`** |

---

## 3. Direct-P2P 80-Chain CUDA Graph AllReduce 微基准 (`test_core_allreduce bench`)

模拟 `Qwen4-35B-A3B` 单轮解码内连续 `80` 次 AllReduce（`40` 层 × `2` 处边界，`hidden = 2048` BF16），在 PCIe Gen2 x16 物理拓扑下实测单张 CUDA Graph 的总耗时与单次均值：

| 拓扑与 PCIe 路径 | `M=1` (80 次总计) | `M=4` (80 次总计) | `M=6` (80 次总计) | `M=8` (80 次总计) | `M=8` 单次均值 (`us/AR`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`TP=2 PIX`** (同 PCIe Switch) | `0.535 ms` | `0.696 ms` | `0.804 ms` | **`0.906 ms`** | **`11.33 us/AR`** |
| **`TP=2 PHB`** (跨 Host Bridge) | `0.455 ms` | `0.700 ms` | `0.818 ms` | **`0.936 ms`** | **`11.70 us/AR`** |
| **`TP=4`** (4-Way All-to-All) | `0.871 ms` | `1.627 ms` | `1.956 ms` | **`2.292 ms`** | **`28.65 us/AR`** |

- 跨 1,200 轮 CUDA Graph 往返 + 200 轮人为抖动注入，`direct_p2p` 与 `host_bounce` 在 `N=2` 与 `N=4` 下全部达成 **`0` 比特不一致**（固定 IEEE-754 `(r0+r1)+(r2+r3)` 树状归约）。

---

## 4. 全词表 (`248,320`) 无损精度回归门禁 (`seppia validate --compare-logits`)

以 Wave 1 (`ab3fc27`, `TP=1`) 在代码与中文+JSON 用例上录制的 `34` 个阶段全词表（`248,320` 维 FP32）Logits 为参考真值，逐阶段验证 Wave 2 在全部拓扑下的数值等价性（默认门禁阈值：`max_kl <= 0.25`、`mean_kl <= 0.01`、`min_top1 >= 0.95`）：

| 拓扑模式 | 门禁判定 | 评估阶段数 | Top-1 一致率 | Mean KL 散度 | Logit 余弦相似度 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`TP=1`** | **PASS** | `34` | **`100.0%` (`34/34`)** | **`9.343e-4`** | **`0.996955`** |
| **`TP=2`** | **PASS** | `34` | **`97.06%` (`33/34`)** | **`5.222e-3`** | **`0.993329`** |
| **`TP=4`** | **PASS** | `34` | **`100.0%` (`34/34`)** | **`4.818e-3`** | **`0.992740`** |

---

## 5. 物理屋顶线分析与拓扑选型决策

对实测数字做物理上限归因（回答“为什么不能再翻倍”及“各拓扑的瓶颈在哪里”）：

1. **为什么 `TP=1` 是多 Agent 高并发集群的吞吐冠军？**
   - `Qwen4-35B-A3B` 解码期受单卡 HBM2e 权重读取带宽限制。当 `B=8` 连续批处理激活时，每步对同一批激活专家的权重只读取 `1×`，且 `H4 + H6` 协作前缀分叉让 `W4_C8` 的 8 个 Agent 共享一次 16K 预填充，单卡聚合吞吐直达 **`427.3–477.8 tok/s`**（单流 **`80.9 tok/s`**），完全不消耗跨卡 PCIe 带宽。多张独立卡前挂 `seppia-router` 即可按卡数线性叠加并发吞吐。
2. **为什么 `TP=2` 在 PCIe Gen2 x16 上拿下单流解码与预填充双料最快？**
   - 双卡将每步 HBM2e 权重读取量减半，在 `M=8` 投机验证轮次中节省约 `~2.5 ms/rnd` 的显存与计算时间；而 80-Chain Direct-P2P AllReduce 仅付出 **`0.906 ms`**（`PIX`）或 **`0.936 ms`**（`PHB`），净收益超过 `1.5 ms/rnd`，把 `W1` 推至 **`372.3 tok/s`**、`W3 Extend` 推至 **`387.5 tok/s`（峰 `406.1`）**、`W4_C4` 峰值达 **`416.0 tok/s`**，预填充保持 **`7,461 tok/s`**。
3. **为什么 `TP=4` 在 PCIe Gen2 x16 上解码与 `TP=2` 持平、预填充受限，却仍具不可替代的架构价值？**
   - **解码瓶颈拆解**：四卡把计算与权重读取再砍一半，同时 80-Chain 4-Way AllReduce 在 PCIe Gen2 x16（仅 `~6.4 GB/s`）上增加到 **`2.292 ms`**（比 `TP=2` 多 `1.386 ms`），恰好与进一步减半的权重读取时间基本抵消。结果 `TP=4` 依然实现 **`7.35–7.77 ms/rnd`** 的超低解码延迟（`W4_C4` `7.35 ms/rnd` 为全拓扑最低，`W2` `255.3 tok/s` 为全拓扑最高）。
   - **预填充瓶颈拆解**：2048-token 预填充块在 80 处边界需跨 PCIe Gen2 x16 执行 4-Way All-to-All，受限于总线 `~6.4 GB/s` 物理上限，冷预填充为 **`4,046 tok/s`**。
   - **显存容量与高带宽互连收益**：`TP=4` 将模型权重分摊至 4 张 64 GB 显卡（单卡仅持 `1/4` 权重与 `kv_share = 0.50` KV），相比单卡释放约 **`4×` 有效 KV 显存容量**；在 PCIe Gen4/5（`32–64 GB/s`）或 NVLink（`300+ GB/s`）主机上，按总线带宽物理测算 80-Chain 4-Way AllReduce 将从 `2.292 ms` 降至 **`< 0.3 ms`**（理论物理推算，非 Gen2 实测），解码与预填充吞吐将同步放大。

| 部署目标 | 推荐拓扑 | 关键理由 |
| :--- | :--- | :--- |
| 多 Agent 高并发生产服务 | **`TP=1` (`--max-batch 8`) × N 卡 + `seppia-router`** | 单卡聚合 `427–478 tok/s`，前缀分叉 TTFT `889 ms`，零跨卡 PCIe 损耗 |
| PCIe 服务器单流极速交互 | **`TP=2` (`--parallel tp`)** | `W1` `372.3 tok/s`、`W3 Extend` `387.5 tok/s`（峰 `406.1`）、预填充 `7,461 tok/s` |
| 超长上下文显存池 / PCIe Gen4/5 / NVLink | **`TP=4` (`--parallel tp`)** | `7.35–7.77 ms/rnd` 解码延迟 + 约 `4×` 有效 KV 显存空间 + 零 `dequant_fallback` |

---

# 第二部分：`[静态与核函数门禁]`

## 6. 编译期零溢出审计、静态热路径门禁与自动化测试清单

### 6.1 `scripts/perf_lint.py --strict` 热路径静态门禁

- 执行结果：**`0` 违规**（严格模式，零基线、零豁免）。
- 覆盖规则：零 `cudaDeviceSynchronize()`、零热路径动态显存分配与流同步、零未缓存 `cublasLtMatmulAlgoGetHeuristic()`、零未缓存 `getenv()`、零可变 `__device__` 全局邮箱、所有锁页分配受主机内存预算约束。

### 6.2 `cuobjdump` `SM80` 核函数零寄存器溢出审计

对全部改动 CUDA 编译单元执行 `cuobjdump -res-usage` 与 `-sass` 审计：

| 审计目标对象 | `STACK` (栈帧) | `LOCAL` (本地显存) | SASS `STL` / `LDL` 指令数 | 判定 |
| :--- | ---: | ---: | ---: | :---: |
| `allreduce.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `gemv.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `libseppia_kernels_moe.a` | `0 B` | `0 B` | `0` | **PASS** |
| `qwen4_kernels.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `dflash2_kernels.cu.o` | `0 B` | `0 B` | `0` | **PASS** |

### 6.3 自动化测试套件通过清单

| 测试目标 | 覆盖范围与核心不变量 | 结果 |
| :--- | :--- | :---: |
| `test_engine_options` | CLI / 环境变量解析、`TP=2`/`TP=4` 设备数校验、`seal4` 默认配置与非法参数拒绝 | **PASS** |
| `test_core_allreduce` | `N=2` 与 `N=4`、`direct_p2p` 与 `host_bounce`、1,200 轮图回放 + 200 轮抖动、IEEE-754 比特一致与故障恢复 | **PASS** |
| `test_kernels_dense_gemv` | `K=128` / `K=1024` 原生 `BF16/FP8/INT8` GEMV、内联小 K `Q8_0_split` MMA 与每流 `Q8StreamScratchSlot` | **PASS** |
| `test_kernels_moe_tp` | `TP=2` (`inter=256`) 与 `TP=4` (`inter=128`, `TileSpec::h2048_i128_e256`, `Q8Split4RowsDown<128>`) 预量化融合核 | **PASS** |
| `test_dflash2_kernels` | 块注意力、分组卷积、`Q6_K` / 切分 Top-K 候选提取与选择器游走 | **PASS** |
| `test_model_tp_synthetic` | `TP=2` 与 `TP=4` 合成全模型（非投机、`DFlash2`、贪婪 argmax、无截断 Gumbel-max、分布式 `top_k/min_p/top_p`）等价性 | **PASS** |
| `test_model_batch_parity` | **`28/28`** 项全通：`B=1..8` 分桶图、协作共享前缀分叉、SRPF 切片抢占与多槽 PLE 状态隔离 | **PASS** |

### 6.4 复现验证命令

```bash
# 1. 静态热路径门禁
python3 scripts/perf_lint.py --strict

# 2. CPU 单元测试
cmake --workflow --preset cpu-tests

# 3. Direct-P2P AllReduce 正确性与 80-Chain 图微基准 (需 2 或 4 张 GPU)
./build/sm80/test_core_allreduce
./build/sm80/test_core_allreduce bench

# 4. 全词表 (248,320) Logit 无损门禁对比
# 录制基准参考 Logits (TP=1)
./build/sm80/seppia validate <MODEL_GGUF> --quant kv=seal4 --ctx 262144 \
  --prompts prompts.json --record-logits ref_logits.bin

# 在 TP=1 / TP=2 / TP=4 上逐阶段比对全词表 Logits
./build/sm80/seppia validate <MODEL_GGUF> --devices 0,1 --parallel tp \
  --quant kv=seal4 --ctx 262144 --compare-logits ref_logits.bin
./build/sm80/seppia validate <MODEL_GGUF> --devices 0,1,2,3 --parallel tp \
  --quant kv=seal4 --ctx 262144 --compare-logits ref_logits.bin

# 5. 非投机 M=1 与投机解码延迟基准
./build/sm80/seppia bench <MODEL_GGUF> --devices 0,1 --parallel tp \
  --quant kv=seal4 --drafter none --tokens 128 --runs 3
```
