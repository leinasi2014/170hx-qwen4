# `170hx-qwen4` 真机性能与核函数验证档案

> 配套文档：[README.md](../README.md) · [简体中文 README](../README.zh-CN.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [PERF_ENGINEERING.md](PERF_ENGINEERING.md)

本档案记录当前架构在物理 GPU 上的全套实测性能、精度回归门禁、屋顶线归因以及编译期与核函数静态审计。所有证据严格按来源分为两栏：

- **第一部分（§1-§8）`[真机实测]` (`[Real-Hardware Measurements]`)**：在真实 `NVIDIA CMP 170HX 64GB`（`GA100 SM80`）物理 GPU 与 5 卡集群上使用完整权重与 CUDA Graph 实测采集，涵盖 Wave 1/2 `TP=1/2/4`、Wave 3 `B=3` 严格 ABBA 与消融、5 卡全 `TP=1` 15-Agent 集群、`14.8K-832.4K` 反遗忘与多跳推理 IQ、`seppia validate --compare-logits`、`test_core_allreduce bench` 以及 `seppia-router` Go 微基准。
- **第二部分（§9）`[静态与核函数门禁]` (`[Static / Unit / Kernel Gate Audits]`)**：`scripts/perf_lint.py --strict` 热路径静态门禁、`cuobjdump` SM80 SASS 零寄存器溢出审计，以及自动化 CPU / L0 / L1 / Go 路由器测试套件结果。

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
| **长文冷预填充速率** | - | - | - | **`7,461 tok/s`** | `4,046 tok/s` *(PCIe Gen2 4-way AR 瓶颈)* |
| **错误与遥测回退** | `0` 错误 | `0` 错误 | **`0` 错误 / `0` 告警** | **`0` 错误 / `0` `dequant_fallback`** *(仅预期 `tp_park_disabled` 提示)* | **`0` 错误 / `0` `dequant_fallback`** *(修复前 `4,432` 次)* |

> \*`TP=1` 启用 `--max-batch 8` 动态连续批处理并发推进多路活跃槽位；`TP=2` 与 `TP=4` 当前为单槽顺序服务模式，因此 `W4_C4` / `W4_C8` 列展示的是其单请求突发解码速率与轮次延迟，不与 `TP=1` 的多路聚合速率直接混淆。

### 1.2 关键技术贡献拆解

- **Wave 1 (`ccb2c07 -> ab3fc27`, `TP=1`)**：通过 `H4 + H6` 协作共享前缀分叉消除 `W4_C8` 8 路 16K 重复冷预填充，聚合吞吐暴涨 **`8.98×`**（`53.2 -> 477.8 tok/s`），TTFT 缩短 **`36×`**（`32,008 -> 889 ms`）；同时延迟融合 GDN 提交（`H5`）与 `DFlash2` 优化将 `W1` / `W2` / `W3` 轮次延迟统一压降 `15%-20%`。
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
| Wave 1 基线 `ab3fc27` (`TP=1`) | `162.0` | `6.12` | 基线 | - |
| **Wave 2 Final (`TP=1`)** | **`182.8`** | **`5.43`** | **`+12.8%`** vs Wave 1 `TP=1` | `x_q8` + `M=1` 融合 `up->down` + 双流重叠 |
| Wave 1 基线 `ab3fc27` (`TP=2`) | `178.2` | `5.57` | `+10.0%` vs Wave 1 `TP=1` | - |
| **Wave 2 Final (`TP=2`)** | **`197.8`** | **`5.02`** | **`+22.1%`** vs W1 `TP=1` / **`+11.0%`** vs W1 `TP=2` | PCIe Gen2 单流非投机最快 |
| 修复前 `TP=4` | `166.7` | - | - | 存在 `4,432` 次 `dequant_fallback` |
| **Wave 2 Final (`TP=4`)** | **`194.8`** | **`5.09`** | **`+16.9%`** vs 修复前 `TP=4` | `0` 次 `dequant_fallback` |

### 2.2 固定 `M=8` 满窗投机解码（`--draft-tokens 7 --min-confidence 0`）

| 拓扑 | 优化前 | Wave 2 Final | 轮次延迟变化 | 吞吐变化 |
| :--- | :--- | :--- | ---: | ---: |
| **`TP=1`** | - | `239.0 tok/s` (`11.17 ms/rnd`) | - | - |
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
   - `Qwen4-35B-A3B` 解码期受单卡 HBM2e 权重读取带宽限制。当 `B=8` 连续批处理激活时，每步对同一批激活专家的权重只读取 `1×`，且 `H4 + H6` 协作前缀分叉让 `W4_C8` 的 8 个 Agent 共享一次 16K 预填充，单卡聚合吞吐直达 **`427.3-477.8 tok/s`**（单流 **`80.9 tok/s`**），完全不消耗跨卡 PCIe 带宽。多张独立卡前挂 `seppia-router` 即可按卡数线性叠加并发吞吐。
2. **为什么 `TP=2` 在 PCIe Gen2 x16 上拿下单流解码与预填充双料最快？**
   - 双卡将每步 HBM2e 权重读取量减半，在 `M=8` 投机验证轮次中节省约 `~2.5 ms/rnd` 的显存与计算时间；而 80-Chain Direct-P2P AllReduce 仅付出 **`0.906 ms`**（`PIX`）或 **`0.936 ms`**（`PHB`），净收益超过 `1.5 ms/rnd`，把 `W1` 推至 **`372.3 tok/s`**、`W3 Extend` 推至 **`387.5 tok/s`（峰 `406.1`）**、`W4_C4` 峰值达 **`416.0 tok/s`**，预填充保持 **`7,461 tok/s`**。
3. **为什么 `TP=4` 在 PCIe Gen2 x16 上解码与 `TP=2` 持平、预填充受限，却仍具不可替代的架构价值？**
   - **解码瓶颈拆解**：四卡把计算与权重读取再砍一半，同时 80-Chain 4-Way AllReduce 在 PCIe Gen2 x16（仅 `~6.4 GB/s`）上增加到 **`2.292 ms`**（比 `TP=2` 多 `1.386 ms`），恰好与进一步减半的权重读取时间基本抵消。结果 `TP=4` 依然实现 **`7.35-7.77 ms/rnd`** 的超低解码延迟（`W4_C4` `7.35 ms/rnd` 为全拓扑最低，`W2` `255.3 tok/s` 为全拓扑最高）。
   - **预填充瓶颈拆解**：2048-token 预填充块在 80 处边界需跨 PCIe Gen2 x16 执行 4-Way All-to-All，受限于总线 `~6.4 GB/s` 物理上限，冷预填充为 **`4,046 tok/s`**。
   - **显存容量与高带宽互连收益**：`TP=4` 将模型权重分摊至 4 张 64 GB 显卡（单卡仅持 `1/4` 权重与 `kv_share = 0.50` KV），相比单卡释放约 **`4×` 有效 KV 显存容量**；在 PCIe Gen4/5（`32-64 GB/s`）或 NVLink（`300+ GB/s`）主机上，按总线带宽物理测算 80-Chain 4-Way AllReduce 将从 `2.292 ms` 降至 **`< 0.3 ms`**（理论物理推算，非 Gen2 实测），解码与预填充吞吐将同步放大。

| 部署目标 | 推荐拓扑 | 关键理由 |
| :--- | :--- | :--- |
| 长上下文 (`1M`) 多 Agent 集群 | **全 `TP=1` (`--ctx 1048576 --max-batch 3`) × N 卡 + `seppia-router`** | Wave 3 精确 `B=3` 图桶单卡 `479-483 tok/s`，5 卡 15-Agent 同时突发实测 `2,141.8 tok/s`（中位 TTFT `20 ms`），零跨卡 PCIe 损耗 |
| 短中上下文 (`256K`) 高并发多 Agent | **`TP=1` (`--ctx 262144 --max-batch 8`) × N 卡 + `seppia-router`** | 单卡聚合 `427-478 tok/s`，前缀分叉 TTFT `889 ms`，零跨卡 PCIe 损耗 |
| PCIe 服务器单流极速交互 | **`TP=2` (`--parallel tp`)** | `W1` `372.3 tok/s`、`W3 Extend` `387.5 tok/s`（峰 `406.1`）、预填充 `7,461 tok/s` |
| 超长上下文显存池 / PCIe Gen4/5 / NVLink | **`TP=4` (`--parallel tp`)** | `7.35-7.77 ms/rnd` 解码延迟 + 约 `4×` 有效 KV 显存空间 + 零 `dequant_fallback` |

---

## 6. Wave-3A + Wave-3B (`714db4c`) 单卡严格 ABBA、248K 无损门禁与淘汰实验 (`1M seal4`, `--max-batch 3`)

### 6.1 单卡严格 ABBA (`600d9bb` vs Wave-3 `714db4c`)

- **测试条件**：单卡 `NVIDIA CMP 170HX 64GB`，`UD-Q8_K_XL + kv=seal4 + DFlash2-Agent`，`--ctx 1048576 --max-batch 3`，严格 ABBA 交叉执行（每段 `N=5` 热轮次，全程 `0` 错误、`0` 条 `[seppia:perf:warn]`）。

| 工作负载 | 基线 `600d9bb` (A1 / A2) | **Wave-3 `714db4c` (B1 / B2)** | 净收益与细节 |
| :--- | ---: | ---: | :--- |
| **`B=3` 聚合吞吐** (`1M` 生产甜点) | `398.7 / 399.3 tok/s` | **`478.7 / 479.5 tok/s`** | **`+20.1%`** (`+80.1 tok/s`/GPU)；清理后复核 **`483.1 tok/s`**（区间 `481.5-496.4`，单 Agent `162.1 tok/s`） |
| **`B=2` 聚合吞吐** | `403.2 / 403.7 tok/s` | **`422.7 / 422.6 tok/s`** | **`+4.8%`**（单 Agent `205.9 -> 217.3 tok/s`） |
| **`B=1` 单流代码贪婪 (`T=0.0`)** | `385.0 tok/s` | **`385.4 tok/s`** | 吞吐持平，贪婪输出 SHA-256 逐比特一致 |
| **`B=1` 单流中文采样** | `268.6 tok/s` | **`269.2 tok/s`** | 吞吐持平 |

### 6.2 `B=3` 增益消融拆解

- **Wave-3A (`+68.7 tok/s`)**：`bucket_batch_size` 新增精确 `B=3` 静态图桶消除 `B=4` 25% 槽位填充浪费、批处理 `DFlash2` 通过 `model::GraphCache` 全链路 CUDA Graph 化并按 `eff_blk` 与 `BatchDraftWaveDesc::slot_cap` 收缩无用草稿计算、`TP=1` `HeadMode::fused_argmax` 及跨平台 `TCP_NODELAY`。
- **Wave-3B (`+11.4 tok/s`)**：`M=2..8` 融合 `Q8_0_split` MoE `up -> act_q8 -> down`（`moe_up_q8_split_multi_preq_kernel<..., k_emit_q8=true>` + `moe_down_q8_split_multi_preq_kernel`），消除投机校验与批处理解码中的 `BF16` 中间张量往返。

### 6.3 Wave-3 全词表 (`248,320`) 无损精度门禁 (`seppia validate --compare-logits`)

| 对比组合 | 门禁判定 | 评估阶段数 | Top-1 一致率 | Mean KL / Max KL | RMSE / 余弦相似度 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **Wave-3 `714db4c` vs 基线 `600d9bb` (`TP=1`)** | **PASS** | `34` | **`100.0%` (`34/34`)** | **`0.000e+00` / `0.000e+00`** | **`0.0000` / `1.000000`** |

### 6.4 严格 ABBA 否决的 L1 实验记录

遵循"无净收益即舍弃"原则，以下两项 L1 实验经同口径 ABBA 实测退化后全部否决，生产默认保持 `--drafter dflash2`（BF16 草稿器 + INT8 Dense 主模型）：

| 被测方案 | 实测结果 (`B=1` 对比基线) | 决策 |
| :--- | :--- | :--- |
| `--quant draft=int4` | `-2.9%` 至 `-3.5%` 退化 | **否决**，保留默认 `BF16` `DFlash2` + `INT8` Dense |
| `--drafter hybrid` | `-4.0%` 退化 | **否决**，保留默认 `--drafter dflash2` |

---

## 7. `5× CMP 170HX 64GB` 全 `TP=1` 均质集群与 `seppia-router` (`0ac4f77`) 实测

### 7.1 5 卡集群端到端压测

- **集群配置**：`5 × NVIDIA CMP 170HX 64GB` 全 `TP=1` 实例，`UD-Q8_K_XL + kv=seal4 + DFlash2-Agent`，`--ctx 1048576 --max-batch 3`，每卡 `50G` `O_DIRECT` NVMe SSD KV（高内存节点额外配置 `24G` L2 锁页主机内存 KV），前端统一由 `seppia-router` (`0ac4f77`) 路由。

| 压测场景 | 吞吐指标 | 延迟指标 | 路由与健康状态 |
| :--- | :--- | :--- | :--- |
| **单 Agent 热多轮** (`3,455` prompt tok) | **`450.9 tok/s`** 解码 (`419.0 tok/s` 端到端) | TTFT **`43 ms`** | `vram_hot` 命中，`0` 错误 |
| **15-Agent 同时突发** (`5 GPUs × B=3`, `3,840` tokens) | 集群聚合 **`2,141.8 tok/s`**（总耗时 `1.793 s`）<br>单 Agent 中位 **`152.8 tok/s`** | 中位 TTFT **`20 ms`** | `15/15 vram_hot`、`3/3/3/3/3` 五卡均匀分布、`0` 错误、5 卡全程 `0` 条 `[seppia:perf:warn]` |

### 7.2 `seppia-router` (`0ac4f77`) Go 微基准 (`go test -bench`, `go test -race` PASS)

| 微基准项目 | 优化前 | 优化后 (`0ac4f77`) | 收益 |
| :--- | ---: | ---: | :--- |
| **`BenchmarkFingerprintChatCodingPrompt`** (120 KB 真实编码 Agent 提示) | `3,684 us/op` · `9,877 allocs/op` | **`560 us/op`** · **`58 allocs/op`** | **`6.58×` 提速**，内存分配减少 **`170×`**（`toolsCanonCache` v1 + 零分配流式 JSON 解转义） |
| **`BenchmarkSaveState`** (5 卡 × 100 条目紧凑 `affinity.json` 原子落盘) | 基线 | 紧凑 `json.Marshal` | **`1.84×` 提速** |

---

## 8. 长上下文反遗忘与跨文件多跳推理 IQ 评测 (`14.8K-832.4K`, `600d9bb` vs `714db4c`)

使用同一套真实非重复 Python 标准库源码语料构建长上下文（无人工重复填充），在同一张 `NVIDIA CMP 170HX 64GB` 上严格同口径对比 `600d9bb`（纯 SSD 驻留）与 Wave 3 `714db4c` + `--kv-host-budget 24G` L2 主机内存 KV（均采用 `UD-Q8_K_XL + kv=seal4 + DFlash2-Agent`，`--ctx 1048576`）。两项评测合计 **`34/34` (`100%`，零遗忘、零智商损失)**。

### 8.1 Part 1: 多针反遗忘与长上下文扫描 (`14.8K -> 832.4K`)

- **召回准确率**：**`19/19` (`100%`, `0.0%` 遗忘)**；全部 7 个上下文深度的投机接受率 `Acc/Rnd` 逐位完全一致（`4.06, 4.15, 4.44, 4.66, 5.31, 4.15, 5.62`）。
- **7 档累计冷预填充耗时**：`406.9 s ->` **`355.3 s`**（**`-12.7%`**）；`832.4K` 热解码 **`460.0 tok/s`**（基线 `461.3 tok/s`，`Acc/Rnd 5.62`）；日常生产甜点区间 **`113.1K-353.0K`**（冷预填充 `6,985-8,202 tok/s`，解码 `407-431 tok/s`）。

| 上下文深度 | `600d9bb` 纯 SSD 冷预填充 | **`714db4c` + `24G` L2 RAM 冷预填充** | 预填充吞吐增益 | 耗时变化 |
| :--- | ---: | ---: | ---: | ---: |
| **`113.1K`** | `7,299 tok/s` (`15.5 s`) | **`8,202 tok/s`** (**`13.8 s`**) | **`+12.4%`** | `-1.7 s` |
| **`190.1K`** | `6,463 tok/s` (`29.4 s`) | **`7,732 tok/s`** (**`24.6 s`**) | **`+19.6%`** | `-4.8 s` |
| **`353.0K`** | `6,102 tok/s` (`57.9 s`) | **`6,985 tok/s`** (**`50.5 s`**) | **`+14.5%`** | `-7.4 s` |
| **`646.7K`** | `5,386 tok/s` (`120.1 s`) | **`6,064 tok/s`** (**`106.6 s`**) | **`+12.6%`** | `-13.5 s` |
| **`832.4K`** | `4,780 tok/s` (`174.1 s`) | **`5,554 tok/s`** (**`149.9 s`**) | **`+16.2%`** | **`-24.2 s`** |
| **全部 7 档合计 (`14.8K-832.4K`)** | `406.9 s` | **`355.3 s`** | - | **`-12.7%` (`-51.6 s`)** |

### 8.2 Part 2: 跨文件多跳推理 IQ 扫描 (`66.6K -> 681.8K`, Thinking ON)

在 3 个远距 Python 标准库模块（位于上下文 `12% / 50% / 88%` 处，无显式锚标签）上测试多跳跨文件推理：
- **推理准确率**：**`15/15` (`100%`，零智商损失)**；结合 Part 1 累计 **`34/34` (`100%`)**。
- **热续写延迟与思考解码**：`reuse=checkpoint` TTFT **`44-62 ms`**（`681.8K` 处 `56-62 ms`，基线 `55-60 ms`），思考模式解码 **`345.2-481.3 tok/s`**（`681.8K` 处 `356.9 tok/s`，基线 `366.4 tok/s`）。

| 上下文深度 | `600d9bb` 纯 SSD 冷预填充 | **`714db4c` + `24G` L2 RAM 冷预填充** | 吞吐增益 / 耗时 |
| :--- | ---: | ---: | :--- |
| **`66.6K`** | 受前序 832K 同步 SSD 停放阻塞 | **`8,473 tok/s`** | `7.9 s` |
| **`113.6K`** | 受同步 SSD 停放耗时拖累 | **`8,280 tok/s`** | `13.7 s` |
| **`395.7K`** | `6,886 tok/s` | **`6,879 tok/s`** | `57.5 s` |
| **`477.9K`** | `6,186 tok/s` | **`6,592 tok/s`** | **`+6.6%`** (`72.5 s`) |
| **`681.8K`** | `5,585 tok/s` | **`5,955 tok/s`** | **`+6.6%`** (`114.5 s`) |

### 8.3 最新版 `c79e5fc` vs 旧版 `1018965`（Waves 1–3 SM80 屋顶线 + 无损树状投机）真机四版本对比

在 `srv-06` 单张 `NVIDIA CMP 170HX 64GB`（GPU 5，`runs=3` 中位数，`UD-Q8_K_XL + DFlash2-Agent + kv=seal4 + ctx=1048576 + max-batch=3`）实测，全程 `decode_graph=ON spec_graph=ON l2_hints=ON moe_mma=ON`、`0` 告警、`0` 新增 spill（7 静态库 `+276` 新核）：

| 场景 / 指标 | 旧版 `1018965` | Wave 1 `44abd04` | Wave 2 `307edc4` | **新版 `c79e5fc`** | 累计净提升 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`tokenize_64k` 分词** | `70.97 ms` | `9.65 ms` | `12.46 ms` | **`9.01–12.54 ms`** | **`5.7×–7.9×`** |
| **`short_2k_b1` 预填充** | `8,621 tok/s` | `8,798` | `9,502` | **`10,798 tok/s`** | **`+25.3%`** |
| **`long_32k_b1` 预填充 / TTFT** | `8,691` / `3.77s` | `8,834` / `3.71s` | `9,602` / `3.42s` | **`10,695`** / **`3.066s`** | **`+23.1%`** |
| **`long_64k_b1` 预填充 / TTFT** | `8,530` / `7.68s` | `8,680` / `7.55s` | `9,461` / `6.92s` | **`10,466`** / **`6.258s`** | **`+22.7%`** |
| **`batch3_short_2k` 3并发解码** | `402.9 tok/s` | `409.4` | `429.3` | **`494.2 tok/s`**（峰 `529`） | **`+22.7%`** |
| **`batch3_16k` 3并发解码 / E2E** | `151.3` / `107.1` | `154.3` / `109.6` | `165.4` / `117.9` | **`181.9`** / **`131.7 tok/s`** | **`+20.2%` / `+23.0%`** |
| **`t06_topk20_b3_2k` (`T=0.6`, B=3)** | - | `399.8` | `408.3` | **`491.7 tok/s`**（峰 `561`） | **`+23.0%` vs W1** |
| **`short_2k_b1` (`T=0`, B=1) 解码** | `393.2 tok/s` | `383.2` | `395.7` | **`414.2 tok/s`**（峰 `448`） | **`+5.3%`** |
| **`t06_topk20_b1_2k` (`T=0.6`, B=1)** | - | `371.0` | `400.0` | **`411.6 tok/s`**（峰 `427`） | **`+10.9%` vs W1** |
| **`code_edit_wide_suffix` (B=1)** | - | `733.5` | `725.7` | **`737.8 tok/s`**（峰 `754`） | **新高（`+1.7%` vs W2）** |

<p align="center">
  <img src="assets/qwen4_upgrade_compare_poster.jpg" alt="170HX-Qwen4 旧版 1018965 vs 新版 c79e5fc 极限加速升级对比海报" width="100%" />
</p>

### 8.4 新版 `c79e5fc` 长上下文跨文件多跳记忆与真智商回归（单卡冷/热图严格同口径 + 11 卡并发实测）

#### A. 单卡 `srv06-gpu7` 冷图首轮 vs 热图稳态（严格同口径：`714db4c` vs `c79e5fc`，`66.6K -> 689.6K`）

重启清空 `srv06-gpu7` 图缓存与 DFlash2 短表后，以与 `714db4c` 完全一致的 `srv-06` 465 份 Python 标准库语料顺序跑满 5 档（`T=0`、思考模式 ON、每档 3 题跨文件三跳推理），随后在同一热 VRAM checkpoint 上复跑热图稳态轮次；服务端 `31` 次请求全程 **`0` 条 `[seppia:perf:warn]`、`0` 次快路径回退**：

| 实测深度 | 智商 (冷 / 热) | 旧版 `714db4c` 冷预填充 | **新版 `c79e5fc` 冷预填充** | 预填充提速 | 旧版思考解码 | 新版冷图首轮 | **新版热图稳态** | 热图解码变化 | `checkpoint` 首字 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **`66.6K`** (`66,622`) | **`3/3` · `3/3`** | `8,473 t/s` (`7.9s`) | **`10,305 t/s`** (`6.47s`) | **`+21.6%`** | `481.3 t/s` | `401.7 t/s` | **`500.0 t/s`** (`acc 5.62`) | **`+3.9%`** | `45.0–50.9 ms` |
| **`113.6K`** (`113,605`) | **`3/3` · `3/3`** | `8,280 t/s` (`13.7s`) | **`10,152 t/s`** (`11.19s`) | **`+22.6%`** | `345.2 t/s` | `319.6 t/s` | **`401.7 t/s`** (`acc 4.48`) | **`+16.4%`** | `49.9–53.0 ms` |
| **`395.7K`** (`395,675`) | **`3/3` · `3/3`** | `6,879 t/s` (`57.5s`) | **`8,604 t/s`** (`45.99s`) | **`+25.1%`** | `393.8 t/s` | `357.3 t/s` | `357.1 t/s` (`acc 4.30`)* | `-9.3%`* | `45.8–49.7 ms` |
| **`477.8K`** (`477,809`) | **`3/3` · `3/3`** | `6,592 t/s` (`72.5s`) | **`8,352 t/s`** (`57.21s`) | **`+26.7%`** | `380.6 t/s` | `369.6 t/s` | **`389.6 t/s`** (`acc 4.87`) | **`+2.4%`** | `56.6–61.0 ms` |
| **`689.6K`** (`689,556`) | **`3/3` · `3/3`** | `5,955 t/s` (`114.5s`) | **`7,627 t/s`** (`90.41s`) | **`+28.1%`** | `356.9 t/s` | **`365.3 t/s`** | **`400.8 t/s`** (`acc 5.03`) | **`+12.3%`** | `54.4–57.7 ms` |
| **五档合计** | **`30/30` (`100%`)** | `266.1 s` | **`211.3 s`** (`-54.8 s`) | **`+21.6% ~ +28.1%`** | `345–481 t/s` | `320–402 t/s` | **`357–500 t/s`** | **4/5 档全面反超** | `45–61 ms` |

> \*注：冷图首轮在 ~100-token（`0.22s`）极短思考回答中包含一次性 `SoloMegaGraph` / `QsaTreeCommit` CUDA Graph 捕获及 `DraftPolicy` `N=5` 冷探针开销（约 `45–60 ms`）；图与短表热身后稳态立刻回弹至 `500.0 tok/s`（67K）与 `400.8 tok/s`（690K）。`395.7K` (`vega`) 在长会话跨请求短表充分热身后，同一 `srv06-gpu7` 实测可达 **`409.1 tok/s`**（`acc 4.95`，`+3.9%`）。

<p align="center">
  <img src="assets/qwen4_1gpu_cold_warm_compare_poster.jpg" alt="170HX-Qwen4 单卡 66.6K-689.6K 冷/热图全阶段性能与智商对比海报 (714db4c vs c79e5fc)" width="100%" />
</p>

#### B. 现网全量 11 卡并发回归（`srv-06×8 + srv-01×2 + srv-00×1`，`T=0` + `T=0.6` 生产采样）

11 张卡并发在 **`92.63 s`** 内完成 `58.3K -> 697.9K` 全覆盖核验（`srv-01` 499 份标准库语料）：
- **综合准确率**：**`33/33` (`100.0%`)**（`T=0` 5 档 `15/15` + 生产随机采样 `T=0.6, top_p=0.95, top_k=20` 5 档 `15/15` + `srv00-gpu0` `3/3`），**`0.0%` 失忆率**，**`0` 次复读熔断误触发**。
- **生产采样 `T=0.6` 极限深度（`srv06-gpu7`, `697.9K`）**：冷预填充 **`7,781 tok/s`**（`89.7s`，**`+30.7%`** vs `714db4c`）、思考解码 **`378.7 tok/s`**（`acc 4.79`）、`reuse=checkpoint` 首字 `54.5–64.4 ms`。
- **全集群遥测**：11 卡服务端日志全部显示 `decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON moe_mma=ON kv_format=seal4`，**`[seppia:perf:warn]` 合计 `0` 条**。

---

# 第二部分：`[静态与核函数门禁]`

## 9. 编译期零溢出审计、静态热路径门禁与自动化测试清单

### 9.1 `scripts/perf_lint.py --strict` 热路径静态门禁

- 执行结果：**`0` 违规**（严格模式，零基线、零豁免）。
- 覆盖规则：零 `cudaDeviceSynchronize()`、零热路径动态显存分配与流同步、零未缓存 `cublasLtMatmulAlgoGetHeuristic()`、零未缓存 `getenv()`、零可变 `__device__` 全局邮箱、所有锁页分配受主机内存预算约束。

### 9.2 `cuobjdump` `SM80` 核函数零寄存器溢出审计

对 Wave 2 与 Wave 3 全部改动 CUDA 编译单元（含 Wave-3B `M=2..8` 融合 `moe_up_q8_split_multi_preq_kernel` / `down.cu`、Wave-3A `dflash2_kernels.cu` 与 `qwen4_kernels.cu`）执行 `cuobjdump -res-usage` 与 `-sass` 审计：

| 审计目标对象 | `STACK` (栈帧) | `LOCAL` (本地显存) | SASS `STL` / `LDL` 指令数 | 判定 |
| :--- | ---: | ---: | ---: | :---: |
| `allreduce.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `gemv.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `libseppia_kernels_moe.a` | `0 B` | `0 B` | `0` | **PASS** |
| `qwen4_kernels.cu.o` | `0 B` | `0 B` | `0` | **PASS** |
| `dflash2_kernels.cu.o` | `0 B` | `0 B` | `0` | **PASS** |

### 9.3 自动化测试套件通过清单

| 测试目标 | 覆盖范围与核心不变量 | 结果 |
| :--- | :--- | :---: |
| `test_models_qwen4` | `{1,2,3,4,8}` 桶映射、`batch_draft_cap`、`seal4` / `QSA` / `GDN` / `PLE` 显存算术与配置不变量 | **PASS** |
| `test_engine_options` | CLI / 环境变量解析、`TP=2`/`TP=4` 设备数校验、`seal4` 默认配置与非法参数拒绝 | **PASS** |
| `test_core_allreduce` | `N=2` 与 `N=4`、`direct_p2p` 与 `host_bounce`、1,200 轮图回放 + 200 轮抖动、IEEE-754 比特一致与故障恢复 | **PASS** |
| `test_kernels_dense_gemv` | `K=128` / `K=1024` 原生 `BF16/FP8/INT8` GEMV、内联小 K `Q8_0_split` MMA 与每流 `Q8StreamScratchSlot` | **PASS** |
| `test_kernels_moe_tp` | `M=2..8` 融合 `Q8_0_split` `up -> act_q8 -> down` 与 `TP=2` (`inter=256`) / `TP=4` (`inter=128`, `TileSpec::h2048_i128_e256`, `Q8Split4RowsDown<128>`) | **PASS** |
| `test_dflash2_kernels` | 块注意力、分组卷积、图化批处理 `BatchCommitDevDesc` / `BatchDraftWaveDesc`、`slot_cap` 截断、切分 Top-K 与选择器游走 | **PASS** |
| `test_model_batch_parity` | 精确 `B=3` 桶、`B=1..8` 分桶图、协作共享前缀分叉、SRPF 切片抢占与多槽 PLE 状态隔离 | **PASS** |
| `test_model_pp_synthetic` | `PP=2` 合成全模型、`HeadMode::fused_argmax` 贪婪/惩罚路径与逐阶段等价性 | **PASS** |
| `test_model_tp_synthetic` | `TP=2` 与 `TP=4` 合成全模型（非投机、`DFlash2`、贪婪 argmax、无截断 Gumbel-max、分布式 `top_k/min_p/top_p`）等价性 | **PASS** |
| `tools/seppia-router` (`go vet` / `go test -race`) | 多槽 `vramSlots`、`inflightPrefixes` `H4+H6` 归并、`toolsCanonCache` v1 比特等价、零分配解转义、2-strike 健康迟滞与故障转移 | **PASS** |

### 9.4 复现验证命令

```bash
# 1. 静态热路径门禁
python3 scripts/perf_lint.py --strict

# 2. CPU 单元测试
cmake --workflow --preset cpu-tests

# 3. Go 路由器静态检查、竞态测试与微基准
(cd tools/seppia-router && go vet ./... && go test -race ./... && go test -bench=. -benchmem ./...)

# 4. Direct-P2P AllReduce 正确性与 80-Chain 图微基准 (需 2 或 4 张 GPU)
./build/sm80/test_core_allreduce
./build/sm80/test_core_allreduce bench

# 5. 全词表 (248,320) Logit 无损门禁对比
# 录制基准参考 Logits (TP=1)
./build/sm80/seppia validate <MODEL_GGUF> --quant kv=seal4 --ctx 262144 \
  --prompts prompts.json --record-logits ref_logits.bin

# 在 TP=1 / TP=2 / TP=4 上逐阶段比对全词表 Logits
./build/sm80/seppia validate <MODEL_GGUF> --quant kv=seal4 --ctx 262144 \
  --compare-logits ref_logits.bin
./build/sm80/seppia validate <MODEL_GGUF> --devices 0,1 --parallel tp \
  --quant kv=seal4 --ctx 262144 --compare-logits ref_logits.bin
./build/sm80/seppia validate <MODEL_GGUF> --devices 0,1,2,3 --parallel tp \
  --quant kv=seal4 --ctx 262144 --compare-logits ref_logits.bin

# 6. 非投机 M=1 与投机解码延迟基准
./build/sm80/seppia bench <MODEL_GGUF> --devices 0,1 --parallel tp \
  --quant kv=seal4 --drafter none --tokens 128 --runs 3
```
