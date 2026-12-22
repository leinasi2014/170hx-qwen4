<h1 align="center">170hx-qwen4</h1>

<h4 align="center">
面向 <code>NVIDIA CMP 170HX 64GB</code> / <code>A100</code> (<code>SM80</code>) 的纯 C++20 / CUDA 12.8 <code>Qwen4-35B-A3B</code> 生产推理引擎<br>
<code>SealKV (seal4)</code> 无损 4-bit KV · 无损 <code>Tree-DFlash2</code> 与 <code>Solo Mega-Graph</code> · <code>DFlash2 Q4</code> 32K 短列表 · 原生 <code>SM80 W8A8 IMMA</code> + <code>WY16 GDN</code> + <code>HcPrefillCache</code> + <code>i8tc</code> · 8 卡共享 <code>/dev/shm</code> PLE UVA · 11 卡全 <code>TP=1</code> 前缀亲和集群
</h4>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="#核心架构与关键技术"><b>架构与技术</b></a> ·
  <a href="#1-模型与-dflash2-草稿器清单huggingface-地址与校验"><b>模型与 DF2 清单</b></a> ·
  <a href="#2-真机实测性能与精度对比"><b>实测对比数据</b></a> ·
  <a href="#3-编译安装与静态门禁"><b>编译安装</b></a> ·
  <a href="#4-生产启动模板tp1--tp2--tp4--集群路由"><b>启动模板</b></a> ·
  <a href="#5-双模采样参数与客户端接入"><b>客户端接入</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>架构规范</b></a> ·
  <a href="docs/BENCHMARKS.md"><b>完整评测档案</b></a>
</p>

<p align="center">
  <img src="docs/assets/qwen4_upgrade_compare_poster.jpg" alt="170HX-Qwen4 旧版 1018965 vs 新版 c79e5fc 极限加速升级对比海报" width="100%" />
</p>

---

## 核心架构与关键技术

`170hx-qwen4` 是纯 C++20 / CUDA 12.8 零 Python 运行时依赖的原生推理引擎与多 Agent 服务栈（单二进制 `seppia` + 零外部依赖 Go 前缀亲和路由器 `tools/seppia-router`）。仓库针对 `Qwen4-35B-A3B`（`30× GDN + 10× QSA + 4-Stream mHC + 256-Expert MoE + 20.5B PLE`）与无 NVLink PCIe 多卡服务器（`NVIDIA CMP 170HX 64GB`，`GA100 SM80`）重构了计算、显存、通信与调度全链路：

- **最新 SM80 屋顶线与无损树状投机升级（`1018965` → `c79e5fc`）**：
  - **无损树状投机 + `Solo Mega-Graph` + 批量 `Lattice-DDTree`**：引入 `EVICT N=5/8` 单路树、精确 `T>0` SpecInfer 多 CTA Top-K 拒绝采样（`452 us → 53.8 us`，提速 `8.4×`）、批量每槽 `Lattice-DDTree`（`B=3` 每轮接受率 `0.95 → 2.52`，`T=0.6` 从 `0.91 → 2.80`）、设备侧动态种子 `SoloMegaGraph`（跨请求零重录 / `0` 次 `graph_cache_evict`）及图化 `solo_qsa_commit_graphs`（将 29 次 QSA/PLE 后置提交折叠为单次图回放）。
  - **DFlash2 紧凑 `Q4` 32K 短列表 + 自动 VRAM 码本**：DFlash2 词头耗时直降 **`4.0×`**（`579 us → 145 us`），支持全部 13 种权重格式、512 槽滚动热尾同步与融合 `int4` `fc1+swiglu`。
  - **SM80 预填充引擎重构（破 `10.7K tok/s`，`+22.7%`～`+25.3%`）**：原生 `sm_80` `W8A8` IMMA 预填充（覆盖 `hc.down_inject [260, 8192]`）、4 阶段 `mbarrier` `WY16` GDN 预填充（`2.19×` 加速）与融合 `conv1d+recurrent`、融合 `HcPrefillCache`（`hc_read_prefill` + `hc_up_pre_mix_prefill` + `Q8_0_split` `prefill_routed`）、128 寄存器 2-CTA/SM `i8tc` 稀疏预填充（`1.33×–1.66×`）、`qsa_prefill_u16` 与 `>= 48 GiB` 大显存自动 `4096` 预填充分块。
  - **8 卡共享 `/dev/shm` PLE UVA 与多 Agent 稳定护栏**：两级零拷贝 UVA PLE 查表（`Q8_0` 与全 9 种格式）配 inode 校验伴生 `.lock` 串行冷启与孤儿清扫，单机 8 卡共用 1 份 `20.27 GiB` `/dev/shm` 表（第 2–8 卡零额外 PLE 内存），小内存主机自动无感回退双缓冲 `PlePrefetchWorker`；集成并行前缀稳定 BPE（64K 分词提速 `7.9×`）、32-gram 思考复读熔断自救（`--thinking-loop-guard 32` / `--thinking-max-tokens 49152` / `--thinking-answer-reserve 512`）与嵌套 XML 工具调用防劫持。
- **六层无环 C++20 / CUDA 12.8 底座与零溢出门禁**：源码严格遵守单向依赖 `core/ -> kernels/ -> nn/ -> models/{common,qwen4}/ -> engine/ -> serve/ -> cli/`。所有临时显存统一由 `nn::Ctx` 单源计算（`measure()` 与 `run()` 生命周期一致），热路径由 `scripts/perf_lint.py --strict` 门禁保证 `0` 违规（无热循环 `cudaMalloc`、`cudaDeviceSynchronize` 或未缓存 `getenv`），所有修改算子经 `cuobjdump` 静态审计达到 `0 B` 栈帧、`0 B` 本地显存与 `0` 条 SASS `STL`/`LDL`。
- **`SealKV (seal4)` 无损 4-bit K / 4-bit V KV 缓存 + `MFlashKV (QSA)` FP8 稀疏索引**：`Qwen4` 默认 KV 格式为 `seal4`（`4-bit K / 4-bit V` CPTC 格型量化），消除长程多 Agent 任务中的 V 精度退化。单槽 `256K` 完整序列状态仅占 `1.52 GiB`（`1M` 仅占 `5.89 GiB`，相较 `bf16` 的 `20.38 GiB` 节省 `14.49 GiB`）；`20.5B` 3-gram PLE 词表通过宿主机只读 `mmap` 驻留（`0 GiB` VRAM），并在 `TP=4` 下执行精确的 QSA KV 头复制（`kv_heads=2 -> {0,1}->kv0, {2,3}->kv1`）与 `device_shares()` 显存预算。
- **`INT8` Dense + `Q8_0_split` MoE 全路径融合与 `TP=1` 融合 Argmax（`TP=1/2/4` 通用提速）**：
  - `hc_up_pre_mix_int8` 融合输出预量化 `x_q8`，直接驱动 `moe_up_q8_split_m1_preq_kernel`（`M=1`）与 `moe_up_q8_split_multi_preq_kernel`（`M=2..8`，`k_emit_q8 = true`），在 `M=1..8` 全解码与投机校验宽度下均以 `up -> act_q8 -> down` 跳过 `BF16` 中间往返与二次量化（`sm_80` 下 `0` 溢出、`0` 条 SASS `STL`/`LDL`）。
  - `SharedAuxMode::{q8_swiglu, native_gemv}` 在 CUDA Graph 内部将 `shared_gate + shared_up + swiglu + shared_down` 调度至独立 `aux_stream`（配每流 `Q8StreamScratchSlot`），与主 `stream` 上的 `router + moe_up + moe_down` 完全重叠。
  - 内联小 K 维度 `Q8_0_split` MMA（`K in {128, 256, 512}`）、原生 `BF16/FP8/INT8` `GEMV`（`K in {128, 1024}`）、`TP=4` 专用 `TileSpec::h2048_i128_e256` 与 `Q8Split4RowsDown<128>` 彻底消除 `dequant_fallback`（`TP=4` 从 `4,432` 次降至 `0` 次）。
  - `TP=1`（及非切分 `PP=2`）贪婪解码引入 `HeadMode::fused_argmax`（`kernels::dense::gemv_topk` + `kernels_q4::reduce_topk1_argmax`），将 argmax 及激活态惩罚项（`GemvTopkPenalty`）直接融合进 `lm_head`，跳过 `[m, 248320]` FP32 Logits 写回（非贪婪采样、forced token 或不满足 `can_fuse_unsharded_argmax(m)` 时自动走 `HeadMode::full_logits`）；同时 `src/serve/http.cpp` 全平台开启 `TCP_NODELAY`，消除 SSE 首包与增量分片 Nagle 延迟。
  - 延迟融合 GDN 提交（`H5`）在投机校验接受阶段消除逐层快照拷贝停顿。
- **Direct-P2P `TP=2` / `TP=4` 张量并行与 `< 2 KB` 零 Logit 聚合分布式采样**：
  - 1-shot Direct-P2P All-to-All `AllReduce`（`N in {2, 4}`）采用寄存器驻留 `uint4` 拉取、双缓冲信用序列协议、超时/中止故障恢复与 `host_bounce` 回退，在各卡上以 IEEE-754 `(r0+r1)+(r2+r3)` 树状求和实现比特一致输出；`allreduce_hc_post_combine` 将共享 MLP 加权累加、跨卡 AllReduce、4 流 HC 后合并与下一层分组 RMSNorm 压进单次内核启动。
  - 词表切分 `lm_head`（`248,320 / tp`）配合 `gemv_mma_q8_split_topk_kernel`、分布式 Gumbel-max 校验及 `sharded_topk_from_logits` / `sharded_topk_sample_step1` / `sharded_topk_verify_decide`（支持 `top_k <= 32` + `min_p` + `top_p`），将跨卡采样通信从 `4 MB` 全词表 FP32 聚合压缩至 **`< 2 KB`**（贪婪模式 `64 B`，无截断 `temp > 0` 校验 `< 256 B`），零新增 CUDA Graph 键；`DFlash2` 草稿器同步采用切分反嵌入双图流水（`draft_graph -> sharded_unembed -> draft_post_graph`）。
- **单卡 `{1, 2, 3, 4, 8}` 连续批处理 + 图化批处理 `DFlash2` + 协作前缀分叉 (`H4 + H6`) + 多槽前缀亲和集群**：
  - `bucket_batch_size` 与 `batch_draft_cap` 提供精确 `{1, 2, 3, 4, 8}` 五档静态图桶（`B=1->7, B=2->3, B=3->2, B=4->1, B=8->0`），彻底消除 `B=3`（64 GB 显存 `1M seal4` 生产甜点位）上 25% 的空闲槽位填充；批处理 `DFlash2` 通过 `model::GraphCache` + `model::capture_or_replay` 全链路图化，透传 `max_draft_tokens`、在因果模式下收缩 `eff_blk`、设备端按 `BatchDraftWaveDesc::slot_cap` 截断，并具备 `drain_desc_rings()` 生命周期安全与 `draft_topk_fallback` 遥测门禁（同批删除全部 6 个旧版非 `_dev` 批包装核约 350 LOC）。单卡 `B=3` 聚合吞吐提升 **`+20.1%`**（`399 -> 479-483 tok/s`）。
  - SRPF 可重入预填充抢占（`--prefill-slice`）、卡内 HBM2e `clone_slot_checkpoint` 与协作共享前缀分叉（`H4 + H6`）在 `C=8` 16K 共享前缀并发下将聚合吞吐提升至 **`427.3-477.8 tok/s`**（`8-9×` 加速），首 token 延迟压至 **`889 ms`**（`36×` 加速）；冷会话通过 `VRAM <-> Pinned Host <-> O_DIRECT NVMe SSD` 三级池自动驻留。
  - `tools/seppia-router` 重构升级为多槽批量感知（`max_batch` / `running_slots` + `vramSlots` LRU）、`inflightPrefixes` 并发 `H4+H6` 共享前缀归并、有界保活连接池、2-strike 健康迟滞、`<250 ms` 安全陈旧连接重试、按主机 `ssdRestoreSems`、`toolsCanonCache` 缓存与零分配流式 JSON 解转义（120 KB 提示指纹加速 `6.58×`），支撑 **`5× CMP 170HX` 全 `TP=1` 集群 15-Agent 同时突发输出 `2,141.8 tok/s`**。

```mermaid
flowchart TD
    Clients["OpenAI / Responses / Anthropic 客户端"] --> Router["tools/seppia-router (多槽感知 · H4+H6 前缀归并 · 零分配指纹)"]
    Router --> Serve["serve/ + cli/ (HTTP/SSE TCP_NODELAY · 双模采样 · 认知补丁)"]
    Serve --> Engine["engine/ (SlotPool · 协作前缀分叉 · SRPF 切片抢占 · 三级 KV 驻留)"]
    Engine --> Qwen4["models/qwen4/ (30x GDN + 10x QSA + 4-Stream mHC + 256-MoE + 20.5B mmap PLE)"]
    Engine --> Draft["models/common/dflash2 (BF16 5 层块扩散 · 图化批处理与切分反嵌入)"]
    Qwen4 --> NN["nn/ (Ctx 单源显存测算 · Linear · Norm · Attn · MoE · Head)"]
    Draft --> NN
    NN --> Kernels["kernels/ (SealKV seal4 · QSA FP8 · M=1..8 融合 Q8_0_split MoE · 融合/分布式采样)"]
    Kernels --> Core["core/cuda/ (Direct-P2P AllReduce TP=2/4 · TpPool · CUDA Graph · Arena)"]
```

---

## 1. 模型与 DFlash2 草稿器清单（HuggingFace 地址与校验）

本仓库全部真机实测与生产部署均锁定以下精确权重组合（基于 [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)）：

| 组件角色 | HuggingFace 仓库地址 | 精确文件名 | 体积 | 精度与加载方式 | SHA-256 校验值 |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **主模型（分片 1/2：主干权重）** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00001-of-00002.gguf` | `40.53 GB` | `INT8` Dense + `Q8_0_split` MoE（SM80 默认） | `f163214506e85e6699c8ebbf43758a110aad4b277d184fdf6f591bed32d16ed9` |
| **主模型（分片 2/2：20.5B PLE 词表）** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00002-of-00002.gguf` | `21.76 GB` | `Q8_0` 宿主机只读 `mmap`（`0 GiB` VRAM） | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| **DFlash2 投机草稿器 (`--drafter dflash2`)** | [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) | `model.safetensors` *(含同目录 `config.json`)* | `790.3 MB` | `BF16` 5 层块扩散草稿器（Swift 隐状态 + Coding-Agent 微调） | `0aea4af218fe7d7ce29ec34a4e44e1adc3705f9d53cd366ba6b84e8023a5145e` |
| **多模态视觉投影（可选 `--mmproj`）** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `mmproj-Qwen4-35B-A3B-BF16.gguf` | `902.8 MB` | `BF16` 原生 ViT + 3D M-RoPE | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

```bash
mkdir -p /data/models && cd /data/models

# 1. 下载主模型 UD-Q8_K_XL（双分片：主干 + 20.5B PLE 表）及可选多模态投影器
hf download OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF \
  Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00001-of-00002.gguf \
  Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00002-of-00002.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir /data/models/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF

# 2. 下载 Swift 专用 DFlash2-Agent 5 层 BF16 草稿模型（含 model.safetensors 与 config.json）
hf download quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent \
  --local-dir /data/models/Swift-Qwen4-35B-A3B-Dflash2-Agent
```

---

## 2. 真机实测性能与精度对比

下文严格区分 **`[真机实测]`** 与 **`[静态与核函数门禁]`**。完整逐项数据、80-Chain AllReduce 微基准、物理屋顶线推导与复现脚本见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `[真机实测]` 测试平台与统一工作负载（严格同口径）

- **硬件**：`NVIDIA CMP 170HX 64GB`（`GA100 SM80`，74 SMs，`1728 MHz` HBM2e `1.77 TB/s`，PCIe Gen2 x16 `~6.4 GB/s` P2P）
- **模型**：[`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF)（`UD-Q8_K_XL`，`INT8` Dense + `Q8_0_split` MoE + `Q8_0` host-mmap PLE）
- **草稿器**：[`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent)（`BF16` 5 层块扩散，`--drafter dflash2`，默认 `min_confidence=0.40`）
- **Wave 1/2 统一配置**：`--quant kv=seal4 --ctx 262144 --max-batch 8`（单次完整基准涵盖 `W1` 4K 代码 `T=0.0`、`W2` 4K 中文+JSON `T=0.7, top_k=20, top_p=0.80`、`W3` 139K 长文冷启与续写 `T=0.0`、`W4_C4` 4-Agent 异构并发、`W4_C8` 8-Agent 16K 共享前缀分叉；共 `12,544` 生成 token、`1,149,316` 提示 token，全部轮次 `0` 错误）

### `[真机实测]` 最新版 `c79e5fc` vs 旧版 `1018965` 单卡与 11 卡集群升级对比（`1M seal4`，`--max-batch 3`）

在 `NVIDIA CMP 170HX 64GB`（`srv-06` GPU 5，`runs=3` 中位数，`Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL` + `DFlash2-Agent`，`--quant kv=seal4 --ctx 1048576 --max-batch 3`）上严格同口径测得；全量开启 `decode_graph=ON spec_graph=ON l2_hints=ON moe_mma=ON`，**`0` 条 `[seppia:perf:warn]`**、**`0` 次 `graph_cache_evict`**：

| 场景 / 指标 | 旧版 `1018965` | Wave 1 `44abd04` | Wave 2 `307edc4` | **新版 `c79e5fc`** | 累计总提升 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`tokenize_64k` 64K 分词耗时** | `70.97 ms` | `9.65 ms` | `12.46 ms` | **`9.01–12.54 ms`** | **提速 `5.7×–7.9×`** |
| **`short_2k_b1` 预填充** | `8,621 tok/s` | `8,798` | `9,502` | **`10,798 tok/s`** | **`+25.3%`** |
| **`long_32k_b1` 预填充 / TTFT** | `8,691` / `3.77s` | `8,834` / `3.71s` | `9,602` / `3.42s` | **`10,695`** / **`3.066s`** | **`+23.1%`** |
| **`long_64k_b1` 预填充 / TTFT** | `8,530` / `7.68s` | `8,680` / `7.55s` | `9,461` / `6.92s` | **`10,466`** / **`6.258s`** | **`+22.7%`**（总耗时 `-1.40s`） |
| **`batch3_short_2k` 3并发解码** | `402.9 tok/s` (`acc 0.95`) | `409.4` | `429.3` | **`494.2 tok/s`**（峰 `529`，`acc 2.52`） | **`+22.7%`** |
| **`batch3_16k` 3并发解码 / E2E** | `151.3` / `107.1` | `154.3` / `109.6` | `165.4` / `117.9` | **`181.9`** / **`131.7 tok/s`** | **`+20.2%` / `+23.0%`** |
| **`t06_topk20_b3_2k`（`T=0.6`, B=3）** | - | `399.8` (`acc 0.91`) | `408.3` | **`491.7 tok/s`**（峰 `561`，`acc 2.80`） | **`+23.0%` vs W1** |
| **`short_2k_b1`（`T=0`, B=1）解码** | `393.2 tok/s` (`acc 2.92`) | `383.2` | `395.7` | **`414.2 tok/s`**（峰 `448`，`acc 3.72`） | **`+5.3%`** |
| **`t06_topk20_b1_2k`（`T=0.6`, B=1）** | - | `371.0` (`acc 2.98`) | `400.0` | **`411.6 tok/s`**（峰 `427`，`acc 3.47`） | **`+10.9%` vs W1** |
| **`code_edit_wide_suffix`（代码改写 B=1）** | - | `733.5` | `725.7` | **`737.8 tok/s`**（峰 `754`） | **新高（`+1.7%` vs W2）** |
| **8 卡宿主机 PLE 内存（`srv-06`）** | `8×` 主机暂存 | `8×` 主机暂存 | `1×` `20.27 GiB` `/dev/shm` | **`1×` `20.27 GiB` 共享 UVA**（`78 GiB` 可用 / `251 GiB`） | 零拷贝 GPU 查表，第 2–8 卡零额外 PLE 内存 |
| **11 卡全集群现网验收** | - | - | - | **`11/11` 健康，`11/11` 并发 `1.09s` 全通** | `10/10` 算术精确 + XML 工具调用无损 |
| **无损精度门禁 (`validate --verify-path`)** | - | - | - | **`math_seal4`：`0 non-argmax, max_gap 0.0000`**（`dt7` 192 tok `max_gap 0.1250`） | 三版本输出对齐 (`1018965` / `307edc4` / `c79e5fc`) 全过 |

### `[真机实测]` 端到端 `seppia serve` 核心对比表（Wave 1 / Wave 2, `256K`）

| 工作负载 / 指标 | 原始基线 `ccb2c07` (`TP=1`) | Wave 1 `ab3fc27` (`TP=1`) | **Wave 2 `TP=1`** (单卡多 Agent) | **Wave 2 `TP=2`** (双卡低延迟) | **Wave 2 `TP=4`** (四卡最大显存) | 相对基线收益 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`W1` 4K 代码 (`T=0.0`)** | `270.7 tok/s`<br>(`11.08 ms/rnd`) | `310.6 tok/s`<br>(`9.05 ms/rnd`) | `311.7 tok/s` (峰 `347.9`)<br>(`8.82 ms/rnd`) | **`372.3 tok/s`** (峰 `384.0`)<br>(`7.71 ms/rnd`) | `358.1 tok/s` (峰 **`384.6`**)<br>(**`7.70 ms/rnd`**) | **`TP=2` +37.5%**<br>(`TP=1` `-20.4% ms/rnd`) |
| **`W2` 4K 中文+JSON (`T=0.7, k=20, p=0.80`)** | `191.3 tok/s`<br>(`10.99 ms/rnd`) | `218.7 tok/s`<br>(`8.80 ms/rnd`) | `231.0 tok/s` (峰 `243.6`)<br>(`8.62 ms/rnd`) | `253.7 tok/s` (峰 **`290.8`**)<br>(`7.84 ms/rnd`) | **`255.3 tok/s`** (峰 `262.6`)<br>(**`7.77 ms/rnd`**) | **`TP=4` +33.5%**<br>(`TP=1` `+20.8%`) |
| **`W3` 139K 冷启 (`T=0.0`)** | `239.9 tok/s`<br>(`11.80 ms/rnd`) | `278.1 tok/s`<br>(`9.85 ms/rnd`) | `281.8 tok/s`<br>(`9.94 ms/rnd`) | **`288.1 tok/s`**<br>(**`9.41 ms/rnd`**) | `229.3 tok/s`<br>(`11.12 ms/rnd`) *(PCIe Gen2 4-way)* | **`TP=2` +20.1%**<br>(`TP=1` `+17.5%`) |
| **`W3` 139K 续写 (`T=0.0`)** | `321.6 tok/s`<br>(`11.85 ms/rnd`) | `373.9 tok/s`<br>(`10.13 ms/rnd`) | `372.3 tok/s` (峰 `376.1`)<br>(`9.64 ms/rnd`) | **`387.5 tok/s`** (峰 **`406.1`**)<br>(**`8.33 ms/rnd`**) | `377.8 tok/s` (峰 `385.8`)<br>(`8.37 ms/rnd`) | **`TP=2` +20.5%**<br>(`-29.7% ms/rnd`) |
| **`W4_C4` 4-Agent 异构并发** | `128.8` 聚合 / `47.5` 单流<br>(`47.30 ms/rnd`) | `146.7` 聚合 / `55.3` 单流<br>(`30.71 ms/rnd`) | `143.6` 聚合 / **`56.0`** 单流<br>(`30.61 ms/rnd`) | `281.5` 单流突发 (峰 **`416.0`**)<br>(`7.42 ms/rnd`)* | **`302.6`** 单流突发 (峰 `396.6`)<br>(**`7.35 ms/rnd`**)* | `TP=1` 批调度提速；<br>`TP=4` 最低轮次延迟 |
| **`W4_C8` 8-Agent 16K 共享前缀分叉** | `53.2` 聚合 / `56.0` 单流<br>(TTFT `32,008 ms`) | **`477.8`** 聚合 / `78.1` 单流<br>(TTFT **`889 ms`**) | `427.3` 聚合 / **`80.9`** 单流<br>(峰 `84.9`，`12.49 ms/rnd`) | `368.2` 单流突发 (峰 `401.6`)<br>(`7.97 ms/rnd`)* | `360.9` 单流突发 (峰 `392.3`)<br>(`7.83 ms/rnd`)* | **聚合 `8-9×` 提速**<br>**TTFT 缩短 `36×`** |
| **非投机 `M=1` 纯解码 (`8.6K` 代码)** | - | `162.0 tok/s` (`TP=1`)<br>`178.2 tok/s` (`TP=2`) | **`182.8 tok/s`**<br>(`5.43 ms/tok`) | **`197.8 tok/s`**<br>(**`5.02 ms/tok`**) | **`194.8 tok/s`**<br>(`5.09 ms/tok`) | **`TP=2` +22.1%**<br>(`TP=1` `+12.8%`) |
| **运行错误 / `dequant_fallback`** | `0` 错误 | `0` 错误 | **`0` 错误 / `0` 告警** | **`0` 错误 / `0` 回退** | **`0` 错误 / `0` 回退** *(原 `4,432`)* | 全路径零静默回退 |

> \*注：`TP=1` 在 `W4_C4` / `W4_C8` 中以 `--max-batch 8` 连续批处理并发服务多路请求；当前 `TP=2` / `TP=4` 按单槽顺序服务突发请求，表内记录其单请求突发解码速率与轮次延迟。

### `[真机实测]` Wave 3 (`714db4c`) 单卡严格 ABBA 与 `5× CMP 170HX` 全 `TP=1` 集群 (`1M seal4`, `--max-batch 3`)

在单卡 `CMP 170HX 64GB` 上执行严格 ABBA（基线 `600d9bb` vs Wave 3 `714db4c`，每组 `N=5` 热轮次，配置 `--quant kv=seal4 --ctx 1048576 --max-batch 3 --drafter dflash2`，`0` 错误、`0` 条 `[seppia:perf:warn]`）：

| 实测场景 (`1M seal4 + DFlash2-Agent`) | 基线 `600d9bb` | **Wave 3 `714db4c`** | 收益与拆解 |
| :--- | ---: | ---: | :--- |
| **单卡 `B=3` 聚合吞吐** (ABBA A1/A2 vs B1/B2) | `398.7 / 399.3 tok/s` | **`478.7 / 479.5 tok/s`** | **`+20.1%`** (`+80.1 tok/s`/GPU；消融：Wave-3A `+68.7`，Wave-3B `M=2..8` MoE `+11.4`；清理后复核 **`483.1 tok/s`**，区间 `481.5-496.4`，单 Agent `162.1 tok/s`) |
| **单卡 `B=2` 聚合吞吐** (ABBA A1/A2 vs B1/B2) | `403.2 / 403.7 tok/s` | **`422.7 / 422.6 tok/s`** | **`+4.8%`** (单 Agent `205.9 -> 217.3 tok/s`) |
| **单卡 `B=1` 单流解码** (代码贪婪 / 中文采样) | `385.0` / `268.6 tok/s` | **`385.4`** / **`269.2 tok/s`** | 吞吐持平，贪婪输出 SHA-256 逐比特一致 |
| **5 卡全 `TP=1` 集群：单 Agent 热多轮** (`3,455` prompt tok) | - | **`450.9 tok/s`** 解码 | 端到端 `419.0 tok/s`，TTFT **`43 ms`** (`vram_hot`，`seppia-router 0ac4f77`) |
| **5 卡全 `TP=1` 集群：15-Agent 同时突发** (`5 GPUs × B=3`) | - | **`2,141.8 tok/s`** 聚合 | `3,840` tokens 总耗时 `1.793 s`，单 Agent 中位 **`152.8 tok/s`**，中位 TTFT **`20 ms`**，`15/15 vram_hot`、`3/3/3/3/3` 均衡分布、`0` 告警 |

> 完整消融与被淘汰实验（`--quant draft=int4` `B=1` 退化 `-2.9%` 至 `-3.5%`、`--drafter hybrid` `B=1` 退化 `-4.0%`，均保留默认 `dflash2`）及 `seppia-router` Go 微基准（120 KB 提示指纹 `3,684 us -> 560 us` 快 **`6.58×`**、内存分配降 **`170×`**，`SaveState` 快 **`1.84×`**）见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `[真机实测]` 长上下文反遗忘与跨文件多跳推理 IQ (`14.8K-832.4K`, `1M seal4 + DFlash2-Agent`)

使用同一套真实非重复 Python 标准库源码语料在 `NVIDIA CMP 170HX 64GB` 上严格同口径复测（涵盖 `600d9bb` 纯 SSD、Wave 3 `714db4c` + L2 内存 KV、**新版 `c79e5fc` 单卡冷图首轮/热图稳态双口径**，以及 **11 卡现网并发全集群核验**）：

| 评测维度 | 上下文跨度 | 准确率 | 实测速度与延迟 |
| :--- | :--- | :---: | :--- |
| **多针反遗忘扫描** (`714db4c` vs `600d9bb`) | `14.8K -> 832.4K` | **`19/19`** (`0.0%` 遗忘)<br>全部 7 档 `Acc/Rnd` 逐位一致 | `832.4K` 冷预填充 `4,780 ->` **`5,554 tok/s`**（**`+16.2%`**，`174.1s -> 149.9s`，快 `-24.2s`）；7 档累计预填充 `406.9s -> 355.3s`（**`-12.7%`**）；日常甜点 **`113.1K-353.0K`**（预填充 `6,985-8,202 tok/s`）；`832.4K` 热解码 **`460.0 tok/s`** (`Acc/Rnd 5.62`) |
| **跨文件多跳推理 IQ — 单卡 `c79e5fc` vs `714db4c`** (思考 ON, 3 远距模块 @ `12%/50%/88%`, 无锚标签, `srv06-gpu7` 同机 465 份语料) | `66.6K -> 689.6K` | **`30/30`** (`100%`)<br>冷图 `15/15` + 热图 `15/15`<br>`0.0%` 失忆、`0` 告警 | 五档冷预填充全线 **`+21.6% ~ +28.1%`**（`66.6K` `8,473 ->` **`10,305 tok/s`**、`113.6K` `8,280 ->` **`10,152 tok/s`**、`395.7K` `6,879 ->` **`8,604 tok/s`**、`477.8K` `6,592 ->` **`8,352 tok/s`**、`689.6K` `5,955 ->` **`7,627 tok/s`**，五档总预填充 `266.1s ->` **`211.3s`**）；热图思考解码：`66.6K` **`500.0 tok/s`**（`+3.9%`）、`113.6K` **`401.7 tok/s`**（`+16.4%`）、`477.8K` **`389.6 tok/s`**（`+2.4%`）、`689.6K` **`400.8 tok/s`**（`+12.3%`，近 700K 突破 400）；`reuse=checkpoint` 首字 **`45-61 ms`** |
| **跨文件多跳推理 IQ — 11 卡现网全集群并发** (`c79e5fc`, `T=0` 五档 + `T=0.6, top_p=0.95, top_k=20` 五档 + `srv00-gpu0`) | `58.3K -> 697.9K` | **`33/33`** (`100%`)<br>`0.0%` 失忆、`0` 复读误触发、`0` 告警 | 11 张卡并发仅 **`92.63 s`** 跑完；`697.9K` 生产采样 `T=0.6` 冷预填充 **`7,781 tok/s`**（`89.7s`，**`+30.7%`**）、思考解码 **`378.7 tok/s`**（`acc 4.79`）；`22/22` 续轮命中 `reuse=checkpoint`（`45-64 ms`），全程 `decode_graph=ON spec_graph=ON l2_hints=ON moe_mma=ON` |

<p align="center">
  <img src="docs/assets/qwen4_1gpu_cold_warm_compare_poster.jpg" alt="170HX-Qwen4 单卡 66.6K-689.6K 冷热图全阶段多跳智商与速度对比海报 (714db4c vs c79e5fc)" width="100%" />
</p>

### `[真机实测]` 全词表 (`248,320`) 无损精度门禁 (`seppia validate --compare-logits`)

在代码与中文/JSON 共 34 个预填充/解码阶段逐 token 校验全词表 FP32 Logits：

| 对比组合 | 门禁结果 | Top-1 一致率 | Mean / Max KL 散度 | Logit RMSE / 余弦相似度 |
| :--- | :---: | ---: | ---: | ---: |
| **Wave 3 `714db4c` vs `600d9bb` (`TP=1`)** | **PASS** | **`100.0%` (`34/34`)** | **`0.000e+00` / `0.000e+00`** | **`0.0000` / `1.000000`** |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=1`)** | **PASS** | **`100.0%` (`34/34`)** | **`9.343e-4`** | `0.996955` (cos) |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=2`)** | **PASS** | **`97.06%` (`33/34`)** | **`5.222e-3`** | `0.993329` (cos) |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=4`)** | **PASS** | **`100.0%` (`34/34`)** | **`4.818e-3`** | `0.992740` (cos) |

### 拓扑选型指南（为什么不同场景选择不同 `TP`）

- **长上下文 (`1M`) 多 Agent 集群 -> 选全 `TP=1` (`--ctx 1048576 --max-batch 3`) + `seppia-router`**：64 GB 单卡精准命中 `B=3` 静态图桶，单卡稳定输出 `479-483 tok/s`（单 Agent `162.1 tok/s`）；5 卡全 `TP=1` 集群 15-Agent 同时突发实测 **`2,141.8 tok/s`**（中位 TTFT `20 ms`），零跨卡 PCIe 通信税且单卡独立承接长上下文 `1M seal4` 会话。
- **短中上下文 (`256K`) 高并发多 Agent -> 选 `TP=1` (`--ctx 262144 --max-batch 8`) + `seppia-router`**：单卡开启连续批处理与协作前缀分叉可输出 `427.3-477.8 tok/s` 聚合吞吐（单流 `80.9 tok/s`，共享前缀 TTFT `889 ms`）。
- **PCIe 低延迟单流交互 -> 选 `TP=2` (`--parallel tp`)**：双卡将权重 HBM2e 读取减半，而 PCIe Gen2 x16 上 80-Chain AllReduce 仅增加 `0.906 ms`（`11.33 us/AR`），综合单流解码高达 `372.3-416.0 tok/s`（`7.42-7.84 ms/rnd`），预填充 `7,461 tok/s`。
- **超大上下文显存容量 / PCIe Gen4/5 / NVLink -> 选 `TP=4` (`--parallel tp`)**：四卡在 PCIe Gen2 x16 上仍保持与 `TP=2` 同档解码延迟（`7.35-7.77 ms/rnd`，`W4_C4` 达成全拓扑最低 `7.35 ms/rnd`），同时将单卡权重摊薄至 `1/4`、释放约 `4×` 有效 KV 显存池；在 PCIe Gen4/5 或 NVLink 互连上 80-Chain AllReduce 耗时从 `2.292 ms` 降至 `< 0.3 ms`，预填充与解码可进一步放大。

### `[静态与核函数门禁]` 编译期与自动化测试通过状态

- `python3 scripts/perf_lint.py --strict`：**`0` 违规**。
- `cuobjdump` `SM80` 静态寄存器溢出审计（覆盖全部 7 个静态库 `libseppia_models_common.a`、`libseppia_kernels_{gdn,attn,head,dense,moe}.a`、`libseppia_model_qwen4.a`，较 Wave 2 新增 `+276` 核）：**`0` 新增 `STACK`、`0` 新增 `LOCAL`、`0` 新增 SASS `STL`/`LDL`**。
- 独立盲审（`GENERAL_OF_PRS` + `BIG_CHIEF_UNSLOP` 全量扫查 `1018965..c79e5fc`）：**`9.1 / 10`（`0` P0 / `0` P1 — SHIP）**。
- 全量 CPU（`32/32` PASS）、单卡 GPU L0（`17/17` PASS）、多卡合成与 Go 路由器（`go vet`、`go test -race`）测试 **全部 PASS**。

---

## 3. 编译安装与静态门禁

### 环境依赖

- **构建工具**：`CMake >= 3.28`、`Ninja`、C++20 编译器（Linux `GCC 13+` 或 Windows `MSVC 2022`）
- **CUDA 工具链**：`CUDA Toolkit 12.8+`（`sm_80` / `sm_86` / `sm_89` 最低兼容 `12.4+`；Blackwell `sm_120` / `sm_121` 需 `12.8+`）
- **集群路由器（可选）**：`Go >= 1.21`（仅依赖标准库）

### 使用 `CMakePresets.json` 编译

```bash
git clone https://github.com/leinasi2014/170hx-qwen4.git
cd 170hx-qwen4

# 1. 编译 NVIDIA CMP 170HX 64GB / A100 专用二进制 (CMAKE_CUDA_ARCHITECTURES=80)
cmake --preset sm80 && cmake --build --preset sm80 -j
# 产物: ./build/sm80/seppia

# 其他架构预设 (见 CMakePresets.json):
#   sm86 (RTX 3090) | sm89 (RTX 4090) | sm120 (RTX 5090) | sm121 (GB10)
#   dev (sm_86;89;120 含测试) | release (sm_80;86;89;120 便携发行版)

# 2. 编译零外部依赖 Go 前缀亲和路由器（含静态检查与竞态测试）
(cd tools/seppia-router && go vet ./... && go test -race ./... && go build -trimpath -ldflags="-s -w" -o ../../build/seppia-router .)

# 3. 执行静态性能门禁与零 GPU 单元测试
python3 scripts/perf_lint.py --strict
cmake --workflow --preset cpu-tests

# 4. 安装到系统目录
sudo install -m 0755 ./build/sm80/seppia /usr/local/bin/seppia
sudo install -m 0755 ./build/seppia-router /usr/local/bin/seppia-router
sudo install -d -m 0755 /etc/seppia
sudo install -m 0644 ./configs/qwen4-cognitive-patch.txt /etc/seppia/qwen4-cognitive-patch.txt
```

---

## 4. 生产启动模板（`TP=1` / `TP=2` / `TP=4` / 集群路由）

下列命令参数均与 [src/cli/args.cpp](src/cli/args.cpp)、[src/cli/serve.cpp](src/cli/serve.cpp) 及 [tools/seppia-router/main.go](tools/seppia-router/main.go) 一一对齐。将 `<MODEL_GGUF>` 替换为 `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL` 权重路径，`<DFLASH2_DIR>` 替换为 `Swift-Qwen4-35B-A3B-Dflash2-Agent` 目录。

### 4.1 `TP=1` 单卡多 Agent 连续批处理模式（最高单卡聚合吞吐）

#### 4.1.1 `1M × --max-batch 3` 长上下文多 Agent 生产甜点模板（`64 GB` 显卡推荐）

精确命中 Wave 3 `B=3` 静态图桶（`batch_draft_cap(3) = 2`），单卡同时常驻 3 路 `1M seal4` 上下文槽位，单卡实测 `479-483 tok/s`，5 卡集群 15-Agent 同时突发实测 `2,141.8 tok/s`：

```bash
mkdir -p /data/seppia-kv/gpu0

seppia serve <MODEL_GGUF> \
  --device 0 \
  --model-id qwen4-35b-a3b \
  --drafter dflash2 \
  --drafter-path <DFLASH2_DIR> \
  --draft-tokens 7 \
  --quant kv=seal4 \
  --ctx 1048576 \
  --max-batch 3 \
  --prefill-chunk 2048 \
  --prefill-slice 4096 \
  --kv-host-budget 24G \
  --kv-disk-dir /data/seppia-kv/gpu0 \
  --kv-disk-budget 50G \
  --min-park-tokens 4096 \
  --min-park-delta-tokens 4096 \
  --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
  --max-queue 16 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 0.0.0.0 \
  --port 18090
```

> 宿主机物理内存充裕的节点可将 `--kv-host-budget` 设为 `24G`（或 `auto`）启用 L2 锁页主机内存 KV 缓存；若宿主机物理内存紧张且并行启动多卡独立实例，改为 `--kv-host-budget off`，将物理内存保留给共享只读 `mmap` 的 `20.5B` PLE 词表，直接由 `O_DIRECT` NVMe 承担冷会话驻留。

#### 4.1.2 `256K × --max-batch 8` 高并发短中上下文模板

```bash
mkdir -p /data/seppia-kv/gpu0

seppia serve <MODEL_GGUF> \
  --device 0 \
  --model-id qwen4-35b-a3b \
  --drafter dflash2 \
  --drafter-path <DFLASH2_DIR> \
  --draft-tokens 7 \
  --quant kv=seal4 \
  --ctx 262144 \
  --max-batch 8 \
  --prefill-chunk 2048 \
  --prefill-slice 4096 \
  --kv-host-budget auto \
  --kv-disk-dir /data/seppia-kv/gpu0 \
  --kv-disk-budget 50G \
  --min-park-tokens 4096 \
  --min-park-delta-tokens 4096 \
  --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
  --max-queue 16 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 0.0.0.0 \
  --port 18090
```

### 4.2 `TP=2` 双卡低延迟 Direct-P2P 模式（PCIe 单流最快）

```bash
seppia serve <MODEL_GGUF> \
  --devices 0,1 \
  --parallel tp \
  --model-id qwen4-35b-a3b \
  --drafter dflash2 \
  --drafter-path <DFLASH2_DIR> \
  --draft-tokens 7 \
  --quant kv=seal4 \
  --ctx 262144 \
  --prefill-chunk 2048 \
  --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
  --max-queue 8 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 0.0.0.0 \
  --port 18090
```

### 4.3 `TP=4` 四卡最大显存 / NVLink 就绪模式

```bash
seppia serve <MODEL_GGUF> \
  --devices 0,1,2,3 \
  --parallel tp \
  --model-id qwen4-35b-a3b \
  --drafter dflash2 \
  --drafter-path <DFLASH2_DIR> \
  --draft-tokens 7 \
  --quant kv=seal4 \
  --ctx 262144 \
  --prefill-chunk 2048 \
  --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
  --max-queue 8 \
  --request-timeout 0 \
  --decode-idle-timeout 120 \
  --host 0.0.0.0 \
  --port 18090
```

### 4.4 多实例 / 多节点 `seppia-router` 前缀亲和集群

单机多卡或跨节点多张独立 `TP=1`（如 `5× CMP 170HX` 全 `TP=1`、`1M seal4`、`--max-batch 3`）前挂 `seppia-router`，按多槽 `max_batch`/`running_slots`、前缀哈希、`inflightPrefixes` 并发归并与 `previous_response_id` 亲和路由至热 KV 所在后端：

```bash
# 5 卡全 TP=1 集群示例 (本机 3 卡 127.0.0.1:18090..18092 + 远端节点 2 卡 <node-ip>:18090..18091)
seppia-router \
  --listen 0.0.0.0:8099 \
  --backends gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091,gpu2=http://127.0.0.1:18092,gpu3=http://<node-ip>:18090,gpu4=http://<node-ip>:18091 \
  --state-file /var/lib/seppia-router/affinity.json \
  --short-spill-tokens 8192 \
  --long-affinity-tokens 16384 \
  --max-affinity-queue 2 \
  --max-concurrent-ssd-restores 2 \
  --max-body-mb 256 \
  --health-interval 1s \
  --request-timeout 0

# 健康与路由状态巡检
curl -s http://127.0.0.1:8099/health | jq .
curl -s http://127.0.0.1:8099/v1/stats | jq '{router: .router}'
```

### 4.5 服务端认知协议补丁（[configs/qwen4-cognitive-patch.txt](configs/qwen4-cognitive-patch.txt)）

通过 `--append-system-file` 统一将认知协议追加到 `messages[0]` 尾部，可抑制 `<think>` 中的逐行默写与日志反刍，同时保证跨轮前缀哈希一致以命中 KV `reuse=extend`（单次请求携带请求头 `X-Seppia-No-System-Patch: 1` 可临时跳过）：

```xml
<cognitive_protocol>
- Avoid ghost-drafting: Use reasoning for root causes, invariants, and edge cases; do not draft full files line-by-line inside thought.
- Triage large inputs: When given long logs, files, or context, extract only task-relevant signals and anomalies instead of mentally summarizing the whole dump.
- Parallelize & pivot fast: Batch independent read/search tool calls in one turn. If an approach or command fails twice consecutively, stop retrying it—verify assumptions, switch strategy, or report the blocker.
- Ground contracts & fail closed: Never guess unseen APIs, fields, or return types. Enforce fail-closed handling on missing/invalid/unauthorized states and verify upstream caller contracts.
- Direct clarity: Keep your direct, zero-fluff tone, surface critical ambiguities explicitly, and always reply in the user's language.
</cognitive_protocol>
```

### 4.6 `seppia serve` 核心参数与默认值速查

| CLI 参数 | 对应环境变量 | 代码默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `MODEL` *(位置参数)* | `SEPPIA_MODEL` | *(必填)* | 主模型 `.gguf` 文件路径或 Safetensors 目录 |
| `--device N` | `SEPPIA_DEVICE` | `0` | 单卡 CUDA 设备索引 |
| `--devices LIST` | `SEPPIA_DEVICES` | - | 逗号分隔多卡索引（如 `0,1` 或 `0,1,2,3`），需配合 `--parallel` |
| `--parallel MODE` | `SEPPIA_PARALLEL` | `none` | 多卡并行模式：`none` / `pp`（2 卡流水线）/ `tp`（2 卡或 4 卡张量并行） |
| `--quant COMP=FMT` | `SEPPIA_KV` / `SEPPIA_DENSE` | Qwen4 默认 `kv=seal4` | 量化覆盖；`kv=seal4` 为 Qwen4 无损 4-bit K/V 默认格式 |
| `--ctx N\|auto[:CAP]` | `SEPPIA_CTX` | `auto` (`512000`) | 最大上下文长度（如 `262144`、`1048576`） |
| `--max-batch N` | `SEPPIA_MAX_BATCH` | `1` | 单卡并发驻留槽位数 `[1..8]`（配合 `{1,2,3,4,8}` 分桶 CUDA Graph） |
| `--drafter KIND` | `SEPPIA_DRAFTER` | profile `auto` | 投机草稿器：`none,dspark,dflash2,mtp,suffix,hybrid` |
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | - | 外挂 `DFlash2` 草稿器权重目录 |
| `--draft-tokens N` | `SEPPIA_DRAFT_TOKENS` | `7` | 每轮最大投机提议 token 数 `[1..16]` |
| `--min-confidence F` | `SEPPIA_MIN_CONFIDENCE` | `DFlash2` 默认 `0.40` | 草稿置信度截断阈值 `[0, 1]`（见 `dflash2::k_default_min_confidence`） |
| `--prefill-chunk N` | `SEPPIA_PREFILL_CHUNK` | `4096` (`>=48 GiB` Qwen4) / `2048` | 预填充单块 token 数（显存余量 `< 4 GiB` 时自动回退 `2048`） |
| `--prefill-slice N` | `SEPPIA_PREFILL_SLICE` | `4096` | SRPF 可重入预填充切片大小（`>= 256`） |
| `--kv-host-budget SPEC` | `SEPPIA_KV_HOST_BUDGET` | `auto` | L2 锁页主机内存 KV 驻留池预算（`auto` / `off` / `SIZE`） |
| `--kv-disk-dir DIR` | `SEPPIA_KV_DISK_DIR` | disabled | L3 `O_DIRECT` NVMe `.kv` 持久化目录 |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | 无上限 | L3 NVMe KV 池上限（超限按 LRU 淘汰） |
| `--min-park-tokens N` | `SEPPIA_MIN_PARK_TOKENS` | `4096` | 触发 KV 换出驻留的最小前缀长度 |
| `--min-park-delta-tokens N` | `SEPPIA_MIN_PARK_DELTA_TOKENS` | `4096` | 覆盖已有磁盘快照所需的最小新增 token 数 |
| `--append-system-file PATH` | `SEPPIA_APPEND_SYSTEM_FILE` | - | 服务端统一追加的 UTF-8 系统提示词文件 |
| `--request-timeout SEC` | - | `0` (无限制) | 请求总时长上限（含排队与预填充） |
| `--decode-idle-timeout SEC` | - | `0` (无限制) | 首个生成 token 后相邻 token 之间的最大静音秒数 |
| `--on-reasoning-loop MODE` | `SEPPIA_ON_REASONING_LOOP` | `recover` | 思考复读处理策略：`recover`（同槽位检查点外科恢复）或 `abort`（立即中止） |
| `--loop-recovery-bridge MODE` | `SEPPIA_LOOP_RECOVERY_BRIDGE` | `adaptive` | 恢复收束桥接模式：`adaptive`（按语言自适应）或 `none`（仅原生关闭思考标签） |
| `--thinking-loop-guard N` | `SEPPIA_THINKING_LOOP_GUARD` | `32` | 32-gram 思考复读窗口哨兵（`0` 关闭） |
| `--thinking-max-tokens N` | `SEPPIA_THINKING_MAX_TOKENS` | `49152` | 思考 token 硬预算上限，触发后软着陆收束（`0` 不限） |
| `--thinking-answer-reserve N` | `SEPPIA_THINKING_ANSWER_RESERVE` | `512`（含工具 `1024`） | 关闭 `</think>` 后为最终正文/工具调用保留的最小 token 数 |
| *(环境变量控制)* | `SEPPIA_ALLREDUCE` | `auto` | 强制指定 AllReduce 后端：`auto` / `direct` / `bounce` |

---

## 5. 双模采样参数与客户端接入

### 5.1 Qwen4 双模自动采样默认参数（[src/serve/openai.cpp](src/serve/openai.cpp)）

客户端未显式覆盖时，`seppia serve` 会按请求是否开启思考模式自动切换采样超参：

| 模式 | 触发方式 | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thinking ON** | 默认，或 `reasoning_effort: "low"\|"medium"\|"high"` | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **Thinking OFF** | `reasoning_effort: "none"` 或 `chat_template_kwargs.enable_thinking: false` | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` |

### 5.2 OpenAI Responses / Chat Completions 接入示例

服务单端口兼容 `/v1/chat/completions`、有状态 `/v1/responses`（支持 `previous_response_id` 会话续接）、Anthropic `/v1/messages` 与内置离线 Web UI。

```toml
# Codex CLI / Codex Desktop (~/.codex/config.toml)
model_provider = "seppia-qwen4"
model = "qwen4-35b-a3b"
model_reasoning_effort = "high"

[model_providers.seppia-qwen4]
name = "Seppia Qwen4-35B-A3B"
base_url = "http://127.0.0.1:8099/v1"   # 远程部署可改为 http://<node-ip>:8099/v1
wire_api = "responses"
env_key = "SEPPIA_API_KEY"              # 本地免鉴权导出任意非空值即可
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8099/v1", api_key="local")

# 1. Thinking ON + Responses API 多轮续接
r1 = client.responses.create(
    model="qwen4-35b-a3b",
    reasoning={"effort": "high"},
    input="审查无锁环形队列的内存序边界，并指出缺失的 acquire/release 配对。",
)
r2 = client.responses.create(
    model="qwen4-35b-a3b",
    previous_response_id=r1.id,
    reasoning={"effort": "high"},
    input="给出修复后的 C++20 实现与多线程压力测试用例。",
)

# 2. Thinking OFF 结构化直答 (自动套用 temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5)
fast = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "将以下告警行提取为 JSON 数组，字段为 ts、level、code。"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

长任务用量与防护说明：
- Chat Completions 在 `usage.completion_tokens_details.reasoning_tokens` 返回推理 token 计数（已含于 `completion_tokens`）；流式请求需传 `stream_options.include_usage=true`。
- 服务端采用 `2048`-token 滑动环形检测器，每 `64` 个 token 检查周期 `1..256` 的精确复读：思考区连续精确复读达 `1024` token（周期 `1..128`）或 `1536` token（周期 `129..256`）即触发处理；默认 `--on-reasoning-loop=recover` 会在同一 Job 与同一槽位上执行单次原子回退，回滚至干净思考边界并注入原生思考结束序列转入正文/工具调用，同时保留原始提示词检查点不破坏下轮 KV 命中（非流式响应附加 `X-Seppia-Loop-Recovered: 1` 响应头，统计计数见 `/v1/stats`；Responses SSE 流中的 `reasoning_text.done`、`output_item.done`、`response.completed` 与 `ResponsesStore` 均写入清洗后的思考前缀）。使用 `--on-reasoning-loop=abort` 或恢复后发生复发（重入思考、空答或 `512`-token 正文复读）时立即中止并返回 `reasoning_loop` / `repetition_loop`；普通正文区多词短语/句子复读（周期 `8..256` 且单周期含 `>= 4` 个不同 token）达 `2048` token 时自动中止并返回 `repetition_loop`。

---

## 6. 仓库文档导航

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**：六层无环架构、`Qwen4-35B-A3B` 混合执行流、`SealKV (seal4)` 与 `QSA` 显存推导、`M=1..8` 融合 `Q8_0_split` MoE 与 `TP=1` 融合 Argmax、Direct-P2P `TP=2/TP=4` 分布式采样、`{1,2,3,4,8}` 连续批处理与图化 `DFlash2` 全解。
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**：`[真机实测]` 完整对比档案（Wave 1/2 `TP=1/2/4`、Wave 3 `B=3` ABBA 与消融、5 卡全 `TP=1` 15-Agent 集群、`14.8K-832.4K` 长上下文反遗忘与多跳 IQ、80-Chain AllReduce、全词表无损校验、Go 路由器微基准）与 `[静态与核函数门禁]` 审计清单。
- **[tools/seppia-router/README.md](tools/seppia-router/README.md)**：多槽感知与 `H4+H6` 前缀归并 Go HTTP/SSE 路由器设计、Go 微基准与 `/v1/stats` 指标。
- **[docs/sealkv.md](docs/sealkv.md)**：`SealKV` CPTC 格型量化算法规格。
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** 与 **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)**：`[seppia:perf]` 遥测契约、`scripts/perf_lint.py --strict` 门禁规则、Nsight Systems 剖析与 C++20/CUDA 规范。

---

## 双许可证与开源溯源 (Dual-License & Provenance)

本仓库严格维护清晰的两类版权与许可证边界（完整组件矩阵详见 **[NOTICE.md](NOTICE.md)**）：

- **上游基础引擎与衍生 C++20/CUDA 核心代码 ([LICENSE](LICENSE))**：`include/`、`src/`、`tests/` 与 `web/` 下的全部 C++20/CUDA 引擎、算子、模型运行时、三级存储、CLI 与测试代码（含 `SM80` 64 GB 多卡 `PP=2`/`TP=2`/`TP=4`、Direct-P2P 分布式采样、`1..8` 动态连续批处理与协作前缀分叉、`SealKV (seal4)`/`MFlashKV` 与 Direct-I/O NVMe 寿命保护扩展）均衍生自上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)`），整体受 **[LICENSE](LICENSE)** 中的 **Business Source License 1.1 (BSL-1.1)** 约束（允许个人、学术/非营利研究及总融资额 `< USD $1,000,000` 且非竞争性独立托管推理 API 的商业实体免费用于生产环境，并于 **`2030-12-07` 自动转换为 Apache-2.0**）；同时 `leinasi2014` 对自身可分离的原创作者贡献在不抵触上游 BSL-1.1 条款的前提下额外授予宽松的 **MIT ([LICENSE-MIT](LICENSE-MIT))** 许可。
- **独立原创工具、配置与评测文档 ([LICENSE-MIT](LICENSE-MIT))**：`tools/seppia-router/`（100% 独立零外部依赖 Go 前缀亲和路由器）、`configs/qwen4-cognitive-patch.txt`、独立架构与真机评测档案（`docs/ARCHITECTURE.md`、`docs/BENCHMARKS.md`、`docs/HOUSE/FIRST_TRY_BUILDER.md`）以及仓库治理/CI 配置（`CONTRIBUTING.md`、`SECURITY.md`、`CODE_OF_CONDUCT.md`、`CHANGELOG.md`、`.github/`）均为 `leinasi2014` 的独立原创作品，纯按 OSI 认证的 **MIT License** 授权。
- **内置第三方开源库 ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))**：`nlohmann/json`、`cpp-httplib`、`utf8proc`、`spdlog`、`llama-jinja`、`stb_image` 与 `libwebp` 均遵循其各自的 MIT / BSD-3-Clause / Public Domain 宽松许可。
