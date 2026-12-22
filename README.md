<h1 align="center">170hx-qwen4</h1>

<h4 align="center">
Pure C++20 / CUDA 12.8 Production Inference Engine for <code>Qwen4-35B-A3B</code> on <code>NVIDIA CMP 170HX 64GB</code> / <code>A100</code> (<code>SM80</code>)<br>
<code>SealKV (seal4)</code> Lossless 4-bit KV · Lossless <code>Tree-DFlash2</code> &amp; <code>Solo Mega-Graph</code> · <code>DFlash2 Q4</code> 32K Shortlist · Native <code>SM80 W8A8 IMMA</code> + <code>WY16 GDN</code> + <code>HcPrefillCache</code> + <code>i8tc</code> · 8-GPU Shared <code>/dev/shm</code> PLE UVA · 11-GPU All-<code>TP=1</code> Prefix-Affinity Cluster
</h4>

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#architecture-and-core-engineering"><b>Architecture</b></a> ·
  <a href="#1-model-and-dflash2-drafter-manifest-huggingface-urls-and-sha-256"><b>Models &amp; DFlash2</b></a> ·
  <a href="#2-real-hardware-benchmarks-and-accuracy-gates"><b>Benchmarks</b></a> ·
  <a href="#3-build-install-and-static-gates"><b>Build &amp; Install</b></a> ·
  <a href="#4-production-launch-templates-tp1--tp2--tp4--router"><b>Launch Templates</b></a> ·
  <a href="#5-dual-mode-sampling-and-client-integration"><b>Client Setup</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>Architecture Spec</b></a> ·
  <a href="docs/BENCHMARKS.md"><b>Full Benchmarks</b></a>
</p>

<p align="center">
  <img src="docs/assets/qwen4_upgrade_compare_poster.jpg" alt="170HX-Qwen4 Old (1018965) vs New (c79e5fc) Performance Comparison Poster" width="100%" />
</p>

---

## Architecture and core engineering

`170hx-qwen4` is a zero-Python C++20 / CUDA 12.8 inference engine and multi-agent serving stack consisting of a single `seppia` binary and a zero-dependency Go prefix-affinity router (`tools/seppia-router`). It is engineered end-to-end for `Qwen4-35B-A3B` (`30x GDN + 10x QSA + 4-Stream mHC + 256-Expert MoE + 20.5B PLE`) on PCIe multi-GPU servers without NVLink (`NVIDIA CMP 170HX 64GB`, `GA100 SM80`):

- **Latest SM80 Roofline & Lossless Tree-DFlash2 Upgrade (`1018965` → `c79e5fc`)**:
  - **Lossless Tree-DFlash2 + `Solo Mega-Graph` + Batched `Lattice-DDTree`**: Adds `EVICT N=5/8` solo trees, exact `T>0` SpecInfer multi-CTA top-k rejection sampling (`452 us → 53.8 us`, `8.4x` faster), batched per-slot `Lattice-DDTree` (`B=3` acceptance `0.95 → 2.52`, `T=0.6` `0.91 → 2.80`), device-seeded `SoloMegaGraph` (zero cross-request graph recaptures / `0` `graph_cache_evict`), and graphed `solo_qsa_commit_graphs` collapsing 29 post-sync QSA/PLE launches into 1 graph replay.
  - **DFlash2 Compact `Q4` 32K Tier-0 Shortlist + Auto-VRAM Codebooks**: Cuts DFlash2 drafter LM-head latency `4.0x` (`579 us → 145 us`) across all 13 `DenseFormat`s with rolling 512-slot hot-tail sync and fused `int4` `fc1+swiglu`.
  - **SM80 Prefill Overhaul (`10.7K+ tok/s`, `+22.7%` to `+25.3%`)**: Native `sm_80` `W8A8` IMMA prefill (including `hc.down_inject [260, 8192]`), 4-stage `mbarrier` `WY16` GDN prefill (`2.19x` faster) + fused `conv1d+recurrent`, fused `HcPrefillCache` (`hc_read_prefill` + `hc_up_pre_mix_prefill` + `Q8_0_split` `prefill_routed`), 128-reg 2-CTA/SM `i8tc` sparse prefill (`1.33x–1.66x` faster), `qsa_prefill_u16`, and dynamic `4096` prefill chunks on `>= 48 GiB` GPUs.
  - **8-GPU Shared `/dev/shm` PLE UVA & Production Guardrails**: 2-tier zero-copy UVA PLE gather (`Q8_0` + all 9 storages) with inode-verified companion `.lock` cold-start serialization and orphan sweep — 8 GPUs on a single host share ONE `20.27 GiB` `/dev/shm` table (`0 MiB` extra PLE RAM for GPUs 1..7) and gracefully fall back to double-buffered `PlePrefetchWorker` on smaller-RAM hosts. Includes parallel prefix-stable BPE (`7.9x` faster 64K tokenization), 32-gram thinking loop guard (`--thinking-loop-guard 32`, `--thinking-max-tokens 49152`, `--thinking-answer-reserve 512`), and hardened nested XML tool-call parsing.
- **Six-layer acyclic C++20 / CUDA 12.8 stack with zero-spill gates.** The source tree enforces a strict DAG: `core/ -> kernels/ -> nn/ -> models/{common,qwen4}/ -> engine/ -> serve/ -> cli/`. `nn::Ctx` sizes all temporary VRAM from a single source (`measure()` and `run()` share identical scopes). `scripts/perf_lint.py --strict` enforces zero hot-path violations (no hot-loop `cudaMalloc`, `cudaDeviceSynchronize`, or uncached `getenv`), and `cuobjdump` verifies `0 B` stack frame, `0 B` local memory, and `0` SASS `STL`/`LDL` spills across all modified SM80 kernels.
- **`SealKV (seal4)` lossless 4-bit K / 4-bit V cache + `MFlashKV (QSA)` FP8 sparse indexing.** `Qwen4` defaults to `kv=seal4` (4-bit K / 4-bit V CPTC lattice quantization), preventing V-channel accuracy loss across long multi-agent reasoning tasks. Full per-slot sequence state takes `1.52 GiB` at `256K` and `5.89 GiB` at `1M` (saving `14.49 GiB` over `20.38 GiB` `bf16`). The `20.5B` 3-gram PLE table stays host-resident via read-only `mmap` (`0 GiB` VRAM). Under `TP=4`, QSA KV heads replicate across rank pairs (`kv_heads=2 -> {0,1}->kv0, {2,3}->kv1`) with exact `device_shares()` memory accounting (`kv_share = 0.50`).
- **Full-width `M=1..8` fused `Q8_0_split` MoE, `INT8` Dense overlap, and `TP=1` fused argmax.**
  - `hc_up_pre_mix_int8` emits pre-quantized `x_q8` inline, feeding `moe_up_q8_split_m1_preq_kernel` (`M=1`) and `moe_up_q8_split_multi_preq_kernel` (`M=2..8`, `k_emit_q8 = true`). Both single-token and speculative/batched `M=2..8` widths run `up -> act_q8 -> down` directly without BF16 intermediate round-trips or extra `quantize_q8_1_global_kernel` passes (`0` spills and `0` SASS `STL`/`LDL` on `sm_80`).
  - `SharedAuxMode::{q8_swiglu, native_gemv}` schedules `shared_gate + shared_up + swiglu + shared_down` on `aux_stream` with per-stream `Q8StreamScratchSlot` inside CUDA Graphs, overlapping shared MLP execution with `router + moe_up + moe_down` on the main stream.
  - Inline small-K `Q8_0_split` MMA (`K in {128, 256, 512}`), native `BF16/FP8/INT8` `GEMV` (`K in {128, 1024}`), `TileSpec::h2048_i128_e256`, and `Q8Split4RowsDown<128>` eliminate `dequant_fallback` completely (`TP=4` drops from `4,432` fallbacks to `0`).
  - Unsharded greedy `HeadMode::fused_argmax` (`kernels::dense::gemv_topk` + `kernels_q4::reduce_topk1_argmax` on `TP=1` and `PP=2`) fuses argmax and active repetition/frequency/presence penalties (`GemvTopkPenalty`) directly into `lm_head`, skipping `[m, 248320]` FP32 logit materialization and falling back to `HeadMode::full_logits` for non-greedy sampling, forced tokens, or shapes outside `can_fuse_unsharded_argmax(m)`. `src/serve/http.cpp` sets cross-platform `TCP_NODELAY` on serve sockets to avoid Nagle stalls on SSE tokens.
  - Deferred fused GDN snapshot commit (`H5`) removes per-layer copy stalls when accepting speculative prefixes.
- **Direct-P2P `TP=2` / `TP=4` tensor parallelism with `< 2 KB` distributed sampling.**
  - One-shot Direct-P2P All-to-All `AllReduce` (`N in {2, 4}`) pulls peer shards via `uint4` loads using a double-buffered credit sequence protocol, timeout/fault recovery, `host_bounce` fallback, and deterministic IEEE-754 tree summation `(r0+r1)+(r2+r3)`. `allreduce_hc_post_combine` fuses gated shared MLP addition, cross-GPU AllReduce, 4-stream HC post-combine, and next-layer grouped RMSNorm into one kernel launch.
  - Sharded `lm_head` (`248,320 / tp`) pairs with `gemv_mma_q8_split_topk_kernel`, distributed Gumbel-max verification, and `sharded_topk_from_logits` / `sharded_topk_sample_step1` / `sharded_topk_verify_decide` (`top_k <= 32`, `min_p`, `top_p`), shrinking per-round sampling traffic from `4-8 MB` full-vocab gathers to **`< 2 KB`** (`64 B` greedy, `< 256 B` unfiltered `temp > 0`) with zero new CUDA Graph keys. `DFlash2` shares this sharded unembed path via paired graphs (`draft_graph -> sharded_unembed -> draft_post_graph`).
- **Exact `{1, 2, 3, 4, 8}` continuous batching, graphed batched `DFlash2`, `H4 + H6` prefix forking, and multi-slot cluster routing.**
  - `bucket_batch_size` and `batch_draft_cap` map active slots to exact `{1, 2, 3, 4, 8}` static CUDA Graph buckets (`B=1->7, B=2->3, B=3->2, B=4->1, B=8->0`), removing 25% wasted slot padding on `B=3` (the `1M seal4` sweet spot on 64 GB GPUs). Batched `DFlash2` runs inside `model::GraphCache` + `model::capture_or_replay`, threads `max_draft_tokens`, shrinks causal `eff_blk`, clamps per-slot output via `BatchDraftWaveDesc::slot_cap`, drains descriptor rings safely via `drain_desc_rings()`, guards `draft_topk_fallback` telemetry, and deletes all 6 legacy non-`_dev` batched wrappers (~350 LOC removed). Single-GPU `B=3` aggregate throughput rises **`+20.1%`** (`399 -> 479-483 tok/s`).
  - SRPF re-entrant prefill slicing (`--prefill-slice`), intra-GPU HBM2e `clone_slot_checkpoint`, and cooperative shared-prefix forking (`H4 + H6`) raise `C=8` 16K shared-prefix throughput to **`427.3-477.8 tok/s`** (`8-9x` faster) and cut TTFT to **`889 ms`** (`36x` faster). Cold sessions park automatically across `VRAM <-> Pinned Host <-> O_DIRECT NVMe SSD`.
  - The overhauled `tools/seppia-router` (`0ac4f77`) adds `max_batch`/`running_slots` multi-slot awareness, multi-slot `vramSlots` LRU tracking (`leafHash`, `persisted`), `inflightPrefixes` concurrent `H4+H6` shared-prefix coalescing, bounded keep-alive pools, 2-strike health hysteresis, `<250 ms` safe stale-socket retry, per-host `ssdRestoreSems`, `toolsCanonCache` v1 SHA-256 caching, zero-alloc streaming JSON unescaping (`6.58x` faster on 120 KB prompts), and compact `affinity.json`, driving **`2,141.8 tok/s`** across 15 simultaneous agents on a `5x CMP 170HX` all-`TP=1` cluster.

```mermaid
flowchart TD
    Clients["OpenAI / Responses / Anthropic Clients"] --> Router["tools/seppia-router (Multi-Slot · H4+H6 Coalescing · Zero-Alloc Hash)"]
    Router --> Serve["serve/ + cli/ (HTTP/SSE TCP_NODELAY · Dual-Mode Sampling · Cognitive Patch)"]
    Serve --> Engine["engine/ (SlotPool · Prefix Forking · SRPF Slicing · 3-Tier KV)"]
    Engine --> Qwen4["models/qwen4/ (30x GDN + 10x QSA + 4-Stream mHC + 256-MoE + 20.5B mmap PLE)"]
    Engine --> Draft["models/common/dflash2 (BF16 5-Layer Block Diffusion · Graphed Batch & Sharded Unembed)"]
    Qwen4 --> NN["nn/ (Single-Source Ctx Sizing · Linear · Norm · Attn · MoE · Head)"]
    Draft --> NN
    NN --> Kernels["kernels/ (SealKV seal4 · QSA FP8 · M=1..8 Fused Q8_0_split MoE · Fused/Sharded Head)"]
    Kernels --> Core["core/cuda/ (Direct-P2P AllReduce TP=2/4 · TpPool · CUDA Graph · Arena)"]
```

---

## 1. Model and DFlash2 drafter manifest (HuggingFace URLs and SHA-256)

All real-hardware benchmarks and production templates in this repository lock the exact weights below (derived from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)):

| Component | HuggingFace repository | Exact filename | Size | Precision & loading | SHA-256 checksum |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Main model (Shard 1/2: backbone)** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00001-of-00002.gguf` | `40.53 GB` | `INT8` Dense + `Q8_0_split` MoE (SM80 default) | `f163214506e85e6699c8ebbf43758a110aad4b277d184fdf6f591bed32d16ed9` |
| **Main model (Shard 2/2: 20.5B PLE)** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00002-of-00002.gguf` | `21.76 GB` | `Q8_0` host read-only `mmap` (`0 GiB` VRAM) | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| **DFlash2 drafter (`--drafter dflash2`)** | [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) | `model.safetensors` *(with sibling `config.json`)* | `790.3 MB` | `BF16` 5-layer block diffusion (Swift taps + Coding-Agent tuning) | `0aea4af218fe7d7ce29ec34a4e44e1adc3705f9d53cd366ba6b84e8023a5145e` |
| **Vision projector (optional `--mmproj`)** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `mmproj-Qwen4-35B-A3B-BF16.gguf` | `902.8 MB` | `BF16` native ViT + 3D M-RoPE | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

```bash
mkdir -p /data/models && cd /data/models

# 1. Download main model UD-Q8_K_XL (backbone + 20.5B PLE shard) and optional mmproj
hf download OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF \
  Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00001-of-00002.gguf \
  Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL-00002-of-00002.gguf \
  mmproj-Qwen4-35B-A3B-BF16.gguf \
  --local-dir /data/models/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF

# 2. Download Swift DFlash2-Agent 5-layer BF16 drafter (model.safetensors + config.json)
hf download quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent \
  --local-dir /data/models/Swift-Qwen4-35B-A3B-Dflash2-Agent
```

---

## 2. Real-hardware benchmarks and accuracy gates

Results below strictly separate **`[Real-Hardware Measurements]`** from **`[Static / Unit / Kernel Gate Audits]`**. Complete tables, 80-Chain AllReduce microbenchmarks, roofline attribution, and reproduction commands live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `[Real-Hardware Measurements]` Test hardware and apples-to-apples suite

- **Hardware**: `NVIDIA CMP 170HX 64GB` (`GA100 SM80`, 74 SMs, `1728 MHz` HBM2e `1.77 TB/s`, PCIe Gen2 x16 `~6.4 GB/s` P2P)
- **Model**: [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (`UD-Q8_K_XL`, `INT8` Dense + `Q8_0_split` MoE + `Q8_0` host-mmap PLE)
- **Drafter**: [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) (`BF16` 5-layer block diffusion, `--drafter dflash2`, default `min_confidence=0.40`)
- **Wave 1/2 suite**: `--quant kv=seal4 --ctx 262144 --max-batch 8` (`W1` 4K code `T=0.0`, `W2` 4K Chinese+JSON `T=0.7, top_k=20, top_p=0.80`, `W3` 139K cold & extend `T=0.0`, `W4_C4` 4-agent heterogeneous concurrency, `W4_C8` 8-agent 16K shared-prefix fork; `12,544` generated tokens, `1,149,316` prompt tokens, `0` errors)

### `[Real-Hardware Measurements]` Latest `1018965` vs `c79e5fc` Single-GPU & 11-GPU Cluster Upgrade (`1M seal4`, `--max-batch 3`)

Measured strictly apples-to-apples on `NVIDIA CMP 170HX 64GB` (`srv-06` GPU 5, `runs=3` median `[min..max]`, `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL` + `DFlash2-Agent`, `--quant kv=seal4 --ctx 1048576 --max-batch 3`, `decode_graph=ON spec_graph=ON l2_hints=ON moe_mma=ON`, **`0` `[seppia:perf:warn]`**, **`0` `graph_cache_evict`**):

| Case / metric | Old `1018965` | Wave 1 `44abd04` | Wave 2 `307edc4` | **New `c79e5fc`** | Total gain |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`tokenize_64k` latency** | `70.97 ms` | `9.65 ms` | `12.46 ms` | **`9.01–12.54 ms`** | **`5.7x–7.9x` faster** |
| **`short_2k_b1` prefill** | `8,621 tok/s` | `8,798` | `9,502` | **`10,798 tok/s`** | **`+25.3%`** |
| **`long_32k_b1` prefill / TTFT** | `8,691` / `3.77s` | `8,834` / `3.71s` | `9,602` / `3.42s` | **`10,695`** / **`3.066s`** | **`+23.1%`** |
| **`long_64k_b1` prefill / TTFT** | `8,530` / `7.68s` | `8,680` / `7.55s` | `9,461` / `6.92s` | **`10,466`** / **`6.258s`** | **`+22.7%`** (`-1.40s` total) |
| **`batch3_short_2k` agg decode** | `402.9 tok/s` (`acc 0.95`) | `409.4` | `429.3` | **`494.2 tok/s`** (peak `529`, `acc 2.52`) | **`+22.7%`** |
| **`batch3_16k` agg decode / E2E** | `151.3` / `107.1` | `154.3` / `109.6` | `165.4` / `117.9` | **`181.9`** / **`131.7 tok/s`** | **`+20.2%` / `+23.0%`** |
| **`t06_topk20_b3_2k` (`T=0.6`, B=3)** | - | `399.8` (`acc 0.91`) | `408.3` | **`491.7 tok/s`** (peak `561`, `acc 2.80`) | **`+23.0%` vs W1** |
| **`short_2k_b1` (`T=0`, B=1) decode** | `393.2 tok/s` (`acc 2.92`) | `383.2` | `395.7` | **`414.2 tok/s`** (peak `448`, `acc 3.72`) | **`+5.3%`** |
| **`t06_topk20_b1_2k` (`T=0.6`, B=1)** | - | `371.0` (`acc 2.98`) | `400.0` | **`411.6 tok/s`** (peak `427`, `acc 3.47`) | **`+10.9%` vs W1** |
| **`code_edit_wide_suffix` (B=1)** | - | `733.5` | `725.7` | **`737.8 tok/s`** (peak `754`) | **`+1.7%` vs W2 (all-time high)** |
| **8-GPU host PLE RAM (`srv-06`)** | `8x` host staging | `8x` host staging | `1x` `20.27 GiB` `/dev/shm` | **`1x` `20.27 GiB` shared UVA** (`78 GiB` free / `251 GiB`) | Zero-copy GPU gather, `0` extra PLE RAM for GPUs 1..7 |
| **11-GPU cluster live smoke** | - | - | - | **`11/11` healthy, `11/11` concurrent PASS in `1.09s`** | `10/10` exact math + XML tool call verified |
| **Lossless accuracy (`validate --verify-path`)** | - | - | - | **`math_seal4`: `0 non-argmax, max_gap 0.0000`** (`dt7` 192 tok `max_gap 0.1250`) | `3-way` parity (`1018965` vs `307edc4` vs `c79e5fc`) PASS |

### `[Real-Hardware Measurements]` End-to-end `seppia serve` evolution (Wave 1 / Wave 2, `256K`)

| Workload / metric | Baseline `ccb2c07` (`TP=1`) | Wave 1 `ab3fc27` (`TP=1`) | **Wave 2 `TP=1`** (single-GPU multi-agent) | **Wave 2 `TP=2`** (dual-GPU low latency) | **Wave 2 `TP=4`** (4-GPU max KV VRAM) | Gain vs baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`W1` 4K code (`T=0.0`)** | `270.7 tok/s`<br>(`11.08 ms/rnd`) | `310.6 tok/s`<br>(`9.05 ms/rnd`) | `311.7 tok/s` (peak `347.9`)<br>(`8.82 ms/rnd`) | **`372.3 tok/s`** (peak `384.0`)<br>(`7.71 ms/rnd`) | `358.1 tok/s` (peak **`384.6`**)<br>(**`7.70 ms/rnd`**) | **`TP=2` +37.5%**<br>(`TP=1` `-20.4% ms/rnd`) |
| **`W2` 4K zh+JSON (`T=0.7, k=20, p=0.80`)** | `191.3 tok/s`<br>(`10.99 ms/rnd`) | `218.7 tok/s`<br>(`8.80 ms/rnd`) | `231.0 tok/s` (peak `243.6`)<br>(`8.62 ms/rnd`) | `253.7 tok/s` (peak **`290.8`**)<br>(`7.84 ms/rnd`) | **`255.3 tok/s`** (peak `262.6`)<br>(**`7.77 ms/rnd`**) | **`TP=4` +33.5%**<br>(`TP=1` `+20.8%`) |
| **`W3` 139K cold (`T=0.0`)** | `239.9 tok/s`<br>(`11.80 ms/rnd`) | `278.1 tok/s`<br>(`9.85 ms/rnd`) | `281.8 tok/s`<br>(`9.94 ms/rnd`) | **`288.1 tok/s`**<br>(**`9.41 ms/rnd`**) | `229.3 tok/s`<br>(`11.12 ms/rnd`) *(PCIe Gen2 4-way)* | **`TP=2` +20.1%**<br>(`TP=1` `+17.5%`) |
| **`W3` 139K extend (`T=0.0`)** | `321.6 tok/s`<br>(`11.85 ms/rnd`) | `373.9 tok/s`<br>(`10.13 ms/rnd`) | `372.3 tok/s` (peak `376.1`)<br>(`9.64 ms/rnd`) | **`387.5 tok/s`** (peak **`406.1`**)<br>(**`8.33 ms/rnd`**) | `377.8 tok/s` (peak `385.8`)<br>(`8.37 ms/rnd`) | **`TP=2` +20.5%**<br>(`-29.7% ms/rnd`) |
| **`W4_C4` 4-agent heterogeneous** | `128.8` agg / `47.5` stream<br>(`47.30 ms/rnd`) | `146.7` agg / `55.3` stream<br>(`30.71 ms/rnd`) | `143.6` agg / **`56.0`** stream<br>(`30.61 ms/rnd`) | `281.5` single-burst (peak **`416.0`**)<br>(`7.42 ms/rnd`)* | **`302.6`** single-burst (peak `396.6`)<br>(**`7.35 ms/rnd`**)* | `TP=1` batch speedup;<br>`TP=4` lowest round latency |
| **`W4_C8` 8-agent 16K prefix fork** | `53.2` agg / `56.0` stream<br>(TTFT `32,008 ms`) | **`477.8`** agg / `78.1` stream<br>(TTFT **`889 ms`**) | `427.3` agg / **`80.9`** stream<br>(peak `84.9`, `12.49 ms/rnd`) | `368.2` single-burst (peak `401.6`)<br>(`7.97 ms/rnd`)* | `360.9` single-burst (peak `392.3`)<br>(`7.83 ms/rnd`)* | **`8-9x` agg speedup**<br>**`36x` lower TTFT** |
| **Plain `M=1` decode (`8.6K` code)** | - | `162.0 tok/s` (`TP=1`)<br>`178.2 tok/s` (`TP=2`) | **`182.8 tok/s`**<br>(`5.43 ms/tok`) | **`197.8 tok/s`**<br>(**`5.02 ms/tok`**) | **`194.8 tok/s`**<br>(`5.09 ms/tok`) | **`TP=2` +22.1%**<br>(`TP=1` `+12.8%`) |
| **Errors / `dequant_fallback`** | `0` errors | `0` errors | **`0` errors / `0` warns** | **`0` errors / `0` fallbacks** | **`0` errors / `0` fallbacks** *(was `4,432`)* | Zero silent fallbacks |

> \*Note: `TP=1` serves `W4_C4` / `W4_C8` concurrently via `--max-batch 8`. `TP=2` and `TP=4` currently serve single-slot sequentially, so their cells report per-request burst decode rate and round latency.

### `[Real-Hardware Measurements]` Wave 3 (`714db4c`) single-GPU ABBA and `5x CMP 170HX` all-`TP=1` cluster (`1M seal4`, `--max-batch 3`)

Strict single-GPU ABBA on `NVIDIA CMP 170HX 64GB` (`600d9bb` baseline vs Wave 3 `714db4c`, `N=5` warm runs per leg, `--quant kv=seal4 --ctx 1048576 --max-batch 3 --drafter dflash2`, `0` errors, `0` `[seppia:perf:warn]`):

| Workload (`1M seal4 + DFlash2-Agent`) | Baseline `600d9bb` | **Wave 3 `714db4c`** | Gain and breakdown |
| :--- | ---: | ---: | :--- |
| **Single-GPU `B=3` aggregate** (ABBA A1/A2 vs B1/B2) | `398.7 / 399.3 tok/s` | **`478.7 / 479.5 tok/s`** | **`+20.1%`** (`+80.1 tok/s`/GPU; ablation: Wave-3A `+68.7`, Wave-3B `M=2..8` MoE `+11.4`; post-cleanup confirm **`483.1 tok/s`**, range `481.5-496.4`, per-agent `162.1 tok/s`) |
| **Single-GPU `B=2` aggregate** (ABBA A1/A2 vs B1/B2) | `403.2 / 403.7 tok/s` | **`422.7 / 422.6 tok/s`** | **`+4.8%`** (per-agent `205.9 -> 217.3 tok/s`) |
| **Single-GPU `B=1` single stream** (code greedy / zh sampled) | `385.0` / `268.6 tok/s` | **`385.4`** / **`269.2 tok/s`** | Parity, bit-exact greedy SHA-256 |
| **5-GPU all-`TP=1` cluster: single-agent warm turn** (`3,455` prompt tok) | - | **`450.9 tok/s`** decode | `419.0 tok/s` e2e, **`43 ms`** TTFT (`vram_hot`, `seppia-router 0ac4f77`) |
| **5-GPU all-`TP=1` cluster: 15-agent simultaneous burst** (`5 GPUs x B=3`) | - | **`2,141.8 tok/s`** aggregate | `3,840` tokens in `1.793 s` wall, **`152.8 tok/s`** median/agent, **`20 ms`** median TTFT, `15/15 vram_hot`, `3/3/3/3/3` split, `0` warns |

> Rejected L1 ABBA experiments (`--quant draft=int4`: `-2.9%` to `-3.5%` on `B=1`; `--drafter hybrid`: `-4.0%` on `B=1`; both dropped in favor of default `dflash2`) and `seppia-router` Go microbenchmarks (120 KB coding-prompt fingerprint `3,684 us -> 560 us`, **`6.58x`** faster, **`170x`** fewer allocs; `SaveState` **`1.84x`** faster) are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `[Real-Hardware Measurements]` Long-context anti-forgetting and multi-hop IQ (`14.8K-832.4K`, `1M seal4 + DFlash2-Agent`)

Measured on a real, non-repetitive Python standard library corpus on `NVIDIA CMP 170HX 64GB` (strict apples-to-apples re-runs on `srv06-gpu7` comparing `600d9bb` SSD-only, Wave 3 `714db4c` + L2 RAM KV, and **new `c79e5fc` Cold-Graph Pass-1 & Warm-Graph Steady-State**, plus an **11-GPU live cluster concurrent sweep**):

| Evaluation suite | Context span | Accuracy | Measured throughput and latency |
| :--- | :--- | :---: | :--- |
| **Anti-forgetting multi-needle sweep** (`714db4c` vs `600d9bb`) | `14.8K -> 832.4K` | **`19/19`** (`0.0%` forgetting)<br>bit-exact `Acc/Rnd` across all 7 depths | `832.4K` cold prefill `4,780 ->` **`5,554 tok/s`** (**`+16.2%`**, `174.1s -> 149.9s`, `-24.2s`); cumulative 7-depth prefill `406.9s -> 355.3s` (**`-12.7%`**); daily sweet spot **`113.1K-353.0K`** (`6,985-8,202 tok/s` prefill); `832.4K` warm decode **`460.0 tok/s`** (`Acc/Rnd 5.62`) |
| **Cross-file multi-hop IQ — single-GPU `c79e5fc` vs `714db4c`** (Thinking ON, 3 distant modules @ `12%/50%/88%`, no explicit tags, `srv06-gpu7` 465-file corpus) | `66.6K -> 689.6K` | **`30/30`** (`100%`)<br>Cold `15/15` + Warm `15/15`<br>`0.0%` forgetting, `0` warns | Cold prefill **`+21.6%` to `+28.1%`** across all 5 depths (`66.6K` `8,473 ->` **`10,305 tok/s`**, `113.6K` `8,280 ->` **`10,152 tok/s`**, `395.7K` `6,879 ->` **`8,604 tok/s`**, `477.8K` `6,592 ->` **`8,352 tok/s`**, `689.6K` `5,955 ->` **`7,627 tok/s`**, cumulative `266.1s ->` **`211.3s`**); Warm-graph thinking decode: `66.6K` **`500.0 tok/s`** (`+3.9%`), `113.6K` **`401.7 tok/s`** (`+16.4%`), `477.8K` **`389.6 tok/s`** (`+2.4%`), `689.6K` **`400.8 tok/s`** (`+12.3%`, `356.9 -> 400.8`); `reuse=checkpoint` TTFT **`45-61 ms`** |
| **Cross-file multi-hop IQ — 11-GPU live cluster concurrent** (`c79e5fc`, `T=0` 5 depths + `T=0.6, top_p=0.95, top_k=20` 5 depths + `srv00-gpu0`) | `58.3K -> 697.9K` | **`33/33`** (`100%`)<br>`0.0%` forgetting, `0` loop false-triggers, `0` warns | All 11 GPUs finished concurrently in **`92.63 s`**; `697.9K` `T=0.6` cold prefill **`7,781 tok/s`** (`89.7s`, **`+30.7%`** vs `714db4c`) and thinking decode **`378.7 tok/s`** (`acc 4.79`); `22/22` follow-ups hit `reuse=checkpoint` (`45-64 ms`), `decode_graph=ON spec_graph=ON l2_hints=ON moe_mma=ON` |

<p align="center">
  <img src="docs/assets/qwen4_1gpu_cold_warm_compare_poster.jpg" alt="170HX-Qwen4 Single-GPU 66.6K-689.6K Cold vs Warm Multi-Hop IQ & Speed Comparison (714db4c vs c79e5fc)" width="100%" />
</p>

### `[Real-Hardware Measurements]` Full-vocab (`248,320`) lossless logit gate (`seppia validate --compare-logits`)

Verified across 34 prefill and decode steps on code and Chinese+JSON prompts:

| Comparison | Gate | Top-1 agreement | Mean / Max KL | Logit RMSE / cosine |
| :--- | :---: | ---: | ---: | ---: |
| **Wave 3 `714db4c` vs `600d9bb` (`TP=1`)** | **PASS** | **`100.0%` (`34/34`)** | **`0.000e+00` / `0.000e+00`** | **`0.0000` / `1.000000`** |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=1`)** | **PASS** | **`100.0%` (`34/34`)** | **`9.343e-4`** | `0.996955` (cos) |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=2`)** | **PASS** | **`97.06%` (`33/34`)** | **`5.222e-3`** | `0.993329` (cos) |
| **Wave 2 vs Wave 1 `ab3fc27` (`TP=4`)** | **PASS** | **`100.0%` (`34/34`)** | **`4.818e-3`** | `0.992740` (cos) |

### Topology selection guide

- **Long-context (`1M`) multi-agent cluster -> all-`TP=1` (`--ctx 1048576 --max-batch 3`) + `seppia-router`.** Hits the exact `B=3` CUDA Graph bucket on 64 GB cards (`479-483 tok/s`/GPU, `162.1 tok/s`/agent). Five cards deliver **`2,141.8 tok/s`** across 15 simultaneous agents (`20 ms` median TTFT) with zero PCIe AllReduce overhead.
- **Short/medium-context (`256K`) dense multi-agent -> `TP=1` (`--ctx 262144 --max-batch 8`) + `seppia-router`.** Continuous batching plus `H4 + H6` shared-prefix forking reaches `427.3-477.8 tok/s`/GPU (`80.9 tok/s`/stream, `889 ms` TTFT on 8-way 16K forks).
- **Lowest single-stream latency over PCIe -> `TP=2` (`--parallel tp`).** Halves per-GPU weight reads while paying only `0.906 ms` per 80-chain AllReduce (`11.33 us/AR`) on PCIe Gen2 x16, reaching `372.3-416.0 tok/s` (`7.42-7.84 ms/rnd`) and `7,461 tok/s` prefill.
- **Maximum KV VRAM pool or PCIe Gen4/5 / NVLink -> `TP=4` (`--parallel tp`).** Matches `TP=2` decode round latency on PCIe Gen2 x16 (`7.35-7.77 ms/rnd`, lowest `7.35 ms/rnd` on `W4_C4`) while freeing ~`4x` effective KV VRAM; faster interconnects cut 80-chain AllReduce from `2.292 ms` to `< 0.3 ms`.

### `[Static / Unit / Kernel Gate Audits]`

- `python3 scripts/perf_lint.py --strict`: **`0` violations**.
- `cuobjdump` `SM80` register-spill audit across all 7 touched static libraries (`libseppia_models_common.a`, `libseppia_kernels_{gdn,attn,head,dense,moe}.a`, `libseppia_model_qwen4.a`; `+276` new kernels vs Wave 2): **`0` new `STACK`, `0` new `LOCAL`, `0` new SASS `STL`/`LDL`**.
- Independent blind review (`GENERAL_OF_PRS` + `BIG_CHIEF_UNSLOP` across `1018965..c79e5fc`): **`9.1 / 10` (`0` P0 / `0` P1 — SHIP)**.
- All C++ CPU (`32/32` PASS), single-GPU L0 (`17/17` PASS), multi-GPU synthetic, and Go router (`go vet`, `go test -race`) test suites **PASS**.

---

## 3. Build, install, and static gates

### Prerequisites

- **Build tools**: `CMake >= 3.28`, `Ninja`, C++20 compiler (Linux `GCC 13+` or Windows `MSVC 2022`)
- **CUDA toolchain**: `CUDA Toolkit 12.8+` (`sm_80` / `sm_86` / `sm_89` minimum `12.4+`; Blackwell `sm_120` / `sm_121` requires `12.8+`)
- **Cluster router (optional)**: `Go >= 1.21` (standard library only)

### Build with `CMakePresets.json`

```bash
git clone https://github.com/leinasi2014/170hx-qwen4.git
cd 170hx-qwen4

# 1. Build for NVIDIA CMP 170HX 64GB / A100 (CMAKE_CUDA_ARCHITECTURES=80)
cmake --preset sm80 && cmake --build --preset sm80 -j
# Output: ./build/sm80/seppia

# Other architecture presets (see CMakePresets.json):
#   sm86 (RTX 3090) | sm89 (RTX 4090) | sm120 (RTX 5090) | sm121 (GB10)
#   dev (sm_86;89;120 with tests) | release (sm_80;86;89;120 portable build)

# 2. Test and build the zero-dependency Go prefix-affinity router
(cd tools/seppia-router && go vet ./... && go test -race ./... && go build -trimpath -ldflags="-s -w" -o ../../build/seppia-router .)

# 3. Run static perf-lint gate and CPU unit tests
python3 scripts/perf_lint.py --strict
cmake --workflow --preset cpu-tests

# 4. Install binaries and system cognitive patch
sudo install -m 0755 ./build/sm80/seppia /usr/local/bin/seppia
sudo install -m 0755 ./build/seppia-router /usr/local/bin/seppia-router
sudo install -d -m 0755 /etc/seppia
sudo install -m 0644 ./configs/qwen4-cognitive-patch.txt /etc/seppia/qwen4-cognitive-patch.txt
```

---

## 4. Production launch templates (`TP=1` / `TP=2` / `TP=4` / router)

Every flag below is verified against [src/cli/args.cpp](src/cli/args.cpp), [src/cli/serve.cpp](src/cli/serve.cpp), and [tools/seppia-router/main.go](tools/seppia-router/main.go). Replace `<MODEL_GGUF>` with the `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q8_K_XL` path and `<DFLASH2_DIR>` with the `Swift-Qwen4-35B-A3B-Dflash2-Agent` directory.

### 4.1 `TP=1` single-GPU continuous batching (highest per-GPU aggregate throughput)

#### 4.1.1 `1M x --max-batch 3` long-context production sweet spot (recommended for `64 GB` cards)

Targets the exact Wave-3 `B=3` static CUDA Graph bucket (`batch_draft_cap(3) = 2`), holding 3 resident `1M seal4` slots per GPU (`479-483 tok/s`/GPU, `2,141.8 tok/s` across 5 GPUs / 15 simultaneous agents):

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

> Use `--kv-host-budget 24G` (or `auto`) on high-RAM hosts for L2 pinned host-RAM KV caching. On RAM-constrained multi-GPU hosts, set `--kv-host-budget off` to keep host DRAM free for the shared read-only `mmap` `20.5B` PLE table and park cold sessions directly to `O_DIRECT` NVMe.

#### 4.1.2 `256K x --max-batch 8` high-concurrency short/medium-context template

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

### 4.2 `TP=2` dual-GPU Direct-P2P low-latency mode (fastest single stream over PCIe)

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

### 4.3 `TP=4` quad-GPU maximum KV VRAM / NVLink-ready mode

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

### 4.4 Multi-GPU / multi-node `seppia-router` prefix-affinity cluster

Place `seppia-router` in front of local or multi-node `TP=1` workers (such as a `5x CMP 170HX` homogeneous cluster running `1M seal4` with `--max-batch 3`) to route by multi-slot `max_batch`/`running_slots`, rolling SHA-256 prefix affinity, `inflightPrefixes` `H4+H6` coalescing, and `previous_response_id`:

```bash
# 5-GPU all-TP=1 example (3 local GPUs on 127.0.0.1:18090..18092 + 2 remote GPUs on <node-ip>:18090..18091)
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

# Health and routing telemetry inspection
curl -s http://127.0.0.1:8099/health | jq .
curl -s http://127.0.0.1:8099/v1/stats | jq '{router: .router}'
```

### 4.5 Server-side cognitive protocol patch ([configs/qwen4-cognitive-patch.txt](configs/qwen4-cognitive-patch.txt))

Appending this protocol to `messages[0]` via `--append-system-file` curbs line-by-line file ghost-drafting inside `<think>` while keeping prefix hashes stable across turns for KV `reuse=extend`. Send header `X-Seppia-No-System-Patch: 1` to bypass it on an individual request:

```xml
<cognitive_protocol>
- Avoid ghost-drafting: Use reasoning for root causes, invariants, and edge cases; do not draft full files line-by-line inside thought.
- Triage large inputs: When given long logs, files, or context, extract only task-relevant signals and anomalies instead of mentally summarizing the whole dump.
- Parallelize & pivot fast: Batch independent read/search tool calls in one turn. If an approach or command fails twice consecutively, stop retrying it—verify assumptions, switch strategy, or report the blocker.
- Ground contracts & fail closed: Never guess unseen APIs, fields, or return types. Enforce fail-closed handling on missing/invalid/unauthorized states and verify upstream caller contracts.
- Direct clarity: Keep your direct, zero-fluff tone, surface critical ambiguities explicitly, and always reply in the user's language.
</cognitive_protocol>
```

### 4.6 `seppia serve` CLI flags and code defaults

| CLI flag | Environment variable | Code default | Description |
| :--- | :--- | :--- | :--- |
| `MODEL` *(positional)* | `SEPPIA_MODEL` | *(required)* | Main model `.gguf` file or Safetensors directory |
| `--device N` | `SEPPIA_DEVICE` | `0` | Single-GPU CUDA device index |
| `--devices LIST` | `SEPPIA_DEVICES` | - | Comma-separated GPU list (e.g. `0,1` or `0,1,2,3`), used with `--parallel` |
| `--parallel MODE` | `SEPPIA_PARALLEL` | `none` | Parallelism mode: `none` / `pp` (2-GPU pipeline) / `tp` (2-GPU or 4-GPU tensor) |
| `--quant COMP=FMT` | `SEPPIA_KV` / `SEPPIA_DENSE` | Qwen4 default `kv=seal4` | Quantization override; `kv=seal4` is the lossless 4-bit K/V default for Qwen4 |
| `--ctx N\|auto[:CAP]` | `SEPPIA_CTX` | `auto` (`512000`) | Maximum context length (e.g. `262144`, `1048576`) |
| `--max-batch N` | `SEPPIA_MAX_BATCH` | `1` | Per-GPU resident batch slots `[1..8]` (mapped to `{1,2,3,4,8}` graph buckets) |
| `--drafter KIND` | `SEPPIA_DRAFTER` | profile `auto` | Speculative drafter: `none,dspark,dflash2,mtp,suffix,hybrid` |
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | - | External `DFlash2` drafter directory |
| `--draft-tokens N` | `SEPPIA_DRAFT_TOKENS` | `7` | Maximum proposed draft tokens per round `[1..16]` |
| `--min-confidence F` | `SEPPIA_MIN_CONFIDENCE` | `DFlash2` default `0.40` | Draft confidence cutoff `[0, 1]` (`dflash2::k_default_min_confidence`) |
| `--prefill-chunk N` | `SEPPIA_PREFILL_CHUNK` | `4096` (`>=48 GiB` Qwen4) / `2048` | Prefill chunk size in tokens (auto-clamps to `2048` when VRAM headroom `< 4 GiB`) |
| `--prefill-slice N` | `SEPPIA_PREFILL_SLICE` | `4096` | SRPF re-entrant prefill slice size (`>= 256`) |
| `--kv-host-budget SPEC` | `SEPPIA_KV_HOST_BUDGET` | `auto` | L2 pinned host-RAM KV parking budget (`auto` / `off` / `SIZE`) |
| `--kv-disk-dir DIR` | `SEPPIA_KV_DISK_DIR` | disabled | L3 `O_DIRECT` NVMe `.kv` parking directory |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | unlimited | L3 NVMe KV pool cap (LRU eviction above limit) |
| `--min-park-tokens N` | `SEPPIA_MIN_PARK_TOKENS` | `4096` | Minimum prefix length eligible for KV parking |
| `--min-park-delta-tokens N` | `SEPPIA_MIN_PARK_DELTA_TOKENS` | `4096` | Minimum new tokens required before overwriting an existing disk snapshot |
| `--append-system-file PATH` | `SEPPIA_APPEND_SYSTEM_FILE` | - | UTF-8 system prompt file appended server-side |
| `--request-timeout SEC` | - | `0` (unlimited) | Total request deadline including queue and prefill |
| `--decode-idle-timeout SEC` | - | `0` (unlimited) | Maximum idle gap between consecutive decoded tokens |
| `--on-reasoning-loop MODE` | `SEPPIA_ON_REASONING_LOOP` | `recover` | Reasoning-loop action: `recover` (same-slot checkpoint rebase) or `abort` |
| `--loop-recovery-bridge MODE` | `SEPPIA_LOOP_RECOVERY_BRIDGE` | `adaptive` | Recovery close-think bridge: `adaptive` (language-matched) or `none` |
| `--thinking-loop-guard N` | `SEPPIA_THINKING_LOOP_GUARD` | `32` | Hybrid 32-gram thinking-loop window guard (`0` disables) |
| `--thinking-max-tokens N` | `SEPPIA_THINKING_MAX_TOKENS` | `49152` | Max reasoning token budget before soft-landing recovery (`0` unlimited) |
| `--thinking-answer-reserve N` | `SEPPIA_THINKING_ANSWER_RESERVE` | `512` (`1024` w/ tools) | Reserved output tokens guaranteed after closing `</think>` |
| *(env only)* | `SEPPIA_ALLREDUCE` | `auto` | Force AllReduce transport: `auto` / `direct` / `bounce` |

---

## 5. Dual-mode sampling and client integration

### 5.1 Qwen4 automatic dual-mode sampling defaults ([src/serve/openai.cpp](src/serve/openai.cpp))

When the client omits sampling hyperparameters, `seppia serve` selects defaults based on thinking mode:

| Mode | Trigger | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thinking ON** | Default, or `reasoning_effort: "low"\|"medium"\|"high"` | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **Thinking OFF** | `reasoning_effort: "none"` or `chat_template_kwargs.enable_thinking: false` | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` |

### 5.2 OpenAI Responses and Chat Completions examples

A single HTTP port serves OpenAI `/v1/chat/completions`, stateful `/v1/responses` (`previous_response_id`), Anthropic `/v1/messages`, and the built-in offline Web UI.

```toml
# Codex CLI / Codex Desktop (~/.codex/config.toml)
model_provider = "seppia-qwen4"
model = "qwen4-35b-a3b"
model_reasoning_effort = "high"

[model_providers.seppia-qwen4]
name = "Seppia Qwen4-35B-A3B"
base_url = "http://127.0.0.1:8099/v1"   # Use http://<node-ip>:8099/v1 for remote deployments
wire_api = "responses"
env_key = "SEPPIA_API_KEY"              # Any non-empty value works for local unauthenticated setups
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8099/v1", api_key="local")

# 1. Thinking ON + stateful Responses API continuation
r1 = client.responses.create(
    model="qwen4-35b-a3b",
    reasoning={"effort": "high"},
    input="Audit the memory-order boundaries in a lock-free ring buffer and list missing acquire/release pairs.",
)
r2 = client.responses.create(
    model="qwen4-35b-a3b",
    previous_response_id=r1.id,
    reasoning={"effort": "high"},
    input="Provide the fixed C++20 implementation and a multithreaded stress test.",
)

# 2. Thinking OFF structured output (auto-applies temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5)
fast = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Extract these alert lines into a JSON array with fields ts, level, and code."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

Long-running usage accounting and loop guard:
- Chat Completions reports reasoning token counts in `usage.completion_tokens_details.reasoning_tokens` (included inside `completion_tokens`); pass `stream_options.include_usage=true` on streaming requests.
- A sliding `2048`-token ring monitor checks every `64` tokens for exact repeating periods of length `1..256`: inside reasoning, it triggers after `1024` consecutive periodic tokens (`period 1..128`) or `1536` tokens (`period 129..256`), and with `--on-reasoning-loop=recover` (default) performs a single same-job, same-slot atomic rebase back to the clean reasoning prefix with a native thinking-close transition while preserving the original prompt checkpoint for subsequent turns (`X-Seppia-Loop-Recovered: 1` on non-streaming responses; counters under `/v1/stats`; on Responses SSE streams, `reasoning_text.done`, `output_item.done`, `response.completed`, and `ResponsesStore` carry the sanitized clean reasoning prefix). With `--on-reasoning-loop=abort` or on post-recovery relapse (re-entered reasoning, empty answer, or `512`-token content loop), it aborts cleanly (`reasoning_loop` / `repetition_loop`). Normal final-content phrase loops (`period 8..256`, `>= 4` distinct tokens) abort after `2048` consecutive periodic tokens with `repetition_loop`.

---

## 6. Documentation index

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: Six-layer acyclic architecture, `Qwen4-35B-A3B` hybrid execution flow, `SealKV (seal4)` and `QSA` VRAM layout, `M=1..8` fused `Q8_0_split` MoE and `TP=1` fused argmax, Direct-P2P `TP=2/TP=4` distributed sampling, `{1,2,3,4,8}` continuous batching, and graphed `DFlash2`.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**: `[Real-Hardware Measurements]` archive (Wave 1/2 `TP=1/2/4`, Wave 3 `B=3` strict ABBA and ablation, 5-GPU all-`TP=1` 15-agent cluster, `14.8K-832.4K` long-context anti-forgetting and multi-hop IQ, 80-Chain AllReduce, full-vocab validation, Go router microbenchmarks) and `[Static / Unit / Kernel Gate Audits]`.
- **[tools/seppia-router/README.md](tools/seppia-router/README.md)**: Multi-slot prefix-affinity and `H4+H6` coalescing Go HTTP/SSE router design, Go microbenchmarks, and `/v1/stats` telemetry.
- **[docs/sealkv.md](docs/sealkv.md)**: `SealKV` CPTC lattice quantization specification.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** and **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)**: `[seppia:perf]` telemetry contract, `scripts/perf_lint.py --strict` rules, Nsight Systems profiling, and C++20/CUDA style standards.

---

## Dual-license and provenance

This repository maintains a strict boundary between upstream-derived engine code and standalone original components (full component matrix in **[NOTICE.md](NOTICE.md)**):

- **Upstream engine and derived C++20/CUDA core ([LICENSE](LICENSE))**: All C++20/CUDA engine, kernel, model runtime, tiered KV storage, CLI, test, and web UI code under `include/`, `src/`, `tests/`, and `web/` (including `SM80` 64 GB multi-GPU `PP=2`/`TP=2`/`TP=4`, Direct-P2P distributed sampling, `1..8` continuous batching and cooperative prefix forking, `SealKV (seal4)`/`MFlashKV`, and Direct-I/O NVMe endurance extensions) derives from [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (`Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)`) and is governed as a whole by **Business Source License 1.1 (BSL-1.1)** in **[LICENSE](LICENSE)** (free for personal, academic/non-profit, and production commercial use by entities with `< USD $1,000,000` total funding outside competing standalone hosted inference APIs, converting automatically to **Apache-2.0 on `2030-12-07`**). `leinasi2014` additionally grants permissive **MIT ([LICENSE-MIT](LICENSE-MIT))** rights on separable original contributions to the extent compatible with upstream BSL-1.1.
- **Standalone original tools, configs, and documentation ([LICENSE-MIT](LICENSE-MIT))**: `tools/seppia-router/` (100% independent zero-dependency Go prefix-affinity router), `configs/qwen4-cognitive-patch.txt`, original architecture and benchmark documentation (`docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/HOUSE/FIRST_TRY_BUILDER.md`), and repository governance/CI files (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `.github/`) are independent original works by `leinasi2014` licensed purely under the OSI-approved **MIT License**.
- **Bundled third-party libraries ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))**: `nlohmann/json`, `cpp-httplib`, `utf8proc`, `spdlog`, `llama-jinja`, `stb_image`, and `libwebp` retain their respective MIT, BSD-3-Clause, or Public Domain licenses.
