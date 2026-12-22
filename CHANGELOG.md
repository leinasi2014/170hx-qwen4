# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-22

### Added
- **Waves 1–3 SM80 Roofline & Lossless Tree-Speculative Upgrade (`1018965..c79e5fc`):**
  - **Wave 1 (`b6f035f..44abd04`)**: Prefix-stable parallel BPE tokenizer (`tokenize_64k`: `70.97 ms -> 9.01–12.54 ms`, **`5.7x–7.9x`** faster), CUDA 12.8 L2 `cs` residency fallback & `L2PersistPartition` (`#481` DFlash2 L2 gating), warp-bitonic Top-K (`#387`), REDUX MoE router (`#235`) with `-1` sentinel masking (`#464`), SealKV 2 KB LUT / `B=2` Viterbi & QSA NaN/tie-skip, plus `#103/#114/#120/#121/#123/#461/#477/#485/#74` hardening.
  - **Wave 2 (`c599500..307edc4`)**: `sm_80` W8A8 IMMA prefill & fused `add_residual` decode, generalized `PrunedHead` (`H=2048`, `Q8_0`/`Q6_K`/`BF16`, `M=1..32`, `top_k<=64`), 4-stage `mbarrier` WY16 GDN prefill + fused `conv1d+recurrent` + zero-atomic `v128` batched GDN, `qsa_prefill_u16` INT8-TC indexer & `seal4`-compatible grouped `u8` sparse prefill, 2-tier shared-`/dev/shm` PLE UVA gather + 2-slot async `PlePrefetchWorker` (8 GPUs sharing ONE `20.27 GiB` `/dev/shm` PLE table on `srv-06`, saving `7x` host RAM), and Universal `ConsensusSuffix` + `SuffixAimd` (`code_edit_wide_suffix` **`737.8 tok/s`**, peak `754`).
  - **Wave 3 (`c2e75d7..c79e5fc`)**: Compact Q4 DFlash2 shortlist + fused INT4 SwiGLU + tree drafting, `TreeSpec` & online `DraftPolicy`/`SpecPolicy`, `4096`-token `--prefill-chunk` default for large-VRAM GPUs, full solo `SoloMegaGraph` tree-DFlash2 verify/commit + batched `lattice-DDTree` + fused `HcPrefillCache` + `#397` `sm_80` i8tc prefill.
- **Surgical Thinking Loop Recovery & Guardrails (`50a4508..ac127f6`):**
  - Multi-period reasoning/content loop detector with sliding ring monitor, `--thinking-loop-guard 32` (32-gram default ON), `--thinking-max-tokens 49152`, `--thinking-answer-reserve 512`, and atomic same-slot job rebase soft-landing (`LoopRecovery`).
- **Verified Production Speedups (`NVIDIA CMP 170HX 64GB`, `UD-Q8_K_XL + DFlash2-Agent + kv=seal4 + 1M ctx`, `0` warns, `0` new spills):**
  - Single-GPU (`srv-06` GPU 5, `runs=3` median vs `1018965`): `short_2k_b1` prefill `8,621 ->` **`10,798 tok/s`** (**`+25.3%`**), `long_64k_b1` prefill `8,530 ->` **`10,466 tok/s`** (**`+22.7%`**), `batch3_short_2k` agg decode `402.9 ->` **`494.2 tok/s`** (peak `529`, **`+22.7%`**), `t06_topk20_b3_2k` (`T=0.6`, B=3) **`491.7 tok/s`** (peak `561`, **`+23.0%`** vs W1), `short_2k_b1` (`T=0`, B=1) `393.2 ->` **`414.2 tok/s`** (**`+5.3%`**), `t06_topk20_b1_2k` (`T=0.6`, B=1) **`411.6 tok/s`** (**`+10.9%`** vs W1).
  - Single-GPU `66.6K -> 689.6K` cross-file multi-hop IQ (`srv06-gpu7`, `714db4c` vs `c79e5fc`): **`30/30` (`100%`, `0.0%` forgetting)**; cold prefill **`+21.6%` to `+28.1%`** (`689.6K` `5,955 ->` **`7,627 tok/s`**, `114.5s -> 90.4s`); warm-graph thinking decode **`500.0 tok/s`** at `66.6K` (`+3.9%`), **`401.7 tok/s`** at `113.6K` (`+16.4%`), and **`400.8 tok/s`** at `689.6K` (`+12.3%`).
  - Live 11-GPU cluster (`srv-06x8 + srv-01x2 + srv-00x1`): **`33/33` (`100%`)** concurrent `58.3K -> 697.9K` (`T=0` + `T=0.6`) in **`92.63 s`**, `0` warnings, `0` loop false-triggers.

### Fixed
- Closed all 13 blind-review P0/P1 findings (`ba8b89d`, `c79e5fc`): `gqa_decode_seal_m1_cta` sparse-tree self-attention visibility, `hc_prefill.cuh` `sm_120` guard, `moe_up`/`router`/`recurrent.cu` `sm_90+` PDL ordering & CUDA `<13` bounds, `dflash2.h` Clang `override`, `qsa_indexer` `committed_only`, `ple.cpp` `/dev/shm` `O_NOFOLLOW`/orphan-sweep/`lfd` guards, `topk.cuh` `+INFINITY`/raw-logit sort key, `chat.cpp` nested XML arg framing, and `mix.cu` `active_rows_dev`.

## [0.4.0] - 2026-12-17

### Added
- **Wave-3A & Wave-3B Lossless Engine and SM80 Kernel Upgrades (`714db4c`):**
  - Exact `{1, 2, 3, 4, 8}` static CUDA Graph batch buckets (`bucket_batch_size`, `batch_draft_cap`: `B=1->7, B=2->3, B=3->2, B=4->1, B=8->0`), eliminating 25% wasted slot padding on 64 GiB `1M seal4` `--max-batch 3` deployments (`+20.1%` single-GPU `B=3` ABBA aggregate throughput: `399.0 -> 479.1 tok/s`, post-cleanup confirm `483.1 tok/s`).
  - Graphed batched `DFlash2` commit and draft-wave execution backed by `model::GraphCache` and `model::capture_or_replay` with `draft_cap` threading, causal `eff_blk` shrinking, device-side per-slot `slot_cap` clamping, `drain_desc_rings()` lifecycle cleanup, and `draft_topk_fallback` telemetry alerts.
  - `M=2..8` fused `Q8_0_split` MoE `up -> act_q8 -> down` (`moe_up_q8_split_multi_preq_kernel` / `down.cu`) eliminating BF16 intermediate round-trips during speculative verify and batched decode (`0 B` stack/local, `0` SASS `STL`/`LDL` on `sm_80`).
  - `TP=1` greedy `HeadMode::fused_argmax` (`kernels_q4::reduce_topk1_argmax`) with inline `GemvTopkPenalty` support and full-logits fallback for non-greedy sampling or forced tokens.
  - Cross-platform `TCP_NODELAY` on HTTP/SSE serve sockets (`src/serve/http.cpp`).
- **Wave-2 `SealKV (seal4)` Default, `TP=2`/`TP=4` Direct-P2P & `< 2 KB` Distributed Sampling:**
  - Switched `Qwen4` default KV format to lossless 4-bit K / 4-bit V `seal4` (`5.89 GiB` per `1M` slot) with verified `0.0%` forgetting (`19/19` across `14.8K -> 832.4K`) and `100%` cross-file multi-hop reasoning IQ (`15/15` across `66.6K -> 681.8K`, thinking ON; combined `34/34`).
  - 1-shot Direct-P2P `TP=2`/`TP=4` AllReduce with `< 2 KB` sharded Top-K / Gumbel-max distributed sampling (`sharded_topk_from_logits`, `sharded_topk_sample_step1`, `sharded_topk_verify_decide`), `SharedAuxMode` dual-stream MoE overlap, `H4 + H6` cooperative shared-prefix forking (`8-9x` aggregate speedup, `36x` TTFT reduction on `C=8` 16K forks), and `H5` deferred fused GDN commit.
- **`tools/seppia-router` Multi-Slot Overhaul (`0ac4f77`):**
  - Full `max_batch` / `running_slots` slot awareness, multi-slot `vramSlots` LRU tracking (`leafHash`, `persisted`), `inflightPrefixes` concurrent `H4 + H6` shared-prefix coalescing, bounded keep-alive connection pool with 2-strike health hysteresis, `< 250 ms` stale-retry guard, per-host `ssdRestoreSems`, `toolsCanonCache` v1 SHA-256 canonicalization, zero-alloc streaming JSON unescaper (`6.58x` faster 120 KB prompt fingerprinting, `170x` fewer allocations), and compact `affinity.json` (`1.84x` faster persistence).
  - Verified live on a 5-GPU all-`TP=1` (`CMP 170HX 64GB`, `1M seal4`, `--max-batch 3`) cluster at **`2,141.8 tok/s`** across 15 simultaneous agents (`152.8 tok/s` median/agent, `20 ms` median TTFT, `15/15 vram_hot`).
- **Operational Controls, Cognitive Patch & Bilingual Docs:**
  - Added `--decode-idle-timeout`, reasoning token counts in Chat Completions usage, `reasoning_loop` guardrails, updated `configs/qwen4-cognitive-patch.txt` for `Swift-Qwen4-35B-A3B`, renamed repository to `170hx-qwen4`, and published English (default) and Simplified Chinese (`README.zh-CN.md`) documentation with before-vs-after benchmark posters.
  - Added a [four-turn GPU regression check](scripts/check_qwen4_short_prefill.py) for single-slot Qwen4 workers.

### Fixed
- Sized Qwen4 INT8 Hyper-Connection split accumulators and counters for all 64 rows supported by the kernel, preventing short-prefill overwrites while preserving prefix reuse.
- Corrected the lifetime of a recorded request in the Anthropic protocol test.
- Removed 6 dead legacy non-`_dev` batched `DFlash2` wrappers and zeroed `dequant_fallback` (`4,432 -> 0` on `TP=4`).

## [0.3.0] - 2026-12-08

### Added
- **NVIDIA CMP 170HX 64GB (`GA100` / `sm_80`) Native Backend:**
  - Hand-tuned `sm_80` CUDA/PTX kernels for `Qwen4-35B-A3B` (`Q8_0` split-layout MoE experts, `K=8192` pipelined dense GEMV, Ampere INT8 cuBLASLt prefill pinning, fused Hyper-Connection `Q8_0` pre/post-combine, GDN `conv1d` + recurrent + replay commit, `DFlash2` HMMA speculative attention with `Q6_K` top-k LM head, and CUDA 12.4+ L2 residency hints).
  - Sustains up to `430.5 tok/s` peak code decode (`16K`), `8,784 tok/s` cold prefill, and `333.3 tok/s` decode at `1M` context (`1,042,969` tokens) within `40.88 GiB` flat VRAM on a single 64 GiB CMP 170HX card.
- **`MFlashKV` / `SealKV` `1M`–`2M` `seal42` Multi-Wave Sparse-Union & `O_DIRECT` NVMe Tier:**
  - Asymmetric `seal42` (4-bit K / 2-bit V trellis-coded KV) post-commit block packing supporting native `1M`–`2M` QSA attention.
  - Multi-wave `256 MiB` KV unpack (`>131K` tokens) and 1-bit bitmap sparse union (`>524K` tokens) with 12-bit coarse multi-CTA top-k selection, holding peak VRAM flat across `1K -> 1M`.
  - Direct-I/O (`O_DIRECT` / unbuffered) NVMe KV disk tier (`src/tier/host/disk.cpp`) bypassing OS page-cache pollution and GGUF `mmap` eviction, hardened with **5-point SSD write-endurance guardrails**:
    1. `min_park_tokens` (`4096` tokens) minimum prompt threshold before disk parking.
    2. `min_park_delta_tokens` (`4096` tokens) incremental growth gate skipping redundant re-parks (`skipped_parks` counter).
    3. `4096`-byte page-aligned `8 MiB` streaming `O_DIRECT` slab I/O (`put_stream` / `get_stream`) eliminating OS double-buffering write amplification.
    4. `300 s` throttled `mtime` touch window (`k_mtime_touch_interval`) preventing metadata inode writes on hot cache hits.
    5. Bounded `disk_budget_bytes` LRU capacity cap with live `bytes_written`, `bytes_read`, `park_ops`, `restore_ops`, and `skipped_parks` telemetry.
- **Dynamic Continuous Batching (`--max-batch 1..8`):**
  - Fixed-address `SlotPool` device residency management for multi-slot KV, GDN recurrent state, PLE n-gram buffers, and `DFlash2` drafter slots (`+3.51 GiB` / `~514 MiB` per extra `64K` slot from `B=1` `37,086 MiB` to `B=8` `40,682 MiB` on `CMP 170HX 64GB`).
  - Bucketed `{1, 2, 4, 8}` CUDA Graph capture and replay across weight-stationary INT8 `m16n8k32` batched decode and verification steps (`238.7 tok/s` wall / `254.7 tok/s` decode-window throughput and `4.02×–4.38×` lower multi-agent `TTFT`, verified `100%` token-exact across `32/32` CPU and `38/38` GPU `L0/L1` test suites).
  - Intra-VRAM HBM2e checkpoint fork (`clone_slot_checkpoint`, `reuse=checkpoint`) cutting 4-way `22,748`-token shared-prefix fan-out to `40 ms` first-branch / `190.9 ms` average `TTFT` (`14.76×` faster than single cold prefill).
  - **SRPF** (`--prefill-slice`) slice-reentrant prefill preemption cutting foreground interactive `TTFT` during a concurrent `55,665`-token cold prefill by `16.25×` (`7,028.6 ms -> 432.6 ms`).
- **Multi-GPU `PP=2` & `TP=2` P2P Execution:**
  - Native CUDA peer-to-peer pipeline parallelism (`PP=2`) and tensor parallelism (`TP=2`) across dual `sm_80` GPUs, plus NVML PCI bus binding and peer-access validation.
- **Expanded API Surface & On-Policy TITO `DriftMap`:**
  - OpenAI `/v1/responses` API (including stateful `previous_response_id` continuation) and Anthropic `/v1/messages` SSE streaming API alongside `/v1/chat/completions`.
  - On-policy Token-In-Token-Out (`TITO`) `DriftMap` boundary canonicalization for multi-turn agentic tool loops.
  - Qwen4 dual-mode thinking / non-thinking sampling defaults, GGUF Jinja `tools` / `tool_call` parser, `min_p` and repetition/presence penalties, `--append-system-file` with `X-Seppia-No-System-Patch` header bypass, and OpenAI/DSH prompt cache-hit usage fields.
- **`tools/seppia-router` Prefix-Affinity Go Router:**
  - Zero-dependency Go `1.21+` multi-GPU aggregation router supporting `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` with `cch=` normalization, prefix-hash worker affinity, `response_id` session pinning, and automatic health-checked failover.

### Fixed
- Guarded 32-bit signed multiplication overflow and malformed GGUF metadata bounds in Qwen4 PLE head offset and vocabulary parsing.
- Separated `stop` from client `cancel` in `FinishReason` accounting, hardened forced staging/PLE stream synchronization on cancellation, and enforced per-request `[seppia:perf:warn]` delta reporting.

## [0.2.0] - 2026-12-03

### Added
- Bare-metal `SealKV` trellis-coded KV cache compression (`seal2`, `seal3`, `seal4`, arXiv:2612.02036), packing `1,048,576` full-attention KV tokens on `Inkling-2-Mini` into `4.82 GiB` VRAM with zero speculative verify violations.
- Roofline decode and prefill kernels reaching `701 tok/s` greedy decode on RTX 4090 (`sm_89`), `416 tok/s` on RTX 3090 (`sm_86`), and `16.9K tok/s` cold prefill.
- Zero-VRAM host-`mmap` streaming for Qwen4-35B-A3B's 20.5B-parameter (`11 GB`) PLE n-gram table overlapped behind layer 0 (`0.005 ms` GPU cost).

## [0.1.0] - 2026-11-28

### Added
- Initial release of the six-layer C++20/CUDA `seppia` inference engine (`core -> kernels -> nn -> models -> engine -> serve -> cli`) across Linux and Windows (`sm_86`, `sm_89`, `sm_120a`).
- Model support for `Qwen4-35B-A3B` and `Inkling-2-Mini` (text and W4A8 CUDA vision) with `TurboQuant` (`tq3`, `tq4`) and `k8v4` KV cache formats.
- Native `DFlash2`, `DSpark`, and zero-VRAM suffix-tree speculative decoding with CUDA Graph decode/verify replay.
- Built-in OpenAI-compatible HTTP server, web chat UI, `[seppia:perf]` fast-path telemetry, and zero-exemption `scripts/perf_lint.py --strict` CI gate.

[Unreleased]: https://github.com/leinasi2014/170hx-qwen4/compare/v0.4.0...main
[0.4.0]: https://github.com/leinasi2014/170hx-qwen4/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/leinasi2014/170hx-qwen4/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/leinasi2014/170hx-qwen4/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/leinasi2014/170hx-qwen4/releases/tag/v0.1.0
