# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Sized Qwen4 INT8 Hyper-Connection split accumulators and counters for all 64 rows supported by the kernel. Since `245cab5`, a single decode slot reserved only eight rows. Short prefills and the last chunk of a long prompt could overwrite adjacent GPU memory and trigger repeated output. The fix preserves prefix reuse.
- Corrected the lifetime of a recorded request in the Anthropic protocol test.

### Added
- Added a [four-turn GPU regression check](scripts/check_qwen4_short_prefill.py) for single-slot Qwen4 workers. It checks the answer, finish reason and number of newly prefilled tokens.
- Added `--decode-idle-timeout` to limit silence after the first generated token independently of the total request deadline. Both limits default to zero.
- Exposed reasoning token counts in Chat Completions usage and added repetition diagnostics. A request fails with `reasoning_loop` only when all output so far is reasoning and the same token occurs 4,352 times consecutively. Longer repeating patterns only trigger a warning.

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

[Unreleased]: https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/compare/v0.3.0...main
[0.3.0]: https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/releases/tag/v0.1.0
