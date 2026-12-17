# `seppia-router` · Multi-GPU Prefix-Affinity Router (`170hx-qwen4`)

`seppia-router` is a standalone, zero-external-dependency Go 1.21 HTTP/1.1 and SSE reverse proxy built for multi-GPU `seppia serve` clusters (such as `5x NVIDIA CMP 170HX 64GB` all-`TP=1` deployments running `1M seal4` with `--max-batch 3`). It maximizes cluster-wide L1 GPU VRAM (`extend` / `checkpoint` / intra-GPU HBM2e fork) and L2/L3 (`HostRam` / `O_DIRECT` NVMe `DiskStore`) KV cache hit rates across **OpenAI Chat Completions**, **OpenAI Responses**, and **Anthropic Messages** without re-tokenizing prompts or duplicating large multimodal payloads.

For full engine and KV tier architecture details, see [../../README.md](../../README.md), [../../docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §6.3, and [../../docs/BENCHMARKS.md](../../docs/BENCHMARKS.md) §7.

---

## 1. Architecture overview

```mermaid
flowchart LR
    Client["Agent / SDK Clients (OpenAI Chat, Responses, Anthropic)"]
    Router["seppia-router (:8099) - Multi-Slot LRU, H4+H6 Coalescing & Zero-Alloc SHA-256"]
    W0["gpu0 - seppia serve (127.0.0.1:18090, --max-batch 3)"]
    W1["gpu1 - seppia serve (127.0.0.1:18091, --max-batch 3)"]
    W2["gpu2 - seppia serve (127.0.0.1:18092, --max-batch 3)"]
    W3["gpu3..4 - remote node (<node-ip>:18090..18091, --max-batch 3)"]

    Client -->|"HTTP / SSE"| Router
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W0
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W1
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W2
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W3
```

### Source layout (`tools/seppia-router/`)

| File | Responsibility |
| :--- | :--- |
| `go.mod` | Standard-library-only Go 1.21 module (`module seppia-router`, zero third-party packages). |
| `main.go` | CLI flag parsing, initial synchronous `/health` probe, HTTP server lifecycle, and graceful `SIGINT`/`SIGTERM` drain with final state flush. |
| `prefix.go` | Zero-copy streaming JSON byte scanner computing cumulative rolling SHA-256 prefix chains and token estimates (`4 B/tok` text + `2,000 tok/image`), `toolsCanonCache` (64-entry SHA-256 cache for canonicalized `tools` JSON up to 256 KB preserving bit-exact v1 hashes), and zero-alloc streaming JSON string unescaping (`unescapeJSONStringToBuf`, `measureUnescapedJSONString`, `streamUnescapeJSONString`). |
| `router.go` | 5-tier worker selection engine, `/health`-driven `max_batch` and `running_slots` multi-slot awareness, per-worker `vramSlots` LRU (`leafHash`, `persisted`), `inflightPrefixes` concurrent `H4+H6` shared-prefix coalescing, `/health` polling with `stateSeq` stale-probe protection and 2-strike `healthFailThreshold` hysteresis, per-host `ssdRestoreSems`, and telemetry counters. |
| `state.go` | O(1) `ParkedLRU` and `RespOwnerLRU` tables, `<= 17`-checkpoint session demotion compaction (`selectDemoteCheckpoints`), `vramSlot` / `Worker` structs, and debounced atomic temp-file + `fsync` + `rename` compact JSON (`affinity.json`) persistence. |
| `proxy.go` | Streaming SSE / JSON reverse proxy, bounded keep-alive connection pool (`MaxIdleConns=32`, `MaxIdleConnsPerHost=4`, `IdleConnTimeout=3s`) protecting upstream `cpp-httplib` worker threads, SSE first-decode-token inspector, `<250 ms` (`staleConnRetryWindow`) safe 1-shot stale-socket retry, dial-error & HTTP `503` failover, and aggregated `GET /health` & `GET /v1/stats`. |
| `router_test.go` | Unit and integration tests covering zero-copy prefix hashing, `toolsCanonCache` v1 bit-exactness, Anthropic billing-header normalization, multi-slot `vramSlots` & `inflightPrefixes` coalescing, affinity spill rules, `previous_response_id` pinning, SSE promotion, 2-strike health hysteresis, and failover. |
| `bench_test.go` | Go microbenchmarks for 120 KB coding-agent prompt fingerprinting (`BenchmarkFingerprintChatCodingPrompt`, `BenchmarkFingerprintChatCodingPromptColdTools`) and compact `affinity.json` persistence (`BenchmarkSaveState`). |

### Key routing mechanisms

1. **Zero-copy multi-protocol rolling prefix fingerprinting (`prefix.go`).**
   - Scans raw request bytes directly in place without allocating DOM trees or copying multi-megabyte base64 image payloads.
   - Uses `toolsCanonCache` (64-entry SHA-256 cache up to 256 KB) to avoid re-parsing unchanged tool schemas on every turn while preserving bit-exact v1 hashes, and hashes escaped JSON strings without heap copies via `unescapeJSONStringToBuf` and `streamUnescapeJSONString`.
   - Folds `tools`, `tool_choice`, `prompt_cache_key`, `X-Session-ID`, and leading `system`/`developer` messages (`idx < MinPrefixIdx`) into the rolling SHA-256 seed without emitting standalone system-only keys, preventing false cross-session collisions when independent agents share a system prompt.
   - Normalizes Claude Code's rotating cache-buster (`x-anthropic-billing-header: ... cch=<hex>;` -> `cch=fffff;`) on `/v1/messages` while forwarding the untouched original body upstream.
   - Hashes `/v1/responses` string-shorthand `"input": "..."` identically to single user message items so turn-1 string inputs match turn-2 item-array continuations.
2. **5-tier multi-slot prefix affinity and `H4+H6` coalescing (`Router.Select` in `router.go`).**
   - **Priority 0 (`resp_pin`):** Requests with `previous_response_id` (plus `GET`/`DELETE /v1/responses/{id}`) hard-pin to the owning worker recorded in `RespOwnerLRU` because only that `seppia serve` replica holds the in-memory `ResponsesStore` chain.
   - **Priority 1 (`vram_hot` / `vram_hot_wait`):** Scans rolling prefixes longest-to-shortest against each healthy worker's live multi-slot `vramSlots` LRU (`leafHash`, `persisted`, sized to `/health`-reported `max_batch` in `1..8`) and active `inflightPrefixes`. Simultaneous cold requests sharing a long prefix coalesce onto the same GPU while free batch slots exist so `seppia serve` executes intra-GPU HBM2e `clone_slot_checkpoint` (`H4+H6`) instead of redundant prefill. Matches on a worker with a free batch slot (`load < max_batch`) dispatch immediately (`vram_hot`). If the affinity worker has no free batch slot:
     - Prompts shorter than `--short-spill-tokens` (`8192`) spill to an idle GPU (`spill_short`).
     - Matched prefixes `>= --long-affinity-tokens` (`16384`) wait on the affinity GPU (`vram_hot_wait`) while its queued depth behind active batch slots (`max(0, load - max_batch)`) `< --max-affinity-queue` (`2`), then spill (`spill_busy` or `least_loaded`).
   - **Priority 2 (`ssd_parked` / `ssd_parked_wait`):** Scans per-worker `ParkedLRU` tables for the longest previously demoted prefix (`>= 1024` tokens). Applies the same short-spill / long-affinity queue trade-off, preferring a deep SSD-parked match over a much shorter VRAM-hot match (`ssd > vram + short_spill_tokens`) or a busy worker's deep `>= 16384`-token parked prefix over a tiny `< 16384`-token free-slot match when within `--max-affinity-queue`.
   - **Priority 3 (`idle_lru`):** New sessions prefer a truly idle GPU (`load == 0`) with a free VRAM slot (fewest occupied slots first), and otherwise evict the oldest `lastActiveSeq` (LRU) idle GPU so recently active VRAM caches stay warm.
   - **Priority 4 (`least_loaded` & `failover`):** When all GPUs are busy, prefers workers with a free batch slot, then lowest queued depth behind active batch slots, then lowest effective load (`max(inFlight, remoteRunningSlots + remoteWaiting)`), tie-breaking by free VRAM slot and oldest `lastActiveSeq`.
3. **First-real-decode SSE promotion and per-host NVMe restore semaphores (`proxy.go`).**
   - `seppia serve` returns HTTP `200 text/event-stream` on queue admission before prefill starts. `seppia-router` inspects SSE frames in flight (`sseInspector`) and promotes prefixes into `vramSlots` only after the first real decode token arrives without an SSE error.
   - Idle `ssd_parked` restores with `>= 65,536` estimated tokens acquire per-host `ssdRestoreSems` (`--max-concurrent-ssd-restores`, default `2` per backend host) without holding `inFlight` while waiting, and release the semaphore once the first decode token streams. Distinct physical hosts restore concurrently without contending on each other's NVMe bandwidth.
4. **Bounded keep-alive pool, health hysteresis, stale-socket retry, and failover.**
   - Caps idle keep-alive sockets (`MaxIdleConns=32`, `MaxIdleConnsPerHost=4`, `IdleConnTimeout=3s`) so idle router connections cannot exhaust upstream `cpp-httplib` worker threads.
   - Polls `GET /health` every `--health-interval` (`1s`) with 2-strike hysteresis (`healthFailThreshold=2`) for transient HTTP/decode failures and immediate unhealthy marking on TCP dial connect refusals. Recovery from unhealthy to healthy automatically demotes stale `vramSlots` to `ssdParked` and purges volatile `RespOwnerLRU` entries.
   - Reused idle keep-alive sockets returning `io.EOF` or connection reset before execution (write failed or within `<250 ms` of `WroteRequest`, `staleConnRetryWindow`) receive a safe 1-shot fresh-connection retry on the same worker. Mid-execution crashes never replay or cascade to another GPU.
   - Connection dial errors mark the backend unhealthy immediately and fail over to remaining healthy workers (`RouteFailover`). Upstream HTTP `503` (worker queue full) marks the rejecting worker saturated and retries remaining healthy workers before surfacing `503`.
   - Every proxied inference response carries `X-Seppia-Worker: <name>` and `X-Seppia-Route: <reason>` headers.

---

## 2. Build, test, and verified benchmarks

Requires **Go 1.21+** (standard library only):

```bash
cd tools/seppia-router

# Static checks, race-detector test suite, and microbenchmarks
go vet ./...
go test -race -v ./...
go test -bench=. -benchmem ./...

# Build standalone binary
go build -trimpath -ldflags="-s -w" -o seppia-router .
```

### `[Static / Unit / Microbenchmark]` Go benchmark results (`0ac4f77`, `go test -race` PASS)

| Benchmark | Before | After (`0ac4f77`) | Speedup / alloc reduction |
| :--- | ---: | ---: | :--- |
| `BenchmarkFingerprintChatCodingPrompt` (120 KB coding prompt) | `3,684 us/op` (`9,877` allocs) | **`560 us/op`** (**`58`** allocs) | **`6.58x` faster**, **`170x` fewer allocs** |
| `BenchmarkSaveState` (compact `affinity.json`) | baseline | compact `json.Marshal` | **`1.84x` faster** |

### `[Real-Hardware Measurements]` 5-GPU all-`TP=1` cluster (`5x CMP 170HX 64GB`, `1M seal4`, `--max-batch 3`)

- **Single-agent warm multi-turn** (`3,455` prompt tokens, `vram_hot`): **`450.9 tok/s`** decode (`419.0 tok/s` e2e, **`43 ms`** TTFT).
- **15-agent simultaneous burst** (`5 GPUs x B=3`, `3,840` tokens, `0` errors, `15/15 vram_hot`, `3/3/3/3/3` balanced placement): **`2,141.8 tok/s`** cluster aggregate (`1.793 s` wall), **`152.8 tok/s`** median per agent, **`20 ms`** median TTFT, `0` `[seppia:perf:warn]` across all 5 GPUs.

---

## 3. CLI flags and configuration

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--listen ADDR` | `0.0.0.0:8099` | HTTP listen address (`host:port`). |
| `--backends LIST` | *(required)* | Comma-separated `name=url` worker list, e.g. `gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091`. |
| `--state-file PATH` | `""` (disabled) | Optional JSON file path to persist per-worker `ssd_parked` prefix affinity across router restarts (debounced `2 s` / `15 s` max-age atomic compact JSON `fsync` + `rename`). |
| `--short-spill-tokens N` | `8192` | Spill busy-affinity requests shorter than `N` estimated tokens to an idle GPU (`spill_short`). |
| `--long-affinity-tokens N` | `16384` | Minimum matched prefix estimated tokens required to wait on a busy affinity GPU (`vram_hot_wait` / `ssd_parked_wait`). |
| `--max-affinity-queue N` | `2` | Spill a saturated affinity GPU when queued requests behind active batch slots (`max(0, load - max_batch)`) `>= N` and another GPU is idle (`spill_busy`). |
| `--max-concurrent-ssd-restores N` | `2` | Maximum concurrent `>= 65,536` est-token idle `ssd_parked` restores **per backend host**. |
| `--max-body-mb N` | `256` | Maximum HTTP request body size in MiB (returns `413` when exceeded). |
| `--health-interval DUR` | `1s` | Backend `GET /health` polling interval. |
| `--request-timeout DUR` | `0` (unlimited) | Upstream response header / request timeout (`0` allows unbounded long-thinking streaming generations). |
| `--max-prefixes-per-worker N` | `2048` | Bounded LRU capacity of `ssd_parked` prefix hashes per worker. |
| `--max-response-owners N` | `2048` | Bounded LRU capacity of stateful OpenAI `/v1/responses` ID -> worker mappings. |

---

## 4. Proxied protocols, `/health`, and telemetry (`/v1/stats`)

### Inference and management routes

- `POST /v1/chat/completions`: OpenAI Chat Completions (streaming SSE and JSON).
- `POST /v1/responses`, `POST /v1/responses/input_tokens`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` (plus `/responses*` aliases): OpenAI Responses API with automatic `previous_response_id` worker pinning.
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (plus `/messages*` aliases): Anthropic Messages API.
- `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/logs`, `GET /`: Proxied to the first healthy worker with dial-error failover.

### `GET /health` cluster health snapshot

Returns HTTP `200` when `healthy_workers > 0` and HTTP `503` when all workers are down:

```json
{
  "status": "ok",
  "model": "qwen4-35b-a3b",
  "running": true,
  "waiting": 0,
  "max_queue": 80,
  "healthy_workers": 5,
  "total_workers": 5,
  "workers": [
    {
      "name": "gpu0",
      "url": "http://127.0.0.1:18090",
      "healthy": true,
      "model": "qwen4-35b-a3b",
      "running": true,
      "running_slots": 3,
      "max_batch": 3,
      "waiting": 0,
      "max_queue": 16,
      "in_flight": 3,
      "vram_hot_slots": 3,
      "vram_hot_prefixes": 21,
      "ssd_parked_prefixes": 82
    }
  ]
}
```

### `GET /v1/stats` aggregated cluster and router metrics

Concurrently fetches `/v1/stats` from every healthy `seppia serve` worker (`2s` timeout) and combines them with router affinity telemetry (`router` object):

- **`router.routes`:** Exact request counts per `RouteReason` (`vram_hot`, `vram_hot_wait`, `ssd_parked`, `ssd_parked_wait`, `spill_short`, `spill_busy`, `idle_lru`, `least_loaded`, `failover`, `resp_pin`).
- **`router.{vram_hit_rate, ssd_hit_rate, prefix_hit_rate, token_cache_hit_rate}`:** Request-level affinity hit ratios and actual token-level cache reuse (`cached_tokens_total / prompt_tokens_total` parsed directly from upstream usage payloads).
- **`router.{ssd_restores_total, ssd_restores_active, client_cancels, active_sessions, response_owners}`:** Live SSD restore semaphore occupancy, client disconnects, and session table sizes.
- **`workers.<name>`:** Full per-GPU `seppia serve` `/v1/stats` payload (VRAM, NVML power/temp, `active_slots`, `max_batch`, and `parking.{host,disk}` SSD endurance counters).

---

## 5. Multi-GPU `CMP 170HX` deployment example (`1M seal4`, `--max-batch 3`)

The example below launches three local `Qwen4-35B-A3B` `TP=1` workers (`--ctx 1048576 --max-batch 3`) on GPUs `0, 1, 2` and joins two remote workers on `<node-ip>` behind `seppia-router` on `0.0.0.0:8099`:

```bash
# 1. Start local per-GPU seppia serve workers on ports 18090..18092
#    (Repeat on remote host <node-ip> for gpu3..gpu4 on ports 18090..18091)
for i in 0 1 2; do
  port=$((18090 + i))
  mkdir -p "/data/seppia-kv/gpu${i}"
  seppia serve <MODEL_GGUF> \
    --device "$i" \
    --model-id qwen4-35b-a3b \
    --drafter dflash2 --drafter-path <DFLASH2_DIR> \
    --draft-tokens 7 \
    --quant kv=seal4 --ctx 1048576 \
    --max-batch 3 --prefill-chunk 2048 --prefill-slice 4096 \
    --kv-host-budget 24G \
    --kv-disk-dir "/data/seppia-kv/gpu${i}" --kv-disk-budget 50G \
    --min-park-tokens 4096 --min-park-delta-tokens 4096 \
    --append-system-file /etc/seppia/qwen4-cognitive-patch.txt \
    --max-queue 16 --request-timeout 0 --decode-idle-timeout 120 \
    --host 0.0.0.0 --port "$port" &
done

# 2. Start seppia-router on :8099 across all 5 TP=1 GPUs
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
```

Verify cluster health and routing headers:

```bash
curl -s http://127.0.0.1:8099/health | jq .
curl -s http://127.0.0.1:8099/v1/stats | jq .router
```
