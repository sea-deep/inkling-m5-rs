# `inkling-m5-rs` — High-Throughput Rust Runtime & Pi Coding Harness for Inkling 2 Mini on 16 GB Apple Silicon (M5)

**36.34 tok/s short-context · 31.65 tok/s fanless sustained · 22.45 tok/s at 8K with 0 swapouts · 100% 16K needle recall**

A native Rust (`axum` + `tokio`) OpenAI & Anthropic API server, macOS hardware telemetry probe, fail-safe interactive installer, **Pi (`@earendil-works/pi-coding-agent`)** configurator, and reproducible benchmark suite for **Thinking Machines Lab's `Inkling-2-Mini`** quantized with **`LookAtMyQuant` M5 Metal 4 (`mpp::tensor_ops::matmul2d`) Neural Accelerators** and a distilled **4-bit `DSpark` MTP speculative drafter**.

Designed specifically around the thermal and memory boundaries of a **fanless 16 GB MacBook Air M5** (`Mac17,3`), without touching `sudo sysctl iogpu.wired_limit_mb` or closing your desktop apps.

---

## Quickstart

```bash
git clone https://github.com/sea-deep/inkling-m5-rs.git
cd inkling-m5-rs
./install.sh
```

`./install.sh` checks for Rosetta 2, builds the optimized ARM64 Rust release binary, repairs or reuses your ARM64 `.venv` (`uv` + `lookatmyquant`), verifies or downloads the `5.4GB` model + `mtp_4bit_5p4gb_v2.safetensors` drafter in `~/.cache/huggingface/hub`, resolves port collisions automatically, installs a macOS `launchd` background service if desired, and installs/wires **Pi** (`inkling pi`) with switchable `16K`, `32K`, `64K`, and `128K` context profiles.

> **Why Pi instead of heavy IDE harnesses?** Mainstream harnesses dump ~24,000 tokens of built-in tool schemas and skill descriptions on Turn 1 (~2–3 minutes just to prefill on a 16 GB laptop). **Pi** uses a ~1,000-token system prompt and 4 core coding tools (`read`, `bash`, `edit`, `write`), yielding fast first-token latency and multi-turn prefix caching on Apple M5.

---

## Architecture: Why Rust Gateway + Persistent MLX GPU Worker?

Apple MLX does not currently expose a first-class native Rust binding with Metal 4 `mpp::tensor_ops::matmul2d`, `SpecEvolve` M5 kernels, and continuous-batch `DSpark` paged KV pooling. Rewriting HTTP parsing, SSE framing, OpenAI/Anthropic/Responses schema translation, Inkling token-ID state-machine parsing, agent repetition guards, CLI, installer, benchmarks, and Darwin kernel telemetry in **Rust** eliminates Python GIL contention on the HTTP plane while keeping M5 Metal 4 GPU kernels hot inside a single persistent Python/MLX worker over a **Unix Domain Socket (`AF_UNIX`)**.

```mermaid
flowchart LR
  subgraph Clients["Local Agents & Clients"]
    PI["Pi Coding Agent<br/>(~1K-token harness · inkling pi)"]
    SDK["OpenAI / Anthropic SDKs<br/>(/v1/chat/completions, /v1/messages)"]
    CLI["inkling chat / bench"]
  end

  subgraph Rust["inkling (Rust · Tokio + Axum · Objective-C FFI)"]
    API["HTTP Router (:8080)<br/>/v1/chat/completions<br/>/v1/responses · /v1/messages"]
    XFORM["Schema Translator &<br/>Tool-Loop Repetition Guard"]
    FSM["OutputParser Token FSM<br/>thinking · text · tool_json"]
    TELEM["Darwin Telemetry FFI<br/>sysctl · host_statistics64 · NSProcessInfo"]
    UDS["NDJSON IPC Multiplexer<br/>(/tmp/inkling-m5-*.sock)"]
  end

  subgraph Worker["worker/inkling_worker.py (Single-Thread-Affine MLX)"]
    SCHED["ContinuousBatchScheduler<br/>(auto_start=False · prefill_step=512)"]
    KV["PagedInklingPool<br/>(4-bit RHT-128 Global KV)"]
    GPU["Apple M5 Metal 4 GPU<br/>mpp::tensor_ops + DSpark-4"]
  end

  Clients --> API
  API --> XFORM --> UDS
  UDS <-->|"Newline-delimited JSON<br/>[tid, utf8_piece] batches"| SCHED
  SCHED --> KV --> GPU
  UDS --> FSM --> API
  TELEM -.->|"thermalState · swapouts"| API
```

---

## Measured Benchmarks & Visual Receipts

All graphs below render natively in GitHub Flavored Markdown via Mermaid **`xychart-beta`** (light/dark adaptive, zero text clipping) backed by exact JSON receipts in [`bench/results/`](bench/results/) on an un-tweaked **MacBook Air M5 (`Mac17,3`, 16 GB unified memory, macOS 27.2.1, `iogpu.wired_limit_mb=0`)**. Offline wide-margin SVG exports can also be generated into [`assets/`](assets/) via [`scripts/generate_charts.py`](scripts/generate_charts.py).

### 1. Rust (`inkling serve`) vs Python (`lamq serve`) Live API Throughput

```mermaid
xychart-beta horizontal
    title "Live SSE Streaming Throughput (256 tokens, MacBook Air M5)"
    x-axis ["Python HTTP (lamq serve)", "Rust Axum + UDS (AB)", "Rust Axum + UDS (warm_code_256)", "Rust Eval (merge_intervals)"]
    y-axis "Decode Speed (tok/s)" 0 --> 35
    bar [14.00, 27.62, 29.71, 30.03]
```

| Metric (256-token SSE coding/systems prompt, `fair (1)` thermal state) | Rust (`inkling serve`) | Python (`lamq serve`) |
|---|---:|---:|
| **End-to-end stream decode** | **27.62 tok/s** (29.71–30.03 tok/s in `inkling bench`) | 14.00 tok/s |
| **Total wall time (256 completion tokens)** | **9.80 s** | 18.29 s |
| **First-delta timing note** | **0.529 s** (measured on token 1) | 0.002 s* (empty `role` SSE frame emitted before prefill) |

### 2. Speculative Decoding (`DSpark` 4-Bit Drafter) vs Serial Baseline (`5.4GB`)

```mermaid
xychart-beta horizontal
    title "Speculative Decoding vs Serial Decode (5.4GB + mtp_4bit_5p4gb_v2)"
    x-axis ["DSpark Fixed-6 (cool)", "DSpark Adaptive+Ngram", "DSpark Adaptive 6-8", "DSpark Tree 3-1 (fair)", "Serial Baseline (cool)", "DSpark Fixed-4 (hot fair)", "DSpark Fixed-8 (cool)", "DSpark Fixed-6 (hot fair)", "Cold Shader Compile"]
    y-axis "Generation Speed (tok/s)" 0 --> 40
    bar [36.34, 36.16, 36.13, 33.54, 32.03, 31.65, 30.43, 27.52, 23.45]
```

| Configuration (`5.4GB`, `LAMQ_GLOBAL_KV=fp16`) | TTFT (s) | Decode (tok/s) | Tokens / Check | Peak MLX (GB) | Swapins / Swapouts | Thermal State |
|---|---:|---:|---:|---:|---:|---|
| Cold first run (Metal shader compile) | 6.286 | 23.45 | 2.95 | 6.678 | 12 / 13,240 | `nominal (0)` |
| Serial baseline (no drafter) | 0.320 | 32.03 | — | 6.512 | 12 / 0 | `nominal (0)` |
| DSpark adaptive (6–8) | 0.338 | 36.13 | 2.95 | 6.506 | 0 / 0 | `nominal (0)` |
| DSpark adaptive + N-gram | 0.342 | 36.16 | 2.95 | 6.506 | 40 / 0 | `nominal (0)` |
| **DSpark fixed block-6 (`TRIM_BLEN=1`)** | **0.334** | **36.34** | 2.81 | **6.506** | **4 / 0** | `nominal (0)` |
| DSpark fixed block-8 | 0.325 | 30.43 | 2.91 | 6.506 | 0 / 0 | `nominal (0)` |
| DSpark tree `3-1` | 0.343 | 33.54 | 2.44 | 6.506 | 0 / 0 | `fair (1)` |
| **DSpark fixed block-4 (`TRIM_BLEN=1`, hot)** | 0.338 | **31.65** | 2.37 | 6.506 | **0 / 0** | `fair (1)` |

### 3. The 16 GB Live Desktop Memory & Swap Wall (`5.4GB` vs `8.9GB`)

```mermaid
xychart-beta horizontal
    title "Peak MLX Memory on Active 16 GB Desktop (Lower = More Swap Headroom)"
    x-axis ["5.4GB Short DSpark", "5.4GB 4K (q4 KV)", "5.4GB 16K (q4 KV)", "5.4GB 8K (q4 KV)", "8.9GB Short (cool)", "8.9GB 4K (fp8 thrash)"]
    y-axis "Peak MLX GPU Memory (GB)" 0 --> 12
    bar [6.51, 7.52, 7.76, 7.95, 10.00, 10.18]
```

Testing `8.9GB` on an actual working MacBook Air (`~6.8–7.9 GB` free physical RAM after macOS, Spotlight, browser, and editor buffers) revealed why "9 GB fits in 16 GB" estimates break under real workloads: wiring `8.834 GB` weights leaves virtually zero headroom for KV caches and Metal command buffers, triggering **387,675 swapins / 189,100 swapouts** and dropping 4K `fp8` warmup decode to **1.78 tok/s**. Switching to `5.4GB` (`5.336 GB` active) eliminates swapouts completely through 8K context.

### 4. Global KV Cache Quantization Across 4K, 8K, and 16K Contexts

```mermaid
xychart-beta
    title "Long-Context Decode Speed: q4 RHT-128 (top) vs fp8 vs fp16 (bottom)"
    x-axis ["4K (4,099 tok)", "8K (8,194 tok)", "16K (16,387 tok)"]
    y-axis "Decode Speed (tok/s)" 0 --> 25
    line [15.10, 22.45, 14.56]
    line [12.91, 17.57, 12.42]
    line [14.22, 17.59, 10.40]
```
*Series order top-to-bottom at 8K/16K: **Line 1** `q4` 4-bit RHT-128 (`15.10 -> 22.45 -> 14.56 tok/s`, **0 swapouts** through 8K) · **Line 2** `fp8` E4M3 (`12.91 -> 17.57 -> 12.42`) · **Line 3** `fp16` (`14.22 -> 17.59 -> 10.40`).*

| Global KV Mode | Context | Chunk | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | MLX Peak (GB) | Swapins / Swapouts | 100% Needle (`DELTA-9173`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fp16` | 4K | 256 | 21.63 | 189.5 | 14.22 | 7.677 | 1,270 / 14,680 | PASS |
| `fp16` | 8K | 256 | 42.60 | 192.4 | 17.59 | 7.923 | 11,605 / 96,688 | *(hit thinking cap)* |
| `fp16` | 16K | 256 | 98.53 | 166.6 | 10.40 | 8.419 | 100,429 / 96,644 | PASS |
| `fp8` | 4K | 256 | 21.81 | 187.9 | 12.91 | 7.563 | 839 / **0** | PASS |
| `fp8` | 8K | 512 | 50.28 | 163.0 | 17.57 | 8.053 | 13,865 / **0** | PASS |
| `fp8` | 16K | 256 | 126.71 | 129.3 | 12.42 | 7.953 | 242,625 / 280,032 | PASS |
| **`q4` (4-bit RHT-128)** | **4K** | 256 | 23.93 | 171.3 | 15.10 | **7.519** | 12,141 / **0** | **PASS** |
| **`q4` (4-bit RHT-128)** | **8K** | 512 | **47.34** | **173.1** | **22.45** | **7.954** | 13,871 / **0** | **PASS** |
| **`q4` (4-bit RHT-128)** | **16K** | 256 | 137.71 | 119.0 | **14.56** | **7.756** | 396,734 / 444,878 | **PASS** |
| `lm4_2` (2-bit residual) | 4K | 256 | 24.66 | 166.2 | 13.06 | 7.502 | 4,064 / **0** | PASS |

Because Inkling 2 Mini uses a **5:1 hybrid attention ratio** (20 local `1024`-token sliding-window layers + only 4 physical global attention layers), 4-bit Randomized Hadamard Transform (`LAMQ_GLOBAL_KV=q4`) slashes global KV RAM enough to keep `0` swapouts through 8K and beat `fp8`/`fp16` on decode throughput (`+27.8%` at 8K) without losing exact needle recall at 16K.

### 5. Prefill Chunk Optimization (Why `--prefill-chunk -1` Hurts on 16 GB)

```mermaid
xychart-beta
    title "4K Prefill Chunk Sweep: Prefill tok/s (Bars) vs Decode tok/s"
    x-axis ["chunk 256 (0 swap)", "chunk 512 (0 swap)", "chunk 1024 (50K swap)", "auto -1 (52K swap)"]
    y-axis "Prefill Speed (tok/s)" 0 --> 260
    bar [210.9, 238.4, 215.9, 176.6]
```

| `--prefill-chunk` | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | MLX Peak (GB) | Swapins / Swapouts |
|---:|---:|---:|---:|---:|---:|
| `256` | 19.44 | 210.9 | **23.74** | **7.563** | 1,961 / **0** |
| **`512`** | **17.20** | **238.4** | 21.02 | 7.919 | 161 / **0** |
| `1024` | 18.99 | 215.9 | 16.94 | 8.245 | 32,489 / 50,296 |
| `-1` (auto) | 23.27 | 176.6 | 10.71 | 9.110 | 28,802 / 52,076 |

`lamq`'s automatic chunk heuristic (`-1`) sizes intermediate Metal prefill buffers for larger unified memory pools, peaking at **9.110 GB** on 4K context (`52,076` swapouts, `10.71 tok/s` decode). Explicitly setting **`--prefill-step 512`** (serving default) or **`256`** hits **238.4 tok/s** M5 MPP prefill with **0 swapouts** and **`7.56–7.92 GB`** peak memory.

### 6. Fanless Thermal Equilibrium & Coding Accuracy (`8 × 384` Sustained)

```mermaid
xychart-beta
    title "Fanless MacBook Air M5 Sustained Decode (8 x 384 Tokens, thermalState = fair)"
    x-axis ["Turn 1", "Turn 2", "Turn 3", "Turn 4", "Turn 5", "Turn 6", "Turn 7", "Turn 8"]
    y-axis "Decode Speed (tok/s)" 0 --> 18
    bar [13.29, 13.76, 14.28, 12.05, 12.69, 11.74, 12.23, 12.02]
    line [13.29, 13.76, 14.28, 12.05, 12.69, 11.74, 12.23, 12.02]
```

Under 30+ minutes of cumulative heat soak with macOS `NSProcessInfo.thermalState = fair (1)`:
- **Peak MLX memory stays pinned at `6.471 GB`** after turn 1, with **`0` swapouts on 7 of 8 turns**.
- Throughput settles gracefully from **`14.28 tok/s`** to **`11.74–12.69 tok/s`** without OOM or swap death-spirals.
- **Rust API Eval Suite (`inkling bench`):** `4/4` passed in [`bench/results/latest_rust_bench.json`](bench/results/latest_rust_bench.json) (`code_lru_cache` at **50.47 tok/s**, `code_merge_intervals` at **49.39 tok/s** with `0` swapouts, and `prefix_cached_256` reusing **512** cached tokens out of `546` prompt tokens). Across the broader Python 5-task eval (`results_5p4gb_eval_q4.json`), `3/3` coding tasks and logic passed; multi-step arithmetic `math_train` missed (`124` vs `74.4`, `4/5` total) under the 960-token thinking cap.

---

## Eight Engineering Insights Discovered Building This Stack

1. **OSX `pmset -g therm` Is Silent on M5; Read `NSProcessInfo.thermalState` via Cached ObjC FFI + Mach `host_statistics64`.**
   On Apple Silicon M5 (`macOS 27.2.1`), `pmset -g therm` reports `"No thermal warning level has been recorded"` even while clocks actively throttle under sustained load. [`src/telemetry.rs`](src/telemetry.rs) resolves `NSProcessInfo` + `sel_registerName("thermalState")` once in a `OnceLock` and calls `host_statistics64(mach_host_self(), HOST_VM_INFO64, ...)` alongside `sysctl`, eliminating subprocess `vm_stat` spawns and repeated `dlopen` lookups on `/health`.
2. **MLX Stream Handles Are Thread-Affine (`There is no Stream(cpu, 1) in current thread`).**
   Calling `Runtime.load(...)` on the main thread and starting `ContinuousBatchScheduler(..., auto_start=True)` on a second thread triggers MLX CPU stream errors during batched decode. [`worker/inkling_worker.py`](worker/inkling_worker.py) pins `Runtime.load` and `scheduler.run_forever()` (`auto_start=False`) to one dedicated `ThreadPoolExecutor(max_workers=1)` thread, keeping all Metal/CPU ops thread-affine while Rust handles network concurrency.
3. **`LAMQ_DRAFTER_TRIM_BLEN=1` + `dspark_draft_len=4` Wins Once the Chassis Warms Up.**
   Trimming drafter blocks yields **+12.9% to +13.9%** speedup (`27.52` vs `24.38 tok/s` at `dlen=6`), and dropping draft length from `6` to `4` outperforms longer blocks once fanless thermal throttling begins (`31.65 tok/s` vs `27.52 tok/s` at `fair (1)`).
4. **Never Force `mx.set_cache_limit(256MB)` + `mx.clear_cache()` Between Turns.**
   Micro-managing MLX's Metal allocator pool forces repeated shader buffer reallocation and kernel page faults on every request, dropping warm throughput sharply. Leave MLX's default buffer cache active.
5. **`HF_HUB_CACHE` Orphaned `.incomplete` Blobs Fool Naive Cache Checks.**
   Hugging Face CLI retries sometimes leave stale `*.incomplete` files in `blobs/` even after a later download completes every symlink in `snapshots/<rev>/`. [`src/hf.rs`](src/hf.rs) verifies every required weight file via resolved `fs::metadata` symlinks inside the snapshot instead of scanning `blobs/` alone, avoiding redundant 5.1 GB re-downloads.
6. **`512` Prefill Quantum > Auto (`-1`) on 16 GB.**
   Pinning `--prefill-step 512` (or `256` at 16K) keeps Metal intermediate tensors inside remaining RAM headroom instead of pushing pageouts onto NVMe swap.
7. **Think-Budget Calibration, Early Usage Metadata & Clean `SIGTERM` Worker Teardown.**
   Inkling 2 Mini is trained as a looped reasoning model; unbounded thinking can consume small `max_tokens` budgets (`32–128`) before emitting final text or `tool_calls`. [`worker/inkling_worker.py`](worker/inkling_worker.py) maps `EFFORT_THINKING_CAPS` directly into `ContinuousBatchScheduler` (`none=0`, `minimal=128`, `low=384`, `medium=960`, `high=2048`, `xhigh=3072`, `max=4096`) with automatic answer-headroom reservation, emits exact `prompt_tokens` and `cached_tokens` via `WorkerEvent::Meta` (including on Anthropic SSE `message_start`), exposes CPU-only HF tokenization on `/v1/messages/count_tokens`, and pairs Rust `SIGINT`+`SIGTERM` handling with a parent-PID watchdog so stopping a service releases the `6.6 GB` GPU worker in under 1 second.
8. **Tiny-Model Reliability Guardrails: Prefix-Safe Auto-Fit, Tool JSON Repair, Near-Greedy DSpark & Loop Breakers.**
   - **Prefix-Safe Context Overflow Fitting:** Drops oldest non-system exchange groups atomically (keeping leading `system` prompts untouched for `PagedInklingPool` KV reuse) instead of breaking client compaction on `16K` tiers (opt out via `"strict_context": true`).
   - **Tool & Structured Output Hygiene:** Sorts declared tools deterministically for KV cache stability, injects tail-only `response_format` (`json_object` / `json_schema`) and `tool_choice: "required"` directives, repairs minor trailing commas / unclosed braces / fenced JSON in [`src/parser.rs`](src/parser.rs), and snaps near-greedy tool/JSON temperatures (`<= 0.25`) to `0.0` so DSpark 4-bit speculative verification stays enabled.
   - **Telemetry Admission Gate & Loop Guards:** Serializes GPU admission under active macOS memory pressure or critical thermal load via [`src/worker.rs`](src/worker.rs), breaks 3-repeat / alternating `A-B-A-B` tool streaks in [`src/api_types.rs`](src/api_types.rs), and cancels degenerate intra-generation repetition loops early with `RepeatLoopGuard`.

---

## Ecosystem Comparison (Verified Candidates for 16 GB Apple Silicon)

| Candidate / Quantization | Runtime / Engine | Disk / Peak RAM | M5 `mpp` / Speculative Support | Quality & Fidelity | 16 GB Reality Check |
|---|---|---|---|---|---|
| **`Inkling-2-Mini-LookAtMyQuant-5.4GB`** + `mtp_4bit_5p4gb_v2` **(Selected)** | `lookatmyquant` (`lamq`) + **`inkling-m5-rs`** | **5.1 GiB** + 171 MiB (**6.47–7.95 GB**) | **Yes (`mpp::tensor_ops` + 4-bit DSpark + `q4` RHT-128 KV)** | 3/3 coding evals pass, 100% 16K needle, 4/5 suite | **0 swapouts** through 8K on active 16 GB desktop |
| **`Inkling-2-Mini-LookAtMyQuant-8.9GB`** + `mtp_4bit_8p9gb_v2` | `lookatmyquant` | 8.88 GB + 0.18 GB (**10.0–10.18 GB**) | Same M5 MPP + 4-bit DSpark stack | **96.5% GSM8K**, **94.5% HumanEval**, 0.0278 KL | Thrashing on live 16 GB desktop at 4K+ (`1.78 tok/s`); best for **>=24 GB** Macs |
| `Techguardai/Inkling-2-Mini-TG-MLX` | `Nuemac` / `oMLX` 0.8.2+ | **11.84 GB** (incl. vision) | No DSpark MTP (copy-drafting) | 94.2% top-1, 0.041 KL | Requires **`sudo sysctl iogpu.wired_limit_mb=14500`** |
| `mlx-community/Inkling-2-Mini-oQ2.5e-mtp` | `oMLX` PR `#5793` | 11.57 GB | PR-stage M5 NAX + BF16 DSpark | 65.7% 6-bench mean, 0.099 KL | Multi-turn leak `#5539` & FP16 overflow `#5493` open at eval time |
| `LocallyInferred/Inkling-2-Mini-MLX-3.1bpw-DWQ` | `mlx-lm` PR `#2086` | 10.26 GB | No DSpark MTP, no M5 SpecEvolve | 87.29% top-1, 0.1835 KL | Unmerged PR, higher KL, slower serial decode |
| `netprojects/Inkling-2-Mini-LayerFit-2bit/2.5bit` | `mlx-vlm` PR `#2778` | 10.16 / 11.44 GB (**17–18 GB 8K peak**) | DSpark + 2-bit vision | 90.2–91.0% top-1 | Exceeds 16 GB RAM at 8K without heavy swap |
| `Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed` | `MTPLX` 2.13.x | 16.02 GB | Custom Metal + MTP | N/A on 16 GB | Too large for 16 GB Macs |
| `ISTA-DASLab` / `unsloth` GGUF | `llama.cpp` | 9–14 GB | No Metal 4 `mpp` / no DSpark | Strong Q3/IQ3 | 3–10x slower prefill (~68 vs 238 tok/s) |

---

## Fail-Safe Interactive Installer & Pi Harness Setup

Both `./install.sh` (zero prerequisites) and `inkling install` are engineered like `rustc` diagnostics—detecting system faults upfront, explaining them with `error[E00xx]` / `note:` / `help:`, backing up configs atomically, and never failing mid-flight:

- **Rosetta 2 Guard:** Detects `sysctl.proc_translated == 1` and re-execs natively under `arch -arm64`.
- **Hardware & Thermal Preflight:** Adapts cleanly across M5 (Metal 4 MPP), M1–M4 (standard MLX Metal fallback), 16 GB (defaults to `5.4GB` + `q4` KV), and 24+ GB (`8.9GB` option).
- **Disk & Cache Intelligence:** Checks `statvfs` free GiB before downloading; reuses completed HF snapshots cleanly even when stale `.incomplete` blobs exist.
- **Port Collision Auto-Resolution:** Probes TCP bind availability + `lsof` owner; reuses an already-healthy `inkling-m5-rs` instance or selects the next open port automatically.
- **Pi Harness Auto-Config:** Installs `@earendil-works/pi-coding-agent` (`pi`) if missing and atomically merges `providers["inkling-local"]` into `~/.pi/agent/models.json` with backup and compatibility flags (`supportsDeveloperRole: false`, `thinkingFormat: "reasoning_effort"`).
- **Multi-Context Profiles (`16k`, `32k`, `64k`, `128k`):** `PagedInklingPool` allocates Q4 KV blocks lazily per token, so serving up to `128K` costs zero idle RAM while letting Pi `/model` (`Ctrl+P`) or OpenAI clients pick `inkling-2-mini-16k`, `-32k`, `-64k`, or `-128k` on demand.

### CLI Commands

```bash
# 1. Interactive fail-safe setup + context preset (16K/32K/64K/128K) + Pi harness
inkling install
inkling install --dry-run
inkling install --yes --context 64k

# 2. Check Apple M5 hardware, Metal 4 MPP, swap, thermalState, and HF paths
inkling doctor

# 3. Start OpenAI (/v1/chat/completions, /v1/responses) + Anthropic (/v1/messages) API
inkling --kv q4 serve --port 8080 --context 64k --prefill-step 256 --dspark-draft-len 4 --reasoning-effort low

# 4. Launch Pi (~1K-token harness built for small/local models)
inkling pi --dir ~/code/my-project

# 5. Interactive terminal REPL (automatically reuses running daemon to avoid double RAM)
inkling chat

# 6. Reproducible API + coding/logic eval benchmark
inkling bench --out bench/results/latest_rust_bench.json

# 7. Manage background macOS LaunchAgent service (~/Library/LaunchAgents/dev.inkling.m5.plist)
inkling service status
inkling service logs -n 60
inkling service stop
inkling service start
```

### API Examples (`curl`, Pi, SDKs)

**OpenAI Chat Completions (`/v1/chat/completions`):**
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "reasoning_effort": "low",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}]
  }'
```

**Anthropic Messages API (`/v1/messages`):**
```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: local" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"inkling-2-mini","max_tokens":512,"messages":[{"role":"user","content":"Explain M5 MPP."}]}'
```

**OpenAI Responses API (`/v1/responses`):**
```bash
curl http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","input":"Summarize KV cache RHT-128 quantization.","stream":true}'
```

---

## Reproducing Charts & Benchmarks

```bash
# Re-run unit tests (token FSM, Darwin FFI telemetry, Pi models.json merge, port prober)
cargo test

# Run live Rust API + coding/logic benchmark against a running server or auto-spawned worker
inkling bench --out bench/results/latest_rust_bench.json

# Regenerate all 6 SVG figures under assets/
.venv/bin/python scripts/generate_charts.py
```

Raw experimental receipts live in [`bench/results/`](bench/results/) (`results_5p4gb_spec.json`, `results_5p4gb_dlen_sweep.json`, `results_5p4gb_chunk_needle.json`, `results_5p4gb_ctx_*.json`, `results_5p4gb_needle_*.json`, `results_5p4gb_sustained_q4.json`, `results_5p4gb_eval_q4.json`, `results_spec_fp16.json`, `latest_rust_bench.json`, `latest_api_ab.json`).

---

## License & Credits

- **License:** [Apache License 2.0](LICENSE)
- **Full Attributions & Upstream URLs:** See [NOTICE](NOTICE)
  - **Thinking Machines Lab** (`thinkingmachines/Inkling-2-Mini`, Apache-2.0) — base hybrid looped MoE architecture & DSpark MTP head.
  - **ShinMegamiBoson (`LookAtMyQuant`)** (`ShinMegamiBoson/lookatmyquant`, MIT) — M5 Metal 4 `mpp::tensor_ops` / `SpecEvolve` kernels, 4 KB SRAM trellis packing, `4-bit RHT-128` global KV cache, and distilled 4-bit DSpark drafters.
  - **Apple Machine Learning Research** (`ml-explore/mlx`, MIT) — Apple Silicon array framework & unified memory Metal runtime.
  - **Community Benchmarks & Explorations:** `oMLX` (`jundot/omlx`), `Nuemac` (`TechGuardCoders/nuemac`), `MTPLX` (`youssofal/MTPLX`), `inkling2-mlx` (`internet-projects/inkling2-mlx`), `LocallyInferred` DWQ, `TechGuard` TG-MLX, and `Omko` AppleSilicon MLX.
