# Kimi-K3.1-Pro (2.8T / 104B Active, EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, TP=2)

**Run the full 93-layer 2.8-trillion-parameter `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` Mixture-of-Experts model (896 routed experts/layer, top-16 + shared expert, 70 KDA + 23 MLA/DSA sparse layers) natively across a 512 GB + 256 GB M5 Ultra Mac Studio pair (`TP=2` over 4× Thunderbolt 5 RDMA) with lossless Rank-0 local [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative decoding, TP=2 exact prefix caching, and Apple M5 `simdgroup_bfloat8x8` MMA prefill in TensorFold's native Metal engine — up to `36.22 tok/s` refactor, `32.87 tok/s` Python codegen, `25.10 tok/s` reasoning, `24.54–31.0 tok/s` prose/agent decode, `84.3 tok/s` cold prefill (`2.43×` vs `v1.1` on 13.9K agent prompts), `0.95–3.19 s` cached Turn 2+ / `/new` TTFT (`99.8%` prefix hit), and `6.2 s` warm load time.**

Prebuilt zero-build macOS ARM64 binaries (`tensorfold-native` **1.4.0**, `tf-k3-pair-test`, `tf-k3-exlr8-check`) are attached in Release [`v1.3`](https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark/releases/tag/v1.3) (rebased onto upstream **TensorFold `v1.4.0`** with full Qwen4-35B-A3B, DeepSeek-V4.1, Gemma 4, Inkling 2 EXL3, and Metal/API updates) so you can serve immediately without installing Zig or Xcode.

---

## Verified Live OpenAI API Server Benchmarks (`tensorfold-native` `1.4.0` / recipe `v1.3`, 93 Layers, Asymmetric `512 GB + 256 GB` TP=2)

**Hardware**: Mac A (`512 GB` M5 Ultra, Rank 0: `16/24` routed halves + `3.22 GiB` local Q8-backbone/Q4-head DSpark drafter) + Mac B (`256 GB` M5 Ultra, Rank 1: `8/24` routed halves + `48`-half K2.0 shared expert), bonded over **4× Thunderbolt 5 RDMA (`mcdma-fabric`)**.  
**Checkpoints**: [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (EXLR8 v4 `pmul1x-f16`, K1.5 routed + K2.0 shared, quantized Q4/Q8 dense) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (5L Qwen3 GQA + Markov rank-512 + confidence head, Rank 0 only).

### Long-Context Agent & Prefix-Cache Benchmarks (`v1.2` vs `v1.1`, `CTX=131072`, `--prompt-cache-gib 12`)

Tested live through Hermes Agent (`13,859`-token initial prompt injection: system prompt + skills catalog + 19 tool definitions):

| Scenario | Prompt Tokens | Prefix Hit | `v1.1` TTFT / Prefill | **`v1.2` TTFT / Prefill** | **`v1.2` Decode** | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Cold Turn 1 (13.9K Hermes prompt injection)** | 13,859 | `0%` | `400.14 s` (`35.9 tok/s`) | **`164.36 s` (`84.3 tok/s`, `2.43×`)** | **`31.0 tok/s`** | One-time cold prefill of Hermes's ~13.9K injected prompt; zero `PairLinkFailed` / `503` |
| **Cached Turn 2+ (multi-turn)** | 13,906 | **`99.8%`** (`13,881 / 13,906`) | `~390–400 s` (no cache) | **`1.92 s`** (`~203×` faster; `1.92–3.19 s`) | **`24.2–27.8 tok/s`** | Synchronized Rank 0 + Rank 1 KDA/MLA + DSpark ring snapshot restore |
| **Fresh `/new` Session (same system+tools)** | 13,858 | **`99.8%`** (`13,830 / 13,858`) | `~390–400 s` (no cache) | **`0.95 s` compute TTFT** | **`28.5 tok/s`** | Byte-identical system+tools prefix hits immediately across new sessions |

> [!NOTE]
> **Why Turn 1 is slow in Hermes (and why Turn 2+ is `1.9 s`):** Even if you only type `"hello"`, Hermes injects `~13.9K` tokens of system instructions, `<available_skills>`, and 19 JSON tool schemas on Turn 1. Prefilling all `13,859` tokens cold once per server boot takes `~164 s` (`84.3 tok/s` — `2.43×` faster than `v1.1`). From **Turn 2 onward** (and on every `/new` session), Kimi's TP=2 prefix cache reuses `99.8%` of that injected prompt, dropping TTFT to **`1.92 s` (`~203×` faster than before)**. Short direct prompts without agent injection take only `1.5–3.7 s` even cold. See [Section 5](#5-optional-fast-cold-turn-1-for-hermes--agent-harnesses) below to optionally trim or pre-warm Turn 1.

*5-Layer `rows=512` Metal Micro-Profile (`tf-k3-exlr8-check`, MMA vs `v1.1` scalar)*: `routed_gu` **`2.46×`** (`197.6 → 80.30 ms`), `routed_down` **`3.05×`** (`122.8 → 40.25 ms`), `shared K2` **`4.35×`** (`130.4 → 29.99 ms`). Numerical accuracy (`MMA 20-row` vs `1-row` step-by-step, 2L): `cos = 0.999978`, `max_abs = 0.0625`, `argmax` exact match.

### End-to-End 6-Test Suite (`kimi/bench_kimi_server.py`) — Decode & Accuracy

| Benchmark | Prompt | Prefill / TTFT (`v1.1`) | Output | `v1.0` Decode | **`v1.1` / `v1.2` Decode** | Accepted / Drafted | Avg Tokens / Round | Quality |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **Plain Decode (no drafts)** | — | — | — | `17.90 tok/s` | **`18.62 tok/s`** (`51.5 ms` GPU) | — | `1.00` | Up from `11.62 tok/s` baseline |
| **1. Factual Prose (no-think)** | 56 tok | `3.50 s` cold (`16.0 t/s`) | 95 tok | `19.16 tok/s` | **`24.54 tok/s`** (`40.8 ms/tok`, **`+28.1%`**) | `56 / 77` (`72.7%`) | `2.44` | Exact (`Paris`, `1591`, 3-sent prose) |
| **2. Math & Reasoning (think)** | 139 tok | `3.73 s` (`37.2 t/s`) | 220 tok | `21.98 tok/s` | **`25.10 tok/s`** (`39.9 ms/tok`, **`+14.2%`**) | `157 / 265` (`59.2%`) | `3.55` | Exact (`4 hours`, `360 km`) |
| **3. Python Codegen (no-think)** | 55 tok | `1.56 s` warm (`35.2 t/s`) | 260 tok | `28.62 tok/s` | **`32.87 tok/s`** (`30.4 ms/tok`, **`+14.8%`**) | `213 / 278` (`76.6%`) | `5.65` | Complete `LRUCache` + `Node` |
| **4. Copy-Heavy Code Refactor** | 261 tok | `6.75 s` (`38.7 t/s`) | 280 tok | `32.90 tok/s` | **`36.22 tok/s`** (`27.6 ms/tok`, **`+10.1%`**) | `235 / 278` (`84.5%`) | `6.36` | Complete `RingBuffer(Generic[T])` |
| **5. 1.3K Dense MLA + Needle** | 1,283 tok | `33.20 s` (`38.6 t/s`) | 21 tok | `14.67 tok/s` | **`22.28 tok/s`** (`44.9 ms/tok`, **`+51.9%`**) | `17 / 30` (`56.7%`) | `4.20` | Exact `ORION-7492-COBALT` |
| **6. 4.25K DSA Sparse + Needle** | 4,249 tok | `109.41 s` (`38.8 t/s`) | 68 tok | `16.99 tok/s` | **`21.39 tok/s`** (`46.8 ms/tok`, **`+25.9%`**) | `43 / 74` (`58.1%`) | `2.62` | Exact `HELIOS-9183-QUARTZ` |

*Note*: On `tf-k3-pair-test`, the same Factual Prose prompt reaches **`26.31 tok/s`** adaptive (`AL=2.82`, up to `42.6 tok/s` on 7-token accepted blocks; fixed `D=7` `AL=2.97`, matching official Inferact Writing/Humanities acceptance lengths).

### Memory Footprint & Startup (`memguard.py` Verified, `CTX=131072`)

| Node | Role | Wired Weights | Reclaimable Headroom (All 896 Experts Wired) | Swap Used | Warm Load Time |
|---|---|---|---:|---:|---:|
| **Mac A (512 GB M5 Ultra)** | Rank 0 (`halves 0..16`, no shared, + DSpark Q8/Q4) | `14.1 GiB` dense + `318.6 GiB` routed + `3.22 GiB` DSpark | **`173–305 GiB`** | `0.3 GiB` | **`6.2 s`** |
| **Mac B (256 GB M5 Ultra)** | Rank 1 (`halves 16..24`, + `48`-half K2 shared) | `14.1 GiB` dense + `163.0 GiB` routed/shared | **`71–149 GiB`** | `0.2 GiB` | **`6.2 s`** |

---

## Key Architecture & Metal Kernel Optimizations

1. **Apple M5 `simdgroup_bfloat8x8` MMA Prefill (`2.43×` Cold Prefill) ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal), [`exlr8_kernels.zig`](zig/src/families/kimi_k3/exlr8_kernels.zig))**
   - Rewrote `k3_exlr8_routed_gu_many<16>`, `k3_exlr8_routed_down_many<16>`, `k3_exlr8_shared_gu_many<16>`, and `k3_exlr8_shared_down_many<16>` to decode `pmul1x-f16` trellis tiles into threadgroup BF16 (`k3_pmul1x_decode_bf16_tile`, `8–16 KiB` union smem) and execute native M5 `simdgroup_bfloat8x8 → simdgroup_float8x8` MMA, with 2D grids `(out/128, ceil(rows/16), 1)` for shared K2 and `gpu_rows = 512`.
   - Raises end-to-end 13.9K cold prefill from `35.9 → 84.3 tok/s` (`400s → 164s`) while keeping `cos = 0.999978` exact argmax parity.
2. **Synchronized TP=2 Exact Prompt Prefix Caching + DSpark Ring Snapshots ([`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Added `snap_save` / `snap_restore` / `snap_drop` across Rank 0 and Rank 1, storing each rank's local `kda`, `mla`, `mla_idx` states plus Rank 0's `logits` and 5-layer DSpark sliding-window KV ring (`Dspark.Snap`) with **zero RDMA transfer of snapshot bytes**.
   - Wired `prompt_cache.Store` (`chunk = 512`, `warm = .on`, `repeat_min = 1`, `--prompt-cache-gib 12`), dropping Turn 2+ and fresh `/new` session TTFT from `164–400 s` down to **`0.95–3.19 s`** (`99.8%` hit rate).
3. **Long-Prefill Stability Fix (`PairLinkFailed` / `503` Eliminated) ([`exlr8_model.zig`](zig/src/families/kimi_k3/exlr8_model.zig), [`pair_rows.zig`](zig/src/core/pair_rows.zig))**
   - Fixed `lm_head` relay spin-wait predicate (`sc.rows <= 16` instead of `head_rows <= 16`) so prefill chunks never hit the GPU spin-wait timeout (`K3_PAIR_GAVE_UP`), raised RDMA pair timeouts to `30 s`, added dynamic `chunk_layers` (`96` for decode/verify, `12` for prefill), switched prefill routing to `routeTopkFast`, and raised max `--context` to `1048576`.
4. **Asymmetric `512 GB + 256 GB` Expert-Half Sharding (`16/24` vs `8/24` + Shared)**  
   Automatically detects each Mac's unified memory: Mac A (512 GB) holds `16/24` routed expert halves (`318.6 GiB`), while Mac B (256 GB) holds `8/24` routed halves plus the `48`-half K2.0 shared expert (`163.0 GiB`). Both Macs balance within `< 3 ms` across `rows = 1..8` while keeping `~71–149 GiB` reclaimable on Mac B and `~173–305 GiB` reclaimable on Mac A at `128K` context.
5. **AttnRes Pre-Layer Tap Fix + Q8 DSpark Backbone ([`norms.metal`](zig/kernels/metal/kimi/norms.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Kimi K3.1 uses block `AttnRes` (`attn_res_block_size = 12`). `k3_res_norm_tap` (`KIMI_TAP_MODE=2`) taps the true AttnRes hidden state `h` entering layers `[76, 80, 84, 88, 92]`.
   - Upgraded the 5-layer Qwen3 DSpark backbone from Q4 to **Q8** (`+0.96 GiB`, `3.22 GiB` total with local Q4 `lm_head`), lifting Factual Prose acceptance length from `2.35` (`v1.0`) to **`2.97`** (`D=7`) / **`2.82`** adaptive.
   - Runs 100% locally on Mac A (zero TB5 syncs during drafting) via a single-encoder fused `absorb + propose` pass with explicit `MTLBarrierScopeBuffers` synchronization and keyed Gumbel-Max sampling support.
6. **Per-Block `int16 × uint10 -> int32 imad` EXLR8 Decode + Templated `NR=2/4/8` Shared K2 + Hardware-MMA Q4/Q8 Verify ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal), [`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - Per-128-block `int16` rotated activations + native `int32` `imad` accumulation boosts routed `K=1.5` decode throughput `368 → 421 GB/s` and shared `K=2.0` `361 → 391 GB/s`.
   - Compile-time templated `NR = 2, 4, 8` register-only shared K2 kernels cut Mac B `rows = 2..8` verify latency by `8–27 ms`; software-pipelined `k3_q4_*_mma8` / `k3_q8_rows_mma8` accelerate dense QKV/O/lm_head verify.
7. **Full DSA Sparse Top-2048 Indexer (`> 2048` Context)**
   - Exact Kimi K3.1 DeepSeek Sparse Attention (`k3_dsa_key`, `k3_dsa_scores`, `k3_dsa_topk`, `k3_mla_attend_sparse`, `k3_mla_merge_sparse`) verified end-to-end through `13,906+` tokens.

---

## Quickstart

### 1. Prerequisites
- Two Apple M5 Ultra Mac Studios (**512 GB** Rank 0 + **256 GB** Rank 1) connected via **4× Thunderbolt 5 cables** with `libmcdma-fabric.dylib` configured.
- Target checkpoint [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) present on **both** Macs (default: `~/models/Kimi-K3.1-Pro-exlr8-k1p5`).
- DSpark drafter [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) present on **Mac A (Rank 0) only** (default: `~/models/Kimi-K3.1-Pro-DSpark`).
- Configure your TB5 RDMA pair JSON files from the templates:
  - Mac A: `~/.local/opt/kimi-exlr8/rank0-kimi.json` (see [`kimi/rank0-kimi.example.json`](kimi/rank0-kimi.example.json))
  - Mac B: `~/.local/opt/kimi-exlr8/rank1-kimi.json` (see [`kimi/rank1-kimi.example.json`](kimi/rank1-kimi.example.json))

### 2. One-Shot Serve (Zero-Build Prebuilt ARM64 Binaries)
Run on **Mac A (512 GB)**:
```bash
git clone https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark.git
cd keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark

# Downloads prebuilt macOS ARM64 binaries from v1.3 (TensorFold 1.4.0), stages to Mac B, and serves on :8050 with 128K ctx, 12 GiB prefix cache & memguard.py
./kimi/oneshot-kimi.sh --peer USER@MAC_B --run serve

# Upgrading an existing v1.1/v1.2 install in-place:
./kimi/oneshot-kimi.sh --peer USER@MAC_B --update --run serve
```

Run the 6-test OpenAI API benchmark suite:
```bash
./kimi/oneshot-kimi.sh --peer USER@MAC_B --run bench
```

Stop both ranks cleanly:
```bash
./kimi/oneshot-kimi.sh --peer USER@MAC_B --run stop
```

### 3. Building from Source (Optional — Zig 0.17+ & Xcode)
```bash
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
zig build native tf-k3-pair-test tf-k3-exlr8-check -Doptimize=ReleaseFast
```
Or pass `--build` to `oneshot-kimi.sh`:
```bash
./kimi/oneshot-kimi.sh --peer USER@MAC_B --build --run serve
```

### 4. Useful Environment Knobs & Agent Tips
- `CTX=131072`: Context window (default `131072`; DSA sparse activates above `2048`; supports up to `1048576` — note `131072` uses only `4.3 GiB` KV cache per rank on 256 GB Mac B).
- `PROMPT_CACHE_GIB=12`: Per-rank prefix-cache snapshot budget in GiB (`0` disables caching; default `12`, lazy-allocated).
- `MIN_GB_A=40` / `MIN_GB_B=25`: `memguard.py` reclaimable-memory floor on Mac A / Mac B (`25 GiB` on Mac B safely accommodates all 896 experts wiring during long prefills).
- `KIMI_DSPARK_Q4=1`: Drop the 5-layer DSpark backbone from default Q8 (`3.22 GiB`) to Q4 (`2.26 GiB`) to save ~1 GiB RAM at lower prose acceptance.
- `KIMI_DSPARK_LM_Q8=1`: Upgrade DSpark's local `lm_head` from Q4 to Q8 (`+0.54 GiB`).
- `DRAFTER=none`: Disable DSpark and run with context-copy drafting only.
- **OpenAI / Agent Clients (e.g., Hermes)**: Point your client at `http://<MAC_A_IP>:8050/v1`, model `kimi-k3.1-pro`, `reasoning_effort` in `["max", "high", "medium", "low", "none"]` (avoid `xhigh`), and keep system prompts + tool schemas deterministic across sessions so `/new` hits **99.8% prefix cache** (`~1–3 s` TTFT). If launching from a 3rd controller host over SSH, run `run_kimi_pair.sh` inside a persistent `tmux` session so macOS Local Network / TB5 RDMA session permissions stay active.

### 5. Optional: Fast Cold Turn 1 for Hermes & Agent Harnesses

Turn 1 in Hermes is only slow (`~164 s` at `84.3 tok/s`) because Hermes injects a `~13.9K`-token prompt (`~7.0K` tool schemas + `~6.9K` system prompt & skills catalog) before your first message. Once that prefix is cached on Turn 1, **Turn 2+ drops to `1.92 s` TTFT (`~203×` faster than `v1.1`'s uncached `~390–400 s`)**, and `/new` sessions hit **`99.8%`** cache automatically. If you also want to shrink or eliminate that one-time cold Turn 1 wait, two opt-in options are included:

1. **Trim Hermes's initial tool-schema injection** — see ready-to-use profiles in [`kimi/hermes-kimi.example.yaml`](kimi/hermes-kimi.example.yaml):

| Hermes Profile | Tool Schema Tokens | Saved vs Default | Est. Cold Turn 1 (`84.3 t/s`) | Capabilities |
|---|---:|---:|---:|---|
| **Default Hermes (`hermes-cli`)** | `~6,978` tok | — | `~164 s` (13.9K total) | All 17 eager + default deferred tools |
| **Option A — `tools.tool_search.defer` + `listing: off`** *(Recommended)* | **`~3,580` tok** | **`-3,398` tok** | **`~124 s`** (`-40 s`) | **All tools still callable on-demand** via `tool_search`/`tool_call`; core coding/web/memory eager |
| **Option B — `agent.disabled_toolsets`** | `~4,770` tok | `-2,208` tok | `~138 s` (`-26 s`) | Cleanly removes unused toolsets (`browser`, `vision`, `tts`, `cronjob`, etc.) |
| **Option C — `toolsets: [terminal, file, web]`** | **`~2,952` tok** | **`-4,026` tok** | **`~116 s`** (`-48 s`) | Fast coding + web profile (`[terminal, file]` drops to `~2,468` tok / `-54 s`) |

2. **Pre-warm the TP=2 prefix cache at server boot** (`~1–3 s` TTFT even on your first human Turn 1):
   - Pass `--warm-file PATH` (a `.txt`/`.md` system prompt or `.json` OpenAI chat-completions payload) to `oneshot-kimi.sh`:
     ```bash
     ./kimi/oneshot-kimi.sh --peer USER@MAC_B --warm-file /path/to/system_or_payload.json --run serve
     ```
   - Or run [`kimi/warm_prefix.py`](kimi/warm_prefix.py) standalone (or send one `hermes chat -q "ping"` after boot) to warm the prefix cache in the background before your first interactive turn.

---

## Credits & License
Built on top of [TensorFold](README-TensorFold.md) (Apache-2.0; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). Model weights belong to Moonshot AI / KindlingAI (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`) and Inferact (`Inferact/Kimi-K3.1-Pro-DSpark`).
