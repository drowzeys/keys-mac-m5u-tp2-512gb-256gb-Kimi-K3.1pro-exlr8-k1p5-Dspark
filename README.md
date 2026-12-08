# Kimi-K3.1-Pro (2.8T / 104B Active, EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, TP=2)

**Run the full 93-layer 2.8-trillion-parameter `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` Mixture-of-Experts model (896 routed experts/layer, top-16 + shared expert, 70 KDA + 23 MLA/DSA sparse layers) natively across a 512 GB + 256 GB M5 Ultra Mac Studio pair (`TP=2` over 4× Thunderbolt 5 RDMA) with lossless Rank-0 local [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) Best-First Markov `SpecTree` speculative decoding, Zero-Spill COW `Tree-KDA` + `Tree-MLA/Tree-DSA`, Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator prefill (`gpu_rows=1024`), and TP=2 exact prefix caching — up to `38.16–38.59 tok/s` refactor (peaking `42 tok/s`), `32.37–33.99 tok/s` Python codegen, `27.39–28.10 tok/s` reasoning, `23.83 tok/s` prose / `23.78 tok/s` 4.2K long-context decode, `117.4–120.8 tok/s` cold prefill (`+43%` vs `v1.2/v1.3`, `3.36×` vs `v1.1`), `1.84 s` cached Turn 2+ TTFT (`99.8%` prefix hit), and `12 s` warm load time.**

Prebuilt zero-build macOS ARM64 binaries (`tensorfold-native` **1.4.0**, `tf-k3-pair-test`, `tf-k3-exlr8-check`) are attached in Release [`v1.4`](https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark/releases/tag/v1.4) (built on upstream **TensorFold `v1.4.0`** with all Tessera-inspired Metal 4 + SpecTree + Tree-KDA/MLA + 4-row `K=1.5` verify upgrades) so you can serve immediately without installing Zig or Xcode.

---

## Verified Live OpenAI API Server Benchmarks (`tensorfold-native` `1.4.0` / recipe `v1.4`, 93 Layers, Asymmetric `512 GB + 256 GB` TP=2)

**Hardware**: Mac A (`512 GB` M5 Ultra, Rank 0: `16/24` routed halves + `3.22 GiB` local Q8-backbone/Q4-head DSpark drafter) + Mac B (`256 GB` M5 Ultra, Rank 1: `8/24` routed halves + `48`-half K2.0 shared expert), bonded over **4× Thunderbolt 5 RDMA (`mcdma-fabric`)**.  
**Checkpoints**: [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (EXLR8 v4 `pmul1x-f16`, K1.5 routed + K2.0 shared, quantized Q4/Q8 dense) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (5L Qwen3 GQA + Markov rank-512 + confidence head, Rank 0 only).

### Long-Context Agent & Prefix-Cache Benchmarks (`v1.4` vs `v1.2/v1.3` vs `v1.1`, `CTX=131072`, `--prompt-cache-gib 12`)

Tested live on Hermes-style long agent prompts (`13.9K–15.2K` tokens: system prompt + skills catalog + tool schemas):

| Scenario | Prompt Tokens | Prefix Hit | `v1.1` TTFT / Prefill | `v1.2 / v1.3` TTFT / Prefill | **`v1.4` TTFT / Prefill** | **`v1.4` Decode** | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Cold Turn 1 (Long Agent Prompt)** | 15,244 *(v1.4)* / 13,859 | `0%` | `400.14 s` (`35.9 t/s`) | `164.36 s` (`84.3 t/s`) | **`129.81 s` (`117.4 t/s`, `3.27×` vs `v1.1`)** | **`27.5 tok/s`** | Metal 4 `matmul2d` Neural Accelerators + `gpu_rows=1024`; zero `PairLinkFailed` |
| **Cached Turn 2+ (multi-turn)** | 15,287 | **`99.7%`** | `~390–400 s` (no cache) | `1.92 s` | **`1.839 s`** (`8,312 t/s` eff., **`~215×`** faster) | **`26.3 tok/s`** | Synchronized Rank 0 + Rank 1 KDA/MLA + DSpark ring snapshot restore |
| **Fresh `/new` Session (same system+tools)** | 13,858 | **`99.8%`** | `~390–400 s` (no cache) | `0.95 s` compute TTFT | **`~0.9 s` compute TTFT** | **`27–28+ tok/s`** | Byte-identical system+tools prefix hits immediately across new sessions |

> [!NOTE]
> **Why Turn 1 is slow in Hermes (and why Turn 2+ is `1.8 s`):** Even if you only type `"hello"`, Hermes injects `~13.9K` tokens of system instructions, `<available_skills>`, and 19 JSON tool schemas on Turn 1. With `v1.4`'s Metal 4 Neural Accelerator prefill (`117–121 tok/s`), cold Turn 1 drops to **`~118–130 s`** (down from `164 s` in `v1.2` and `400 s` in `v1.1`). From **Turn 2 onward** (and on every `/new` session), Kimi's TP=2 prefix cache reuses `99.7–99.8%` of that injected prompt, dropping TTFT to **`1.84 s` (`~215×` faster than `v1.1`)**. Short direct prompts without agent injection take only `1.5–4.0 s` even cold. See [Section 5](#5-optional-fast-cold-turn-1-for-hermes--agent-harnesses) below to optionally trim or pre-warm Turn 1.

*5-Layer Metal 4 `matmul2d` Micro-Profile (`tf-k3-exlr8-check`, `v1.4` vs `v1.2`)*: `70× KDA qkvg (Q4)` **`1.78×`** (`29.00 → 16.33 ms`), `92× MoE dense` **`1.64×`** (`9.86 → 6.01 ms`), `92× routed_down` **`1.12×`** (`40.25 → 35.83 ms`), full local prefill normalized per 512 tokens **`+43.2%`** (`284.29 ms` at `rows=512` → `198.51 ms` at `rows=1024`). Numerical parity: MMA vs 1-row `cos = 0.999977`; 4L 8-node branching `Tree-KDA + Tree-MLA + Compaction + Non-contiguous Replay` vs linear verify: **`cos = 1.000000`, `max_abs = 0.0000` (bit-exact across every branch)**.

### End-to-End 6-Test Suite (`kimi/bench_kimi_server.py`) — `v1.4` Decode & Prefill

| Benchmark | Prompt | `v1.2 / v1.3` Prefill | **`v1.4` Prefill** | Output | `v1.0` Decode | `v1.2 / v1.3` Decode | **`v1.4` Decode** | Accepted / Drafted (`v1.4`) | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Factual Prose (no-think)** | 56 tok | `16.0 t/s` | `15.0 t/s` | 94 tok | `19.16 tok/s` | `18.1–22.1 tok/s` | **`23.83 tok/s`** (`42.0 ms/tok`) | `57 / 89` (`64.0%`, 37 rds) | Exact (`Paris`, `1591`, 3-sent prose) |
| **2. Math & Reasoning (think)** | 139 tok | `37.2 t/s` | `27.9 t/s` | 220 tok | `21.98 tok/s` | `24.8–25.1 tok/s` | **`27.39–28.10 tok/s`** (`35.6 ms/tok`) | `162 / 239` (`67.8%`, 57 rds) | Exact (`4 hours`, `360 km`) |
| **3. Python Codegen (no-think)** | 55 tok | `35.2 t/s` | `21.6 t/s` | 260 tok | `28.62 tok/s` | `31.6–32.9 tok/s` | **`32.37–33.99 tok/s`** (`29.4 ms/tok`) | `213 / 288` (`74.0%`, 46 rds) | Complete `LRUCache` + `Node` |
| **4. Copy-Heavy Code Refactor** | 261 tok | `38.7 t/s` | `42.5 t/s` | 280 tok | `32.90 tok/s` | `35.1–36.2 tok/s` | **`38.16–38.59 tok/s`** *(peaks `42 t/s`)* | `238 / 265` (`89.8%`, 41 rds) | Complete `RingBuffer(Generic[T])` |
| **5. 1.3K Dense MLA + Needle** | 1,283 tok | `65.9 t/s` | **`84.2 t/s`** | 21 tok | `14.67 tok/s` | `21.5–22.3 tok/s` | **`23.12 tok/s`** (`43.3 ms/tok`) | `17 / 30` (`56.7%`, 5 rds) | Exact `ORION-7492-COBALT` |
| **6. 4.25K DSA Sparse + Needle** | 4,249 tok | `84.3 t/s` | **`120.8 t/s`** (`+43.3%`) | 65 tok | `16.99 tok/s` | `18.5–21.4 tok/s` | **`23.78 tok/s`** (`42.1 ms/tok`) | `45 / 66` (`68.2%`, 21 rds) | Exact `HELIOS-9183-QUARTZ` |

*Note*: On `tf-k3-pair-test`, the same Factual Prose prompt reaches **`26.31 tok/s`** adaptive (`AL=2.82`, up to `42.6 tok/s` on 7-token accepted blocks; fixed `D=7` `AL=2.97`, matching official Inferact Writing/Humanities acceptance lengths).

### Memory Footprint & Startup (`memguard.py` Verified, `CTX=131072`)

| Node | Role | Wired Weights | Reclaimable Headroom (All 896 Experts Wired) | Swap Used | Warm Load Time |
|---|---|---|---:|---:|---:|
| **Mac A (512 GB M5 Ultra)** | Rank 0 (`halves 0..16`, no shared, + DSpark Q8/Q4) | `14.1 GiB` dense + `318.6 GiB` routed + `3.22 GiB` DSpark | **`173–305 GiB`** | `0.3 GiB` | **`6.2 s`** |
| **Mac B (256 GB M5 Ultra)** | Rank 1 (`halves 16..24`, + `48`-half K2 shared) | `14.1 GiB` dense + `163.0 GiB` routed/shared | **`71–149 GiB`** | `0.2 GiB` | **`6.2 s`** |

---

## Key Architecture & Metal Kernel Optimizations

1. **Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator Prefill + `gpu_rows = 1024` (`120.8 tok/s` Cold Prefill, `3.36×` vs `v1.1`) ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal), [`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - Upgraded MoE (`k3_exlr8_routed_gu_many<32>`, `k3_exlr8_routed_down_many<32>`, `k3_exlr8_shared_gu_many<64>`, `k3_exlr8_shared_down_many<64>`) AND Q4/Q8 dense (`k3_q8_slice_mma`, `k3_q4_slice_mma`) prefill kernels to Metal 4 `mpp::tensor_ops::matmul2d` (`<metal_tensor>`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`), inspired by [`kindlingai/tessera`](https://github.com/kindlingai/tessera).
   - Bumped `gpu_rows` from `512` → `1024`, raising cold prefill from `84.3 → 117.4–120.8 tok/s` (`+43%` over `v1.2/v1.3`) with `cos = 0.999977` exact argmax parity.
2. **Best-First Markov `SpecTree` + Metal Zero-Spill COW `Tree-KDA` + `Tree-MLA/Tree-DSA` ([`kda.metal`](zig/kernels/metal/kimi/kda.metal), [`mla.metal`](zig/kernels/metal/kimi/mla.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig), [`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig))**
   - **Zero-Spill COW `Tree-KDA`**: 3-stage Metal kernel (`k3_kda_tree_qkv`, `k3_kda_tree_state` with 5-slot bank-conflict-free `s_cow[5][32][32]` = `20 KiB` TG memory across 512 TGs, `k3_kda_tree_out`) supporting arbitrary branching speculative trees and non-contiguous `kept_path` replay.
   - **NoPE `Tree-MLA` + `Tree-DSA` + In-Place Compaction**: ancestor bitmask masking (`k3_mla_attend_tree`, `k3_dsa_scores_tree`) plus `k3_mla_compact` (~25 µs across 23 MLA layers) synchronized across Rank 0 and Rank 1 (`CmdKind.run_tree` / `advance_tree`). Verified **bit-exact (`cos = 1.000000`, `max_abs = 0.0000`)** against linear verification across every branch.
   - **Best-First Markov `SpecTree` (+ Optional Pass-2 Beam)**: Confidence-calibrated best-first tree expansion automatically stays a deep linear chain (`D=7`) on confident code (`32–38.6 tok/s`, peaking `42 tok/s`) and branches on uncertain prose (`23.83 tok/s`, `+31.7%` vs `v1.2/v1.3`).
3. **4-Row Single-Pass `K=1.5` Routed Verify + `extract_bits` ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal))**
   - Replaced bit-shift bitfield extraction with single-instruction `extract_bits` and upgraded `k3_exlr8_routed_gu_v_part` / `k3_exlr8_routed_down_v` to process up to 4 rows per weight DRAM pass on hot shared experts and sibling tree nodes.
4. **Synchronized TP=2 Exact Prompt Prefix Caching + DSpark Ring Snapshots ([`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Added `snap_save` / `snap_restore` / `snap_drop` across Rank 0 and Rank 1, storing each rank's local `kda`, `mla`, `mla_idx` states plus Rank 0's `logits` and 5-layer DSpark sliding-window KV ring (`Dspark.Snap`) with **zero RDMA transfer of snapshot bytes**.
   - Wired `prompt_cache.Store` (`chunk = 1024`, `warm = .on`, `repeat_min = 1`, `--prompt-cache-gib 12`), dropping Turn 2+ and fresh `/new` session TTFT to **`0.9–1.84 s`** (`99.7–99.8%` hit rate).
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

# Downloads prebuilt macOS ARM64 binaries from v1.4 (TensorFold 1.4.0 + Metal 4 + SpecTree), stages to Mac B, and serves on :8050 with 128K ctx, 12 GiB prefix cache & memguard.py
./kimi/oneshot-kimi.sh --peer USER@MAC_B --run serve

# Upgrading an existing v1.1/v1.2/v1.3 install in-place:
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
- `KIMI_TREE=1` *(default)*: Enables Best-First Markov `SpecTree` + Zero-Spill COW `Tree-KDA` + `Tree-MLA/Tree-DSA` (`KIMI_TREE=0` reverts to linear chain drafting).
- `KIMI_BEAM_PASS2=0` *(default)*: Set `KIMI_BEAM_PASS2=1` to run an optional 2nd 5-layer contextual DSpark pass on the `#2` root branch when top-1 confidence `< KIMI_BEAM_THRESH_PCT` (default `68`).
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
