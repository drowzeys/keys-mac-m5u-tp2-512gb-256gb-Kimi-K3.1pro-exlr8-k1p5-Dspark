# Kimi-K3.1-Pro (2.8T / 104B Active, EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, TP=2)

**Run the full 93-layer 2.8-trillion-parameter `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` Mixture-of-Experts model (896 routed experts/layer, top-16 + shared expert, 70 KDA + 23 MLA/DSA sparse layers) natively across a 512 GB + 256 GB M5 Ultra Mac Studio pair (`TP=2` over 4× Thunderbolt 5 RDMA) with lossless Rank-0 local [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative decoding + context-copy drafting in TensorFold's native Metal engine — up to `36.22 tok/s` refactor, `32.87 tok/s` Python codegen, `25.10 tok/s` reasoning, `24.54–26.31 tok/s` prose, `38.8 tok/s` sustained prefill (verified through 4.25K DSA sparse context), and `6.2 s` warm load time.**

Prebuilt zero-build macOS ARM64 binaries (`tensorfold-native`, `tf-k3-pair-test`, `tf-k3-exlr8-check`) are attached in Release [`v1.1`](https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark/releases/tag/v1.1) so you can serve immediately without installing Zig or Xcode.

---

## Verified Live OpenAI API Server Benchmarks (`tensorfold-native` `v1.1`, 93 Layers, Asymmetric `512 GB + 256 GB` TP=2)

**Hardware**: Mac A (`512 GB` M5 Ultra, Rank 0: `16/24` routed halves + `3.22 GiB` local Q8-backbone/Q4-head DSpark drafter) + Mac B (`256 GB` M5 Ultra, Rank 1: `8/24` routed halves + `48`-half K2.0 shared expert), bonded over **4× Thunderbolt 5 RDMA (`mcdma-fabric`)**.  
**Checkpoints**: [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (EXLR8 v4 `pmul1x-f16`, K1.5 routed + K2.0 shared, quantized Q4/Q8 dense) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (5L Qwen3 GQA + Markov rank-512 + confidence head, Rank 0 only).

### End-to-End 6-Test Suite (`kimi/bench_kimi_server.py`) — `v1.1` vs `v1.0`

| Benchmark | Prompt | Prefill / TTFT | Output | `v1.0` Decode | **`v1.1` Decode** | Accepted / Drafted | Avg Tokens / Round | Quality |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **Plain Decode (no drafts)** | — | — | — | `17.90 tok/s` | **`18.62 tok/s`** (`51.5 ms` GPU) | — | `1.00` | Up from `11.62 tok/s` baseline |
| **1. Factual Prose (no-think)** | 56 tok | `3.50 s` cold (`16.0 t/s`) | 95 tok | `19.16 tok/s` | **`24.54 tok/s`** (`40.8 ms/tok`, **`+28.1%`**) | `56 / 77` (`72.7%`) | `2.44` | Exact (`Paris`, `1591`, 3-sent prose) |
| **2. Math & Reasoning (think)** | 139 tok | `3.73 s` (`37.2 t/s`) | 220 tok | `21.98 tok/s` | **`25.10 tok/s`** (`39.9 ms/tok`, **`+14.2%`**) | `157 / 265` (`59.2%`) | `3.55` | Exact (`4 hours`, `360 km`) |
| **3. Python Codegen (no-think)** | 55 tok | `1.56 s` warm (`35.2 t/s`) | 260 tok | `28.62 tok/s` | **`32.87 tok/s`** (`30.4 ms/tok`, **`+14.8%`**) | `213 / 278` (`76.6%`) | `5.65` | Complete `LRUCache` + `Node` |
| **4. Copy-Heavy Code Refactor** | 261 tok | `6.75 s` (`38.7 t/s`) | 280 tok | `32.90 tok/s` | **`36.22 tok/s`** (`27.6 ms/tok`, **`+10.1%`**) | `235 / 278` (`84.5%`) | `6.36` | Complete `RingBuffer(Generic[T])` |
| **5. 1.3K Dense MLA + Needle** | 1,283 tok | `33.20 s` (`38.6 t/s`) | 21 tok | `14.67 tok/s` | **`22.28 tok/s`** (`44.9 ms/tok`, **`+51.9%`**) | `17 / 30` (`56.7%`) | `4.20` | Exact `ORION-7492-COBALT` |
| **6. 4.25K DSA Sparse + Needle** | 4,249 tok | `109.41 s` (`38.8 t/s`) | 68 tok | `16.99 tok/s` | **`21.39 tok/s`** (`46.8 ms/tok`, **`+25.9%`**) | `43 / 74` (`58.1%`) | `2.62` | Exact `HELIOS-9183-QUARTZ` |

*Note*: On `tf-k3-pair-test`, the same Factual Prose prompt reaches **`26.31 tok/s`** adaptive (`AL=2.82`, up to `42.6 tok/s` on 7-token accepted blocks; fixed `D=7` `AL=2.97`, matching official Inferact Writing/Humanities acceptance lengths).

### Memory Footprint & Startup (`memguard.py` Verified)

| Node | Role | Wired Weights | Reclaimable Headroom | Swap Used | Warm Load Time |
|---|---|---|---:|---:|---:|
| **Mac A (512 GB M5 Ultra)** | Rank 0 (`halves 0..16`, no shared, + DSpark Q8/Q4) | `14.1 GiB` dense + `318.6 GiB` routed + `3.22 GiB` DSpark | **`226.7 GiB`** | `0.3 GiB` | **`6.2 s`** |
| **Mac B (256 GB M5 Ultra)** | Rank 1 (`halves 16..24`, + `48`-half K2 shared) | `14.1 GiB` dense + `163.0 GiB` routed/shared | **`98.0 GiB`** | `0.2 GiB` | **`6.2 s`** |

---

## Key Architecture & Metal Kernel Optimizations

1. **Asymmetric `512 GB + 256 GB` Expert-Half Sharding (`16/24` vs `8/24` + Shared)**  
   Automatically detects each Mac's unified memory: Mac A (512 GB) holds `16/24` routed expert halves (`318.6 GiB`), while Mac B (256 GB) holds `8/24` routed halves plus the `48`-half K2.0 shared expert (`163.0 GiB`). Both Macs balance within `< 3 ms` across `rows = 1..8` while keeping `~98 GiB` reclaimable on Mac B and `~227 GiB` reclaimable on Mac A.
2. **AttnRes Pre-Layer Tap Fix + Q8 DSpark Backbone ([`norms.metal`](zig/kernels/metal/kimi/norms.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Kimi K3.1 uses block `AttnRes` (`attn_res_block_size = 12`). Added `k3_res_norm_tap` (`KIMI_TAP_MODE=2`, default in `v1.1`) to tap the true AttnRes hidden state `h` entering layers `[76, 80, 84, 88, 92]` (fixing missing cross-block history at layer 84 where `84 % 12 == 0`).
   - Upgraded the 5-layer Qwen3 DSpark backbone from Q4 to **Q8** (`+0.96 GiB`, `3.22 GiB` total with local Q4 `lm_head`), lifting Factual Prose acceptance length from `2.35` (`v1.0`) to **`2.97`** (`D=7`) / **`2.82`** adaptive.
   - Runs 100% locally on Mac A (zero TB5 syncs during drafting) via a single-encoder fused `absorb + propose` pass with explicit `MTLBarrierScopeBuffers` synchronization and keyed Gumbel-Max sampling support.
3. **Per-Block `int16 × uint10 -> int32 imad` EXLR8 Kernels + Templated `NR=2/4/8` Shared K2 ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal))**
   - Replaced FP32 `ushort -> float` conversion in the ALU-bound `pmul1x-f16` trellis inner loop with per-128-block `int16` rotated activations + native `int32` `imad` accumulation (15-bit precision, `0.0008%` RMS delta vs FP32), boosting routed `K=1.5` throughput from `368 → 421 GB/s` and shared `K=2.0` from `361 → 391 GB/s`.
   - Eliminated dynamic-index register spills and double DRAM passes in `k3_exlr8_shared_gu_v_part` / `k3_exlr8_shared_down_v_part` with compile-time templated `NR = 2, 4, 8` register-only kernels, cutting Mac B `rows = 2..8` verify latency by `8–27 ms`.
4. **Hardware-MMA Multi-Row Q4 & Q8 Verify Kernels ([`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - Software-pipelined `k3_q4_rows_mma8`, `k3_q4_rows_add_mma8`, `k3_q4_qkvg_mma8`, and `k3_q8_rows_mma8` (`128` threads, 128-byte coalesced K-slice loads, `simdgroup_bfloat8x8` hardware MMA, zero intermediate `part` buffer).
   - Uses zero-barrier scalar `r2` at `rows = 2` (`70× KDA qkvg`: `10.07 → 8.29 ms`, `836 GB/s`) and `mma8` at `rows = 3..8` (`10.15 ms`, plus accelerating Q8 DSpark `propose` and target Q8 `lm_head`).
5. **Parallel 896-Expert Router & Recalibrated `verify_window = 8` ([`norms.metal`](zig/kernels/metal/kimi/norms.metal), [`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig))**
   - `k3_router_plan_r1` (`1.20 ms` across 92 layers) + parallel `k3_route_topk_fast` + `O(pairs ≤ 128)` `k3_router_plan_many` (`1.8–2.2 ms`).
   - Recalibrated live TP=2 row costs (`51.7, 72.5, 97.5, 112.0, 129.5, 141.0, 156.5, 171.0 ms` for `rows = 1..8`) and removed redundant double barriers on spin-wait pair exchanges.
6. **Full DSA Sparse Top-2048 Indexer (`> 2048` Context)**
   - Exact Kimi K3.1 DeepSeek Sparse Attention (`k3_dsa_key`, `k3_dsa_scores`, `k3_dsa_topk`, `k3_mla_attend_sparse`, `k3_mla_merge_sparse`) verified end-to-end at `4,249` tokens with exact needle recall.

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

# Downloads prebuilt macOS ARM64 binaries from v1.1, stages to Mac B, and serves on :8050 with memguard.py
./kimi/oneshot-kimi.sh --peer USER@MAC_B --run serve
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

### 4. Useful Environment Knobs
- `KIMI_DSPARK_Q4=1`: Drop the 5-layer DSpark backbone from default Q8 (`3.22 GiB`) to Q4 (`2.26 GiB`) to save ~1 GiB RAM at lower prose acceptance.
- `KIMI_DSPARK_LM_Q8=1`: Upgrade DSpark's local `lm_head` from Q4 to Q8 (`+0.54 GiB`).
- `DRAFTER=none`: Disable DSpark and run with context-copy drafting only.
- `CTX=16384`: Override context window (supports up to `131072` with DSA sparse attention above `2048` tokens).

---

## Credits & License
Built on top of [TensorFold](README-TensorFold.md) (Apache-2.0; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). Model weights belong to Moonshot AI / KindlingAI (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`) and Inferact (`Inferact/Kimi-K3.1-Pro-DSpark`).
