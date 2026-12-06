# Kimi-K3.1-Pro (2.8T / 104B Active, EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, TP=2)

**Run the full 93-layer 2.8-trillion-parameter `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` Mixture-of-Experts model (896 routed experts/layer, top-16 + shared expert, 70 KDA + 23 MLA/DSA sparse layers) natively across a 512 GB + 256 GB M5 Ultra Mac Studio pair (`TP=2` over 4× Thunderbolt 5 RDMA) with lossless Rank-0 local [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative decoding + context-copy drafting in TensorFold's native Metal engine — up to `32.90 tok/s` refactor, `28.62 tok/s` Python codegen, `21.98 tok/s` reasoning, `19.16–22.59 tok/s` prose, `39.0 tok/s` sustained prefill (verified through 4.25K DSA sparse context), and `6.4 s` warm load time.**

Prebuilt zero-build macOS ARM64 binaries (`tensorfold-native`, `tf-k3-pair-test`, `tf-k3-exlr8-check`) are attached in Release [`v1.0`](https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark/releases/tag/v1.0) so you can serve immediately without installing Zig or Xcode.

---

## Verified Live OpenAI API Server Benchmarks (`tensorfold-native`, 93 Layers, Asymmetric `512 GB + 256 GB` TP=2)

**Hardware**: Mac A (`512 GB` M5 Ultra, Rank 0: `16/24` routed halves + `2.26 GiB` local Q4 DSpark drafter) + Mac B (`256 GB` M5 Ultra, Rank 1: `8/24` routed halves + `48`-half K2.0 shared expert), bonded over **4× Thunderbolt 5 RDMA (`mcdma-fabric`)**.  
**Checkpoints**: [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (EXLR8 v4 `pmul1x-f16`, K1.5 routed + K2.0 shared, quantized Q4/Q8 dense) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (5L Qwen3 GQA + Markov rank-512 + confidence head, Rank 0 only).

### End-to-End 6-Test Suite (`kimi/bench_kimi_server.py`)

| Benchmark | Prompt | Prefill / TTFT | Output | Decode Speed | Accepted / Drafted | Avg Tokens / Round | Quality |
|---|---:|---|---:|---:|---:|---:|---|
| **Plain Decode (no drafts)** | — | — | — | **17.9 tok/s** (`53.5 ms` GPU) | — | `1.00` | Up from `11.62 tok/s` baseline |
| **1. Factual Prose (no-think)** | 56 tok | `3.45 s` cold (`16.1 t/s`) | 131 tok | **19.16 tok/s** (`52.2 ms/tok`) | `64 / 114` (`56.1%`) | `1.96` | Exact (`Paris`, `1591`, 3-sent prose) |
| **2. Math & Reasoning (think)** | 139 tok | `3.70 s` (`37.4 t/s`) | 220 tok | **21.98 tok/s** (`45.5 ms/tok`) | `148 / 269` (`55.0%`) | `3.10` | Exact (`4 hours`, `360 km`) |
| **3. Python Codegen (no-think)** | 55 tok | `1.53 s` warm (`35.5 t/s`) | 260 tok | **28.62 tok/s** (`34.9 ms/tok`) | `196 / 256` (`76.6%`) | `4.13` | Complete `LRUCache` + `_Node` |
| **4. Copy-Heavy Code Refactor** | 261 tok | `6.72 s` (`38.8 t/s`) | 280 tok | **32.90 tok/s** (`30.4 ms/tok`) | `227 / 260` (`87.3%`) | `5.38` | Complete `RingBuffer(Generic[T])` |
| **5. 1.3K Dense MLA + Needle** | 1,283 tok | `32.87 s` (`39.0 t/s`) | 21 tok | **14.67 tok/s** (`68.2 ms/tok`) | `14 / 42` (`33.3%`) | `2.63` | Exact `ORION-7492-COBALT` |
| **6. 4.25K DSA Sparse + Needle** | 4,249 tok | `109.50 s` (`38.8 t/s`) | 65 tok | **16.99 tok/s** (`58.9 ms/tok`) | `37 / 84` (`44.0%`) | `2.24` | Exact `HELIOS-9183-QUARTZ` |

*Note*: On longer technical prose (`128` generated tokens), `tf-k3-pair-test` adaptive DSpark reached **22.59 tok/s** (`AL=2.51`, `128/128 EXACT` lossless parity vs plain decode).

### Memory Footprint & Startup (`memguard.py` Verified)

| Node | Role | Wired Weights | Reclaimable Headroom | Swap Used | Warm Load Time |
|---|---|---|---:|---:|---:|
| **Mac A (512 GB M5 Ultra)** | Rank 0 (`halves 0..16`, no shared, + DSpark Q4) | `14.1 GiB` dense + `318.6 GiB` routed + `2.26 GiB` DSpark | **`207.8 GiB`** | `0.3 GiB` | **`6.4 s`** |
| **Mac B (256 GB M5 Ultra)** | Rank 1 (`halves 16..24`, + `48`-half K2 shared) | `14.1 GiB` dense + `163.0 GiB` routed/shared | **`75.2 GiB`** | `0.2 GiB` | **`7.4 s`** |

---

## Key Architecture & Metal Kernel Optimizations

1. **Asymmetric `512 GB + 256 GB` Expert-Half Sharding (`16/24` vs `8/24` + Shared)**  
   Automatically detects each Mac's unified memory: Mac A (512 GB) holds `16/24` routed expert halves (`318.6 GiB`), while Mac B (256 GB) holds `8/24` routed halves plus the `48`-half K2.0 shared expert (`163.0 GiB`). Both Macs balance to within `< 1 ms` per token at `rows=1` while keeping `> 75 GiB` reclaimable on Mac B and `> 200 GiB` reclaimable on Mac A.
2. **Native Rank-0 Metal DSpark Drafter ([`dspark.metal`](zig/kernels/metal/kimi/dspark.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Runs 100% locally on Mac A (zero TB5 syncs during drafting, `2.26 GiB` total: Q8 tap projection `fc`, Q4-g64 5-layer Qwen3 GQA backbone with NeoX RoPE & 2048-slot ring buffer, local full-vocab `163840 × 7168` Q4 `lm_head`, BF16 rank-512 Markov head, F32 confidence head).
   - **Single-encoder fused `absorb + propose`** runs in **`3.6 ms`** for up to 7 draft tokens (`rows = 2..8`), with explicit `MTLBarrierScopeBuffers` synchronization and keyed Gumbel-Max sampling support.
   - Feeds exact per-token cumulative reach probabilities into TensorFold's `lanes.Engine` alongside exact context-copy drafting.
3. **Hardware-MMA Multi-Row Q4 Verify Kernels ([`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - Software-pipelined `k3_q4_rows_mma8`, `k3_q4_rows_add_mma8`, and `k3_q4_qkvg_mma8` (`128` threads, 128-byte coalesced K-slice loads, `uint4` packed BF16 dequant, `simdgroup_bfloat8x8` hardware MMA, zero intermediate `part` buffer).
   - Unpacks each Q4 weight **once** across `rows = 2..8`, cutting `70× KDA qkvg` at `rows=4` from `14.31 ms` to `10.14 ms` and slashing DSpark's own `propose()` latency from `4.80 ms` to `3.6 ms`.
4. **Zero-Barrier Direct-128 `2ct` EXLR8 Routed Kernels ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal))**
   - Replaces threadgroup-staged barriers with zero-barrier 4-simdgroup × 2-column-tile direct L1 loads (`k3_exlr8_routed_gu_r1_part`, `k3_exlr8_routed_down_r1`, `k3_exlr8_routed_gu_v_part`, `k3_exlr8_routed_down_v`), sustaining **`368–377 GB/s`** across 92 cold DRAM MoE layers with exact Hadamard-bias epilogues.
5. **Parallel 896-Expert Router & Calibrated `verify_window = 8` ([`norms.metal`](zig/kernels/metal/kimi/norms.metal), [`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig))**
   - Fixed a 512-expert truncation bug in `k3_router_plan_r1` (now 256 threads × 4 experts/thread = 1024 capacity, zero register spill, `1.20 ms` across 92 layers) and added parallel `k3_route_topk_fast` + `O(pairs ≤ 128)` `k3_router_plan_many` (cutting `rows=4` routing from `4.66 ms` to `2.18 ms`).
   - Calibrated exact TP=2 row costs (`54.0, 85.5, 102.5, 116.5, 137.5, 154.0, 170.0, 186.0 ms` for `rows = 1..8`) so every speculative round stays inside the concurrent `rows ≤ 8` fast path and automatically drops to plain 1-row decode (`54 ms`) whenever drafter confidence is low.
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

# Downloads prebuilt macOS ARM64 binaries from v1.0, stages to Mac B, and serves on :8050 with memguard.py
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
- `KIMI_DSPARK_Q8=1`: Quantize the 5-layer DSpark backbone to Q8 instead of Q4 (`3.22 GiB` vs `2.26 GiB`, slightly higher acceptance at `+1.8 ms` draft latency; default Q4 is faster end-to-end).
- `DRAFTER=none`: Disable DSpark and run with context-copy drafting only.
- `CTX=16384`: Override context window (supports up to `131072` with DSA sparse attention above `2048` tokens).

---

## Credits & License
Built on top of [TensorFold](README-TensorFold.md) (Apache-2.0; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). Model weights belong to Moonshot AI / KindlingAI (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`) and Inferact (`Inferact/Kimi-K3.1-Pro-DSpark`).
