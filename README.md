# Kimi-K3.1-Pro (2.8T / 104B Active, EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, TP=2)

**Run the full 93-layer 2.8-trillion-parameter `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` Mixture-of-Experts model (896 routed experts/layer, top-16 + shared expert, 70 KDA + 23 MLA/DSA sparse layers) natively across a 512 GB + 256 GB M5 Ultra Mac Studio pair (`TP=2` over 4× Thunderbolt 5 RDMA) with Rank-0 local [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative decoding (tree drafts below 2K context, linear chains above), TP=2 exact prefix caching, and Metal 4 `matmul2d` prefill in TensorFold's native Metal engine. Measured on the same pair, same day, same harness as `v1.3`: cold prefill `+48–56%` (`84 → 125–140 tok/s`; a 15.3K-token agent prompt goes from `181.8 s` to `123.0 s`), decode `+6.6–7.5%` on code and refactor (`35.8` / `40.4 tok/s`), `+2.6%` reasoning, `+5%` on 4.2K long-context decode, prose and long agent turns unchanged. Context tested to `524288` tokens on this pair (exact needle retrieval at 57K tokens, short-context decode unchanged); see [Long Context](#long-context-512k-tested-1m-allocates).**

Prebuilt macOS ARM64 binaries (`tensorfold-native` **1.4.0**, `tf-k3-pair-test`, `tf-k3-exlr8-check`) for the latest published release are attached to [Releases](https://github.com/drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark/releases), so you can serve without installing Zig or Xcode.

**Keys abliteration add-on** (optional): gated overlay [`drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on`](https://huggingface.co/drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on) — L10–70 `self_attn.o_proj` only; k1p5 experts stay this pack. See **[ABLIT.md](ABLIT.md)**.

---

## Live OpenAI API Server Benchmarks (`v1.4` vs `v1.3`, 93 Layers, Asymmetric `512 GB + 256 GB` TP=2)

**Hardware**: Mac A (`512 GB` M5 Ultra, Rank 0: `16/24` routed halves + `3.22 GiB` local Q8-backbone/Q4-head DSpark drafter) + Mac B (`256 GB` M5 Ultra, Rank 1: `8/24` routed halves + `48`-half K2.0 shared expert), bonded over **4× Thunderbolt 5 RDMA (`mcdma-fabric`)**.  
**Checkpoints**: [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) (EXLR8 v4 `pmul1x-f16`, K1.5 routed + K2.0 shared, quantized Q4/Q8 dense) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (5L Qwen3 GQA + Markov rank-512 + confidence head, Rank 0 only).  
**Method**: both versions served back to back on the same pair (`CTX=131072`, `--prompt-cache-gib 12`, greedy), `v1.3` from its release binary. Numbers are the mean of two runs of [`kimi/bench_kimi_server.py`](kimi/bench_kimi_server.py) per version; the server's `sha` of each output tells whether both versions generated the same text.

### 6-Test Suite (`kimi/bench_kimi_server.py`)

| Benchmark | Prompt | `v1.3` Decode | **`v1.4` Decode** | Δ | Same output as `v1.3` | Quality |
|---|---:|---:|---:|---:|:---:|---|
| **1. Factual Prose (no-think)** | 56 tok | `23.6 tok/s` | **`23.5 tok/s`** | `−0.5%` | no (94 vs 147 tok) | Exact (`Paris`, `1591`) |
| **2. Math & Reasoning (think)** | 139 tok | `27.2 tok/s` | **`27.9 tok/s`** | `+2.6%` | yes | Exact (`4 hours`, `360 km`) |
| **3. Python Codegen (no-think)** | 55 tok | `33.3 tok/s` | **`35.8 tok/s`** | `+7.5%` | no | Complete `LRUCache` |
| **4. Copy-Heavy Code Refactor** | 261 tok | `37.9 tok/s` | **`40.4 tok/s`** | `+6.6%` | yes | Complete `RingBuffer(Generic[T])` |
| **5. 1.3K Dense MLA + Needle** | 1,283 tok | `22.2 tok/s` | **`23.7 tok/s`** | `+6.8%` | yes | Exact `ORION-7492-COBALT` |
| **6. 4.25K DSA Sparse + Needle** | 4,249 tok | `23.2 tok/s` | **`24.4 tok/s`** | `+5.2%` | no (64 vs 65 tok) | Exact `HELIOS-9183-QUARTZ` |
| Prefill, test 5 (1.3K) | 1,283 tok | `51–61 tok/s` | **`95.1–95.8 tok/s`** | `+56%` or more | | |
| Prefill, test 6 (4.2K) | 4,249 tok | `89.5 tok/s` | **`139.4–140.0 tok/s`** | `+56%` | | |

Where the text is identical the speedup is per verify round: refactor `179 → 168 ms/round` (41 rounds each), reasoning `141 → 134 ms`, 1.3K needle `184 → 168 ms`.

### Long Agent Prompt: Cold Turn 1 + Cached Turn 2 ([`kimi/bench_hermes_long.py`](kimi/bench_hermes_long.py))

A deterministic Hermes-style prompt (system prompt, skills catalog, 19 JSON tool schemas), Turn 1 cold, then Turn 2 on the cached prefix:

| Prompt | Turn | `v1.3` | **`v1.4`** |
|---|---|---:|---:|
| 15,313 tok | Turn 1 cold TTFT | `181.8 s` (`84.2 tok/s` prefill) | **`123.0 s` (`124.5 tok/s`)** |
| 15,379 tok (`99.7%` cached) | Turn 2 TTFT | `2.33 s` | **`2.33 s`** |
| 15,379 tok | Turn 2 decode | `19.9 tok/s` | **`19.7–20.1 tok/s`** |
| 14,470 tok | Turn 1 cold TTFT | `172.1 s` (`84.1 tok/s`) | **`105.6 s` (`137.0 tok/s`)** |
| 14,536 tok | Turn 2 decode (same text in both) | `19.3 tok/s` | **`20.7 tok/s`** |

Turn 1's answer is the same text in both versions. Hermes adds about 14K tokens of system prompt and tool schemas to Turn 1 even for "hello", so the cold prefill is what you wait for once per server boot; Turn 2 and new sessions with the same system prompt hit the prefix cache. See [Section 5](#5-optional-fast-cold-turn-1-for-hermes--agent-harnesses) to trim or pre-warm Turn 1.

### Verify-Window and Tree A/B (same `v1.4` build)

| Setting | Prose | Reasoning | Codegen | Refactor | 1.3K | 4.2K DSA |
|---|---:|---:|---:|---:|---:|---:|
| **Window 8, tree below 2K ctx (default)** | **`23.5`** | **`27.9`** | **`35.8`** | **`40.4`** | **`23.7`** | **`24.4`** |
| Window 8, tree at every length (`KIMI_TREE_MAX_CTX=0`) | `23.5` | `27.9` | `35.8` | `40.4` | `23.7` | `21.5` |
| Window 8, linear only (`KIMI_TREE=0`) | `20.7–23.2` | `27.6–28.8` | `34.4` | `38.3` | `22.9–30.6`¹ | `24.3` |
| Window 12 (`KIMI_VERIFY_WINDOW=12`) | `24.9` | `28.3` | `33.0` | `39.7` | `21.1` | `22.8` |
| Window 16 (`KIMI_VERIFY_WINDOW=16`) | `24.8` | `28.4` | `32.9` | `40.5` | `19.6` | `22.3` |

¹ 21-token answer; the client-side rate swings with when the first token lands. Server-side decode time was `0.87 s` in both runs.

Wider windows lose on codegen (same text, `7.24 → 7.84 s`) because every row past 8 takes the 16-row dense MMA kernels, which cost about `1.7×` the 8-row ones (rank 0, 5 layers, Q4 KDA projections: `1.49 ms` at 8 rows, `2.51 ms` at 9, `2.63 ms` at 16). The window therefore stays at 8 by default; 9–16 remain available.

### Exactness

- `tf-k3-exlr8-check` (4 layers): a 16-node draft tree verified in one pass matches linear 16-row verification of each branch bit for bit (`cos = 1.000000`, `max_abs = 0`, branches A–E and the post-compaction follow-up); `q4_mma16` vs `q4_r8`: `cos = 0.999994`. The two new kernel changes in this release give the same check output as the previous build, number for number.
- With the default settings, repeated runs gave the same output `sha` on every test (3 runs of the 6-test suite). With `KIMI_TREE=0` the prose test changed between runs (the adaptive chain width varies with timing).
- Greedy output is not identical across verify shapes. Rows 1–2, 3–8 and 9–16 use different dense kernels whose sums round differently (`cos ≈ 0.99997`), so a near-tie token can flip when the tree, window or version changes. Against plain one-token-per-step decoding (`DRAFTER=none`, `--no-drafts`, `16.6–18.2 tok/s`) the `v1.4` default produces the same text on 4 of 6 tests (prose, reasoning, refactor, 1.3K needle), `v1.3` on 3 of 6; tree-at-every-length matches 5 of 6 but is `12%` slower on the 4.2K test, where the default's linear chains pick a different near-tie token. Every output answered correctly.

### Memory Footprint & Startup (`memguard.py` Verified, `CTX=131072`)

| Node | Role | Wired Weights | Reclaimable Headroom (All 896 Experts Wired) | Swap Used | Warm Load Time |
|---|---|---|---:|---:|---:|
| **Mac A (512 GB M5 Ultra)** | Rank 0 (`halves 0..16`, no shared, + DSpark Q8/Q4) | `14.1 GiB` dense + `318.6 GiB` routed + `3.22 GiB` DSpark | **`173–305 GiB`** | `0.3 GiB` | **`6.2 s`** |
| **Mac B (256 GB M5 Ultra)** | Rank 1 (`halves 16..24`, + `48`-half K2 shared) | `14.1 GiB` dense + `163.0 GiB` routed/shared | **`71–149 GiB`** | `0.2 GiB` | **`6.2 s`** |

### Long Context: 512K Tested, 1M Allocates

Kimi K3.1 Pro is a hybrid: only 24 of the 93 layers (MLA/DSA) keep a per-token cache; the 69 KDA layers keep a fixed-size state. Each rank allocates the full MLA latent (`512 + 64` × bf16) plus the DSA index key (`128` × bf16) for every MLA layer, so the cache is `24 × 1,408 = 33,792` bytes per token **on each rank** (computed from the allocation code): `4.1 GiB` at `131072`, `16.5 GiB` at `524288`, `33.0 GiB` at `1048576`. The KDA state (~0.2 GiB) and the 12 GiB prompt-cache budget do not grow with context; the DSpark drafter keeps only a 2,048-token sliding window. Past `KIMI_TREE_MAX_CTX=2048` tokens the drafter switches to linear chains, so long contexts draft the same way at 128K or 512K.

Measured on the `512 GB + 256 GB` pair, `v1.4` binary, `--prompt-cache-gib 12`, `memguard.py` floors `MIN_GB_A=40` and `MIN_GB_B=20`:

| `--context` | Mac A Metal allocation | Mac B Metal allocation | Mac B lowest reclaimable | Result |
|---:|---:|---:|---:|---|
| `131072` | not recorded | `189.9 GiB` | `91.5 GiB` (idle, after use) | serves (previous default) |
| **`524288`** | **`363.4 GiB`** | **`203.5 GiB`** | **`28.5 GiB`** (during a 57K prefill) | **serves; tested below** |
| `1048576` | `381.9 GiB` | `222.0 GiB` | `14.2 GiB` (first request) | loads, but memguard killed rank 1 on the first request (floor `20 GiB`) |

Peak wired memory during the 57K-token prefill at `524288`: Mac A `371.9 GiB` of 512, Mac B `210.8 GiB` of 256. (Metal allocation is the IOGPU "Alloc system memory" counter, which includes other GPU clients; the engine's own share on Mac B is about 8 GiB less, by subtracting the known weight and cache sizes.)

**`524288` is the largest power-of-two context we run on a 256 GB Mac B.** At 1M the engine on Mac B would need about `213 GiB`, right at the "RAM minus ~45 GB" ceiling we keep for macOS (a 512 GB Mac kernel-panicked earlier when an engine target crowded its wired limit), and reclaimable memory fell under the guard floor. The engine accepts `--context 1048576`; it needs more free memory on Mac B than this pair has with the guard at 20 GiB. On two 512 GB Macs it fits with room to spare (estimate, not measured).

Results at `--context 524288`:

| Test | Prompt | TTFT | Prefill | Decode | Answer |
|---|---:|---:|---:|---:|---|
| Needle (passphrase at 60% depth, thinking off) | `57,454 tok` | `430.2 s` | `133.5 tok/s` | — | **Exact** (`VIOLET-TANGERINE-4729`) |
| Short prose, 256 tokens (2 runs) | `37 tok` | `2.9–3.1 s` | | **`22.0–22.1 tok/s`** | |
| Short code, 256 tokens (2 runs) | `48 tok` | | | **`21.4–21.5 tok/s`** | |

Same short prompts at `--context 131072` on the same binary, just before the restart: prose `21.4–22.0 tok/s`, code `21.4–21.5 tok/s`. Raising the allocation to 512K did not change short-context decode. (These two prompts are not the 6-test suite above; they were used only for the before/after comparison.) A 1M-token prefill was not run: at ~130 tok/s it would take over two hours.

---

## Key Architecture & Metal Kernel Optimizations

**New in `v1.4`** (on top of the previous agent's tree drafting and Metal 4 prefill work, both finished and measured here):

- **Shared K2 verify (Mac B critical path)**: `k3_exlr8_shared_gu_v_part_t` / `k3_exlr8_shared_down_v_part_t` stage each 128-wide block of the int16 activations in threadgroup memory once instead of re-reading them from device memory for every row in every simdgroup, and rows 9–16 run as a second group of threadgroups instead of a serial second pass. Rank 1, 5 layers, shared K2 time: `1.22 → 0.84 ms` at 4 rows, `2.32 → 1.33 ms` at 8, `3.10 → 1.79 ms` at 9, `4.61 → 2.41 ms` at 16. Rank 1's local forward at 8 rows: `9.46 → 8.89 ms`. Output unchanged bit for bit.
- **Routed K1.5 verify, experts hit by 3+ rows**: same activation staging in `k3_exlr8_routed_gu_v_part` / `k3_exlr8_routed_down_v`. Rank 0 local forward, real routing, 8 rows: `8.74 → 8.45–8.53 ms`. Output unchanged bit for bit.
- **Tree drafts only below 2K context** (`KIMI_TREE_MAX_CTX`, default `2048`): past the DSA top-2048 threshold the tree lost to linear chains (4.2K test `21.5` vs `24.4 tok/s`), so long contexts verify linear chains and short ones keep the tree.
- **Verify window as a runtime option** (`KIMI_VERIFY_WINDOW`, default `8`, up to `16`), with the 9–16 entries of the TP=2 cost table rescaled from measured local forwards. Default 8 measured fastest (table above).

1. **Metal 4 `mpp::tensor_ops::matmul2d` Prefill + `gpu_rows = 1024` ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal), [`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - MoE (`k3_exlr8_routed_gu_many<32>`, `k3_exlr8_routed_down_many<32>`, `k3_exlr8_shared_gu_many<64>`, `k3_exlr8_shared_down_many<64>`) and Q4/Q8 dense (`k3_q8_slice_mma`, `k3_q4_slice_mma`) prefill kernels use Metal 4 `mpp::tensor_ops::matmul2d`, an approach taken from [`kindlingai/tessera`](https://github.com/kindlingai/tessera).
   - Cold prefill `84 → 125–140 tok/s` (measured above).
2. **Tree speculative decoding: best-first Markov draft tree + copy-on-write `Tree-KDA` + `Tree-MLA/Tree-DSA` ([`kda.metal`](zig/kernels/metal/kimi/kda.metal), [`mla.metal`](zig/kernels/metal/kimi/mla.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig), [`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig))**
   - `Tree-KDA`: 3-stage kernel (`k3_kda_tree_qkv`, `k3_kda_tree_state` with copy-on-write state slots in threadgroup memory, `k3_kda_tree_out`) for branching drafts and non-contiguous accepted paths.
   - `Tree-MLA` / `Tree-DSA`: ancestor-mask attention (`k3_mla_attend_tree`, `k3_dsa_scores_tree`) plus in-place compaction (`k3_mla_compact`) kept in step on both ranks. Bit-exact against linear verification of every branch (Exactness above).
   - Best-first expansion over DSpark's Markov + confidence heads; an optional second DSpark pass (`KIMI_BEAM_PASS2=1`) stays off by default.
3. **Multi-row `K=1.5` routed verify**: `k3_exlr8_routed_gu_v_part` / `k3_exlr8_routed_down_v` decode each weight tile once for up to 4 rows that share an expert, with `extract_bits` state extraction.
4. **Synchronized TP=2 Exact Prompt Prefix Caching + DSpark Ring Snapshots ([`kimi_exlr8_host.zig`](zig/src/native/kimi_exlr8_host.zig), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Added `snap_save` / `snap_restore` / `snap_drop` across Rank 0 and Rank 1, storing each rank's local `kda`, `mla`, `mla_idx` states plus Rank 0's `logits` and 5-layer DSpark sliding-window KV ring (`Dspark.Snap`) with **zero RDMA transfer of snapshot bytes**.
   - Wired `prompt_cache.Store` (`warm = .on`, `repeat_min = 1`, `--prompt-cache-gib 12`): Turn 2 on a 14.5–15.4K-token agent prompt starts in `2.2–2.3 s` with `99.7%` of the prompt cached (measured above).
5. **Long-Prefill Stability Fix (`PairLinkFailed` / `503` Eliminated) ([`exlr8_model.zig`](zig/src/families/kimi_k3/exlr8_model.zig), [`pair_rows.zig`](zig/src/core/pair_rows.zig))**
   - Fixed `lm_head` relay spin-wait predicate (`sc.rows <= 16` instead of `head_rows <= 16`) so prefill chunks never hit the GPU spin-wait timeout (`K3_PAIR_GAVE_UP`), raised RDMA pair timeouts to `30 s`, added dynamic `chunk_layers` (`96` for decode/verify, `12` for prefill), switched prefill routing to `routeTopkFast`, and raised max `--context` to `1048576`.
6. **Asymmetric `512 GB + 256 GB` Expert-Half Sharding (`16/24` vs `8/24` + Shared)**  
   Automatically detects each Mac's unified memory: Mac A (512 GB) holds `16/24` routed expert halves (`318.6 GiB`), while Mac B (256 GB) holds `8/24` routed halves plus the `48`-half K2.0 shared expert (`163.0 GiB`). Both Macs balance within `< 3 ms` across `rows = 1..8` while keeping `~71–149 GiB` reclaimable on Mac B and `~173–305 GiB` reclaimable on Mac A at `128K` context.
7. **AttnRes Pre-Layer Tap Fix + Q8 DSpark Backbone ([`norms.metal`](zig/kernels/metal/kimi/norms.metal), [`dspark.zig`](zig/src/families/kimi_k3/dspark.zig))**
   - Kimi K3.1 uses block `AttnRes` (`attn_res_block_size = 12`). `k3_res_norm_tap` (`KIMI_TAP_MODE=2`) taps the true AttnRes hidden state `h` entering layers `[76, 80, 84, 88, 92]`.
   - Upgraded the 5-layer Qwen3 DSpark backbone from Q4 to **Q8** (`+0.96 GiB`, `3.22 GiB` total with local Q4 `lm_head`), lifting Factual Prose acceptance length from `2.35` (`v1.0`) to **`2.97`** (`D=7`) / **`2.82`** adaptive.
   - Runs 100% locally on Mac A (zero TB5 syncs during drafting) via a single-encoder fused `absorb + propose` pass with explicit `MTLBarrierScopeBuffers` synchronization and keyed Gumbel-Max sampling support.
8. **Per-Block `int16 × uint10 -> int32 imad` EXLR8 Decode + Templated `NR=2/4/8` Shared K2 + Hardware-MMA Q4/Q8 Verify ([`exlr8_pmul1x.metal`](zig/kernels/metal/kimi/exlr8_pmul1x.metal), [`dense_q8.metal`](zig/kernels/metal/kimi/dense_q8.metal))**
   - Per-128-block `int16` rotated activations + native `int32` `imad` accumulation boosts routed `K=1.5` decode throughput `368 → 421 GB/s` and shared `K=2.0` `361 → 391 GB/s`.
   - Compile-time templated `NR = 2, 4, 8` register-only shared K2 kernels cut Mac B `rows = 2..8` verify latency by `8–27 ms`; software-pipelined `k3_q4_*_mma8` / `k3_q8_rows_mma8` accelerate dense QKV/O/lm_head verify.
9. **Full DSA Sparse Top-2048 Indexer (`> 2048` Context)**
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
- `CTX=131072`: Context window (default `131072`; DSA sparse activates above `2048`). The cache costs `33,792` bytes per token on each rank: `4.1 GiB` at `131072`, `16.5 GiB` at `524288`, `33.0 GiB` at `1048576`. **`CTX=524288` is the tested maximum on a 512 GB + 256 GB pair** (see [Long Context](#long-context-512k-tested-1m-allocates)); the engine accepts up to `1048576`, but on a 256 GB Mac B that ran memory under the guard floor. Set your client's context length to the same value.
- `PROMPT_CACHE_GIB=12`: Per-rank prefix-cache snapshot budget in GiB (`0` disables caching; default `12`, lazy-allocated).
- `MIN_GB_A=40` / `MIN_GB_B=25`: `memguard.py` reclaimable-memory floor on Mac A / Mac B. At `CTX=524288` Mac B's reclaimable memory bottomed at `28.5 GiB` during a 57K prefill; we ran it with `MIN_GB_B=20`. Do not lower the floor to fit 1M on a 256 GB Mac.
- `KIMI_TREE=1` *(default)*: tree drafts (best-first Markov tree + `Tree-KDA` + `Tree-MLA/Tree-DSA`); `KIMI_TREE=0` drafts linear chains only.
- `KIMI_TREE_MAX_CTX=2048` *(default)*: use the tree only while the context is shorter than this; longer contexts draft linear chains. `0` keeps the tree at every length.
- `KIMI_VERIFY_WINDOW=8` *(default)*: rows verified per round (`2..16`). Above 8 the dense kernels switch to 16-row MMA and codegen got slower in our A/B, so leave it at 8 unless you measure otherwise.
- `KIMI_BEAM_PASS2=0` *(default)*: Set `KIMI_BEAM_PASS2=1` to run an optional 2nd 5-layer contextual DSpark pass on the `#2` root branch when top-1 confidence `< KIMI_BEAM_THRESH_PCT` (default `68`).
- `KIMI_DSPARK_Q4=1`: Drop the 5-layer DSpark backbone from default Q8 (`3.22 GiB`) to Q4 (`2.26 GiB`) to save ~1 GiB RAM at lower prose acceptance.
- `KIMI_DSPARK_LM_Q8=1`: Upgrade DSpark's local `lm_head` from Q4 to Q8 (`+0.54 GiB`).
- `DRAFTER=none`: Disable DSpark and run with context-copy drafting only.
- Benchmarks: [`kimi/bench_kimi_server.py`](kimi/bench_kimi_server.py) (6-test suite) and [`kimi/bench_hermes_long.py`](kimi/bench_hermes_long.py) (~15.2K-token agent prompt, cold Turn 1 + cached Turn 2; `--salt` keeps Turn 1 cold across runs).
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

### 6. Hermes / Agent Clients: Thinking ON + Keyless Web Search

Two client-side settings made Hermes reliable on this server. Both are in [`kimi/hermes-kimi.example.yaml`](kimi/hermes-kimi.example.yaml).

1. **Keep thinking on** (`chat_template_kwargs: {thinking: true, enable_thinking: true}` in both `model.extra_body` and the `custom_providers` entry).
   - With thinking off and Hermes's ~28K-character system prompt, Kimi often wrote its reasoning as the reply, or answered "I'll get the data", and stopped (`finish=stop`, no tool call). Hermes then ended the turn with nothing done.
   - Replaying the same conversation history with thinking on produced the tool calls instead (3 parallel `web_search` calls in one response).
   - Tool calling itself works with thinking on or off, streaming and non-streaming; the failure was the model choosing to narrate instead of calling.
   - Thinking tokens count against `max_tokens`, so keep `max_tokens` generous (`16384` in the example).
2. **Use a keyless web backend**: `web.backend`, `web.search_backend` and `web.extract_backend` set to `keenable`.
   - The previous setup (Brave free tier for search + `ddgs` for extract) failed under agent load: Brave returned HTTP 429, and `ddgs` cannot extract page text.
   - `keenable` needs no API key and handles search and extract. Hermes falls over to `exa`, `parallel` or `firecrawl` if you have those configured; all four returned results in our test.
3. **Match `model.context_length` to the server's `--context`** (`524288` in the example, see [Long Context](#long-context-512k-tested-1m-allocates)). If the client thinks the window is larger than the server's, the server refuses an over-long request (`prompt plus reply exceeds configured --context`) instead of Hermes compressing history first.

Known server quirk: tool call ids repeat across turns (`call_1` every response). Hermes renames duplicates itself, so nothing breaks, but other clients that key on the id may need the same handling.

---

## Credits & License

- **[TensorFold](README-TensorFold.md)** (Apache-2.0; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)): the native Metal engine, EXLR8 projection schedule, pair/MCDMA fabric and serving stack this recipe is built on.
- **Moonshot AI**: the Kimi K3.1 Pro model and architecture (KDA, MLA/DSA, AttnRes, SiTU).
- **Kindling AI**: the EXLR8 v4 `pmul1x-f16` quantization and the [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) checkpoint, the `kindlingai/exlr8` reference decoder, and [`kindlingai/tessera`](https://github.com/kindlingai/tessera), whose Metal 4 `matmul2d` approach the prefill kernels follow.
- **Inferact**: the [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) drafter (DSpark block drafting, Markov and confidence heads).
- **ExLlamaV3 / EXL3**: the trellis + Hadamard quantization family EXLR8 descends from.
- **Gemini (Google)** and **Claude (Anthropic)** coding agents: `v1.4`'s tree drafting, Tree-KDA/MLA/DSA, Metal 4 prefill and 16-row verify kernels were written in an earlier agent session (Gemini, then Claude); a later Claude session finished the runtime window option, the shared/routed verify activation staging, the long-context tree limit, and the measurements in this README.
- **[Hermes Agent](https://github.com/NousResearch/hermes-agent)** (Nous Research): the agent client used for the long-prompt benchmark, the tool-calling checks and the client settings in Section 6.
- **Keenable**, **Exa**, **Parallel** and **Firecrawl**: the web search/extract backends Hermes used in Section 6 (`keenable` keyless primary, the others as fallbacks).
- Model weights belong to their owners: Moonshot AI / Kindling AI (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`) and Inferact (`Inferact/Kimi-K3.1-Pro-DSpark`).
