#!/usr/bin/env bash
# One-shot setup & launcher for Kimi-K3.1-Pro (EXLR8 K1.5/K2) + Native Metal DSpark on Dual M5 Ultra Mac Studios (512 GB + 256 GB, TP=2).
#
# Usage (run on Mac A, 512 GB):
#   ./kimi/oneshot-kimi.sh --peer USER@MAC_B --run serve
#   ./kimi/oneshot-kimi.sh --peer USER@MAC_B --run bench
#   ./kimi/oneshot-kimi.sh --peer USER@MAC_B --build --run serve
#
# Options:
#   --peer USER@HOST       SSH target for Mac B (Rank 1, 256 GB) [required]
#   --model-dir PATH       Target checkpoint directory (default: ~/models/Kimi-K3.1-Pro-exlr8-k1p5)
#   --drafter-dir PATH     DSpark drafter directory on Mac A (default: ~/models/Kimi-K3.1-Pro-DSpark, or "none")
#   --bin-dir PATH         Install directory on both Macs (default: ~/.local/opt/kimi-exlr8)
#   --port PORT            OpenAI API port on Mac A (default: 8050)
#   --context TOKENS       Context window (default: 131072; DSA sparse activates > 2048; engine max 1048576;
#                          524288 is the tested max on a 512 GB + 256 GB pair)
#   --prompt-cache-gib GIB Prefix-cache snapshot budget in GiB (default: 12; 0 to disable)
#   --warm-file PATH       Optional system-prompt (.txt/.md) or OpenAI payload (.json) to pre-warm TP=2 cache on start
#   --update               Force re-download of prebuilt release binaries
#   --build                Build tensorfold-native from source (Zig 0.17+ & Xcode) instead of downloading release binary
#   --download             Download checkpoints from Hugging Face (kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 + Inferact/Kimi-K3.1-Pro-DSpark)
#   --run MODE             serve | bench | stop (default: serve)
set -euo pipefail

REPO_SLUG="drowzeys/keys-mac-m5u-tp2-512gb-256gb-Kimi-K3.1pro-exlr8-k1p5-Dspark"
RELEASE_TAG="v1.4"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PEER=""
MODEL_DIR="${MODEL_DIR:-$HOME/models/Kimi-K3.1-Pro-exlr8-k1p5}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/Kimi-K3.1-Pro-DSpark}"
BIN_DIR="${BIN_DIR:-$HOME/.local/opt/kimi-exlr8}"
PORT="${PORT:-8050}"
CTX="${CTX:-131072}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-12}"
WARM_FILE="${WARM_FILE:-}"
DO_BUILD=0
DO_UPDATE=0
DO_DOWNLOAD=0
RUN_MODE="serve"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --peer) PEER="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --drafter-dir) DRAFTER_DIR="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --context) CTX="$2"; shift 2 ;;
    --prompt-cache-gib) PROMPT_CACHE_GIB="$2"; shift 2 ;;
    --warm-file) WARM_FILE="$2"; shift 2 ;;
    --update) DO_UPDATE=1; shift ;;
    --build) DO_BUILD=1; shift ;;
    --download) DO_DOWNLOAD=1; shift ;;
    --run) RUN_MODE="$2"; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $1"; exit 1 ;;
  esac
done

if [[ -z "$PEER" ]]; then
  echo "ERROR: --peer USER@MAC_B is required."
  exit 1
fi

if [[ "$RUN_MODE" == "stop" ]]; then
  MAC_B="$PEER" BIN_DIR="$BIN_DIR" bash "$SCRIPT_DIR/run_kimi_pair.sh" --stop
  exit 0
fi

mkdir -p "$BIN_DIR"
ssh -o BatchMode=yes "$PEER" "mkdir -p '$BIN_DIR'"

# 1. Install or build tensorfold-native
if [[ "$DO_BUILD" -eq 1 ]]; then
  echo "[1/4] Building tensorfold-native from source (ReleaseFast)..."
  export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
  (cd "$ROOT_DIR" && zig build native tf-k3-pair-test tf-k3-exlr8-check -Doptimize=ReleaseFast)
  cp "$ROOT_DIR/zig-out/native/bin/tensorfold-native" "$BIN_DIR/tensorfold-native"
  cp "$ROOT_DIR/zig-out/bin/tf-k3-pair-test" "$BIN_DIR/tf-k3-pair-test"
  cp "$ROOT_DIR/zig-out/bin/tf-k3-exlr8-check" "$BIN_DIR/tf-k3-exlr8-check"
elif [[ ! -x "$BIN_DIR/tensorfold-native" || "$DO_UPDATE" -eq 1 ]]; then
  echo "[1/4] Downloading prebuilt macOS ARM64 binaries ($RELEASE_TAG)..."
  TARBALL="/tmp/kimi-exlr8-macos-arm64-${RELEASE_TAG}.tar.gz"
  curl -fL "https://github.com/$REPO_SLUG/releases/download/$RELEASE_TAG/kimi-exlr8-macos-arm64-${RELEASE_TAG}.tar.gz" -o "$TARBALL"
  tar -xzf "$TARBALL" -C "$BIN_DIR"
  rm -f "$TARBALL"
else
  echo "[1/4] Using existing $BIN_DIR/tensorfold-native (pass --update to refresh to $RELEASE_TAG)"
fi

cp "$SCRIPT_DIR/memguard.py" "$BIN_DIR/memguard.py"
echo "[2/4] Staging binaries and memguard.py to $PEER..."
scp -q "$BIN_DIR/tensorfold-native" "$BIN_DIR/memguard.py" "$PEER:$BIN_DIR/"
if [[ -x "$BIN_DIR/tf-k3-pair-test" ]]; then
  scp -q "$BIN_DIR/tf-k3-pair-test" "$PEER:$BIN_DIR/"
fi

# 2. Optional Hugging Face checkpoint download
if [[ "$DO_DOWNLOAD" -eq 1 ]]; then
  echo "[3/4] Downloading checkpoints from Hugging Face..."
  hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir "$MODEL_DIR"
  if [[ "$DRAFTER_DIR" != "none" ]]; then
    hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir "$DRAFTER_DIR"
  fi
  echo "NOTE: Ensure $MODEL_DIR is also present on $PEER (DSpark is only needed on Mac A)."
else
  echo "[3/4] Skipping checkpoint download (pass --download to pull from HF)."
fi

# 3. Verify TB5 pair configs exist
if [[ ! -f "$BIN_DIR/rank0-kimi.json" ]]; then
  echo "ERROR: Missing $BIN_DIR/rank0-kimi.json — copy kimi/rank0-kimi.example.json and fill in your TB5 RDMA devices & link-local IPs."
  exit 1
fi
if ! ssh -o BatchMode=yes "$PEER" "test -f '$BIN_DIR/rank1-kimi.json'"; then
  echo "ERROR: Missing $BIN_DIR/rank1-kimi.json on $PEER — copy kimi/rank1-kimi.example.json and fill in your TB5 RDMA devices & link-local IPs."
  exit 1
fi

# 4. Launch server (and optionally pre-warm prefix cache or benchmark)
echo "[4/4] Starting TP=2 server ($MODEL_DIR + DSpark=$DRAFTER_DIR, ctx=$CTX, cache=${PROMPT_CACHE_GIB}GiB)..."
MAC_B="$PEER" MODEL="$MODEL_DIR" DRAFTER="$DRAFTER_DIR" BIN_DIR="$BIN_DIR" PORT="$PORT" CTX="$CTX" PROMPT_CACHE_GIB="$PROMPT_CACHE_GIB" \
  bash "$SCRIPT_DIR/run_kimi_pair.sh"

if [[ -n "$WARM_FILE" ]]; then
  if [[ "$WARM_FILE" == *.json ]]; then
    python3 "$SCRIPT_DIR/warm_prefix.py" --url "http://127.0.0.1:$PORT/v1" --payload-json "$WARM_FILE"
  else
    python3 "$SCRIPT_DIR/warm_prefix.py" --url "http://127.0.0.1:$PORT/v1" --system-file "$WARM_FILE"
  fi
fi

if [[ "$RUN_MODE" == "bench" ]]; then
  python3 "$SCRIPT_DIR/bench_kimi_server.py" "http://127.0.0.1:$PORT/v1/chat/completions"
  MAC_B="$PEER" BIN_DIR="$BIN_DIR" bash "$SCRIPT_DIR/run_kimi_pair.sh" --stop
fi
