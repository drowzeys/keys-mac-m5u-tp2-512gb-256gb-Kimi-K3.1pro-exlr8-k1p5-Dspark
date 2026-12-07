#!/usr/bin/env bash
# Launch Kimi-K3.1-Pro (EXLR8 K1.5/K2) + Native Metal DSpark on a 512 GB + 256 GB M5 Ultra TP=2 pair.
# Run directly on Mac A (Rank 0, 512 GB) with PEER=user@mac-b-host, or remotely with MAC_A and MAC_B set.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAC_A="${MAC_A:-}"                            # Optional: user@mac-a if launching from a 3rd controller host
MAC_B="${MAC_B:?Set MAC_B=user@second-mac}"   # Required: SSH target for Rank 1 (256 GB Mac Studio)
MODEL="${MODEL:-$HOME/models/Kimi-K3.1-Pro-exlr8-k1p5}"
DRAFTER="${DRAFTER:-$HOME/models/Kimi-K3.1-Pro-DSpark}"
BIN_DIR="${BIN_DIR:-$HOME/.local/opt/kimi-exlr8}"
RANK0_JSON="${RANK0_JSON:-$BIN_DIR/rank0-kimi.json}"
RANK1_JSON="${RANK1_JSON:-$BIN_DIR/rank1-kimi.json}"
PORT="${PORT:-8050}"
CTX="${CTX:-131072}"
PARALLEL="${PARALLEL:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-12}"
MIN_GB_A="${MIN_GB_A:-40}"
MIN_GB_B="${MIN_GB_B:-25}"
EXTRA_ENV="${EXTRA_ENV:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

DRAFTER_FLAG=""
if [[ -n "$DRAFTER" && "$DRAFTER" != "none" ]]; then
  DRAFTER_FLAG="--drafter $DRAFTER"
fi

PROMPT_CACHE_FLAG=""
if [[ -n "$PROMPT_CACHE_GIB" && "$PROMPT_CACHE_GIB" != "0" ]]; then
  PROMPT_CACHE_FLAG="--prompt-cache-gib $PROMPT_CACHE_GIB"
fi

run_a() {
  if [[ -n "$MAC_A" ]]; then
    ssh -o BatchMode=yes "$MAC_A" "$@"
  else
    bash -c "$@"
  fi
}

stop_pair() {
  run_a "pkill -x tensorfold-native 2>/dev/null || true; pkill -f 'memguard.py.*kimi' 2>/dev/null || true" || true
  ssh -o BatchMode=yes "$MAC_B" "pkill -x tensorfold-native 2>/dev/null || true; pkill -f 'memguard.py.*kimi' 2>/dev/null || true" || true
}

if [[ "${1:-}" == "--stop" ]]; then
  stop_pair
  echo "Stopped Kimi K3.1 pair on Rank 0 and Rank 1."
  exit 0
fi

stop_pair
sleep 1

echo "Starting Rank 1 on $MAC_B (256 GB, memguard --min-gb $MIN_GB_B)..."
nohup ssh -n -o BatchMode=yes -o ServerAliveInterval=15 "$MAC_B" \
  "script -q /dev/null bash -c 'env $EXTRA_ENV $BIN_DIR/tensorfold-native serve $MODEL --speed-up $RANK1_JSON --host 127.0.0.1 --port $((PORT + 1)) --context $CTX --parallel $PARALLEL $PROMPT_CACHE_FLAG $EXTRA_ARGS --no-update-check & Q=\$!; python3 $BIN_DIR/memguard.py --pid \$Q --min-gb $MIN_GB_B >$BIN_DIR/guard1.log 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC' < /dev/null" \
  > /tmp/kimi_r1.log 2>&1 < /dev/null &
P1=$!

sleep 1

echo "Starting Rank 0 (512 GB, memguard --min-gb $MIN_GB_A, DSpark=${DRAFTER:-none}, cache=${PROMPT_CACHE_GIB}GiB) on :$PORT..."
CMD_A="script -q /dev/null bash -c 'env $EXTRA_ENV $BIN_DIR/tensorfold-native serve $MODEL --speed-up $RANK0_JSON --host 0.0.0.0 --port $PORT --context $CTX --parallel $PARALLEL --name kimi-k3.1-pro $DRAFTER_FLAG $PROMPT_CACHE_FLAG $EXTRA_ARGS --no-update-check & Q=\$!; python3 $BIN_DIR/memguard.py --pid \$Q --min-gb $MIN_GB_A >$BIN_DIR/guard0.log 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC' < /dev/null"
if [[ -n "$MAC_A" ]]; then
  nohup ssh -n -o BatchMode=yes -o ServerAliveInterval=15 "$MAC_A" "$CMD_A" > /tmp/kimi_r0.log 2>&1 < /dev/null &
else
  nohup bash -c "$CMD_A" > /tmp/kimi_r0.log 2>&1 < /dev/null &
fi
P0=$!

HEALTH_HOST="${HEALTH_HOST:-127.0.0.1}"
if [[ -n "$MAC_A" ]]; then
  HEALTH_HOST="${MAC_A#*@}"
fi

echo "Waiting for http://$HEALTH_HOST:$PORT/health (PIDs: R0=$P0 R1=$P1)..."
for i in $(seq 1 360); do
  if curl -sf "http://$HEALTH_HOST:$PORT/health" >/dev/null 2>&1; then
    echo "READY after ${i}s!"
    tr '\r' '\n' < /tmp/kimi_r0.log | grep -E "kimi-exlr8|kimi-dspark|serving " | tail -n 6 || true
    tr '\r' '\n' < /tmp/kimi_r1.log | grep -E "kimi-exlr8|serving " | tail -n 4 || true
    exit 0
  fi
  if ! kill -0 "$P0" 2>/dev/null || ! kill -0 "$P1" 2>/dev/null; then
    echo "ERROR: A rank exited early at ${i}s!"
    echo "--- Rank 0 ---"; tr '\r' '\n' < /tmp/kimi_r0.log | tail -n 30
    echo "--- Rank 1 ---"; tr '\r' '\n' < /tmp/kimi_r1.log | tail -n 30
    stop_pair
    exit 1
  fi
  sleep 1
done

echo "TIMEOUT waiting for server!"
stop_pair
exit 1
