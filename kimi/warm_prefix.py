#!/usr/bin/env python3
"""Optional TP=2 prefix-cache pre-warmer for Kimi-K3.1-Pro (v1.2+).

Sends a single max_tokens=1 chat completion containing your system prompt
(or a full OpenAI chat-completions JSON request payload) right after server
boot so Kimi's synchronized TP=2 prefix cache is already warm before your
first interactive user turn (giving ~1-3s TTFT even on Turn 1).

Examples:
  # Warm a plain-text system prompt file:
  python3 kimi/warm_prefix.py --url http://127.0.0.1:8050/v1 --system-file system.txt

  # Warm an exact OpenAI payload JSON (with messages + tools) captured from your agent:
  python3 kimi/warm_prefix.py --url http://127.0.0.1:8050/v1 --payload-json hermes_prefix.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-warm Kimi-K3.1-Pro TP=2 prompt prefix cache.")
    ap.add_argument("--url", default="http://127.0.0.1:8050/v1", help="OpenAI API base URL (default: http://127.0.0.1:8050/v1)")
    ap.add_argument("--model", default="kimi-k3.1-pro", help="Model name (default: kimi-k3.1-pro)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--system-file", help="Path to a plain-text system prompt file to warm")
    group.add_argument("--payload-json", help="Path to a JSON file with OpenAI chat/completions fields (e.g. messages, tools)")
    ap.add_argument("--timeout", type=int, default=900, help="HTTP timeout in seconds (default: 900)")
    args = ap.parse_args()

    endpoint = args.url.rstrip("/") + "/chat/completions"

    if args.payload_json:
        with open(args.payload_json, "r", encoding="utf-8") as f:
            body = json.load(f)
        body.setdefault("model", args.model)
        body["max_tokens"] = 1
        body["stream"] = False
    else:
        with open(args.system_file, "r", encoding="utf-8") as f:
            system_text = f.read()
        body = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": "ping"},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )

    print(f"Pre-warming TP=2 prefix cache at {endpoint} ({len(data):,} bytes)...", flush=True)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(f"ERROR: HTTP {e.code}: {err_body[:400]}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    dt = time.monotonic() - t0
    try:
        parsed = json.loads(raw)
        usage = parsed.get("usage") or {}
        ptok = usage.get("prompt_tokens", "?")
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", 0)
        rate = (ptok / dt) if isinstance(ptok, int) and dt > 0 else 0.0
        print(f"WARMED in {dt:.2f}s — prompt_tokens={ptok}, cached_tokens={cached} ({rate:.1f} tok/s)")
    except Exception:
        print(f"WARMED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
