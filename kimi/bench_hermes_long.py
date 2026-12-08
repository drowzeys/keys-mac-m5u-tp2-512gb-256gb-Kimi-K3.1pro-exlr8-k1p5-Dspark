#!/usr/bin/env python3
"""Agent-style long-prompt benchmark: cold Turn 1 + prefix-cached Turn 2.

Builds a deterministic ~15.2K-token agent prompt (system prompt, skills catalog and 19 JSON tool
schemas, shaped like what Hermes-style agent harnesses inject on Turn 1), then:

  Turn 1  cold prefill of the whole prompt + short answer
  Turn 2  same prefix + Turn 1 answer + a follow-up question (prefix-cache hit)

Usage: bench_hermes_long.py [URL] [MODEL] [--target-chars N] [--salt S]
`--salt` changes the first line of the system prompt so a run is cold even if an earlier run
left the prefix in the server's prompt cache.
"""
import argparse
import json
import time
import urllib.request

SKILLS = [
    ("git-workflow", "Branching, rebasing, resolving merge conflicts and writing commit messages."),
    ("python-testing", "Writing pytest suites, fixtures, parametrized cases and coverage reports."),
    ("docker-compose", "Composing multi-service stacks, health checks, volumes and networks."),
    ("sql-tuning", "Reading query plans, adding indexes and rewriting slow joins."),
    ("web-scraping", "Fetching pages politely, parsing HTML and respecting robots.txt."),
    ("data-cleaning", "Normalizing CSV/JSON data, deduplicating rows and fixing encodings."),
    ("shell-scripting", "Portable bash, error handling with set -euo pipefail and traps."),
    ("api-design", "REST resource naming, pagination, idempotency keys and error envelopes."),
    ("frontend-build", "Bundlers, code splitting, source maps and cache busting."),
    ("observability", "Structured logs, metrics, traces and alert thresholds."),
    ("release-notes", "Summarizing changes for users, grouping by impact and component."),
    ("math-helper", "Step-by-step arithmetic, unit conversions and sanity checks."),
]

TOOL_NAMES = [
    "terminal", "read_file", "write_file", "patch_file", "search_files", "list_directory",
    "web_search", "web_fetch", "memory_save", "memory_search", "todo_write", "todo_read",
    "python_exec", "http_request", "calendar_lookup", "send_message", "image_describe",
    "tool_search", "delegate_task",
]


def tool_schema(name, i):
    props = {}
    for j in range(6):
        props[f"{name}_arg{j}"] = {
            "type": ["string", "integer", "boolean", "array", "object", "number"][j % 6],
            "description": (
                f"Parameter {j} of {name}. Provide a precise value; when unsure, prefer the conservative "
                f"default and explain the choice in the final answer. This value is validated before the "
                f"call runs and rejected if it does not match the declared type (case {i}-{j})."
            ),
        }
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                f"The {name} tool. Use it when the task needs this capability; never call it speculatively. "
                f"Results come back as JSON with fields status, output and truncated. Long outputs are "
                f"truncated to 16 KB; page with the offset argument. Tool #{i} of {len(TOOL_NAMES)}."
            ),
            "parameters": {"type": "object", "properties": props, "required": [f"{name}_arg0"]},
        },
    }


def build_system(target_chars, salt):
    parts = [
        f"Session profile {salt}.",
        "You are a careful, friendly assistant running inside an agent harness. You can call tools, "
        "keep notes in memory, and delegate subtasks. Follow the operating rules below exactly.",
        "## Operating rules",
    ]
    rules = [
        "Read the user's request twice before acting.",
        "Prefer small, verifiable steps; check the result of every tool call.",
        "Never invent file contents, command output or citations.",
        "When a tool fails, report the error and try one sensible alternative.",
        "Keep answers concise unless the user asks for detail.",
        "Use metric units unless the user uses imperial units first.",
        "Summarize long tool output instead of pasting it verbatim.",
        "Ask a clarifying question only when the request is genuinely ambiguous.",
    ]
    for k, r in enumerate(rules):
        parts.append(f"{k + 1}. {r}")
    parts.append("## Available skills")
    for name, desc in SKILLS:
        parts.append(f"<skill name=\"{name}\">{desc} Load it with tool_search before first use.</skill>")
    parts.append("## Reference notes")
    k = 0
    body = "\n".join(parts)
    while len(body) < target_chars:
        name, desc = SKILLS[k % len(SKILLS)]
        parts.append(
            f"Note {k}: for {name} tasks ({desc.lower()}) start by restating the goal, list the inputs you "
            f"have, then plan at most five steps. Record decisions in memory_save with the tag '{name}'. "
            f"If a step touches files, read before writing and show a minimal diff."
        )
        k += 1
        body = "\n".join(parts)
    return body


def run(url, model, messages, tools, max_tokens):
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text.append(piece)
    t1 = time.perf_counter()
    ttft = (t_first or t1) - t0
    gen = t1 - (t_first or t1)
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", len(text))
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "ttft_s": ttft,
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "prefill_tps": ptok / ttft if ttft > 0 else 0.0,
        "completion_tokens": ctok,
        "decode_tps": max(0, ctok - 1) / gen if gen > 0 else 0.0,
        "text": "".join(text),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8050/v1/chat/completions")
    ap.add_argument("model", nargs="?", default="kimi-k3.1-pro")
    ap.add_argument("--target-chars", type=int, default=27600)
    ap.add_argument("--salt", default=str(int(time.time())))
    a = ap.parse_args()

    tools = [tool_schema(n, i) for i, n in enumerate(TOOL_NAMES)]
    system = build_system(a.target_chars, a.salt)
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Hi! Quick one: what is 391 + 9? Reply with the number and one short sentence."},
    ]
    r1 = run(a.url, a.model, msgs, tools, 48)
    print(f"Turn 1 (cold): prompt={r1['prompt_tokens']} cached={r1['cached_tokens']} TTFT={r1['ttft_s']:.2f}s "
          f"prefill={r1['prefill_tps']:.1f} tok/s | out={r1['completion_tokens']} decode={r1['decode_tps']:.2f} tok/s")
    print(f"  answer: {r1['text'][:200]!r}")
    msgs += [
        {"role": "assistant", "content": r1["text"]},
        {"role": "user", "content": "Thanks. Now double that number and explain in two sentences why caching a long, unchanged prompt prefix makes the second turn fast."},
    ]
    r2 = run(a.url, a.model, msgs, tools, 120)
    print(f"Turn 2 (cached): prompt={r2['prompt_tokens']} cached={r2['cached_tokens']} TTFT={r2['ttft_s']:.2f}s | "
          f"out={r2['completion_tokens']} decode={r2['decode_tps']:.2f} tok/s")
    print(f"  answer: {r2['text'][:300]!r}")
    print(json.dumps({"turn1": {k: v for k, v in r1.items() if k != 'text'}, "turn2": {k: v for k, v in r2.items() if k != 'text'}}))


if __name__ == "__main__":
    main()
