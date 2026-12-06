#!/usr/bin/env python3
"""End-to-end 6-test OpenAI API benchmark suite for Kimi-K3.1-Pro EXLR8 TP=2 + DSpark."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8050/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "kimi-k3.1-pro"


def run_stream(name, messages, max_tokens=200, temperature=0.0, extra_body=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})

    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    content_parts = []
    reasoning_parts = []
    usage = None

    with urllib.request.urlopen(req, timeout=300) as resp:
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
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = (t_end - t_first) if t_first else 0.0
    ptoks = usage.get("prompt_tokens", 0) if usage else 0
    ctoks = usage.get("completion_tokens", chunks) if usage else chunks
    prefill_tps = ptoks / ttft if ttft > 0 and ptoks > 0 else 0.0
    dec_tps = max(0, ctoks - 1) / gen_s if gen_s > 0 and ctoks > 1 else 0.0

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    print(f"\n=== {name} ===")
    print(f"  prompt={ptoks} tok | prefill={ttft*1e3:.1f} ms ({prefill_tps:.1f} tok/s)")
    print(f"  gen={ctoks} tok in {gen_s:.2f}s | DECODE = {dec_tps:.2f} tok/s ({(gen_s*1e3/max(1,ctoks-1)):.2f} ms/tok)")
    if reasoning:
        print(f"  [reasoning preview]: {reasoning[:160].replace(chr(10), ' ')}...")
    print(f"  [content preview]:   {content[:260].replace(chr(10), ' ')}")
    return {
        "name": name,
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "ttft_ms": ttft * 1e3,
        "prefill_tps": prefill_tps,
        "decode_tps": dec_tps,
        "content": content,
        "reasoning": reasoning,
    }


def main():
    results = []

    results.append(run_stream(
        "1. Factual Prose (no-think)",
        [{"role": "user", "content": "State the capital of France, compute 37 * 43, and then write a concise 3-sentence paragraph explaining how unified memory bandwidth affects LLM token generation speed."}],
        max_tokens=160,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ))

    results.append(run_stream(
        "2. Math & Reasoning (think)",
        [{"role": "user", "content": "A train leaves station A at 60 km/h. Two hours later, a faster train leaves station A on the same track at 90 km/h. How many hours after the second train leaves will it catch up, and how far from station A?"}],
        max_tokens=220,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    ))

    results.append(run_stream(
        "3. Python Codegen (no-think)",
        [{"role": "user", "content": "Write a clean, self-contained Python implementation of an LRU cache with O(1) get and put using a doubly linked list and dictionary, plus a short test."}],
        max_tokens=260,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ))

    src_code = '''class RingBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = [None] * capacity
        self.head = 0
        self.tail = 0
        self.size = 0

    def push(self, item):
        if self.size == self.capacity:
            self.head = (self.head + 1) % self.capacity
        else:
            self.size += 1
        self.data[self.tail] = item
        self.tail = (self.tail + 1) % self.capacity

    def pop(self):
        if self.size == 0:
            raise IndexError("empty")
        item = self.data[self.head]
        self.data[self.head] = None
        self.head = (self.head + 1) % self.capacity
        self.size -= 1
        return item

    def peek(self):
        if self.size == 0:
            return None
        return self.data[self.head]
'''
    results.append(run_stream(
        "4. Copy-Heavy Code Refactor (--drafts target)",
        [{"role": "user", "content": f"Add Python type hints (Generic[T]) and docstrings to every method of this class while keeping all method bodies and logic identical. Output only the updated Python code.\n\n```python\n{src_code}\n```"}],
        max_tokens=280,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ))

    filler = "The observatory recorded steady atmospheric transparency across the northern ridge while calibration instruments logged nominal thermal drift throughout the night. "
    hay_1400 = (filler * 28) + "\nSECRET CODEWORD ALPHA: ORION-7492-COBALT.\n" + (filler * 28)
    results.append(run_stream(
        "5. Medium Prefill (~1.4K, Dense MLA) + Needle",
        [{"role": "user", "content": f"{hay_1400}\n\nWhat is SECRET CODEWORD ALPHA? Answer in one short sentence."}],
        max_tokens=60,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ))

    hay_4600 = (filler * 95) + "\nSECRET CODEWORD OMEGA: HELIOS-9183-QUARTZ.\n" + (filler * 95)
    results.append(run_stream(
        "6. DSA Sparse Long Context (~4.6K > 2048!) + Needle",
        [{"role": "user", "content": f"{hay_4600}\n\nWhat is SECRET CODEWORD OMEGA? Answer in one short sentence, then write two sentences describing why sparse attention scales to long contexts."}],
        max_tokens=110,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ))

    print("\n================ SUMMARY ================")
    for r in results:
        print(f"{r['name']:48s} | in={r['prompt_tokens']:5d} ({r['prefill_tps']:5.1f} t/s) | out={r['completion_tokens']:4d} | decode={r['decode_tps']:6.2f} tok/s")


if __name__ == "__main__":
    main()
