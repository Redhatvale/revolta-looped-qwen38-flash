"""A/B benchmark for ReVolta Qwen3.8-Flash-Next (T=1 baseline vs T=2 looped).

Measures:
  - TTFT, decode tok/s, total tokens (reasoning + content), wall-clock time
  - MTP speculative decoding acceptance rate (from /metrics delta)
  - Quality on coding, Romanian, and logic prompts
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8080"

PROMPTS = [
    {
        "id": "code_algo",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Scrie în Python o funcție `min_window_subseq(s: str, t: str) -> str` "
                    "care găsește cel mai scurt substring contiguu din `s` care conține `t` "
                    "ca subsecvență (ordine păstrată, nu neapărat contiguu). "
                    "Complexitate O(|s|*|t|) timp, O(|t|) spațiu. Include 3 teste edge-case."
                ),
            }
        ],
    },
    {
        "id": "romanian_tech",
        "max_tokens": 768,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explică pe scurt, în română corectă și naturală (fără romgleză excesivă), "
                    "diferența dintre Tensor Parallelism și Pipeline Parallelism la inferența LLM-urilor "
                    "pe 4 GPU-uri legate prin NVLink. Când câștigă fiecare?"
                ),
            }
        ],
    },
    {
        "id": "logic_math",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Într-un turneu cu 13 echipe, fiecare echipă joacă exact o dată cu fiecare "
                    "dintre celelalte echipe (fără egaluri). Demonstrează sau infirmă dacă e posibil "
                    "ca fiecare echipă să câștige exact același număr de meciuri și, dacă da, "
                    "câte victorii are fiecare și care e numărul total de meciuri."
                ),
            }
        ],
    },
    {
        "id": "en_code_async",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a clean, production-grade Python asyncio token-bucket rate limiter "
                    "class `AsyncRateLimiter(rate: float, capacity: int)` with async context "
                    "manager support, monotonic clock, zero busy-waiting, and 3 unit tests."
                ),
            }
        ],
    },
]


def get_metrics() -> dict[str, float]:
    out = {}
    try:
        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if "spec_decode" in line or "mtp" in line.lower():
                m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+-]+)", line)
                if m:
                    out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    except Exception as e:
        out["error"] = str(e)
    return out


def get_model_id() -> str:
    with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def run_stream_prompt(model: str, p: dict) -> dict:
    payload = {
        "model": model,
        "messages": p["messages"],
        "max_tokens": p["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts = []
    reasoning_parts = []
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
    t1 = time.perf_counter()
    comp_tokens = (usage or {}).get("completion_tokens", 0)
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    ttft = (first_tok_t - t0) if first_tok_t else (t1 - t0)
    decode_s = max(1e-6, (t1 - first_tok_t) if first_tok_t else (t1 - t0))
    tok_s = (comp_tokens - 1) / decode_s if comp_tokens > 1 else comp_tokens / decode_s
    return {
        "id": p["id"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 3),
        "wall_s": round(t1 - t0, 3),
        "decode_tok_s": round(tok_s, 2),
        "reasoning_chars": len("".join(reasoning_parts)),
        "content_chars": len("".join(content_parts)),
        "content_preview": "".join(content_parts)[:400],
    }


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    out_path = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/bench_{label}.json"
    model = get_model_id()
    print(f"[{label}] Model: {model}")
    # Warmup 1 short call
    _ = run_stream_prompt(model, {"id": "warmup", "max_tokens": 16, "messages": [{"role": "user", "content": "Salut!"}]})
    m0 = get_metrics()
    results = []
    for p in PROMPTS:
        r = run_stream_prompt(model, p)
        results.append(r)
        print(
            f"  {r['id']:14s}: {r['completion_tokens']:4d} tok | "
            f"TTFT={r['ttft_s']:.2f}s | wall={r['wall_s']:.2f}s | "
            f"decode={r['decode_tok_s']:.1f} tok/s | reasoning_ch={r['reasoning_chars']} content_ch={r['content_chars']}"
        )
    m1 = get_metrics()
    delta_metrics = {}
    for k in set(m0) | set(m1):
        if isinstance(m0.get(k, 0.0), float) and isinstance(m1.get(k, 0.0), float):
            d = m1.get(k, 0.0) - m0.get(k, 0.0)
            if abs(d) > 1e-9:
                delta_metrics[k] = round(d, 4)
    print(f"[{label}] Spec-decode / MTP metric deltas:")
    for k, v in sorted(delta_metrics.items()):
        print(f"  {k}: {v}")
    with open(out_path, "w") as f:
        json.dump({"label": label, "model": model, "results": results, "spec_deltas": delta_metrics}, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
