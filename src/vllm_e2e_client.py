"""
Standalone End-to-End vLLM OpenAI-Compatible Load Benchmark & Prometheus Metrics Client.

Usage (against a running `vllm serve` endpoint):
    python src/vllm_e2e_client.py --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from typing import Any, Dict, List
import urllib.request


def stream_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    system_prompt: str = "You are a concise AI inference engineer.",
) -> Dict[str, Any]:
    """Send a streaming chat completion request and measure TTFT, TPOT, and E2E."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_times: List[float] = []
    tokens_seen = 0

    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                else:
                    chunk_times.append(now)
                tokens_seen += 1

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t_start) if t_first else (t_end - t_start)) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    decode_ms = (t_end - (t_first or t_start)) * 1000.0
    tpot_ms = decode_ms / max(1, tokens_seen - 1) if tokens_seen > 1 else 0.0

    return {
        "tokens": tokens_seen,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
    }


def run_concurrency_sweep(
    base_url: str,
    model: str,
    concurrencies: List[int],
    requests_per_level: int = 8,
    max_tokens: int = 64,
) -> List[Dict[str, Any]]:
    """Benchmark TTFT, TPOT, and aggregate throughput across concurrency levels."""
    prompts = [
        f"Request #{i}: Explain why PagedAttention reduces KV cache fragmentation in 2 sentences."
        for i in range(requests_per_level)
    ]
    summary: List[Dict[str, Any]] = []

    for conc in concurrencies:
        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(stream_chat_completion, base_url, model, p, max_tokens)
                for p in prompts
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        wall_sec = time.perf_counter() - t0

        total_tokens = sum(r["tokens"] for r in results)
        ttfts = sorted(r["ttft_ms"] for r in results)
        tpots = sorted(r["tpot_ms"] for r in results)
        p95_idx = min(len(results) - 1, int(0.95 * len(results)))

        summary.append({
            "concurrency": conc,
            "requests": len(results),
            "wall_sec": round(wall_sec, 2),
            "throughput_tok_s": round(total_tokens / wall_sec, 1),
            "ttft_p50_ms": round(ttfts[len(ttfts) // 2], 1),
            "ttft_p95_ms": round(ttfts[p95_idx], 1),
            "tpot_p50_ms": round(tpots[len(tpots) // 2], 1),
            "tpot_p95_ms": round(tpots[p95_idx], 1),
        })
    return summary


def fetch_vllm_prometheus_metrics(metrics_url: str = "http://localhost:8000/metrics") -> Dict[str, float]:
    """Parse key vLLM Prometheus gauges/counters from /metrics."""
    interesting = (
        "vllm:kv_cache_usage_perc",   # current vLLM name
        "vllm:gpu_cache_usage_perc",  # name used by older vLLM releases
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_queries",
    )
    parsed: Dict[str, float] = {}
    with urllib.request.urlopen(metrics_url, timeout=10) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line or line.startswith("#"):
                continue
            for prefix in interesting:
                if line.startswith(prefix):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            parsed[parts[0]] = float(parts[-1])
                        except ValueError:
                            pass
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible vLLM endpoint.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--concurrencies", default="1,2,4,8")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    concs = [int(c.strip()) for c in args.concurrencies.split(",") if c.strip()]
    rows = run_concurrency_sweep(args.base_url, args.model, concs, args.requests, args.max_tokens)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
