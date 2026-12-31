"""Open-loop load test for an OpenAI-compatible inference endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any, Dict

import aiohttp


async def send_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> Dict[str, Any]:
    started = time.perf_counter()
    first = None
    tokens = 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            for line in raw.decode("utf-8").splitlines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                content = event["choices"][0].get("delta", {}).get("content")
                if content:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    tokens += 1
    ended = time.perf_counter()
    ttft = ((first or ended) - started) * 1000
    tpot = ((ended - (first or ended)) * 1000) / max(1, tokens - 1)
    return {"ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": (ended - started) * 1000, "tokens": tokens}


async def run_open_loop(
    base_url: str,
    model: str,
    arrival_rate: float,
    duration: float,
    max_tokens: int,
) -> list[Dict[str, Any]]:
    import random

    rng = random.Random(42)
    now = 0.0
    tasks = []
    async with aiohttp.ClientSession() as session:
        loop_started = time.monotonic()
        while now < duration:
            now += rng.expovariate(arrival_rate)
            if now >= duration:
                break
            await asyncio.sleep(max(0, now - (time.monotonic() - loop_started)))
            tasks.append(asyncio.create_task(send_request(session, base_url, model, "Explain open-loop LLM load testing.", max_tokens)))
        return await asyncio.gather(*tasks)


def percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(percentile * len(ordered)))]


async def main_async() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    rows = await run_open_loop(args.base_url, args.model, args.arrival_rate, args.duration, args.max_tokens)
    ttft = [r["ttft_ms"] for r in rows]
    tpot = [r["tpot_ms"] for r in rows]
    elapsed = max(r["e2e_ms"] for r in rows) / 1000 if rows else args.duration
    print(json.dumps({
        "requests": len(rows),
        "arrival_rate_rps": args.arrival_rate,
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "tpot_p95_ms": percentile(tpot, 0.95),
        "completed_tokens": sum(r["tokens"] for r in rows),
        "wall_s": elapsed,
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main_async())
