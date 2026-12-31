"""Open-loop load test for an OpenAI-compatible inference endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

import aiohttp


def validate_base_url(base_url: str, allowed_hosts: Optional[Set[str]] = None) -> str:
    """Restrict benchmark requests to an explicitly allowed HTTP(S) host."""
    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError("Invalid inference endpoint URL") from exc

    if (
        parsed.scheme not in {"http", "https"}
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Endpoint must be an HTTP(S) URL without credentials, query, or fragment")

    default_hosts = {"localhost", "127.0.0.1", "::1"}
    hosts = allowed_hosts if allowed_hosts is not None else default_hosts
    permitted_hosts = {host.rstrip(".").lower() for host in hosts}
    if hostname.rstrip(".").lower() not in permitted_hosts:
        raise ValueError(
            f"Endpoint host {hostname!r} is not allowed; pass --allow-host with the exact host to opt in"
        )

    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def parse_stream_event(data: str) -> Tuple[Optional[str], Optional[int]]:
    event = json.loads(data)
    choices = event.get("choices", [])
    content = None
    if choices:
        content = choices[0].get("delta", {}).get("content")
    usage = event.get("usage") or {}
    return content, usage.get("completion_tokens")


async def iter_sse_data(content: Any):
    async for raw in content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data: "):
            yield line[6:]


async def send_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> Dict[str, Any]:
    started = time.perf_counter()
    first = None
    output_chunks = 0
    output_tokens = None
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with session.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=payload,
        allow_redirects=False,
    ) as resp:
        if 300 <= resp.status < 400:
            raise RuntimeError(f"Inference endpoint returned an unexpected redirect: {resp.status}")
        resp.raise_for_status()
        async for data in iter_sse_data(resp.content):
            if data == "[DONE]":
                break
            content, reported_tokens = parse_stream_event(data)
            if reported_tokens is not None:
                output_tokens = reported_tokens
            if content:
                if first is None:
                    first = time.perf_counter()
                output_chunks += 1
    ended = time.perf_counter()
    ttft = ((first or ended) - started) * 1000
    tpot = None
    if first is not None and output_tokens is not None:
        tpot = ((ended - first) * 1000) / max(1, output_tokens - 1)
    return {
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "e2e_ms": (ended - started) * 1000,
        "tokens": output_tokens,
        "output_chunks": output_chunks,
    }


async def run_open_loop(
    base_url: str,
    model: str,
    arrival_rate: float,
    duration: float,
    max_tokens: int,
) -> list[Dict[str, Any]]:
    import random

    if arrival_rate <= 0 or duration <= 0 or max_tokens <= 0:
        raise ValueError("arrival rate, duration, and max_tokens must be greater than zero")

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


def percentile(values: list[float], percentile: float) -> Optional[float]:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, int(percentile * len(ordered)))]


async def main_async() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="explicitly allow a non-loopback endpoint hostname (repeatable)",
    )
    args = parser.parse_args()

    allowed_hosts = {"localhost", "127.0.0.1", "::1", *args.allow_host}
    base_url = validate_base_url(args.base_url, allowed_hosts)
    wall_started = time.monotonic()
    rows = await run_open_loop(base_url, args.model, args.arrival_rate, args.duration, args.max_tokens)
    wall_s = time.monotonic() - wall_started
    ttft = [r["ttft_ms"] for r in rows]
    tpot = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
    token_counts = [r["tokens"] for r in rows]
    print(json.dumps({
        "requests": len(rows),
        "arrival_rate_rps": args.arrival_rate,
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "tpot_p95_ms": percentile(tpot, 0.95),
        "completed_tokens": (
            sum(count for count in token_counts if count is not None)
            if all(count is not None for count in token_counts)
            else None
        ),
        "wall_s": wall_s,
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main_async())
