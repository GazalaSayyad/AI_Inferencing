"""Small infrastructure simulations that run locally without Kubernetes or GPUs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Iterable, List


@dataclass
class InferenceReplica:
    name: str
    kv_usage: float
    waiting: int
    healthy: bool = True
    prefix_hashes: set[str] | None = None

    def __post_init__(self) -> None:
        if self.prefix_hashes is None:
            self.prefix_hashes = set()


def prefix_hash(messages: Iterable[str]) -> str:
    text = "\n".join(messages).encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def route_request(
    replicas: List[InferenceReplica],
    prefix_tokens: Iterable[str],
) -> InferenceReplica:
    """Route to a healthy replica holding the longest matching warm prefix."""
    key = prefix_hash(prefix_tokens)
    candidates = [r for r in replicas if r.healthy]
    if not candidates:
        raise RuntimeError("No healthy inference replica")
    warm = [r for r in candidates if key in (r.prefix_hashes or set())]
    pool = warm or candidates
    return min(pool, key=lambda r: (r.waiting, r.kv_usage))


def open_loop_arrivals(duration_s: float, arrival_rate_rps: float, seed: int = 42) -> List[float]:
    """Generate independent Poisson request arrival timestamps."""
    rng = random.Random(seed)
    arrivals: List[float] = []
    now = 0.0
    while now < duration_s:
        now += rng.expovariate(arrival_rate_rps)
        if now < duration_s:
            arrivals.append(now)
    return arrivals


def estimate_interconnect_scale(
    payload_bytes: int,
    bandwidth_gbps: float,
    latency_us: float,
) -> float:
    """Estimate one-way transfer time in milliseconds."""
    bandwidth_bytes_s = bandwidth_gbps * 1e9 / 8
    return latency_us / 1000.0 + (payload_bytes / bandwidth_bytes_s) * 1000.0
