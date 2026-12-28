"""
LLM Inference Unit Economics Calculator.

Connects hardware hourly cost ($/GPU-hr), cluster size, achieved Goodput (tok/s),
and effective duty cycle utilization into exact $/1M tokens and tokens/dollar.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EconomicsConfig:
    gpu_hourly_usd: float
    num_gpus: int
    achieved_tok_per_sec: float
    utilization: float = 0.65  # Real-world duty cycle accounting for diurnal traffic

    def effective_tok_per_sec(self) -> float:
        return max(1e-6, self.achieved_tok_per_sec * self.utilization)

    def hourly_cluster_cost(self) -> float:
        return self.gpu_hourly_usd * self.num_gpus

    def cost_per_million_tokens_usd(self) -> float:
        tokens_per_hour = self.effective_tok_per_sec() * 3600.0
        return (self.hourly_cluster_cost() / tokens_per_hour) * 1_000_000.0

    def tokens_per_dollar(self) -> float:
        return 1_000_000.0 / self.cost_per_million_tokens_usd()
