"""
Mixture-of-Experts (MoE), Quality Regression Evals (Perplexity / KL-Div),
and Open-Loop Poisson Queuing Simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MoEConfig:
    """Models memory footprint vs active FLOPs in sparse Mixture-of-Experts LLMs."""

    name: str
    total_params_b: float
    active_params_b: float
    num_routed_experts: int
    top_k: int
    weight_bytes: float = 2.0  # 2.0 = BF16/FP16, 1.0 = FP8, 0.55 = 4-bit
    expert_parallel: int = 1
    tensor_parallel: int = 1

    def total_weight_vram_gb(self) -> float:
        return self.total_params_b * self.weight_bytes

    def per_gpu_weight_vram_gb(self) -> float:
        return self.total_weight_vram_gb() / max(1, self.expert_parallel * self.tensor_parallel)

    def sparsity_ratio(self) -> float:
        return self.total_params_b / max(1e-6, self.active_params_b)

    def active_flops_per_token_tflops(self) -> float:
        """Approximate linear forward FLOPs per token ≈ 2 × active_params."""
        return (2.0 * self.active_params_b * 1e9) / 1e12


def compute_kl_divergence(ref_logits: torch.Tensor, quant_logits: torch.Tensor) -> float:
    """
    Compute mean KL(P_ref || P_quant) across token positions.

    Input shape: [batch, seq_len, vocab_size] or [seq_len, vocab_size].
    """
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_quant = F.log_softmax(quant_logits.float(), dim=-1)
    kl = torch.sum(p_ref * (log_p_ref - log_p_quant), dim=-1)
    return float(kl.mean().item())


def compute_perplexity_from_logits(logits: torch.Tensor, target_ids: torch.Tensor) -> float:
    """
    Compute next-token Perplexity from causal LM logits [B, S, V] and target_ids [B, S].
    """
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = target_ids[..., 1:].contiguous()
    nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )
    return float(math.exp(min(20.0, nll.item())))


def simulate_poisson_queue(
    arrival_rate_rps: float,
    service_rate_rps: float,
    max_kv_slots: int,
    num_requests: int = 300,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Discrete-event open-loop M/M/1-style queue simulator illustrating Little's Law
    and KV cache preemption storms when utilization rho >= 0.90.
    """
    rng = random.Random(seed)
    t_arrival = 0.0
    t_server_free = 0.0
    wait_times_ms: List[float] = []
    preemptions = 0
    active_end_times: List[float] = []

    for _ in range(num_requests):
        inter_arrival = rng.expovariate(arrival_rate_rps)
        t_arrival += inter_arrival
        service_time = rng.expovariate(service_rate_rps)

        # Evict completed requests
        active_end_times = [et for et in active_end_times if et > t_arrival]
        if len(active_end_times) >= max_kv_slots:
            preemptions += 1

        start_t = max(t_arrival, t_server_free)
        finish_t = start_t + service_time
        t_server_free = finish_t
        active_end_times.append(finish_t)
        wait_times_ms.append((start_t - t_arrival) * 1000.0)

    wait_sorted = sorted(wait_times_ms)
    p50 = wait_sorted[len(wait_sorted) // 2]
    p99 = wait_sorted[min(len(wait_sorted) - 1, int(0.99 * len(wait_sorted)))]
    return {
        "utilization_rho": arrival_rate_rps / service_rate_rps,
        "p50_queue_wait_ms": p50,
        "p99_queue_wait_ms": p99,
        "kv_preemption_events": float(preemptions),
    }
