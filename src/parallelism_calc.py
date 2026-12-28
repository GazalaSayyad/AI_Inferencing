"""
Model Parallelism & Cluster Sharding Calculator.

Models how Tensor Parallelism (TP), Pipeline Parallelism (PP), Data Parallelism (DP),
and Expert Parallelism (EP) partition weights, KV cache, and collective communication
across multi-GPU inference clusters.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClusterConfig:
    model_params_b: float
    weight_bytes: float
    kv_total_gb: float
    num_layers: int
    tp: int = 1
    pp: int = 1
    dp: int = 1

    @property
    def total_gpus(self) -> int:
        return self.tp * self.pp * self.dp

    def per_gpu_weight_gb(self) -> float:
        """Weights split across TP × PP; replicated across DP."""
        total_weight_gb = self.model_params_b * self.weight_bytes
        return total_weight_gb / (self.tp * self.pp)

    def per_gpu_kv_gb(self) -> float:
        """KV cache heads split across TP and layers split across PP."""
        return self.kv_total_gb / (self.tp * self.pp)

    def per_gpu_total_vram_gb(self, activation_overhead_gb: float = 0.8) -> float:
        return self.per_gpu_weight_gb() + self.per_gpu_kv_gb() + activation_overhead_gb

    def allreduce_calls_per_token(self) -> int:
        """Megatron-LM style TP requires 2 AllReduce collectives per transformer layer (Attn + MLP)."""
        return 0 if self.tp <= 1 else 2 * self.num_layers
