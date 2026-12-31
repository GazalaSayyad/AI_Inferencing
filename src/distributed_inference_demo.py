"""CPU or CUDA collectives demo for TP/PP/EP concepts.

Use one process for CPU Gloo. Use torchrun with NCCL on a CUDA cluster:
  torchrun --nproc_per_node=8 src/distributed_inference_demo.py
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args()

    dist.init_process_group(backend=args.backend)
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = "cuda" if args.backend == "nccl" else "cpu"

    shard = torch.tensor([rank + 1.0], device=device)
    if rank == 0:
        print(f"world_size={world}; backend={args.backend}; device={device}")

    started = time.perf_counter()
    dist.all_reduce(shard, op=dist.ReduceOp.SUM)
    elapsed_ms = (time.perf_counter() - started) * 1000

    if rank == 0:
        expected = sum(range(1, world + 1))
        print(f"all_reduce_sum={shard.item():.1f}; expected={expected:.1f}; latency={elapsed_ms:.3f} ms")
        assert abs(shard.item() - expected) < 1e-5

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
