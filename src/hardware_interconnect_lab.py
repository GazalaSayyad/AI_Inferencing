"""Measure host bandwidth and optional CUDA peer/NCCL topology."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess


def nvidia_smi_json() -> list[dict]:
    try:
        output = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,clocks.current.sm",
            "--format=csv,noheader,nounits",
        ], text=True)
        rows = []
        for line in output.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 5:
                rows.append({
                    "index": int(fields[0]),
                    "name": fields[1],
                    "memory_total_mib": int(fields[2]),
                    "memory_free_mib": int(fields[3]),
                    "sm_clock_mhz": int(fields[4]),
                })
        return rows
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload-mib", type=int, default=64)
    args = parser.parse_args()

    report = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpus": nvidia_smi_json(),
        "payload_mib": args.payload_mib,
    }

    try:
        import torch
        report["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["cuda_devices"] = torch.cuda.device_count()
            report["p2p_pairs"] = [
                [i, j, torch.cuda.can_device_access_peer(i, j)]
                for i in range(torch.cuda.device_count())
                for j in range(torch.cuda.device_count())
                if i != j
            ]
    except ImportError:
        report["torch_cuda_available"] = False

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
