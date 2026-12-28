"""End-to-end local verification of PyTorch, ONNX, Safetensors, SDPA, INT8 KV, and Engine logic."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mini_engine import ContinuousScheduler, EngineRequest, PagedKVPool, PrefixCacheManager
from parallelism_calc import ClusterConfig


class TestInferencePrimitivesE2E(unittest.TestCase):
    def test_onnx_export_and_ort_parity(self):
        class MiniSwiGLU(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(64, 128, bias=False)
                self.up = nn.Linear(64, 128, bias=False)
                self.down = nn.Linear(128, 64, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down(F.silu(self.gate(x)) * self.up(x))

        block = MiniSwiGLU().eval()
        x = torch.randn(1, 8, 64)
        with torch.inference_mode():
            pt_out = block(x).numpy()

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "swiglu.onnx"
            torch.onnx.export(
                block, x, str(onnx_path),
                input_names=["x"], output_names=["y"],
                opset_version=17,
                dynamo=False,
            )
            onnx.checker.check_model(onnx.load(str(onnx_path)))
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"x": x.numpy()})[0]
            self.assertLess(float(np.max(np.abs(pt_out - ort_out))), 1e-4)

    def test_safetensors_zero_copy_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "weights.safetensors"
            w = torch.randn(16, 32)
            save_file({"layer0.weight": w}, str(st_path))
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                loaded = f.get_tensor("layer0.weight")
                self.assertTrue(torch.allclose(w, loaded))

    def test_sdpa_matches_naive_causal_attention(self):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 32, 16)
        k = torch.randn(2, 4, 32, 16)
        v = torch.randn(2, 4, 32, 16)

        with torch.inference_mode():
            sdpa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16)
            mask = torch.triu(torch.ones(32, 32, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            naive_out = torch.matmul(torch.softmax(scores, dim=-1), v)
        self.assertLess((sdpa_out - naive_out).abs().max().item(), 1e-5)

    def test_int8_kv_quantization_accuracy(self):
        torch.manual_seed(42)
        k_fp = torch.randn(1, 2, 64, 64)
        scale = k_fp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        k_q = torch.clamp(torch.round(k_fp / scale), -127, 127).to(torch.int8)
        k_rec = k_q.to(k_fp.dtype) * scale
        rel_err = (k_fp - k_rec).abs().mean().item() / k_fp.abs().mean().item()
        self.assertLess(rel_err, 0.02)

    def test_full_scheduler_lifecycle(self):
        pool = PagedKVPool(num_layers=2, num_blocks=16, block_size=4, num_kv_heads=2, head_dim=8)
        prefix = PrefixCacheManager(block_size=4)
        sched = ContinuousScheduler(pool=pool, max_batch_reqs=2, max_num_batched_tokens=8, prefix_cache=prefix)

        r1 = EngineRequest("r1", [1, 2, 3, 4, 5, 6, 7, 8], max_new_tokens=2)
        r2 = EngineRequest("r2", [1, 2, 3, 4, 9, 10], max_new_tokens=2)
        sched.add_request(r1)
        plan = sched.step_plan()
        self.assertEqual(plan.total_batched_tokens, 8)
        r1.prefilled_tokens = 8
        prefix.register_prompt_blocks(r1.prompt_ids, r1.block_table)

        sched.add_request(r2)
        plan2 = sched.step_plan()
        self.assertEqual(r2.cached_prefix_tokens, 4)
        self.assertEqual(len(plan2.decode_reqs), 1)
        self.assertEqual(plan2.prefill_chunks[0][1], 2)

        cfg = ClusterConfig(model_params_b=70.0, weight_bytes=1.0, kv_total_gb=16.0, num_layers=80, tp=4)
        self.assertAlmostEqual(cfg.per_gpu_weight_gb(), 17.5)


if __name__ == "__main__":
    unittest.main()
