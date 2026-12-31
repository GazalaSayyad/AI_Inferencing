"""Unit tests for src/mini_engine.py (PagedKVPool, PrefixCacheManager, ContinuousScheduler)."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import torch  # noqa: F401
    from mini_engine import ContinuousScheduler, EngineRequest, PagedKVPool, PrefixCacheManager
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local environment")
class TestMiniEngine(unittest.TestCase):
    def test_paged_pool_and_prefix_cache(self):
        pool = PagedKVPool(
            num_layers=2, num_blocks=16, block_size=4, num_kv_heads=2, head_dim=8, device="cpu"
        )
        prefix = PrefixCacheManager(block_size=4)

        req1 = EngineRequest("r1", [10, 11, 12, 13, 14, 15, 16, 17, 99], max_new_tokens=4)
        pool.ensure_blocks_for_tokens(req1, len(req1.prompt_ids))
        self.assertEqual(len(req1.block_table), 3)
        prefix.register_prompt_blocks(req1.prompt_ids, req1.block_table)

        # Second request shares first 8 tokens (2 full blocks of size 4)
        req2_prompt = [10, 11, 12, 13, 14, 15, 16, 17, 42]
        matched_blks, matched_toks, _ = prefix.match_prefix(req2_prompt, pool)
        self.assertEqual(matched_toks, 8)
        self.assertEqual(matched_blks, req1.block_table[:2])

        # Freeing req1 keeps shared blocks alive for req2 until req2 frees them
        req2 = EngineRequest("r2", req2_prompt, max_new_tokens=4, block_table=matched_blks)
        pool.free_request_blocks(req1)
        self.assertEqual(pool.num_used(), 2)
        pool.free_request_blocks(req2)
        self.assertEqual(pool.num_used(), 0)

    def test_chunked_prefill_and_continuous_scheduler(self):
        pool = PagedKVPool(
            num_layers=2, num_blocks=32, block_size=4, num_kv_heads=2, head_dim=8, device="cpu"
        )
        sched = ContinuousScheduler(pool=pool, max_batch_reqs=2, max_num_batched_tokens=6)
        r1 = EngineRequest("r1", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], max_new_tokens=2)
        r2 = EngineRequest("r2", [1, 2, 3, 4], max_new_tokens=2)
        sched.add_request(r1)
        sched.add_request(r2)

        plan1 = sched.step_plan()
        self.assertEqual(plan1.total_batched_tokens, 6)
        self.assertEqual(len(plan1.prefill_chunks), 1)
        self.assertEqual(plan1.prefill_chunks[0][1], 6)


from parallelism_calc import ClusterConfig
from unit_economics import EconomicsConfig
from infrastructure_lab import (
    InferenceReplica,
    estimate_interconnect_scale,
    open_loop_arrivals,
    prefix_hash,
    route_request,
)
from modality_lab import VLMRequest, VoiceTurn
from moe_and_evals import (
    MoEConfig,
    compute_kl_divergence,
    compute_perplexity_from_logits,
    simulate_poisson_queue,
)


class TestParallelismCalc(unittest.TestCase):
    def test_70b_tp8_sharding(self):
        cfg = ClusterConfig(
            model_params_b=70.0,
            weight_bytes=2.0,
            kv_total_gb=32.0,
            num_layers=80,
            tp=8,
            pp=1,
            dp=2,
        )
        self.assertEqual(cfg.total_gpus, 16)
        self.assertAlmostEqual(cfg.per_gpu_weight_gb(), 17.5)
        self.assertAlmostEqual(cfg.per_gpu_kv_gb(), 4.0)
        self.assertEqual(cfg.allreduce_calls_per_token(), 160)


class TestUnitEconomics(unittest.TestCase):
    def test_cost_per_million_tokens(self):
        eco = EconomicsConfig(
            gpu_hourly_usd=0.35,
            num_gpus=1,
            achieved_tok_per_sec=1000.0,
            utilization=0.5,
        )
        # 500 tok/s * 3600s = 1.8M tok/hr -> $0.35 / 1.8 = $0.1944... / 1M tok
        self.assertAlmostEqual(eco.cost_per_million_tokens_usd(), 0.35 / 1.8, places=4)
        self.assertGreater(eco.tokens_per_dollar(), 5_000_000)


class TestMoeAndEvals(unittest.TestCase):
    def test_moe_config_sparsity(self):
        ds = MoEConfig("DeepSeek-V3", 671.0, 37.0, 256, 8, weight_bytes=1.0, expert_parallel=8, tensor_parallel=1)
        self.assertAlmostEqual(ds.per_gpu_weight_vram_gb(), 671.0 / 8.0)
        self.assertGreater(ds.sparsity_ratio(), 18.0)

    def test_poisson_queue_cliff(self):
        low = simulate_poisson_queue(arrival_rate_rps=6.0, service_rate_rps=20.0, max_kv_slots=12)
        high = simulate_poisson_queue(arrival_rate_rps=19.2, service_rate_rps=20.0, max_kv_slots=12)
        self.assertGreater(high["p99_queue_wait_ms"], low["p99_queue_wait_ms"] * 3.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for logit eval tests")
    def test_kl_and_perplexity(self):
        import torch
        logits = torch.randn(1, 6, 32)
        targets = torch.randint(0, 32, (1, 6))
        self.assertAlmostEqual(compute_kl_divergence(logits, logits), 0.0, places=5)
        self.assertGreater(compute_kl_divergence(logits, logits + torch.randn_like(logits) * 0.5), 0.0)
        self.assertGreater(compute_perplexity_from_logits(logits, targets), 1.0)


class TestInfrastructureLab(unittest.TestCase):
    def test_cache_aware_routing(self):
        key = prefix_hash(["shared system prompt"])
        replicas = [
            InferenceReplica("pod-a", kv_usage=0.90, waiting=8),
            InferenceReplica("pod-b", kv_usage=0.50, waiting=2, prefix_hashes={key}),
        ]
        selected = route_request(replicas, ["shared system prompt"])
        self.assertEqual(selected.name, "pod-b")

    def test_open_loop_arrivals_are_monotonic(self):
        arrivals = open_loop_arrivals(duration_s=2.0, arrival_rate_rps=5.0)
        self.assertEqual(len(arrivals), len(set(arrivals)))
        self.assertTrue(all(a < b for a, b in zip(arrivals, arrivals[1:])))

    def test_interconnect_and_modality_models(self):
        latency = estimate_interconnect_scale(payload_bytes=1_000_000, bandwidth_gbps=100, latency_us=5)
        self.assertGreater(latency, 0.0)
        self.assertEqual(VLMRequest(image_tiles=4).visual_tokens(), 1024)
        self.assertGreater(VoiceTurn(50, 80, 200, 400, 50).total_ms(), 700)


if __name__ == "__main__":
    unittest.main()
