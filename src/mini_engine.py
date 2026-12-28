"""
Educational From-Scratch LLM Inference Engine Components.

Implements clean, testable building blocks inspired by vLLM & Eason Huang's
from-scratch LLM inference engine:
  1. PagedKVPool (Virtual -> Physical KV Block Tables)
  2. PrefixCacheManager (Hash-chained shared prompt block reuse)
  3. ContinuousScheduler (Iteration-level scheduling + Chunked Prefill)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import hashlib
import torch


@dataclass
class EngineRequest:
    """Represents a single inference request tracked across scheduler steps."""

    req_id: str
    prompt_ids: List[int]
    max_new_tokens: int
    prefilled_tokens: int = 0
    generated_ids: List[int] = field(default_factory=list)
    block_table: List[int] = field(default_factory=list)
    cached_prefix_tokens: int = 0
    finished: bool = False

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.generated_ids)

    @property
    def is_prefill_done(self) -> bool:
        return self.prefilled_tokens >= len(self.prompt_ids)

    @property
    def remaining_prefill(self) -> int:
        return max(0, len(self.prompt_ids) - self.prefilled_tokens)


class PagedKVPool:
    """
    Fixed-block physical KV memory pool (vLLM PagedAttention style).

    Avoids pre-allocating max_seq_len contiguous buffers per request, eliminating
    internal & external fragmentation.
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.k_cache = torch.zeros(
            (num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.ref_counts: Dict[int, int] = {}

    def num_free(self) -> int:
        return len(self.free_blocks)

    def num_used(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def allocate_block(self) -> int:
        """Pop one free physical block ID and initialize its ref count."""
        if not self.free_blocks:
            raise MemoryError("PagedKVPool out of physical KV blocks!")
        block_id = self.free_blocks.popleft()
        self.ref_counts[block_id] = 1
        return block_id

    def retain_block(self, block_id: int) -> None:
        """Increment reference count for prefix-cached shared blocks."""
        if block_id not in self.ref_counts:
            raise ValueError(f"Block {block_id} is not allocated.")
        self.ref_counts[block_id] += 1

    def free_block(self, block_id: int) -> None:
        """Decrement ref count and return physical block to pool if unused."""
        count = self.ref_counts.get(block_id, 0)
        if count <= 1:
            self.ref_counts.pop(block_id, None)
            self.free_blocks.append(block_id)
        else:
            self.ref_counts[block_id] = count - 1

    def ensure_blocks_for_tokens(self, req: EngineRequest, target_token_count: int) -> int:
        """Ensure req.block_table holds enough physical blocks for target_token_count."""
        needed_blocks = (target_token_count + self.block_size - 1) // self.block_size
        added = 0
        while len(req.block_table) < needed_blocks:
            req.block_table.append(self.allocate_block())
            added += 1
        return added

    def free_request_blocks(self, req: EngineRequest) -> None:
        for blk in req.block_table:
            self.free_block(blk)
        req.block_table.clear()


class PrefixCacheManager:
    """
    Hash-chained Automatic Prefix Caching (APC) manager.

    Each full block of `block_size` tokens is identified by hashing
    (parent_hash, tuple(block_tokens)), so identical system prompts share
    identical physical KV blocks across requests.
    """

    def __init__(self, block_size: int) -> None:
        self.block_size = block_size
        self._hash_to_block: Dict[str, int] = {}

    @staticmethod
    def _compute_block_hash(parent_hash: str, token_chunk: Tuple[int, ...]) -> str:
        payload = f"{parent_hash}:{','.join(map(str, token_chunk))}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def match_prefix(
        self, prompt_ids: List[int], pool: PagedKVPool
    ) -> Tuple[List[int], int, str]:
        """
        Return (matched_physical_blocks, matched_token_count, last_hash).
        Only full blocks of `block_size` are eligible for prefix sharing.
        """
        matched_blocks: List[int] = []
        parent_hash = "ROOT"
        pos = 0

        while pos + self.block_size <= len(prompt_ids):
            chunk = tuple(prompt_ids[pos : pos + self.block_size])
            h = self._compute_block_hash(parent_hash, chunk)
            blk_id = self._hash_to_block.get(h)
            if blk_id is None or blk_id not in pool.ref_counts:
                break
            pool.retain_block(blk_id)
            matched_blocks.append(blk_id)
            parent_hash = h
            pos += self.block_size

        return matched_blocks, pos, parent_hash

    def register_prompt_blocks(self, prompt_ids: List[int], block_table: List[int]) -> None:
        """Register full prompt blocks in the hash index for future requests."""
        parent_hash = "ROOT"
        num_full_blocks = len(prompt_ids) // self.block_size
        for blk_idx in range(num_full_blocks):
            if blk_idx >= len(block_table):
                break
            chunk = tuple(prompt_ids[blk_idx * self.block_size : (blk_idx + 1) * self.block_size])
            h = self._compute_block_hash(parent_hash, chunk)
            self._hash_to_block[h] = block_table[blk_idx]
            parent_hash = h


@dataclass
class SchedulerStepPlan:
    """Work scheduled for a single iteration of the inference engine."""

    decode_reqs: List[EngineRequest]
    prefill_chunks: List[Tuple[EngineRequest, int]]  # (req, chunk_len)
    total_batched_tokens: int


class ContinuousScheduler:
    """
    Iteration-level Continuous Batching + Chunked Prefill scheduler.

    Prioritizes active decode requests (1 token each) to protect TPOT/ITL, then
    allocates remaining `max_num_batched_tokens` budget to prefill chunks.
    """

    def __init__(
        self,
        pool: PagedKVPool,
        max_batch_reqs: int = 8,
        max_num_batched_tokens: int = 128,
        prefix_cache: Optional[PrefixCacheManager] = None,
    ) -> None:
        self.pool = pool
        self.max_batch_reqs = max_batch_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefix_cache = prefix_cache
        self.waiting: deque[EngineRequest] = deque()
        self.running: List[EngineRequest] = []
        self.completed: List[EngineRequest] = []

    def add_request(self, req: EngineRequest) -> None:
        self.waiting.append(req)

    def has_pending(self) -> bool:
        return bool(self.waiting or self.running)

    def step_plan(self) -> SchedulerStepPlan:
        # 1. Evict finished requests & free physical KV blocks immediately
        still_running: List[EngineRequest] = []
        for req in self.running:
            if req.finished:
                self.pool.free_request_blocks(req)
                self.completed.append(req)
            else:
                still_running.append(req)
        self.running = still_running

        # 2. Admit waiting requests up to max_batch_reqs
        while self.waiting and len(self.running) < self.max_batch_reqs:
            req = self.waiting[0]
            # Try prefix cache hit before estimating required blocks
            if self.prefix_cache is not None and req.prefilled_tokens == 0:
                matched_blks, matched_toks, _ = self.prefix_cache.match_prefix(req.prompt_ids, self.pool)
                if matched_blks:
                    req.block_table.extend(matched_blks)
                    req.prefilled_tokens = matched_toks
                    req.cached_prefix_tokens = matched_toks
            # Ensure at least 1 block can be allocated
            if self.pool.num_free() < 1:
                break
            self.waiting.popleft()
            self.running.append(req)

        # 3. Schedule active decode tokens first (1 token per prefilled request)
        token_budget = self.max_num_batched_tokens
        decode_reqs: List[EngineRequest] = []
        prefill_chunks: List[Tuple[EngineRequest, int]] = []

        for req in self.running:
            if req.is_prefill_done and token_budget >= 1:
                self.pool.ensure_blocks_for_tokens(req, req.total_tokens + 1)
                decode_reqs.append(req)
                token_budget -= 1

        # 4. Allocate remaining token budget to chunked prefill requests
        for req in self.running:
            if not req.is_prefill_done and token_budget > 0:
                chunk = min(req.remaining_prefill, token_budget)
                target_toks = req.prefilled_tokens + chunk
                self.pool.ensure_blocks_for_tokens(req, target_toks)
                prefill_chunks.append((req, chunk))
                token_budget -= chunk

        total_tokens = len(decode_reqs) + sum(c for _, c in prefill_chunks)
        return SchedulerStepPlan(
            decode_reqs=decode_reqs,
            prefill_chunks=prefill_chunks,
            total_batched_tokens=total_tokens,
        )
