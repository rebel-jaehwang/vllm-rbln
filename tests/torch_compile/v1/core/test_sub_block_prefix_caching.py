# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for sub-block prefix caching v2.

Tests BigBlockPool, RBLNKVCacheManager, and model runner block ID
conversion (sub-block → big-block).
"""

from unittest.mock import MagicMock

import pytest
import torch
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

from vllm_rbln.v1.core.rbln_kv_cache_manager import (
    BigBlockExhaustedError,
    BigBlockPool,
    RBLNKVCacheManager,
)

from .utils import create_requests, create_runner_output, create_scheduler

# Sub-block caching constants for tests.
BIG_BLOCK_SIZE = 16  # small values for easy testing
SUB_BLOCK_SIZE = 4
R = BIG_BLOCK_SIZE // SUB_BLOCK_SIZE  # 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_block_pool(num_big_blocks: int) -> BlockPool:
    """Create a BlockPool with num_big_blocks * R sub-block entries."""
    _ensure_none_hash()
    num_sub_blocks = num_big_blocks * R
    return BlockPool(
        num_gpu_blocks=num_sub_blocks,
        enable_caching=True,
        hash_block_size=SUB_BLOCK_SIZE,
    )


def _make_kv_cache_config(
    num_big_blocks: int,
    sub_block_size: int = SUB_BLOCK_SIZE,
    num_groups: int = 1,
    hybrid: bool = False,
    sliding_window: int | None = None,
) -> KVCacheConfig:
    """Create a KVCacheConfig.

    Args:
        hybrid: If True and num_groups >= 2, the first group uses
            FullAttentionSpec and the rest use SlidingWindowSpec.
        sliding_window: Window size for SlidingWindowSpec groups.
            When ``hybrid=False``, ALL groups use SlidingWindowSpec.
            When ``hybrid=True``, only non-first groups use it
            (group 0 stays FullAttention).
    """
    groups: list[KVCacheGroupSpec] = []
    for g in range(num_groups):
        if sliding_window is not None:
            if hybrid and g == 0:
                spec = FullAttentionSpec(sub_block_size, 1, 1, torch.float32, False)
            else:
                spec = SlidingWindowSpec(
                    sub_block_size, 1, 1, torch.float32, sliding_window=sliding_window
                )
        elif hybrid and g > 0:
            spec = SlidingWindowSpec(
                sub_block_size, 1, 1, torch.float32, sliding_window=64
            )
        else:
            spec = FullAttentionSpec(sub_block_size, 1, 1, torch.float32, False)
        groups.append(KVCacheGroupSpec([f"layer_{g}"], spec))
    return KVCacheConfig(
        num_blocks=num_big_blocks * R,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


_none_hash_initialized = False


def _ensure_none_hash():
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True


# ===========================================================================
# BigBlockPool Tests
# ===========================================================================


class TestBigBlockPool:
    """Unit tests for BigBlockPool."""

    def test_basic_allocation(self):
        """Allocate a single sub-block for a request."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        blocks = bbpool.allocate_for_request(1, "req-0", 0)
        assert len(blocks) == 1
        # Should come from big block 1 (block 0 is null).
        assert blocks[0].block_id // R == 1
        assert blocks[0].block_id % R == 0  # first sub-block

    def test_contiguous_allocation(self):
        """Multiple sub-blocks for same request come from same big block."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        blocks = bbpool.allocate_for_request(R, "req-0", 0)
        assert len(blocks) == R
        big_ids = {b.block_id // R for b in blocks}
        assert len(big_ids) == 1, "All sub-blocks should be from one big block"

    def test_multi_request_isolation(self):
        """Different requests get different big blocks."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        b0 = bbpool.allocate_for_request(1, "req-0", 0)
        b1 = bbpool.allocate_for_request(1, "req-1", 0)

        big0 = b0[0].block_id // R
        big1 = b1[0].block_id // R
        assert big0 != big1, "Different requests should use different big blocks"

    def test_reserve_serves_from_same_big_block(self):
        """Sequential single-block allocations for same request use reserves."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        first = bbpool.allocate_for_request(1, "req-0", 0)
        second = bbpool.allocate_for_request(1, "req-0", 0)

        big0 = first[0].block_id // R
        big1 = second[0].block_id // R
        assert big0 == big1, "Reserve should serve from same big block"
        assert first[0].block_id + 1 == second[0].block_id

    def test_new_big_block_after_reserve_exhausted(self):
        """After R allocations, next allocation gets a new big block."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        # Fill one big block.
        for _ in range(R):
            bbpool.allocate_for_request(1, "req-0", 0)

        # Next allocation should come from a different big block.
        extra = bbpool.allocate_for_request(1, "req-0", 0)
        big_id = extra[0].block_id // R
        assert big_id != 1, "Should have moved to a new big block"

    def test_free_returns_big_block(self):
        """Freeing all sub-blocks of a big block makes it available again."""
        pool = _make_block_pool(num_big_blocks=2)  # only 1 usable big block
        bbpool = BigBlockPool(pool, R, num_groups=1)

        blocks = bbpool.allocate_for_request(R, "req-0", 0)
        # Free them all.
        pool.free_blocks(blocks)

        # Should be able to allocate again.
        blocks2 = bbpool.allocate_for_request(1, "req-1", 0)
        assert len(blocks2) == 1

    def test_null_block_unavailable(self):
        """Big block 0 (null block) is never allocated."""
        pool = _make_block_pool(num_big_blocks=2)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        blocks = bbpool.allocate_for_request(R, "req-0", 0)
        for b in blocks:
            assert b.block_id // R != 0, "Big block 0 should never be allocated"

    def test_exhaustion_raises(self):
        """Allocating more big blocks than available raises BigBlockExhaustedError."""
        pool = _make_block_pool(num_big_blocks=2)  # 1 usable
        bbpool = BigBlockPool(pool, R, num_groups=1)

        bbpool.allocate_for_request(R, "req-0", 0)  # fills the only usable one
        with pytest.raises(BigBlockExhaustedError):
            bbpool.allocate_for_request(1, "req-1", 0)

    def test_free_request_reserves(self):
        """Freeing reserves releases unused sub-blocks."""
        pool = _make_block_pool(num_big_blocks=3)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        bbpool.allocate_for_request(1, "req-0", 0)
        assert bbpool.get_num_reserved("req-0") == R - 1

        bbpool.free_request_reserves("req-0")
        assert bbpool.get_num_reserved("req-0") == 0

    def test_eviction_hook_evicts_siblings(self):
        """Evicting one sub-block's hash evicts all siblings' hashes."""
        pool = _make_block_pool(num_big_blocks=4)
        bbpool = BigBlockPool(pool, R, num_groups=1)

        blocks = bbpool.allocate_for_request(R, "req-0", 0)

        # Simulate caching: assign hashes to sub-blocks.
        for i, blk in enumerate(blocks):
            blk.block_hash = (i, None)  # TODO: wtf?
            pool.cached_block_hash_to_block.insert((i, None), blk)

        # Evict one sibling — should evict all.
        pool._maybe_evict_cached_block(blocks[0])

        for blk in blocks:
            assert blk.block_hash is None, "All siblings should be evicted"

    # -- LRU ordering tests -------------------------------------------------

    def test_lru_order_basic(self):
        """Big blocks freed earlier are allocated first (LRU eviction)."""
        pool = _make_block_pool(num_big_blocks=4)  # big blocks 1, 2, 3
        bbpool = BigBlockPool(pool, R, num_groups=1)

        # Allocate all 3 usable big blocks.
        b1 = bbpool.allocate_for_request(R, "req-a", 0)
        b2 = bbpool.allocate_for_request(R, "req-b", 0)
        b3 = bbpool.allocate_for_request(R, "req-c", 0)
        big1 = b1[0].block_id // R
        big2 = b2[0].block_id // R
        big3 = b3[0].block_id // R

        # Free in order: b2, b3, b1.
        pool.free_blocks(b2)
        pool.free_blocks(b3)
        pool.free_blocks(b1)

        # Reallocate: should get b2's big block first (freed earliest = LRU).
        r1 = bbpool.allocate_for_request(R, "req-d", 0)
        r2 = bbpool.allocate_for_request(R, "req-e", 0)
        r3 = bbpool.allocate_for_request(R, "req-f", 0)
        assert r1[0].block_id // R == big2, (
            "LRU big block (freed first) should be allocated first"
        )
        assert r2[0].block_id // R == big3
        assert r3[0].block_id // R == big1, (
            "MRU big block (freed last) should be allocated last"
        )

    def test_lru_order_touch_refreshes(self):
        """A big block that is touched (cache hit) gets refreshed in LRU order."""
        pool = _make_block_pool(num_big_blocks=4)  # big blocks 1, 2, 3
        bbpool = BigBlockPool(pool, R, num_groups=1)

        # Allocate and free all 3 big blocks.
        b1 = bbpool.allocate_for_request(R, "req-a", 0)
        b2 = bbpool.allocate_for_request(R, "req-b", 0)
        b3 = bbpool.allocate_for_request(R, "req-c", 0)
        big1 = b1[0].block_id // R
        big2 = b2[0].block_id // R
        big3 = b3[0].block_id // R

        pool.free_blocks(b1)
        pool.free_blocks(b2)
        pool.free_blocks(b3)
        # LRU order: big1 (oldest) → big2 → big3 (newest)

        # Touch big1 (simulates a prefix cache hit) then free it.
        # This should move big1 to the MRU end.
        pool.touch((b1,))
        pool.free_blocks(b1)
        # LRU order now: big2 → big3 → big1

        r1 = bbpool.allocate_for_request(R, "req-d", 0)
        r2 = bbpool.allocate_for_request(R, "req-e", 0)
        r3 = bbpool.allocate_for_request(R, "req-f", 0)
        assert r1[0].block_id // R == big2, "big2 is LRU (never touched)"
        assert r2[0].block_id // R == big3
        assert r3[0].block_id // R == big1, "big1 was touched → now MRU"

    def test_lru_stale_entries_skipped(self):
        """Big blocks that become non-free (stale in deque) are skipped."""
        pool = _make_block_pool(num_big_blocks=4)  # big blocks 1, 2, 3
        bbpool = BigBlockPool(pool, R, num_groups=1)

        # Allocate big block 1, free it → enters _free_big_blocks.
        b1 = bbpool.allocate_for_request(R, "req-a", 0)
        # big1 = b1[0].block_id // R
        pool.free_blocks(b1)

        # Touch one sub-block of big1 → big1 is no longer fully free,
        # but still in the deque as a stale entry.
        pool.touch(([b1[0]],))

        # Allocate big block 2 and 3, free them.
        b2 = bbpool.allocate_for_request(R, "req-b", 0)
        b3 = bbpool.allocate_for_request(R, "req-c", 0)
        big2 = b2[0].block_id // R
        big3 = b3[0].block_id // R
        pool.free_blocks(b2)
        pool.free_blocks(b3)

        # Now allocate: big1 is stale (not fully free), should be skipped.
        r1 = bbpool.allocate_for_request(R, "req-d", 0)
        assert r1[0].block_id // R == big2, "Stale big1 should be skipped"
        r2 = bbpool.allocate_for_request(R, "req-e", 0)
        assert r2[0].block_id // R == big3


# ===========================================================================
# RBLNKVCacheManager Tests
# ===========================================================================


class TestRBLNKVCacheManager:
    """Tests for RBLNKVCacheManager creation and basic operations."""

    def test_construction(self):
        """RBLNKVCacheManager can be constructed."""
        _ensure_none_hash()
        kv_config = _make_kv_cache_config(num_big_blocks=8)
        mgr = RBLNKVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=BIG_BLOCK_SIZE * 8,
            big_block_size=BIG_BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
        )
        assert mgr.R == R
        assert mgr.big_block_pool is not None

    def test_can_use_sub_block_caching(self):
        """Verify the eligibility check."""
        kv_config = _make_kv_cache_config(num_big_blocks=4)
        assert RBLNKVCacheManager.can_use_sub_block_caching(
            kv_config, BIG_BLOCK_SIZE, SUB_BLOCK_SIZE
        )
        # Wrong sub_block_size should fail.
        assert not RBLNKVCacheManager.can_use_sub_block_caching(
            kv_config, BIG_BLOCK_SIZE, 0
        )
        # sub_block_size >= big_block_size should fail.
        assert not RBLNKVCacheManager.can_use_sub_block_caching(
            kv_config, BIG_BLOCK_SIZE, BIG_BLOCK_SIZE
        )

    def test_allocation_contiguity(self):
        """Allocated sub-blocks for one request are from the same big block."""
        _ensure_none_hash()
        kv_config = _make_kv_cache_config(num_big_blocks=8)
        mgr = RBLNKVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=BIG_BLOCK_SIZE * 8,
            big_block_size=BIG_BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
        )

        block_hasher = get_request_block_hasher(SUB_BLOCK_SIZE, sha256)
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        request = Request(
            request_id="test-req",
            prompt_token_ids=list(range(BIG_BLOCK_SIZE)),  # exactly 1 big block
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )

        computed_blocks, num_computed = mgr.get_computed_blocks(request)
        assert num_computed == 0  # nothing cached yet

        new_blocks = mgr.allocate_slots(
            request,
            num_new_tokens=BIG_BLOCK_SIZE,
            num_new_computed_tokens=0,
            new_computed_blocks=computed_blocks,
        )
        assert new_blocks is not None

        # All allocated sub-blocks should be from one big block.
        blocks = mgr.get_blocks("test-req")
        big_ids = {b.block_id // R for b in blocks.blocks[0]}
        assert len(big_ids) == 1

    def test_free_cleans_up_reserves(self):
        """Calling free() on a request cleans up reserves."""
        _ensure_none_hash()
        kv_config = _make_kv_cache_config(num_big_blocks=8)
        mgr = RBLNKVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=BIG_BLOCK_SIZE * 8,
            big_block_size=BIG_BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
        )

        block_hasher = get_request_block_hasher(SUB_BLOCK_SIZE, sha256)
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        request = Request(
            request_id="free-req",
            prompt_token_ids=list(range(SUB_BLOCK_SIZE * 2)),  # 2 sub-blocks
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )

        computed_blocks, _ = mgr.get_computed_blocks(request)
        mgr.allocate_slots(request, SUB_BLOCK_SIZE * 2, 0, computed_blocks)

        # Should have R - 2 reserved sub-blocks.
        assert mgr.big_block_pool.get_num_reserved("free-req") == R - 2

        mgr.free(request)
        assert mgr.big_block_pool.get_num_reserved("free-req") == 0

    def _make_cached_manager_and_request(self, num_big_blocks: int, num_tokens: int):
        """Helper: create a manager, run a first request to populate cache,
        then create a second identical request."""
        _ensure_none_hash()
        kv_config = _make_kv_cache_config(num_big_blocks=num_big_blocks)
        mgr = RBLNKVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=BIG_BLOCK_SIZE * num_big_blocks,
            big_block_size=BIG_BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
        )

        block_hasher = get_request_block_hasher(SUB_BLOCK_SIZE, sha256)
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        # First request fills cache.
        req1 = Request(
            request_id="req-1",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )
        computed1, n_comp1 = mgr.get_computed_blocks(req1)
        mgr.allocate_slots(req1, num_tokens, n_comp1, computed1)
        mgr.free(req1)

        # Second request with same prefix.
        req2 = Request(
            request_id="req-2",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )
        return mgr, req2

    def test_copy_op_generated_for_partial_hit(self):
        """allocate_slots generates a copy op when partial tail is detected."""
        # 1 big block (16) + 2 sub-blocks (8) + 1 extra = 25 tokens.
        # After caching and re-matching: 6 blocks = 24 tokens.
        # Tail: 2 sub-blocks → copy op for 8 tokens.
        num_tokens = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2 + 1
        mgr, req2 = self._make_cached_manager_and_request(
            num_big_blocks=8, num_tokens=num_tokens
        )

        computed2, n_comp2 = mgr.get_computed_blocks(req2)
        # num_computed_tokens should be 24 (6 sub-blocks).
        expected_computed = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2
        assert n_comp2 == expected_computed

        # Pending partial should be recorded.
        assert mgr._pending_partial is not None
        assert mgr._pending_partial.num_tail_sub_blocks == 2

        result = mgr.allocate_slots(req2, num_tokens - n_comp2, n_comp2, computed2)
        assert result is not None

        # A copy op should be pending.
        assert len(mgr.pending_copy_ops) == 1
        op = mgr.pending_copy_ops[0]
        assert op.num_tokens == SUB_BLOCK_SIZE * 2
        assert op.src_big_block_id != op.dst_big_block_id

    def test_no_copy_op_on_big_block_boundary(self):
        """No copy op when cache hit is on an exact big-block boundary."""
        # Exactly 1 big block = 16 tokens + 1 extra token.
        num_tokens = BIG_BLOCK_SIZE + 1
        mgr, req2 = self._make_cached_manager_and_request(
            num_big_blocks=8, num_tokens=num_tokens
        )

        computed2, n_comp2 = mgr.get_computed_blocks(req2)
        # Matches R sub-blocks = BIG_BLOCK_SIZE tokens.  No partial tail.
        assert n_comp2 == BIG_BLOCK_SIZE
        assert mgr._pending_partial is None

        result = mgr.allocate_slots(req2, num_tokens - n_comp2, n_comp2, computed2)
        assert result is not None
        assert len(mgr.pending_copy_ops) == 0

    def test_drain_pending_copy_ops(self):
        """drain_pending_copy_ops returns ops and clears state."""
        num_tokens = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2 + 1
        mgr, req2 = self._make_cached_manager_and_request(
            num_big_blocks=8, num_tokens=num_tokens
        )

        computed2, n_comp2 = mgr.get_computed_blocks(req2)
        mgr.allocate_slots(req2, num_tokens - n_comp2, n_comp2, computed2)
        assert len(mgr.pending_copy_ops) == 1

        ops = mgr.drain_pending_copy_ops()
        assert len(ops) == 1
        assert len(mgr.pending_copy_ops) == 0

    def test_copy_op_fallback_truncation(self):
        """Falls back to truncation when Z block allocation fails."""
        num_tokens = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2 + 1
        mgr, req2 = self._make_cached_manager_and_request(
            num_big_blocks=8, num_tokens=num_tokens
        )

        computed2, n_comp2 = mgr.get_computed_blocks(req2)
        assert mgr._pending_partial is not None

        # Patch _swap_tail_to_fresh_big_block to raise, simulating
        # exhausted pool.  Normal allocation still works.
        import unittest.mock as mock

        with mock.patch.object(
            mgr,
            "_swap_tail_to_fresh_big_block",
            side_effect=BigBlockExhaustedError("No free big blocks"),
        ):
            result = mgr.allocate_slots(req2, num_tokens - n_comp2, n_comp2, computed2)

        assert result is not None
        # No copy op — fell back to truncation.
        assert len(mgr.pending_copy_ops) == 0

    def test_multi_group_copy_ops(self):
        """Multi-group models generate one copy op per group."""
        _ensure_none_hash()
        num_groups = 2
        kv_config = _make_kv_cache_config(
            num_big_blocks=16, num_groups=num_groups, hybrid=True
        )
        mgr = RBLNKVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=BIG_BLOCK_SIZE * 16,
            big_block_size=BIG_BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
        )

        block_hasher = get_request_block_hasher(SUB_BLOCK_SIZE, sha256)
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        # 25 tokens: 6 complete sub-blocks + 1 partial.
        num_tokens = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2 + 1
        req1 = Request(
            request_id="req-1",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )
        computed1, n1 = mgr.get_computed_blocks(req1)
        mgr.allocate_slots(req1, num_tokens, n1, computed1)
        mgr.free(req1)

        req2 = Request(
            request_id="req-2",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )

        computed2, n2 = mgr.get_computed_blocks(req2)
        assert mgr._pending_partial is not None
        assert len(mgr._pending_partial.per_group) == num_groups

        result = mgr.allocate_slots(req2, num_tokens - n2, n2, computed2)
        assert result is not None

        # One copy op per group.
        assert len(mgr.pending_copy_ops) == num_groups
        for i, op in enumerate(mgr.pending_copy_ops):
            assert op.group_id == i
            assert op.num_tokens == SUB_BLOCK_SIZE * 2
            assert op.src_big_block_id != op.dst_big_block_id

        # Different groups should have different destination big blocks.
        dst_ids = {op.dst_big_block_id for op in mgr.pending_copy_ops}
        assert len(dst_ids) == num_groups

        ops = mgr.drain_pending_copy_ops()
        assert len(ops) == num_groups
        assert len(mgr.pending_copy_ops) == 0


# ===========================================================================
# Model Runner Block ID Conversion Tests
# ===========================================================================


class TestBlockIdConversion:
    """Tests for _sub_to_big_block_ids and _sub_to_big_new_block_ids."""

    def _make_runner_stub(self, R: int = R):
        """Create a minimal mock with the conversion methods."""
        # Import the actual methods from the model runner class.
        from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner

        stub = MagicMock(spec=RBLNModelRunner)
        stub._rbln_R = R
        stub._rbln_big_block_size = R * SUB_BLOCK_SIZE
        stub._rbln_sub_block_size = SUB_BLOCK_SIZE
        # Bind the actual methods.
        stub._sub_to_big_block_ids = RBLNModelRunner._sub_to_big_block_ids.__get__(stub)
        stub._sub_to_big_new_block_ids = (
            RBLNModelRunner._sub_to_big_new_block_ids.__get__(stub)
        )
        return stub

    def test_full_big_block(self):
        """R sub-block IDs from same big block → 1 big-block ID."""
        runner = self._make_runner_stub()
        # Sub-blocks 4,5,6,7 → big block 1 (R=4).
        sub_ids = ([4, 5, 6, 7],)
        result = runner._sub_to_big_block_ids(sub_ids)
        assert result == ([1],)

    def test_multiple_big_blocks(self):
        """2R sub-block IDs → 2 big-block IDs."""
        runner = self._make_runner_stub()
        sub_ids = ([4, 5, 6, 7, 8, 9, 10, 11],)
        result = runner._sub_to_big_block_ids(sub_ids)
        assert result == ([1, 2],)

    def test_partial_big_block(self):
        """Fewer than R sub-blocks still produce 1 big-block ID."""
        runner = self._make_runner_stub()
        sub_ids = ([4, 5],)  # 2 out of 4
        result = runner._sub_to_big_block_ids(sub_ids)
        assert result == ([1],)

    def test_empty(self):
        runner = self._make_runner_stub()
        result = runner._sub_to_big_block_ids(([],))
        assert result == ([],)

    def test_no_conversion_when_R_zero(self):
        runner = self._make_runner_stub(R=0)
        sub_ids = ([4, 5, 6],)
        result = runner._sub_to_big_block_ids(sub_ids)
        assert result == sub_ids

    def test_new_block_ids_first_batch(self):
        """New request: all sub-block IDs are new."""
        runner = self._make_runner_stub()
        # req_state.block_ids already contains the new IDs (extended before
        # append_row).
        req_state = MagicMock()
        req_state.block_ids = ([4, 5, 6, 7],)
        new_ids = ([4, 5, 6, 7],)
        result = runner._sub_to_big_new_block_ids(new_ids, req_state)
        # prev_total = 4 - 4 = 0.  sub_idx 0 → emit big_id=1.
        assert result == ([1],)

    def test_new_block_ids_incremental(self):
        """Incremental: adding sub-blocks to an existing request."""
        runner = self._make_runner_stub()
        req_state = MagicMock()
        # Already had 2 sub-blocks [4, 5], now 2 more [6, 7] appended.
        req_state.block_ids = ([4, 5, 6, 7],)
        new_ids = ([6, 7],)
        result = runner._sub_to_big_new_block_ids(new_ids, req_state)
        # prev_total = 4 - 2 = 2.  sub_idx 2 → 2%4≠0, sub_idx 3 → 3%4≠0.
        # No new big block emitted (big block 1 was already in the table).
        assert result == ([],)

    def test_new_block_ids_crosses_boundary(self):
        """New sub-blocks cross a big-block boundary."""
        runner = self._make_runner_stub()
        req_state = MagicMock()
        # Had [4,5,6,7] (big block 1), now add [8,9] (big block 2).
        req_state.block_ids = ([4, 5, 6, 7, 8, 9],)
        new_ids = ([8, 9],)
        result = runner._sub_to_big_new_block_ids(new_ids, req_state)
        # prev_total = 6 - 2 = 4.  sub_idx 4 → 4%4==0 → emit big_id=2.
        assert result == ([2],)

    def test_multi_group(self):
        """Multiple KV cache groups."""
        runner = self._make_runner_stub()
        sub_ids = ([4, 5, 6, 7], [8, 9, 10, 11])
        result = runner._sub_to_big_block_ids(sub_ids)
        assert result == ([1], [2])


# ===========================================================================
# Scheduler Integration Tests
# ===========================================================================


class TestSubBlockSchedulerIntegration:
    """Integration tests: scheduler with sub-block prefix caching."""

    def _create_sub_block_scheduler(
        self,
        num_big_blocks: int = 8,
        big_block_size: int = BIG_BLOCK_SIZE,
        sub_block_size: int = SUB_BLOCK_SIZE,
        max_num_seqs: int = 4,
        sliding_window: int | None = None,
        num_groups: int = 1,
        hybrid: bool = False,
    ):
        """Create a scheduler with sub-block caching enabled.

        We create the scheduler normally and then replace its KV cache
        manager with an RBLNKVCacheManager.

        Args:
            sliding_window: Window size for SlidingWindowSpec groups.
            num_groups: Number of KV cache groups.
            hybrid: If True, group 0 = FullAttention, rest = SlidingWindow.
        """
        R = big_block_size // sub_block_size
        scheduler = create_scheduler(
            block_size=sub_block_size,
            num_blocks=num_big_blocks * R,
            max_num_batched_tokens=big_block_size * 4,
            max_model_len=big_block_size * num_big_blocks,
            enable_prefix_caching=True,
            max_num_seqs=max_num_seqs,
        )
        # Simulate platform stashing _rbln_big_block_size.
        scheduler.cache_config._rbln_big_block_size = big_block_size

        # Override kv_cache_config if non-default config requested.
        if sliding_window is not None or num_groups > 1 or hybrid:
            scheduler.kv_cache_config = _make_kv_cache_config(
                num_big_blocks=num_big_blocks,
                sub_block_size=sub_block_size,
                sliding_window=sliding_window,
                num_groups=num_groups,
                hybrid=hybrid,
            )

        # Replace with RBLNKVCacheManager.
        if RBLNKVCacheManager.can_use_sub_block_caching(
            scheduler.kv_cache_config, big_block_size, sub_block_size
        ):
            scheduler.kv_cache_manager = RBLNKVCacheManager(
                kv_cache_config=scheduler.kv_cache_config,
                max_model_len=scheduler.max_model_len,
                big_block_size=big_block_size,
                sub_block_size=sub_block_size,
                use_eagle=scheduler.use_eagle,
                log_stats=scheduler.log_stats,
                enable_kv_cache_events=scheduler.enable_kv_cache_events,
                dcp_world_size=scheduler.dcp_world_size,
                pcp_world_size=scheduler.pcp_world_size,
                metrics_collector=scheduler.kv_metrics_collector,
            )
        return scheduler

    def test_basic_request(self):
        """A single request is scheduled with sub-block block IDs."""
        _ensure_none_hash()
        scheduler = self._create_sub_block_scheduler()

        requests = create_requests(
            1,
            num_tokens=BIG_BLOCK_SIZE,
            max_tokens=1,
            block_size=SUB_BLOCK_SIZE,
        )
        scheduler.add_request(requests[0])

        output = scheduler.schedule()
        assert len(output.scheduled_new_reqs) == 1

        new_req = output.scheduled_new_reqs[0]
        block_ids = new_req.block_ids[0]  # single group
        # Should have R sub-blocks (1 big block worth).
        assert len(block_ids) == R

        # All from the same big block.
        big_ids = {sid // R for sid in block_ids}
        assert len(big_ids) == 1

    def test_prefix_cache_hit(self):
        """Same prompt scheduled twice: second should get cache hits."""
        _ensure_none_hash()
        scheduler = self._create_sub_block_scheduler(num_big_blocks=16)

        requests = create_requests(
            2,
            num_tokens=BIG_BLOCK_SIZE * 2,  # 2 big blocks
            max_tokens=1,
            same_prompt=True,
            block_size=SUB_BLOCK_SIZE,
        )

        # Schedule and complete first request.
        scheduler.add_request(requests[0])
        output1 = scheduler.schedule()
        runner_output1 = create_runner_output(output1, 0)
        scheduler.update_from_output(output1, runner_output1)

        # Schedule second request with same prompt.
        scheduler.add_request(requests[1])
        output2 = scheduler.schedule()
        assert len(output2.scheduled_new_reqs) == 1

        new_req = output2.scheduled_new_reqs[0]
        # Should have computed tokens from cache.
        # With truncation, we expect at least 1 full big block of cache hits.
        assert new_req.num_computed_tokens >= BIG_BLOCK_SIZE

    def test_partial_big_block_hit_with_copy_op(self):
        """Partial big-block cache hits generate copy ops, preserving all computed tokens."""
        _ensure_none_hash()
        scheduler = self._create_sub_block_scheduler(num_big_blocks=16)

        block_hasher = get_request_block_hasher(SUB_BLOCK_SIZE, sha256)
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        # Request that fills 1 big block + 2 sub-blocks + 1 extra token.
        # The extra token ensures the cap (num_tokens - 1) doesn't truncate
        # the 6th block, giving us a tail of 2 sub-blocks.
        num_tokens = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2 + 1  # 25
        req1 = Request(
            request_id="req-1",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )

        scheduler.add_request(req1)
        output1 = scheduler.schedule()
        runner_output1 = create_runner_output(output1, 1)
        scheduler.update_from_output(output1, runner_output1)

        # Second request with same prefix: partial hit should trigger copy op.
        req2 = Request(
            request_id="req-2",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=None,
            eos_token_id=0,
            block_hasher=block_hasher,
        )

        scheduler.add_request(req2)
        output2 = scheduler.schedule()
        new_req = output2.scheduled_new_reqs[0]

        from vllm_rbln.v1.core.rbln_scheduler import RBLNSchedulerOutput

        assert isinstance(output2, RBLNSchedulerOutput)

        # 6 sub-blocks matched (24 tokens). Cap: min(24, 24) = 24.
        # Tail: (24 % 16) // 4 = 2 sub-blocks.  Copy op scheduled for those.
        expected_computed = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE * 2  # 24
        assert new_req.num_computed_tokens == expected_computed

        # Copy op should be generated for the 2 partial tail sub-blocks.
        assert len(output2.kv_cache_copy_ops) == 1
        op = output2.kv_cache_copy_ops[0]
        assert op.num_tokens == SUB_BLOCK_SIZE * 2
        assert op.src_big_block_id != op.dst_big_block_id

    # -- Sliding window tests -----------------------------------------------

    def test_sliding_window_basic_request(self):
        """A single request is scheduled with sliding window + sub-block caching."""
        _ensure_none_hash()
        # sliding_window = BIG_BLOCK_SIZE + 1 = 17 tokens.
        scheduler = self._create_sub_block_scheduler(
            num_big_blocks=8,
            sliding_window=BIG_BLOCK_SIZE + 1,
        )

        requests = create_requests(
            1,
            num_tokens=BIG_BLOCK_SIZE,
            max_tokens=1,
            block_size=SUB_BLOCK_SIZE,
        )
        scheduler.add_request(requests[0])
        output = scheduler.schedule()
        assert len(output.scheduled_new_reqs) == 1

        new_req = output.scheduled_new_reqs[0]
        block_ids = new_req.block_ids[0]
        assert len(block_ids) == R
        big_ids = {sid // R for sid in block_ids}
        assert len(big_ids) == 1

    def test_sliding_window_frees_old_big_blocks(self):
        """After decode, sliding window frees old sub-blocks and
        big blocks re-enter the free list."""
        _ensure_none_hash()
        # sliding_window=17: covers just over 1 big block.
        # Prompt: 3 big blocks = 48 tokens.
        # After first decode: skipped = 48 - 17 + 1 = 32 tokens → 8 sub-blocks
        # = 2 full big blocks freed.
        num_big_blocks = 8
        sliding_window = BIG_BLOCK_SIZE + 1
        prompt_len = BIG_BLOCK_SIZE * 3

        scheduler = self._create_sub_block_scheduler(
            num_big_blocks=num_big_blocks,
            sliding_window=sliding_window,
        )
        mgr = scheduler.kv_cache_manager
        assert isinstance(mgr, RBLNKVCacheManager)

        free_before_prefill = len(mgr.big_block_pool._free_list)

        requests = create_requests(
            1,
            num_tokens=prompt_len,
            max_tokens=64,
            block_size=SUB_BLOCK_SIZE,
        )
        scheduler.add_request(requests[0])

        # Prefill: allocates 3 big blocks.
        output1 = scheduler.schedule()
        runner_output1 = create_runner_output(output1, 100)
        scheduler.update_from_output(output1, runner_output1)

        free_after_prefill = len(mgr.big_block_pool._free_list)
        assert free_after_prefill == free_before_prefill - 3

        # Decode: remove_skipped_blocks frees 8 sub-blocks = 2 big blocks.
        output2 = scheduler.schedule()
        runner_output2 = create_runner_output(output2, 101)
        scheduler.update_from_output(output2, runner_output2)

        free_after_decode = len(mgr.big_block_pool._free_list)
        # 2 big blocks freed by sliding window, but 1 new big block allocated
        # for the decode token (reserve was empty).  Net: +1.
        assert free_after_decode == free_after_prefill + 1

    def test_sliding_window_prefix_cache_hit(self):
        """Prefix cache still works with sliding window: second request
        reuses cached blocks within the window."""
        _ensure_none_hash()
        sliding_window = BIG_BLOCK_SIZE * 4

        scheduler = self._create_sub_block_scheduler(
            num_big_blocks=16,
            sliding_window=sliding_window,
        )

        prompt_len = BIG_BLOCK_SIZE * 2
        requests = create_requests(
            2,
            num_tokens=prompt_len,
            max_tokens=1,
            same_prompt=True,
            block_size=SUB_BLOCK_SIZE,
        )

        # First request: populates cache.
        scheduler.add_request(requests[0])
        output1 = scheduler.schedule()
        runner_output1 = create_runner_output(output1, 0)
        scheduler.update_from_output(output1, runner_output1)

        # Second request: should get cache hits.
        scheduler.add_request(requests[1])
        output2 = scheduler.schedule()
        assert len(output2.scheduled_new_reqs) == 1

        new_req = output2.scheduled_new_reqs[0]
        assert new_req.num_computed_tokens >= BIG_BLOCK_SIZE

    # -- Hybrid (full attention + sliding window) tests ---------------------

    def test_hybrid_full_and_sliding_window(self):
        """Hybrid: group 0 = full attention, group 1 = sliding window.
        After decode, group 1 frees old big blocks while group 0 keeps all."""
        _ensure_none_hash()
        sliding_window_size = BIG_BLOCK_SIZE + 1  # 17 tokens
        prompt_len = BIG_BLOCK_SIZE * 3  # 48 tokens → 3 big blocks per group
        num_big_blocks = 16

        scheduler = self._create_sub_block_scheduler(
            num_big_blocks=num_big_blocks,
            num_groups=2,
            hybrid=True,
            sliding_window=sliding_window_size,
        )
        mgr = scheduler.kv_cache_manager
        assert isinstance(mgr, RBLNKVCacheManager)
        assert len(mgr.coordinator.single_type_managers) == 2

        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        assert isinstance(mgr.coordinator.single_type_managers[0], FullAttentionManager)
        assert isinstance(mgr.coordinator.single_type_managers[1], SlidingWindowManager)

        free_before = len(mgr.big_block_pool._free_list)

        requests = create_requests(
            1,
            num_tokens=prompt_len,
            max_tokens=64,
            block_size=SUB_BLOCK_SIZE,
        )
        scheduler.add_request(requests[0])

        # Prefill: 3 big blocks per group = 6 total.
        output1 = scheduler.schedule()
        assert len(output1.scheduled_new_reqs) == 1
        new_req = output1.scheduled_new_reqs[0]
        assert len(new_req.block_ids) == 2  # 2 groups

        runner_output1 = create_runner_output(output1, 100)
        scheduler.update_from_output(output1, runner_output1)

        free_after_prefill = len(mgr.big_block_pool._free_list)
        assert free_after_prefill == free_before - 6

        # Decode:
        # Group 0 (full attn): 1 new big block allocated, nothing freed.
        # Group 1 (sliding window=17): 2 big blocks freed, 1 new allocated.
        # Net: 2 freed - 2 allocated = 0.
        output2 = scheduler.schedule()
        runner_output2 = create_runner_output(output2, 101)
        scheduler.update_from_output(output2, runner_output2)

        free_after_decode = len(mgr.big_block_pool._free_list)
        assert free_after_decode == free_after_prefill
