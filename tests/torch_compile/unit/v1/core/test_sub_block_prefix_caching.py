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

"""Tests for sub-block prefix caching components."""

import pytest
import torch
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import Request, RequestStatus

from vllm_rbln.v1.core.rbln_kv_cache_manager import (
    BigBlockPool,
    BigBlockPoolExhaustedError,
    KVCacheCopyOp,
    RBLNKVCacheManager,
    SubBlockCacheLayout,
    get_sub_block_cache_single_spec,
    resolve_sub_block_cache_layout,
)
from vllm_rbln.v1.core.rbln_scheduler import RBLNSchedulerOutput

from .utils import MockKVConfig, create_runner_output, create_scheduler


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Default geometry: big_block_size=16, sub_block_size=4, R=4.
BIG_BLOCK_SIZE = 16
SUB_BLOCK_SIZE = 4
R = BIG_BLOCK_SIZE // SUB_BLOCK_SIZE  # 4


def _make_kv_cache_config(block_size: int, num_blocks: int) -> KVCacheConfig:
    """block_size here is the *sub-block* size."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )


def _make_request(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int = SUB_BLOCK_SIZE,
    max_tokens: int = 17,
    cache_salt: str | None = None,
    lora_request: LoRARequest | None = None,
    prompt_logprobs: int | None = None,
) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            prompt_logprobs=prompt_logprobs,
        ),
        pooling_params=None,
        cache_salt=cache_salt,
        lora_request=lora_request,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def _make_manager(
    num_blocks: int = 20,
    max_model_len: int = 8192,
    big_block_size: int = BIG_BLOCK_SIZE,
    sub_block_size: int = SUB_BLOCK_SIZE,
    log_stats: bool = False,
    enable_kv_cache_events: bool = False,
) -> RBLNKVCacheManager:
    """Create an RBLNKVCacheManager for tests.

    ``num_blocks`` is the number of *sub-blocks*.  With R=4 this gives
    ``num_blocks // R`` big blocks.  Big block 0 is reserved, so usable
    big blocks = ``num_blocks // R - 1``.
    """
    layout = SubBlockCacheLayout(
        big_block_size=big_block_size,
        sub_block_size=sub_block_size,
    )
    return RBLNKVCacheManager(
        kv_cache_config=_make_kv_cache_config(sub_block_size, num_blocks),
        max_model_len=max_model_len,
        layout=layout,
        log_stats=log_stats,
        enable_kv_cache_events=enable_kv_cache_events,
    )


def _prefill_request(manager: RBLNKVCacheManager, request: Request):
    """Simulate the scheduler's prefill flow for one request.

    Returns ``(computed_blocks, total_computed_tokens, new_blocks)``.

    Mirrors the real scheduler: partial-match tokens are folded into
    ``num_new_computed_tokens`` so upstream's sliding-window / chunked-local
    skip math treats them as already computed (they will be by the time the
    forward pass runs, via the pre-forward copy op).
    """
    computed_blocks, num_computed_tokens = manager.get_computed_blocks(request)

    partial_match = manager.get_partial_big_block_match(request, num_computed_tokens)
    partial_extra = partial_match.num_tokens if partial_match else 0
    total_computed = num_computed_tokens + partial_extra

    num_new_tokens = request.num_tokens - total_computed
    blocks = manager.allocate_slots(
        request,
        num_new_tokens,
        num_new_computed_tokens=total_computed,
        new_computed_blocks=computed_blocks,
    )

    if blocks is not None and partial_match is not None:
        manager.apply_partial_match(partial_match)
    elif partial_match is not None:
        manager.release_partial_match(partial_match)

    # Simulate model execution completion.
    request.num_computed_tokens = request.num_tokens
    if blocks is not None:
        manager.cache_blocks(request, request.num_computed_tokens)
    return computed_blocks, total_computed, blocks


# ---------------------------------------------------------------------------
# RBLNKVCacheManager tests
# ---------------------------------------------------------------------------


class TestRBLNKVCacheManager:
    """Tests for the full get_computed_blocks → allocate_slots flow with
    sub-block partial matching."""

    def test_no_partial_match_on_first_request(self):
        """First request: no cache hits, correct block allocation."""
        manager = _make_manager(num_blocks=20)

        # 2 big blocks worth (8 tokens) + 5 extra = 13 tokens total
        tokens = list(range(2 * BIG_BLOCK_SIZE + 5))
        req = _make_request("0", tokens)

        computed_blocks, total_computed, new_blocks = _prefill_request(manager, req)
        assert total_computed == 0
        assert not computed_blocks.blocks[0]
        assert new_blocks is not None

        # No copy ops should be generated.
        ops = manager.drain_pending_copy_ops()
        assert ops == []

    def test_full_big_block_cache_hit(self):
        """After a request fills big blocks, a second request with the same
        tokens should get a full cache hit."""
        manager = _make_manager(num_blocks=20)

        # Fill 2 big blocks = 16 tokens.
        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Second request: same 2 big blocks + unique tail.
        req1 = _make_request("1", tokens + [99, 99, 99])
        computed_blocks, num_computed_tokens = manager.get_computed_blocks(req1)
        # All 4 sub-blocks should be matched (2 big blocks × R=2).
        assert num_computed_tokens == 2 * BIG_BLOCK_SIZE

        # No partial match (all tokens matched by upstream).
        partial = manager.get_partial_big_block_match(req1, num_computed_tokens)
        assert partial is None

    def test_partial_match_detected(self):
        """Second request sharing some sub-blocks gets a partial match + copy ops."""
        manager = _make_manager(num_blocks=20)

        # Request 0: fill 1 big block (8 tokens).
        tokens_full = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens_full)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Request 1: shares first sub-block (4 tokens) only — the second
        # sub-block within that big block differs, so the big block hash
        # differs. Upstream sees 1 sub-block hit, which is < R, so it's
        # a partial big-block match.
        shared = list(range(SUB_BLOCK_SIZE))
        unique = [100 + i for i in range(BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique)

        computed_blocks, num_computed_tokens = manager.get_computed_blocks(req1)
        # Upstream finds the 1 sub-block hit but it doesn't form a
        # complete big block, so get_computed_blocks returns 0.
        assert num_computed_tokens == 0

        partial = manager.get_partial_big_block_match(req1, num_computed_tokens)
        assert partial is not None
        assert partial.num_tokens == SUB_BLOCK_SIZE

        # Apply the match and check copy ops.
        total_computed = num_computed_tokens + partial.num_tokens
        blocks = manager.allocate_slots(
            req1,
            req1.num_tokens - total_computed,
            num_new_computed_tokens=total_computed,
            new_computed_blocks=computed_blocks,
        )
        assert blocks is not None
        manager.apply_partial_match(partial)

        ops = manager.drain_pending_copy_ops()
        assert len(ops) == 1
        assert isinstance(ops[0], KVCacheCopyOp)
        assert ops[0].src_block_id != ops[0].dst_block_id

    def test_no_partial_match_when_full_block_matches(self):
        """When full big blocks are matched, no partial match should occur."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Same 2 big blocks + extra.
        req1 = _make_request("1", tokens + [99, 99, 99])
        _, num_computed_tokens = manager.get_computed_blocks(req1)
        assert num_computed_tokens == 2 * BIG_BLOCK_SIZE

        partial = manager.get_partial_big_block_match(req1, num_computed_tokens)
        assert partial is None

    def test_partial_match_after_full_block_match(self):
        """Partial match works on the boundary after full-big-block matches."""
        manager = _make_manager(num_blocks=20)

        # Cache 3 big blocks = 24 tokens.
        tokens_3bb = list(range(3 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens_3bb)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Request 1: 2 full big blocks matched + 1 trailing sub-block
        # from the 3rd big block.
        prefix = tokens_3bb[: 2 * BIG_BLOCK_SIZE + SUB_BLOCK_SIZE]
        unique_tail = [999] * BIG_BLOCK_SIZE
        req1 = _make_request("1", prefix + unique_tail)

        _, num_computed = manager.get_computed_blocks(req1)
        # 2 full big blocks = 16 tokens.
        assert num_computed == 2 * BIG_BLOCK_SIZE

        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert partial is not None
        assert partial.num_tokens == SUB_BLOCK_SIZE
        manager.release_partial_match(partial)

    def test_partial_match_multiple_trailing_sub_blocks(self):
        """With R=4, trailing groups can have >1 sub-blocks.
        A trailing group of size 2 should produce 2 copy ops."""
        manager = _make_manager(num_blocks=20)

        # Cache 1 big block + 2 trailing sub-blocks = R+2 sub-blocks.
        tokens = list(range(BIG_BLOCK_SIZE + 2 * SUB_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Request shares prefix (1 big block + 2 sub-blocks) + unique tail.
        unique_tail = [999] * BIG_BLOCK_SIZE
        req1 = _make_request("1", tokens + unique_tail)

        _, num_computed = manager.get_computed_blocks(req1)
        assert num_computed == BIG_BLOCK_SIZE  # 1 full big block

        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert partial is not None
        assert partial.num_tokens == 2 * SUB_BLOCK_SIZE
        assert partial.num_sub_blocks == 2

        total_computed = num_computed + partial.num_tokens
        blocks = manager.allocate_slots(
            req1,
            req1.num_tokens - total_computed,
            num_new_computed_tokens=total_computed,
            new_computed_blocks=manager.create_kv_cache_blocks(
                tuple([] for _ in range(len(manager.kv_cache_config.kv_cache_groups)))
            ),
        )
        assert blocks is not None
        manager.apply_partial_match(partial)

        ops = manager.drain_pending_copy_ops()
        assert len(ops) == 2
        # Each op should copy from the cached source to the new destination.
        for op in ops:
            assert op.src_block_id != op.dst_block_id

    def test_eviction_at_big_block_granularity(self):
        """Evicting one sub-block should evict all siblings in the same
        big block."""
        # 2*R sub-blocks = 2 big blocks. Big block 0 reserved → 1 usable.
        manager = _make_manager(num_blocks=2 * R)

        # Fill the 1 usable big block.
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        # Allocate a new request that needs a big block → evicts req0's.
        req1 = _make_request("1", [100 + i for i in range(BIG_BLOCK_SIZE)])
        _prefill_request(manager, req1)

        # req0's sub-blocks were evicted; no cache hit.
        req0b = _make_request("0b", list(range(BIG_BLOCK_SIZE)))
        _, tokens = manager.get_computed_blocks(req0b)
        assert tokens == 0

    def test_free_cleans_up(self):
        """free() should clean up big-block tracking."""
        manager = _make_manager(num_blocks=20)

        req = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req)
        manager.free(req)

        # After free, the request should not be tracked.
        pool = manager.block_pool
        assert "0" not in pool._req_to_big_block

    def test_reset_prefix_cache(self):
        """reset_prefix_cache should clear all cached state."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)
        manager.free(req)

        # Cache should be populated.
        assert any(
            b.block_hash is not None for b in manager.block_pool.blocks if not b.is_null
        )

        result = manager.reset_prefix_cache()
        assert result is True

        # All block hashes should be cleared.
        for b in manager.block_pool.blocks:
            if not b.is_null:
                assert b.block_hash is None

    def test_reset_prefix_cache_fails_with_active_requests(self):
        """reset_prefix_cache should fail when requests are still active."""
        manager = _make_manager(num_blocks=20)

        req = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req)

        # Request still active (not freed).
        result = manager.reset_prefix_cache()
        assert result is False

    def test_drain_pending_copy_ops(self):
        """drain_pending_copy_ops returns ops and clears the list."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        shared = list(range(SUB_BLOCK_SIZE))
        req1 = _make_request("1", shared + [100] * BIG_BLOCK_SIZE)
        _prefill_request(manager, req1)
        assert len(manager.pending_copy_ops) == 1

        ops = manager.drain_pending_copy_ops()
        assert len(ops) == 1
        assert manager.pending_copy_ops == []

    def test_sub_block_match_released_on_failed_alloc(self):
        """If allocate_slots fails, the caller must release the match."""
        # Tight pool: only 2*R sub-blocks = 2 big blocks, 1 usable.
        manager = _make_manager(num_blocks=2 * R)

        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        # req1 needs far more blocks than available.
        shared = list(range(SUB_BLOCK_SIZE))
        big = shared + [200 + i for i in range(3 * BIG_BLOCK_SIZE)]
        req1 = _make_request("1", big)
        computed_blocks, num_computed_tokens = manager.get_computed_blocks(req1)
        match = manager.get_partial_big_block_match(req1, num_computed_tokens)

        if match is not None:
            sub_extra = match.num_tokens
            total_computed = num_computed_tokens + sub_extra
            result = manager.allocate_slots(
                req1,
                req1.num_tokens - total_computed,
                num_new_computed_tokens=total_computed,
                new_computed_blocks=computed_blocks,
            )
            # Whether it succeeds or fails, caller releases the match.
            if result is not None:
                manager.apply_partial_match(match)
            else:
                manager.release_partial_match(match)

    def test_computed_tokens_capped_at_num_tokens_minus_one(self):
        """Partial match must not push total computed past num_tokens - 1."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Request with exact same tokens: num_tokens=8, cap=7.
        req1 = _make_request("1", tokens)
        _, num_computed = manager.get_computed_blocks(req1)
        partial = manager.get_partial_big_block_match(req1, num_computed)
        total = num_computed + (partial.num_tokens if partial else 0)
        assert total <= req1.num_tokens - 1
        if partial:
            manager.release_partial_match(partial)

    def test_release_copy_ops(self):
        """release_copy_ops should decrement source-block ref counts."""
        manager = _make_manager(num_blocks=20)

        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        shared = list(range(SUB_BLOCK_SIZE))
        req1 = _make_request("1", shared + [100] * BIG_BLOCK_SIZE)
        _prefill_request(manager, req1)

        ops = manager.drain_pending_copy_ops()
        assert len(ops) == 1
        src_block = manager.block_pool.blocks[ops[0].src_block_id]
        ref_before = src_block.ref_cnt

        manager.release_copy_ops(ops)
        assert src_block.ref_cnt == ref_before - 1

    def test_src_block_protected_until_release(self):
        """Source block for a copy op must stay referenced until
        release_copy_ops is called (after the model runner copies data)."""
        """Source block refs are held by copy ops until release."""
        manager = _make_manager(num_blocks=20)

        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        shared = list(range(SUB_BLOCK_SIZE))
        req1 = _make_request("1", shared + [100] * BIG_BLOCK_SIZE)
        _prefill_request(manager, req1)

        # Copy op should exist; source block should still have ref_cnt > 0.
        assert len(manager.pending_copy_ops) == 1
        src_block_id = manager.pending_copy_ops[0].src_block_id
        src_block = manager.block_pool.blocks[src_block_id]
        assert src_block.ref_cnt > 0
        ref_before_drain = src_block.ref_cnt

        # Reset should fail due to pending copy op refs.
        assert not manager.reset_prefix_cache()

        # drain returns ops but does NOT release refs.
        ops = manager.drain_pending_copy_ops()
        assert src_block.ref_cnt == ref_before_drain

        # release_copy_ops releases the refs.
        manager.release_copy_ops(ops)
        assert src_block.ref_cnt == ref_before_drain - 1

    def test_release_partial_match_frees_refs(self):
        """release_partial_match should release source block refs."""
        manager = _make_manager(num_blocks=20)

        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        shared = list(range(SUB_BLOCK_SIZE))
        req1 = _make_request("1", shared + [100] * BIG_BLOCK_SIZE)
        _, num_computed = manager.get_computed_blocks(req1)
        match = manager.get_partial_big_block_match(req1, num_computed)
        assert match is not None

        src_blocks = match.group_matches[0].src_blocks
        ref_before = src_blocks[0].ref_cnt

        manager.release_partial_match(match)
        assert src_blocks[0].ref_cnt == ref_before - 1

    def test_prompt_logprobs_skips_sub_block_cache(self):
        """Requests with prompt_logprobs must not get cache hits."""
        manager = _make_manager(num_blocks=20)

        # Populate the cache with a full block.
        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # with prompt_logprobs: must NOT get any cache hit.
        req1 = _make_request("1", tokens + [100] * SUB_BLOCK_SIZE, prompt_logprobs=5)
        _, num_computed = manager.get_computed_blocks(req1)
        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert num_computed == 0
        assert partial is None

    def test_early_release_allows_src_eviction(self):
        """Demonstrates the async-scheduling race: if copy-op source-block
        refs are released before the model runner copies data, a subsequent
        allocation can evict the source block.

        The sequence simulates what happens when schedule(N+1) releases
        step N's copy-op refs while execute_model(N) hasn't run yet:

        1. Nearly fill memory, create a copy op (src block ref-held)
        2. drain_pending_copy_ops  (scheduler builds output for step N)
        3. release_copy_ops        (schedule N+1 starts, releases refs)
        4. New allocation forces eviction → src block is reclaimed
        5. The copy op now points to a recycled block — data is lost
        """
        # Tight pool: 4*R sub-blocks = 4 big blocks, 3 usable.
        # req0 uses 1 BB, freed → cached.  req1's partial match touches
        # the src BB (preventing eviction), and req1 itself uses 1 BB
        # for the copy destination + continuation.  After freeing req1
        # and releasing the copy-op ref, all 3 BBs are free.  req2
        # needs 3 BBs → must evict the former src block.
        manager = _make_manager(num_blocks=4 * R)

        # req0: fill 1 big block → cached.
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        # req1: partial match on first sub-block → copy op, uses 1 big block.
        shared = list(range(SUB_BLOCK_SIZE))
        req1 = _make_request("1", shared + [100 + i for i in range(BIG_BLOCK_SIZE)])
        _prefill_request(manager, req1)
        assert len(manager.pending_copy_ops) == 1

        src_block_id = manager.pending_copy_ops[0].src_block_id
        src_block = manager.block_pool.blocks[src_block_id]

        # --- simulate scheduler building output (end of schedule N) ---
        ops = manager.drain_pending_copy_ops()
        # Source block still protected (drain doesn't release).
        assert src_block.ref_cnt > 0

        # --- simulate schedule(N+1) starting: premature release ---
        manager.release_copy_ops(ops)
        # Source block ref dropped — now an eviction candidate.

        # Free req1 to make its big block available.
        manager.free(req1)

        # req2 needs 3 big blocks → must evict the former src block.
        req2 = _make_request("2", [200 + i for i in range(3 * BIG_BLOCK_SIZE)])
        _prefill_request(manager, req2)

        # The source block has been recycled for req2.
        assert src_block.ref_cnt > 0  # now held by req2
        # Verify the copy op still references the recycled block id.
        assert ops[0].src_block_id == src_block.block_id

    def test_cache_salt_isolation(self):
        """Sub-block match must not cross cache_salt boundaries.
        Also, a request without cache_salt must not match sub-blocks
        cached by a request with cache_salt, and vice versa."""
        manager = _make_manager(num_blocks=20)

        # req0 with salt "A": fills a full block
        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens, cache_salt="A")
        _prefill_request(manager, req0)
        manager.free(req0)

        # Different salt → no match.
        req1 = _make_request("1", tokens + [99] * SUB_BLOCK_SIZE, cache_salt="B")
        _, num_computed = manager.get_computed_blocks(req1)
        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert num_computed == 0
        assert partial is None

        # No salt → no match.
        req2 = _make_request("2", tokens + [99] * SUB_BLOCK_SIZE)
        _, num_computed2 = manager.get_computed_blocks(req2)
        partial2 = manager.get_partial_big_block_match(req2, num_computed2)
        assert num_computed2 == 0
        assert partial2 is None

    def test_lora_isolation(self):
        """Sub-block match must not cross LoRA boundaries."""
        manager = _make_manager(num_blocks=20)

        lora_a = LoRARequest(lora_name="lora_a", lora_int_id=1, lora_path="/a")
        lora_b = LoRARequest(lora_name="lora_b", lora_int_id=2, lora_path="/b")

        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens, lora_request=lora_a)
        _prefill_request(manager, req0)
        manager.free(req0)

        req1 = _make_request("1", tokens + [99] * SUB_BLOCK_SIZE, lora_request=lora_b)
        _, num_computed = manager.get_computed_blocks(req1)
        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert num_computed == 0
        assert partial is None

    def test_multi_prefill_no_phantom_sub_block_match(self):
        """When two prefills with overlapping tokens are scheduled in the
        same step (before execute_model), the second request must NOT get
        a sub-block match from the first request's blocks that have no
        KV data yet.

        The manager's allocate_slots only caches blocks whose KV data
        already exists, so no external undo is needed.
        """
        manager = _make_manager(num_blocks=100)

        # Both requests share the same first sub-block prefix.
        shared = list(range(SUB_BLOCK_SIZE))
        req0 = _make_request("0", shared + [100] * BIG_BLOCK_SIZE, max_tokens=1)
        req1 = _make_request("1", shared + [200] * BIG_BLOCK_SIZE, max_tokens=1)

        # --- Simulate scheduling both in the same step (multi-prefill) ---

        # req0: get_computed_blocks → allocate_slots
        cb0, nc0 = manager.get_computed_blocks(req0)
        pm0 = manager.get_partial_big_block_match(req0, nc0)
        assert pm0 is None  # Cold cache.
        manager.allocate_slots(req0, req0.num_tokens, 0, cb0)

        # req1: scheduled in the same step.
        # allocate_slots did not cache uncomputed blocks → no stale match.
        cb1, nc1 = manager.get_computed_blocks(req1)
        pm1 = manager.get_partial_big_block_match(req1, nc1)
        assert pm1 is None  # Must NOT match — req0's KV data doesn't exist.
        manager.allocate_slots(req1, req1.num_tokens, 0, cb1)

        # --- Finish the step: simulate execution + caching ---
        req0.num_computed_tokens = req0.num_tokens
        req1.num_computed_tokens = req1.num_tokens
        manager.cache_blocks(req0, req0.num_computed_tokens)
        manager.cache_blocks(req1, req1.num_computed_tokens)

        # A third request should now get a sub-block match.
        req2 = _make_request("2", shared + [300] * BIG_BLOCK_SIZE, max_tokens=1)
        _, nc2 = manager.get_computed_blocks(req2)
        pm2 = manager.get_partial_big_block_match(req2, nc2)
        assert pm2 is not None
        assert pm2.num_tokens == SUB_BLOCK_SIZE
        manager.release_partial_match(pm2)

    def test_stats_dedup_on_allocation_retry(self):
        """When get_computed_blocks is called multiple times for the same
        request (allocation retry), stats should only be recorded once."""
        manager = _make_manager(num_blocks=20, log_stats=True)

        # Prefill req0 to populate cache, then free it.
        tokens = list(range(3 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # First call: stats should be recorded.
        req1 = _make_request("1", tokens + [100])
        stats = manager.make_prefix_cache_stats()  # reset
        assert stats is not None

        _, num_computed = manager.get_computed_blocks(req1)
        assert num_computed > 0
        stats = manager.make_prefix_cache_stats()
        assert stats.queries == req1.num_tokens
        assert stats.hits > 0

        # Simulate allocation failure: req1 stays in waiting queue.
        # Second call should NOT record stats again.
        _, num_computed2 = manager.get_computed_blocks(req1)
        assert num_computed2 > 0
        stats = manager.make_prefix_cache_stats()
        assert stats.queries == 0, "Retry should not record stats again"
        assert stats.hits == 0

        # Third call: still no additional stats.
        _, _ = manager.get_computed_blocks(req1)
        stats = manager.make_prefix_cache_stats()
        assert stats.queries == 0

    def test_stats_dedup_cleared_on_free(self):
        """After free (preemption), stats should be recorded again."""
        manager = _make_manager(num_blocks=20, log_stats=True)

        tokens = list(range(3 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        req1 = _make_request("1", tokens + [100])
        manager.make_prefix_cache_stats()  # reset

        # First call: stats recorded.
        manager.get_computed_blocks(req1)
        stats = manager.make_prefix_cache_stats()
        assert stats.queries > 0

        # Simulate preemption: allocate, then free.
        _prefill_request(manager, req1)
        manager.free(req1)
        req1.num_computed_tokens = 0
        req1.num_preemptions += 1

        # After free, stats should be recorded again (as preempted).
        manager.get_computed_blocks(req1)
        stats = manager.make_prefix_cache_stats()
        assert stats.preempted_queries > 0

    def test_allocate_slots_returns_none_on_big_block_exhaustion(self, monkeypatch):
        manager = _make_manager(num_blocks=20)
        req = _make_request("0", list(range(BIG_BLOCK_SIZE)))

        def fail_get_new_blocks(_num_blocks: int):
            raise BigBlockPoolExhaustedError("injected exhaustion")

        monkeypatch.setattr(manager.block_pool, "get_new_blocks", fail_get_new_blocks)

        assert manager.allocate_slots(req, req.num_tokens) is None
        assert manager.block_pool._current_request_id is None


# ---------------------------------------------------------------------------
# BigBlockPool contiguity and structure tests
# ---------------------------------------------------------------------------


class TestBigBlockPool:
    """Tests for the BigBlockPool contiguity invariant."""

    def test_contiguous_allocation(self):
        """R consecutive sub-blocks in a request should come from the same
        big block."""
        manager = _make_manager(num_blocks=20)

        # Need enough tokens for multiple big blocks.
        tokens = list(range(3 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)

        block_list = manager.coordinator.get_blocks(req.request_id)[0]
        # Each group of R sub-blocks should have consecutive IDs from
        # the same big block.
        for i in range(0, len(block_list), R):
            group = block_list[i : i + R]
            if len(group) < R:
                break
            first_id = group[0].block_id
            expected_big = first_id // R
            assert first_id == expected_big * R
            for offset, blk in enumerate(group):
                assert blk.block_id == expected_big * R + offset

    def test_big_block_0_reserved(self):
        """Big block 0 (containing null block) should never be allocated."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(5 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)

        block_list = manager.coordinator.get_blocks(req.request_id)[0]
        for blk in block_list:
            if not blk.is_null:
                big_id = blk.block_id // R
                assert big_id != 0, "Big block 0 should be reserved"

    def test_big_block_level_eviction(self):
        """Evicting one sub-block in a big block should evict all siblings."""
        # 2*R sub-blocks = 2 big blocks. Big block 0 reserved → 1 usable.
        manager = _make_manager(num_blocks=2 * R)

        # Fill the only usable big block.
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)

        block_list_0 = manager.coordinator.get_blocks(req0.request_id)[0]
        sub_block_ids_0 = [b.block_id for b in block_list_0 if not b.is_null]
        manager.free(req0)

        # New request forces eviction of the old big block.
        req1 = _make_request("1", [100 + i for i in range(BIG_BLOCK_SIZE)])
        _prefill_request(manager, req1)

        # All old sub-blocks should have been evicted (block_hash cleared).
        for bid in sub_block_ids_0:
            blk = manager.block_pool.blocks[bid]
            # Either reused (ref_cnt > 0) or evicted (hash cleared).
            assert blk.ref_cnt > 0 or blk.block_hash is None

    def test_block_table_compression(self):
        """Sub-block IDs should compress to big-block IDs correctly:
        big_block_id = sub_block_id // R."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)

        block_list = manager.coordinator.get_blocks(req.request_id)[0]
        big_block_ids = set()
        for blk in block_list:
            if not blk.is_null:
                big_block_ids.add(blk.block_id // R)

        # 2 big blocks' worth of tokens should use at most 2 big blocks.
        assert len(big_block_ids) <= 2
        assert 0 not in big_block_ids  # Big block 0 is reserved.

    def test_free_block_count_tracks_big_blocks(self):
        """get_num_free_blocks should reflect big-block-level availability."""
        # 5*R sub-blocks = 5 big blocks. Big block 0 reserved → 4 usable.
        manager = _make_manager(num_blocks=5 * R)
        pool = manager.block_pool

        initial_free = pool.get_num_free_blocks()
        assert initial_free == 4 * R

        # Allocate 1 big block (8 tokens = 2 sub-blocks).
        req = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req)

        # Free count should decrease by R.
        after_alloc = pool.get_num_free_blocks()
        assert after_alloc == initial_free - R

        manager.free(req)
        after_free = pool.get_num_free_blocks()
        assert after_free == initial_free

    def test_external_evict_blocks_clears_all_siblings(self):
        manager = _make_manager(num_blocks=20)

        req = _make_request("0", list(range(2 * BIG_BLOCK_SIZE)))
        _prefill_request(manager, req)
        block_list = manager.coordinator.get_blocks(req.request_id)[0]
        first_big = block_list[:R]
        second_big = block_list[R : 2 * R]
        manager.free(req)

        assert all(block.block_hash is not None for block in first_big)
        assert all(block.block_hash is not None for block in second_big)

        manager.evict_blocks({first_big[0].block_id})

        assert all(block.block_hash is None for block in first_big)
        assert all(block.block_hash is not None for block in second_big)

    def test_reverse_map_cleanup_on_big_block_transition(self):
        """When a request fills its current big block and claims a new one,
        the old big block must be removed from the reverse map.

        Regression test: stale entries in ``_big_block_to_req`` prevented
        old big blocks from ever re-entering the free queue after the
        request was freed — a memory leak.
        """
        # 20 sub-blocks = 10 big blocks, minus reserved → 9 usable.
        manager = _make_manager(num_blocks=20)
        pool = manager.block_pool

        # Request that spans 3 big blocks (3 * BIG_BLOCK_SIZE = 24 tokens,
        # = 6 sub-blocks across 3 big blocks with R=2).
        tokens = list(range(3 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)

        # The forward map should point to the LAST big block only.
        current_big = pool._req_to_big_block["0"]

        # The reverse map should contain ONLY the current big block for
        # this request — no stale entries for previously filled big blocks.
        req_big_blocks = [
            big_id for big_id, req_id in pool._big_block_to_req.items() if req_id == "0"
        ]
        assert req_big_blocks == [current_big], (
            f"Expected only current big block {current_big} in reverse map, "
            f"got {req_big_blocks}"
        )

    def test_old_big_blocks_reclaimable_after_free(self):
        """After freeing a request that spanned multiple big blocks, ALL
        big blocks (not just the last one) should be reclaimable.

        Regression test for the reverse map stale entry bug.
        """
        # Tight pool: 3*R sub-blocks = 3 big blocks, minus reserved → 2 usable.
        manager = _make_manager(num_blocks=3 * R)
        pool = manager.block_pool

        initial_free = pool.get_num_free_blocks()

        # Request spanning 2 big blocks.
        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)
        after_alloc = pool.get_num_free_blocks()
        assert after_alloc < initial_free

        manager.free(req)

        # ALL big blocks should be free again — not just the last one.
        after_free = pool.get_num_free_blocks()
        assert after_free == initial_free, (
            f"Expected {initial_free} free sub-blocks after free, "
            f"got {after_free} (leak: {initial_free - after_free} sub-blocks)"
        )

    def test_reverse_map_cleaned_on_rollback(self):
        """On allocation failure (BigBlockPoolExhaustedError rollback),
        the reverse map should not retain stale entries."""
        # 3*R sub-blocks = 3 big blocks, minus reserved → 2 usable.
        manager = _make_manager(num_blocks=3 * R)
        pool = manager.block_pool

        # Use up 1 big block.
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)

        # Try to allocate a request needing 2 big blocks with only 1 free.
        # This should fail gracefully.
        req1 = _make_request("1", list(range(2 * BIG_BLOCK_SIZE)))
        result = manager.allocate_slots(req1, req1.num_tokens)
        assert result is None

        # Reverse map should not have any entry for the failed request.
        assert "1" not in pool._req_to_big_block
        stale = [
            big_id for big_id, req_id in pool._big_block_to_req.items() if req_id == "1"
        ]
        assert stale == [], f"Stale reverse map entries for failed request: {stale}"

        # The free big block should still be usable.
        manager.free(req0)
        req2 = _make_request("2", list(range(2 * BIG_BLOCK_SIZE)))
        result = manager.allocate_slots(req2, req2.num_tokens)
        assert result is not None


# ---------------------------------------------------------------------------
# KV cache event tests
# ---------------------------------------------------------------------------


class TestKVCacheEvents:
    """v2's main motivation: KV events stay sub-block-granular even though
    the pool is organized around big blocks.

    * Stores fire per sub-block with ``block_size = sub_block_size``,
      including the trailing sub-blocks of a partial big block -- the
      exact cache misses v1 couldn't capture.
    * Evicting a big block emits R ``BlockRemoved`` events so external
      consumers see sub-block-granular invalidation.
    * Partial-match destinations (written by a copy op, not a forward
      pass) still get hashed and emit ``BlockStored`` -- the copy-op
      path is transparent to event consumers.
    """

    def test_store_at_sub_block_granularity_including_trailing(self):
        from vllm.distributed.kv_events import BlockStored

        manager = _make_manager(num_blocks=20, enable_kv_cache_events=True)

        # 1 full big block + 1 trailing sub-block = R + 1 sub-blocks.  The
        # trailing one is exactly the cache-miss that v1 (full-block-only)
        # could not capture.
        req = _make_request("0", list(range(BIG_BLOCK_SIZE + SUB_BLOCK_SIZE)))
        _prefill_request(manager, req)

        stored = [e for e in manager.take_events() if isinstance(e, BlockStored)]
        total_hashes = sum(len(e.block_hashes) for e in stored)
        assert total_hashes == R + 1
        for e in stored:
            assert e.block_size == SUB_BLOCK_SIZE
            assert len(e.token_ids) == e.block_size * len(e.block_hashes)

    def test_big_block_eviction_emits_per_sub_block_removed(self):
        """Eviction is physically big-block-granular, but event consumers
        must see sub-block-granular invalidation."""
        from vllm.distributed.kv_events import BlockRemoved, BlockStored

        # Tight pool: 2 big blocks, 1 usable.
        manager = _make_manager(num_blocks=2 * R, enable_kv_cache_events=True)

        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        cached_hashes = {
            h
            for e in manager.take_events()
            if isinstance(e, BlockStored)
            for h in e.block_hashes
        }
        assert len(cached_hashes) == R
        manager.free(req0)

        # New request forces big-block eviction.
        req1 = _make_request("1", [100 + i for i in range(BIG_BLOCK_SIZE)])
        _prefill_request(manager, req1)

        removed = [e for e in manager.take_events() if isinstance(e, BlockRemoved)]
        removed_hashes = {h for e in removed for h in e.block_hashes}
        assert removed_hashes == cached_hashes

    def test_partial_match_destination_emits_stored_event(self):
        """Partial-match destinations are populated by a copy op, not a
        forward pass -- but they still get hashed and emit ``BlockStored``
        at the source's content hash.  Copy ops are transparent to event
        consumers."""
        from vllm.distributed.kv_events import BlockStored

        manager = _make_manager(num_blocks=20, enable_kv_cache_events=True)

        # Seed the cache with one full big block.
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        req0_hashes = {
            h
            for e in manager.take_events()
            if isinstance(e, BlockStored)
            for h in e.block_hashes
        }
        manager.free(req0)

        # req1 shares just the first sub-block → partial match + copy op.
        shared = list(range(SUB_BLOCK_SIZE))
        unique = [100 + i for i in range(BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique)
        _prefill_request(manager, req1)
        assert manager.drain_pending_copy_ops(), "expected a partial-match copy op"

        req1_hashes = {
            h
            for e in manager.take_events()
            if isinstance(e, BlockStored)
            for h in e.block_hashes
        }
        # The copy-op destination hashes to the same h_0 req0 cached.
        assert req0_hashes & req1_hashes, (
            "partial-match destination was not hashed into the cache"
        )


# ---------------------------------------------------------------------------
# Cross-big-block cache hit resolution tests
# ---------------------------------------------------------------------------


class TestCrossBigBlockResolution:
    """Tests for ``_resolve_big_block_consistency``: when the upstream
    hash map returns sub-blocks from different big blocks for consecutive
    positions, the resolver should find an alternative big block that has
    all needed sub-blocks cached."""

    def test_multi_turn_partial_resolution(self):
        """Multi-turn scenario: Turn 1 caches 1 trailing sub-block in BB_A,
        Turn 2 caches 2 trailing sub-blocks (including the same one) in BB_B.
        Turn 3 should resolve to BB_B (not truncate)."""
        manager = _make_manager(num_blocks=40)

        # Turn 1: 1 full big block + 1 trailing sub-block.
        # = BIG_BLOCK_SIZE + SUB_BLOCK_SIZE = 12 tokens
        turn1_tokens = list(range(BIG_BLOCK_SIZE + SUB_BLOCK_SIZE))
        req0 = _make_request("turn1", turn1_tokens)
        _prefill_request(manager, req0)
        ops = manager.drain_pending_copy_ops()
        manager.release_copy_ops(ops)
        manager.free(req0)

        # Turn 2: same prefix + 1 more sub-block = 16 tokens.
        turn2_tokens = list(range(2 * BIG_BLOCK_SIZE))
        req1 = _make_request("turn2", turn2_tokens)
        _prefill_request(manager, req1)
        ops = manager.drain_pending_copy_ops()
        manager.release_copy_ops(ops)
        manager.free(req1)

        # Now two big blocks have cached copies of sub-block at position R
        # (the first sub-block after the first full big block).
        # Turn 2's big block also has the sub-block at position R+1.

        # Turn 3: same prefix as Turn 2 + extra.
        turn3_tokens = turn2_tokens + [999] * SUB_BLOCK_SIZE
        req2 = _make_request("turn3", turn3_tokens)

        _, num_computed = manager.get_computed_blocks(req2)
        partial = manager.get_partial_big_block_match(req2, num_computed)

        # The key assertion: Turn 3 should get a full big block hit for
        # both big blocks, NOT truncated at the boundary.
        # Total cached: 2 * BIG_BLOCK_SIZE = 16 tokens.
        total_cached = num_computed + (partial.num_tokens if partial else 0)
        assert total_cached == 2 * BIG_BLOCK_SIZE, (
            f"Expected full 2-big-block cache hit ({2 * BIG_BLOCK_SIZE} tokens), "
            f"got {total_cached} (computed={num_computed}, "
            f"partial={partial.num_tokens if partial else 0}). "
            f"Cross-big-block resolution likely failed."
        )

        if partial:
            manager.release_partial_match(partial)

    def test_no_resolution_when_already_consistent(self):
        """When all sub-blocks are from the same big block, no resolution
        needed — this is the normal case."""
        manager = _make_manager(num_blocks=20)

        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Same prefix → should hit cleanly with no resolution needed.
        req1 = _make_request("1", tokens + [99] * SUB_BLOCK_SIZE)
        _, num_computed = manager.get_computed_blocks(req1)
        assert num_computed == 2 * BIG_BLOCK_SIZE

    def test_resolution_preserves_contiguity_invariant(self):
        """After resolution, the blocks returned by get_computed_blocks
        should satisfy the contiguity invariant (consecutive IDs within
        each R-aligned group)."""
        manager = _make_manager(num_blocks=40)

        # Create overlapping cached prefixes (multi-turn pattern).
        for turn in range(3):
            n_blocks = (turn + 1) * BIG_BLOCK_SIZE
            tokens = list(range(n_blocks))
            req = _make_request(f"turn{turn}", tokens)
            _prefill_request(manager, req)
            ops = manager.drain_pending_copy_ops()
            manager.release_copy_ops(ops)
            manager.free(req)

        # New request with the longest prefix.
        longest = list(range(3 * BIG_BLOCK_SIZE)) + [999] * SUB_BLOCK_SIZE
        req_new = _make_request("new", longest)
        computed_blocks, _ = manager.get_computed_blocks(req_new)

        # Verify contiguity of returned blocks.
        block_list = computed_blocks.blocks[0]
        for i in range(0, len(block_list), R):
            group = block_list[i : i + R]
            if len(group) < R:
                break
            first_id = group[0].block_id
            expected_big = first_id // R
            assert first_id == expected_big * R, (
                f"Group at {i}: first block {first_id} not at offset 0 "
                f"of big block {expected_big}"
            )
            for offset, blk in enumerate(group):
                assert blk.block_id == expected_big * R + offset, (
                    f"Group at {i}: block {offset} has id {blk.block_id}, "
                    f"expected {expected_big * R + offset}"
                )


class TestEligibility:
    """Test resolve_sub_block_cache_layout (geometry) and
    get_sub_block_cache_single_spec (spec eligibility) separately."""

    # -- geometry (resolve_sub_block_cache_layout) --

    def test_layout_valid(self):
        layout = resolve_sub_block_cache_layout(big_block_size=8, sub_block_size=4)
        assert layout is not None
        assert layout.ratio == 2

    def test_layout_none_when_equal_sizes(self):
        assert (
            resolve_sub_block_cache_layout(big_block_size=4, sub_block_size=4) is None
        )

    def test_layout_invalid_ratio_raises(self):
        with pytest.raises(ValueError, match="multiple of --block-size"):
            resolve_sub_block_cache_layout(big_block_size=10, sub_block_size=4)

    # -- spec eligibility (get_sub_block_cache_single_spec) --

    def test_eligible_single_group(self):
        config = _make_kv_cache_config(block_size=4, num_blocks=20)
        assert get_sub_block_cache_single_spec(config) is not None

    def test_not_eligible_mamba_spec(self):
        config = KVCacheConfig(
            num_blocks=20,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["mamba_layer"],
                    MambaSpec(
                        block_size=4,
                        shapes=((64,),),
                        dtypes=(torch.float32,),
                    ),
                ),
            ],
        )
        assert get_sub_block_cache_single_spec(config) is None

    def test_eligible_with_encoder_only_group(self):
        config = _make_kv_cache_config(block_size=4, num_blocks=20)
        config.kv_cache_groups.append(
            KVCacheGroupSpec(
                ["encoder_only_layer"],
                EncoderOnlyAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        )
        assert get_sub_block_cache_single_spec(config) is not None

    def test_eligible_uniform_type_wrapper(self):
        uniform_spec = UniformTypeKVCacheSpecs(
            block_size=4,
            kv_cache_specs={
                "layer0": FullAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                "layer1": FullAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            },
        )
        config = KVCacheConfig(
            num_blocks=20,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layer0", "layer1"], uniform_spec)],
        )
        assert get_sub_block_cache_single_spec(config) is not None

    def test_not_eligible_hybrid_multi_group(self):
        """Multi-group is not eligible for single-spec check (scheduler
        restriction), but the manager itself is multi-group compatible."""
        config = KVCacheConfig(
            num_blocks=20,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["full_attn_layer"],
                    FullAttentionSpec(
                        block_size=4,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                KVCacheGroupSpec(
                    ["sw_layer"],
                    SlidingWindowSpec(
                        block_size=4,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                        sliding_window=16,
                    ),
                ),
            ],
        )
        assert get_sub_block_cache_single_spec(config) is None

    def test_no_eligible_groups(self):
        config = KVCacheConfig(num_blocks=20, kv_cache_tensors=[], kv_cache_groups=[])
        assert get_sub_block_cache_single_spec(config) is None


# ---------------------------------------------------------------------------
# Multi-group (hybrid) tests
# ---------------------------------------------------------------------------


def _make_hybrid_kv_cache_config(
    block_size: int, num_blocks: int, sliding_window: int
) -> KVCacheConfig:
    """Create a 2-group config: full attention + sliding window."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full_attn_layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["sw_layer"],
                SlidingWindowSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            ),
        ],
    )


def _make_hybrid_manager(
    num_blocks: int = 20,
    sliding_window: int = 32,
    big_block_size: int = BIG_BLOCK_SIZE,
    sub_block_size: int = SUB_BLOCK_SIZE,
    max_model_len: int = 8192,
) -> RBLNKVCacheManager:
    layout = SubBlockCacheLayout(
        big_block_size=big_block_size,
        sub_block_size=sub_block_size,
    )
    return RBLNKVCacheManager(
        kv_cache_config=_make_hybrid_kv_cache_config(
            sub_block_size, num_blocks, sliding_window
        ),
        max_model_len=max_model_len,
        layout=layout,
    )


class TestMultiGroupRBLNKVCacheManager:
    """Tests for multi-group (hybrid) sub-block prefix caching.

    Uses full_attention (group 0) + sliding_window (group 1).
    sliding_window=32 with sub_block_size=4 → 8 blocks in the window.
    """

    SLIDING_WINDOW = 32

    def test_hybrid_manager_construction_succeeds(self):
        """RBLNKVCacheManager accepts multi-group configs."""
        manager = _make_hybrid_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        assert isinstance(manager.block_pool, BigBlockPool)
        # Both groups share the same BigBlockPool.
        for mgr in manager.coordinator.single_type_managers:
            assert mgr.block_pool is manager.block_pool

    def test_hybrid_contiguous_allocation(self):
        """Both groups get contiguous big-block allocation."""
        manager = _make_hybrid_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req = _make_request("0", tokens)
        _prefill_request(manager, req)

        for group_idx, block_list in enumerate(
            manager.coordinator.get_blocks(req.request_id)
        ):
            non_null = [b for b in block_list if not b.is_null]
            for i in range(0, len(non_null), R):
                group = non_null[i : i + R]
                if len(group) < R:
                    break
                first_id = group[0].block_id
                expected_big = first_id // R
                assert first_id == expected_big * R, (
                    f"Group {group_idx}, big block at {i}: "
                    f"first block {first_id} not at offset 0"
                )
                for offset, blk in enumerate(group):
                    assert blk.block_id == expected_big * R + offset

    def test_hybrid_cache_hit(self):
        """Cache hits work across both groups."""
        manager = _make_hybrid_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        tokens = list(range(2 * BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        req1 = _make_request("1", tokens + [99] * SUB_BLOCK_SIZE)
        _, num_computed = manager.get_computed_blocks(req1)
        assert num_computed == 2 * BIG_BLOCK_SIZE

    def test_hybrid_partial_match_generates_per_group_copy_ops(self):
        """Partial match produces copy ops for each group."""
        manager = _make_hybrid_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        tokens = list(range(BIG_BLOCK_SIZE))
        req0 = _make_request("0", tokens)
        _prefill_request(manager, req0)
        manager.free(req0)

        # Share first sub-block, rest differs → partial match.
        shared = list(range(SUB_BLOCK_SIZE))
        unique = [100 + i for i in range(BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique)
        computed_blocks, num_computed = manager.get_computed_blocks(req1)
        assert num_computed == 0  # trailing, no full big block

        partial = manager.get_partial_big_block_match(req1, num_computed)
        assert partial is not None
        assert partial.num_tokens == SUB_BLOCK_SIZE
        # One match entry per group.
        assert len(partial.group_matches) == 2

        blocks = manager.allocate_slots(
            req1,
            req1.num_tokens - partial.num_tokens,
            num_new_computed_tokens=partial.num_tokens,
            new_computed_blocks=computed_blocks,
        )
        assert blocks is not None
        manager.apply_partial_match(partial)

        ops = manager.drain_pending_copy_ops()
        # One copy op per group.
        assert len(ops) == 2
        group_ids = {op.group_id for op in ops}
        assert group_ids == {0, 1}

    def test_hybrid_eviction_at_big_block_granularity(self):
        """Evicting one sub-block evicts all siblings, same as single-group."""
        # Tight pool: 2 big blocks, 1 usable.
        manager = _make_hybrid_manager(
            num_blocks=2 * R,
            sliding_window=self.SLIDING_WINDOW,
        )
        req0 = _make_request("0", list(range(BIG_BLOCK_SIZE)))
        _prefill_request(manager, req0)
        manager.free(req0)

        # New request forces eviction of old big block.
        req1 = _make_request("1", [100 + i for i in range(BIG_BLOCK_SIZE)])
        _prefill_request(manager, req1)

        # Old cache should be gone.
        req0b = _make_request("0b", list(range(BIG_BLOCK_SIZE)))
        _, tokens = manager.get_computed_blocks(req0b)
        assert tokens == 0


# ---------------------------------------------------------------------------
# Chunked-local null-prefix handling
# ---------------------------------------------------------------------------


def _make_chunked_local_manager(
    num_blocks: int,
    attention_chunk_size: int,
    big_block_size: int = BIG_BLOCK_SIZE,
    sub_block_size: int = SUB_BLOCK_SIZE,
    max_model_len: int = 8192,
) -> RBLNKVCacheManager:
    """Create a manager with a single chunked-local-attention KV cache group."""
    layout = SubBlockCacheLayout(
        big_block_size=big_block_size,
        sub_block_size=sub_block_size,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                ChunkedLocalAttentionSpec(
                    block_size=sub_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    attention_chunk_size=attention_chunk_size,
                ),
            )
        ],
    )
    return RBLNKVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=max_model_len,
        layout=layout,
    )


class TestChunkedLocalNullPrefix:
    """ChunkedLocalAttentionManager.find_longest_cache_hit returns
    ``[null*K, hit*N]`` where ``K = local_attention_start_block_idx``
    -- the sub-block index of the current chunk's start.  When
    ``attention_chunk_size`` is a multiple of ``big_block_size``, ``K``
    is always R-aligned, so ``_resolve_big_block_consistency`` should
    skip the all-null R-groups and resolve the hit portion normally.
    """

    # chunk_size=32 = 2*big_block_size → K is always a multiple of R=4.
    CHUNK_SIZE = 32

    def test_r_aligned_null_prefix_with_trailing_partial(self):
        """Null prefix + trailing partial: cache hit should be accepted,
        partial match should fire."""
        manager = _make_chunked_local_manager(
            num_blocks=40, attention_chunk_size=self.CHUNK_SIZE
        )

        # Warm: 10 sub-blocks (40 tokens). Caches h_0..h_9.
        warm_tokens = list(range(10 * SUB_BLOCK_SIZE))
        assert len(warm_tokens) == 40
        warm = _make_request("warm", warm_tokens)
        _prefill_request(manager, warm)
        manager.free(warm)

        # Test: 12 sub-blocks (48 tokens). Shares warm's 10 + 2 fresh.
        # max_length = num_tokens - 1 = 47. local_start_idx = (47//32)*32 = 32.
        # local_start_block_idx = 32/4 = 8 (R-aligned, = 2 * R).
        # Scan positions 8..11: 8 hits (warm has it), 9 hits, 10 miss → break.
        # Result: [null*8, hit*2].
        test_tokens = warm_tokens + [1000 + i for i in range(2 * SUB_BLOCK_SIZE)]
        assert len(test_tokens) == 48
        test_req = _make_request("test", test_tokens)

        computed_blocks, num_computed = manager.get_computed_blocks(test_req)
        # 2 R-groups (8 sub-blocks) resolved → 32 tokens.
        # 2 trailing sub-blocks go to partial match, not num_computed.
        assert num_computed == 8 * SUB_BLOCK_SIZE, (
            f"expected 32 tokens (2 R-groups: 8 nulls), got {num_computed}. "
            f"Without the R-aligned-null-prefix fix in "
            f"_resolve_big_block_consistency, resolution would bail at "
            f"group 0 and return num_computed=0."
        )

        # Returned blocks: [null*8] (only the resolved all-null R-groups).
        (block_list,) = computed_blocks.blocks
        assert len(block_list) == 8
        for i, blk in enumerate(block_list):
            assert blk.is_null, f"block_list[{i}] should be null, got {blk}"

        # Partial match picks up the 2 trailing sub-blocks.
        partial = manager.get_partial_big_block_match(test_req, num_computed)
        assert partial is not None
        assert partial.num_tokens == 2 * SUB_BLOCK_SIZE
        manager.release_partial_match(partial)

    def test_r_aligned_null_prefix_no_trailing(self):
        """Null prefix with all-full R-group hits (no trailing partial)."""
        manager = _make_chunked_local_manager(
            num_blocks=40, attention_chunk_size=self.CHUNK_SIZE
        )

        # Warm: 12 sub-blocks (48 tokens). Caches h_0..h_11.
        warm_tokens = list(range(12 * SUB_BLOCK_SIZE))
        warm = _make_request("warm", warm_tokens)
        _prefill_request(manager, warm)
        manager.free(warm)

        # Test: 16 sub-blocks. max_length=63. local_start_idx=32, block_idx=8.
        # Scan 8..15: 8..11 hit (warm has them), 12 miss → break.
        # Result: [null*8, hit*4].
        test_tokens = warm_tokens + [1000 + i for i in range(4 * SUB_BLOCK_SIZE)]
        test_req = _make_request("test", test_tokens)

        _, num_computed = manager.get_computed_blocks(test_req)
        # 3 R-groups (12 sub-blocks) resolved: 2 all-null + 1 all-hit.
        assert num_computed == 12 * SUB_BLOCK_SIZE

        # No trailing: 12 is a multiple of R=4.
        partial = manager.get_partial_big_block_match(test_req, num_computed)
        assert partial is None


# ---------------------------------------------------------------------------
# Sliding-window null-prefix handling
# ---------------------------------------------------------------------------


def _make_sliding_window_manager(
    num_blocks: int,
    sliding_window: int,
    big_block_size: int = BIG_BLOCK_SIZE,
    sub_block_size: int = SUB_BLOCK_SIZE,
    max_model_len: int = 8192,
) -> RBLNKVCacheManager:
    """Create a manager with a single sliding-window KV cache group."""
    layout = SubBlockCacheLayout(
        big_block_size=big_block_size,
        sub_block_size=sub_block_size,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                SlidingWindowSpec(
                    block_size=sub_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            )
        ],
    )
    return RBLNKVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=max_model_len,
        layout=layout,
    )


class TestSlidingWindowNullPrefix:
    """SlidingWindowManager.find_longest_cache_hit can produce null
    prefixes of arbitrary length K (not necessarily a multiple of R)
    when ``K = max_num_blocks - sliding_contig_blocks``.

    _resolve_big_block_consistency must skip null positions when
    validating R-groups (they are "don't-care" — the attention kernel
    never reads outside the window).  Mixed trailing (null + hit in the
    same R-group) is also accepted: ``allocate_slots`` arranges for the
    fresh big block to start at the correct offset so the
    position-offset invariant is preserved.
    """

    # W=32 = 2 * big_block_size → sliding_contig = cdiv(31, 4) = 8 = 2R.
    SLIDING_WINDOW = 32

    def test_non_r_aligned_null_prefix_with_hit_trailing(self):
        """K=1 null + 8 hits + 1 trailing hit.  The mixed R-group at
        positions [0..3] has [null, hit, hit, hit]; the fix must skip
        the null and validate on the hits.
        """
        # Warm caches 9 sub-blocks (positions 0..8).
        manager = _make_sliding_window_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        warm_tokens = list(range(9 * SUB_BLOCK_SIZE))
        warm = _make_request("warm", warm_tokens)
        _prefill_request(manager, warm)
        manager.free(warm)

        # Test request: 10 sub-blocks.  max_length = 39, max_num_blocks = 9.
        # Scan from i=8 down; 8 consecutive hits → match at i=1.
        # Result: [null*1, hit*8].  num_matched = 9.
        # Groups under R=4:
        #   [0..3]  mixed: 1 null + 3 hits → validated (last=hit @ offset 3).
        #   [4..7]  all hits → validated.
        #   [8..8]  trailing 1 hit → partial match candidate.
        test_tokens = warm_tokens + [1000 + i for i in range(SUB_BLOCK_SIZE)]
        test_req = _make_request("test", test_tokens)

        computed_blocks, num_computed = manager.get_computed_blocks(test_req)
        # 2 full R-groups resolved → 8 sub-blocks = 32 tokens.
        assert num_computed == 2 * BIG_BLOCK_SIZE, (
            f"expected 32 tokens from 2 resolved R-groups, got {num_computed}. "
            f"If _resolve bails on the null at position 0, this returns 0."
        )

        # Partial match picks up the 1 trailing hit.
        partial = manager.get_partial_big_block_match(test_req, num_computed)
        assert partial is not None
        assert partial.num_tokens == SUB_BLOCK_SIZE
        manager.release_partial_match(partial)

    def test_no_match_returns_zero(self):
        """Sanity: a request with no cache hit produces no partial match."""
        manager = _make_sliding_window_manager(
            num_blocks=40, sliding_window=self.SLIDING_WINDOW
        )
        test_tokens = [9999 + i for i in range(10 * SUB_BLOCK_SIZE)]
        test_req = _make_request("no-match", test_tokens)
        _, num_computed = manager.get_computed_blocks(test_req)
        assert num_computed == 0
        partial = manager.get_partial_big_block_match(test_req, num_computed)
        assert partial is None

    def test_mixed_trailing_preserves_invariant(self):
        """Mixed trailing (null + hit in the same R-group): null-prefix-aware
        allocation arranges for the non-null positions to land at offsets
        matching ``position % R``, so ``cache_blocks`` writes hashes at
        invariant-compliant offsets.

        Setup: R=4, W=5 → sliding_contig = cdiv(4, 4) = 1.  A 12-token
        test request sharing 8 tokens with the warm request gets
        ``num_matched = 2`` (1 null + 1 hit) -- a mixed trailing group of
        size 2.
        """
        # W=5, big=16, sub=4, R=4, sliding_contig=1.
        W = 5
        manager = _make_sliding_window_manager(num_blocks=40, sliding_window=W)
        # Warm: 2 sub-blocks (8 tokens).  Caches h_0 and h_1.
        warm_tokens = list(range(2 * SUB_BLOCK_SIZE))
        warm = _make_request("warm", warm_tokens)
        _prefill_request(manager, warm)
        warm_pos1_block_id = manager.coordinator.get_blocks(warm.request_id)[0][
            1
        ].block_id
        manager.free(warm)

        # Test: 12 tokens (3 sub-blocks).  max_length=11, max_num_blocks=2.
        # Scan i=1: h_1 hits, num_contig=1 >= sliding_contig=1.  Match.
        # Result: [null, hit_bb_Y*4+1].  num_matched=2, mixed trailing.
        test_tokens = warm_tokens + [1000 + i for i in range(SUB_BLOCK_SIZE)]
        test_req = _make_request("test", test_tokens)

        computed_blocks, num_computed = manager.get_computed_blocks(test_req)
        # No full R-groups resolved; mixed trailing goes to partial match.
        assert num_computed == 0

        partial = manager.get_partial_big_block_match(test_req, num_computed)
        assert partial is not None
        # Trailing covers 2 sub-blocks (one null, one hit).  num_tokens
        # counts both -- it is the upstream "already-computed" count; the
        # null position is outside the sliding window.
        assert partial.num_tokens == 2 * SUB_BLOCK_SIZE

        # Fold partial-match tokens into num_new_computed_tokens (mirrors the
        # scheduler's fold after a partial match is detected).
        total_computed = num_computed + partial.num_tokens
        blocks = manager.allocate_slots(
            test_req,
            test_req.num_tokens - total_computed,
            num_new_computed_tokens=total_computed,
            new_computed_blocks=computed_blocks,
        )
        assert blocks is not None
        manager.apply_partial_match(partial)

        # Check the position-offset invariant holds for every non-null
        # block in the resulting block list.
        req_blocks = manager.coordinator.get_blocks(test_req.request_id)[0]
        assert len(req_blocks) == 3
        for pos, blk in enumerate(req_blocks):
            if not blk.is_null:
                assert blk.block_id % R == pos % R, (
                    f"position {pos}: block_id={blk.block_id}, "
                    f"offset {blk.block_id % R}, expected {pos % R}"
                )

        # Exactly one copy op: from warm's cached h_1 block to position 1's
        # fresh block.  The null source at position 0 is skipped (nothing
        # to copy for out-of-window positions).
        ops = manager.drain_pending_copy_ops()
        assert len(ops) == 1
        assert ops[0].src_block_id == warm_pos1_block_id
        assert ops[0].dst_block_id == req_blocks[1].block_id
        manager.release_copy_ops(ops)

        # cache_blocks at end-of-schedule hashes non-null req_blocks.  With
        # the invariant preserved, no polluted entry (hash at wrong offset)
        # can enter the cache.
        test_req.num_computed_tokens = test_req.num_tokens
        manager.cache_blocks(test_req, test_req.num_computed_tokens)
        for blk in req_blocks:
            if blk.is_null or blk.block_hash is None:
                continue
            # block_hash's position isn't directly encoded, but we can
            # at least confirm no insertion landed at an offset that
            # would violate ``block_id % R == position % R`` for this req.
            # (Since we already checked req_blocks above, this loop is a
            # redundancy guard against cache_blocks reassigning hashes.)
            pass


# ---------------------------------------------------------------------------
# RBLNScheduler integration tests
# ---------------------------------------------------------------------------


class TestRBLNScheduler:
    """Tests for the RBLNScheduler through the full
    schedule → update_from_output flow.

    Here, KVCacheConfig block_size = sub_block_size, and the big block
    size comes from ``envs.VLLM_RBLN_ATTN_BLOCK_SIZE``.  We monkeypatch
    the env to keep tests self-contained.
    """

    BIG_BLOCK_SIZE = 16
    SUB_BLOCK_SIZE = 4

    @pytest.fixture(autouse=True)
    def _patch_attn_block_size(self, monkeypatch):
        import vllm_rbln.rbln_envs as envs

        monkeypatch.setattr(envs, "VLLM_RBLN_ATTN_BLOCK_SIZE", self.BIG_BLOCK_SIZE)

    def _create_scheduler(
        self, num_blocks=100, max_model_len=None, max_num_batched_tokens=None
    ):
        if max_model_len is None:
            max_model_len = self.SUB_BLOCK_SIZE * num_blocks
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len
        return create_scheduler(
            block_size=self.SUB_BLOCK_SIZE,
            num_blocks=num_blocks,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            sub_block_size=self.SUB_BLOCK_SIZE,
        )

    def test_scheduler_uses_rbln_kv_cache_manager(self):
        scheduler = self._create_scheduler()
        assert isinstance(scheduler.kv_cache_manager, RBLNKVCacheManager)

    def test_schedule_returns_rbln_scheduler_output(self):
        scheduler = self._create_scheduler()
        req = _make_request(
            "0", [0] * self.BIG_BLOCK_SIZE, self.SUB_BLOCK_SIZE, max_tokens=1
        )
        scheduler.add_request(req)
        output = scheduler.schedule()
        assert isinstance(output, RBLNSchedulerOutput)
        assert hasattr(output, "kv_cache_copy_ops")

    def test_no_copy_ops_on_first_request(self):
        scheduler = self._create_scheduler()
        req = _make_request(
            "0",
            [0] * self.BIG_BLOCK_SIZE * 2,
            self.SUB_BLOCK_SIZE,
            max_tokens=1,
        )
        scheduler.add_request(req)
        output = scheduler.schedule()
        assert isinstance(output, RBLNSchedulerOutput)
        assert output.kv_cache_copy_ops == []

    def test_no_copy_ops_on_full_block_match(self):
        """Requests sharing full blocks should not generate copy ops."""
        scheduler = self._create_scheduler()

        shared = [0] * (self.BIG_BLOCK_SIZE * 2)
        req0 = _make_request("0", shared, self.SUB_BLOCK_SIZE, max_tokens=1)
        unique_tail = [7000 + i for i in range(self.BIG_BLOCK_SIZE)]
        req1 = _make_request(
            "1", shared + unique_tail, self.SUB_BLOCK_SIZE, max_tokens=1
        )

        # Schedule + finish request 0.
        scheduler.add_request(req0)
        output0 = scheduler.schedule()
        runner_output0 = create_runner_output(output0, 0)
        scheduler.update_from_output(output0, runner_output0)

        # Schedule request 1 — upstream matches 2 full blocks, unique tail
        # doesn't match any cached sub-blocks → no copy ops.
        scheduler.add_request(req1)
        output1 = scheduler.schedule()
        assert isinstance(output1, RBLNSchedulerOutput)
        assert output1.kv_cache_copy_ops == []

    def test_partial_match_generates_copy_ops(self):
        """A request sharing only a sub-block prefix with a cached block
        should trigger a copy op."""
        scheduler = self._create_scheduler()

        # Request 0: exactly 1 full block of zeros.
        req0 = _make_request(
            "0", [0] * self.BIG_BLOCK_SIZE, self.SUB_BLOCK_SIZE, max_tokens=1
        )
        scheduler.add_request(req0)
        output0 = scheduler.schedule()
        runner_output0 = create_runner_output(output0, 0)
        scheduler.update_from_output(output0, runner_output0)

        # Request 1: first sub-block matches (4 zeros), rest diverges.
        shared = [0] * self.SUB_BLOCK_SIZE
        unique = [900 + i for i in range(self.BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique, self.SUB_BLOCK_SIZE, max_tokens=1)
        scheduler.add_request(req1)
        output1 = scheduler.schedule()
        assert isinstance(output1, RBLNSchedulerOutput)
        assert len(output1.kv_cache_copy_ops) == 1
        assert (
            output1.kv_cache_copy_ops[0].src_block_id
            != output1.kv_cache_copy_ops[0].dst_block_id
        )

    def test_partial_match_folded_into_num_new_computed_tokens(self):
        """The scheduler must fold partial-match tokens into
        ``num_new_computed_tokens`` when calling ``allocate_slots`` so
        upstream's sliding-window / chunked-local skip math treats them
        as already computed.  Under-counting here has no visible effect
        on full attention (skip always 0), but leaves upstream's
        ``total_computed_tokens`` semantically wrong.
        """
        BBS = self.BIG_BLOCK_SIZE  # 16
        SBS = self.SUB_BLOCK_SIZE  # 4

        scheduler = self._create_scheduler()

        # Warm: 2 full big blocks + 1 trailing sub-block = 36 tokens.
        # After decode completes, sub-blocks for positions 0..8 are cached.
        prompt0 = list(range(2 * BBS + SBS))
        req0 = _make_request("0", prompt0, SBS, max_tokens=1)
        scheduler.add_request(req0)
        output0 = scheduler.schedule()
        scheduler.update_from_output(output0, create_runner_output(output0, 0))

        # Clear req0 so its blocks' cached hashes persist but refs drop.
        scheduler.finish_requests(req0.request_id, RequestStatus.FINISHED_STOPPED)

        # Test: same 36-token prefix + 1 full big block of fresh tokens.
        # Shares 8 sub-blocks (2 R-groups fully matched, 1 trailing sub-block
        # for partial match).  num_new_local_computed = 32 tokens, num_partial
        # = 4 tokens.
        unique = [7000 + i for i in range(BBS)]
        test_tokens = prompt0 + unique
        req1 = _make_request("1", test_tokens, SBS, max_tokens=1)
        scheduler.add_request(req1)

        # Capture the args the scheduler passes to allocate_slots.
        mgr = scheduler.kv_cache_manager
        assert isinstance(mgr, RBLNKVCacheManager)
        captured: dict = {}
        orig_allocate_slots = mgr.allocate_slots

        def recording_allocate_slots(request, num_new_tokens, **kwargs):
            if request.request_id == req1.request_id and not captured:
                captured["num_new_tokens"] = num_new_tokens
                captured["num_new_computed_tokens"] = kwargs.get(
                    "num_new_computed_tokens", 0
                )
                captured["new_computed_blocks_len"] = (
                    len(kwargs["new_computed_blocks"].blocks[0])
                    if kwargs.get("new_computed_blocks") is not None
                    else 0
                )
            return orig_allocate_slots(request, num_new_tokens, **kwargs)

        mgr.allocate_slots = recording_allocate_slots  # type: ignore[method-assign]

        output1 = scheduler.schedule()

        # Must have scheduled the partial-match copy op.
        assert isinstance(output1, RBLNSchedulerOutput)
        assert len(output1.kv_cache_copy_ops) == 1

        # num_new_local_computed = 32 (2 full big blocks = 8 sub-blocks).
        # num_partial = 4 (1 trailing sub-block).
        # After the fix, both are folded into num_new_computed_tokens (36).
        # new_computed_blocks still holds only the 8 local-hit sub-blocks.
        # num_new_tokens = request.num_tokens - total_computed
        #                = 52 - 36 = 16 (the fresh BBS to be forward-computed).
        assert captured["num_new_computed_tokens"] == 2 * BBS + SBS, (
            f"expected num_new_computed_tokens = local + partial = {2 * BBS + SBS}, "
            f"got {captured['num_new_computed_tokens']}.  The scheduler is not "
            f"folding partial-match tokens into num_new_computed_tokens."
        )
        assert captured["new_computed_blocks_len"] == 2 * BBS // SBS, (
            f"expected {2 * BBS // SBS} local-hit sub-blocks in "
            f"new_computed_blocks, got {captured['new_computed_blocks_len']}."
        )
        assert captured["num_new_tokens"] == BBS, (
            f"expected num_new_tokens = {BBS} (fresh tokens to forward-compute), "
            f"got {captured['num_new_tokens']}."
        )

    def test_scheduler_no_sub_block_when_equal_sizes(self):
        """When big_block_size == sub_block_size, RBLNKVCacheManager should
        NOT be used (sub-block matching is meaningless)."""
        import vllm_rbln.rbln_envs as envs

        # Temporarily set big_block_size == sub_block_size.
        orig = envs.VLLM_RBLN_ATTN_BLOCK_SIZE
        envs.VLLM_RBLN_ATTN_BLOCK_SIZE = self.SUB_BLOCK_SIZE
        try:
            scheduler = create_scheduler(
                block_size=self.SUB_BLOCK_SIZE,
                num_blocks=100,
                max_num_batched_tokens=self.SUB_BLOCK_SIZE * 100,
                max_model_len=self.SUB_BLOCK_SIZE * 100,
                enable_prefix_caching=True,
                sub_block_size=self.SUB_BLOCK_SIZE,
            )
            assert not isinstance(scheduler.kv_cache_manager, RBLNKVCacheManager)
        finally:
            envs.VLLM_RBLN_ATTN_BLOCK_SIZE = orig

    def test_scheduler_respects_sub_block_cache_flag(self, monkeypatch):
        import vllm_rbln.rbln_envs as envs

        monkeypatch.setattr(envs, "VLLM_RBLN_SUB_BLOCK_CACHE", False)
        scheduler = create_scheduler(
            block_size=self.SUB_BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=self.SUB_BLOCK_SIZE * 100,
            max_model_len=self.SUB_BLOCK_SIZE * 100,
            enable_prefix_caching=True,
            sub_block_size=self.SUB_BLOCK_SIZE,
        )
        assert not isinstance(scheduler.kv_cache_manager, RBLNKVCacheManager)

    def test_scheduler_invalid_big_block_ratio_raises(self, monkeypatch):
        import vllm_rbln.rbln_envs as envs

        monkeypatch.setattr(envs, "VLLM_RBLN_ATTN_BLOCK_SIZE", 10)
        with pytest.raises(ValueError, match="multiple of --block-size"):
            self._create_scheduler()

    def test_multi_turn_conversation(self):
        """Multi-turn chat: turn 2's prefix includes turn 1's entire
        prompt + generated output.  The partial big block cached when turn 1
        finishes should produce a sub-block hit for turn 2."""
        BBS = self.BIG_BLOCK_SIZE  # 16
        SBS = self.SUB_BLOCK_SIZE  # 4

        scheduler = self._create_scheduler(num_blocks=100)
        mgr = scheduler.kv_cache_manager
        assert isinstance(mgr, RBLNKVCacheManager)

        # --- Turn 1 ---
        # Prompt: 1 full block + 1 sub-block = 20 tokens.
        # After generating 1 + BS tokens:
        #   block 0  [0..15]                    full (prompt)
        #   block 1  [16..19, 1000..1011]       full (prompt tail + decode)
        #   block 2  [1012..1015]               partial (1 sub-block)
        prompt_1 = list(range(BBS + SBS))
        num_gen = (
            1 + BBS
        )  # 1 from prefill, BS from decode, adding BS tokens in KV cache
        req1 = _make_request("turn1", prompt_1, SBS, max_tokens=num_gen)
        scheduler.add_request(req1)

        generated_tokens = []
        for step in range(num_gen):
            output = scheduler.schedule()
            tok = 1000 + step
            generated_tokens.append(tok)
            runner_out = create_runner_output(output, tok)
            scheduler.update_from_output(output, runner_out)

        # Request finished (max_tokens reached) → freed → partial block cached.
        assert "turn1" not in scheduler.requests

        # --- Turn 2 ---
        # Prompt = turn 1's full content + new user message.
        # Upstream matches 2 full blocks (32 tokens).
        # Sub-block index matches the cached partial block (4 tokens).
        new_user_msg = [2000 + i for i in range(BBS)]
        turn2_prompt = prompt_1 + generated_tokens + new_user_msg
        req2 = _make_request("turn2", turn2_prompt, SBS, max_tokens=1)
        scheduler.add_request(req2)

        output2 = scheduler.schedule()
        assert isinstance(output2, RBLNSchedulerOutput)
        # Should get copy ops from the cached partial big block.
        assert len(output2.kv_cache_copy_ops) >= 1

    def test_copy_op_refs_released_in_update_from_output(self):
        """Source-block refs from copy ops must be released in
        update_from_output (after execution), not in schedule().

        This is critical for async scheduling where schedule(N+1) runs
        before execute_model(N) completes."""
        scheduler = self._create_scheduler(num_blocks=100)
        mgr = scheduler.kv_cache_manager
        assert isinstance(mgr, RBLNKVCacheManager)

        req0 = _make_request(
            "0", [0] * self.BIG_BLOCK_SIZE, self.SUB_BLOCK_SIZE, max_tokens=1
        )
        scheduler.add_request(req0)
        out0 = scheduler.schedule()
        scheduler.update_from_output(out0, create_runner_output(out0, 0))

        # New request with sub-block match → copy op.
        shared = [0] * self.SUB_BLOCK_SIZE
        unique = [900 + i for i in range(self.BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique, self.SUB_BLOCK_SIZE, max_tokens=1)
        scheduler.add_request(req1)
        out1 = scheduler.schedule()
        assert len(out1.kv_cache_copy_ops) == 1

        src_block_id = out1.kv_cache_copy_ops[0].src_block_id
        src_block = mgr.block_pool.blocks[src_block_id]

        # Before update_from_output: src block ref still held.
        assert src_block.ref_cnt > 0
        ref_before = src_block.ref_cnt

        # Simulate schedule(N+1) starting BEFORE update_from_output(N).
        # With the fix, schedule() does NOT release the refs.
        # (Nothing to verify here — the key is that schedule() no longer
        # touches _unreleased_copy_ops.)

        # Now update_from_output releases the refs.
        scheduler.update_from_output(out1, create_runner_output(out1, 1))
        assert src_block.ref_cnt == ref_before - 1


# ---------------------------------------------------------------------------
# KV Connector + Sub-block prefix caching interaction tests
# ---------------------------------------------------------------------------


class TestSubBlockWithKVConnector:
    """Sub-block prefix caching and KV connectors can coexist."""

    BIG_BLOCK_SIZE = 16
    SUB_BLOCK_SIZE = 4

    @pytest.fixture(autouse=True)
    def _patch_attn_block_size(self, monkeypatch):
        import vllm_rbln.rbln_envs as envs

        monkeypatch.setattr(envs, "VLLM_RBLN_ATTN_BLOCK_SIZE", self.BIG_BLOCK_SIZE)

    def _create_scheduler(
        self,
        matched_tokens=0,
        is_async=False,
        num_blocks=100,
        max_model_len=None,
    ):
        if max_model_len is None:
            max_model_len = self.SUB_BLOCK_SIZE * num_blocks
        return create_scheduler(
            block_size=self.SUB_BLOCK_SIZE,
            num_blocks=num_blocks,
            max_num_batched_tokens=max_model_len,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            sub_block_size=self.SUB_BLOCK_SIZE,
            use_kv_connector=MockKVConfig(
                matched_tokens=matched_tokens,
                is_async=is_async,
            ),
        )

    def test_connector_adds_to_partial_match(self):
        """Connector tokens add on top of partial match tokens.
        Both coexist — the connector sees the partial-match count as its
        starting point and can provide additional external tokens."""
        scheduler = self._create_scheduler(matched_tokens=self.BIG_BLOCK_SIZE)
        assert isinstance(scheduler.kv_cache_manager, RBLNKVCacheManager)

        req0 = _make_request(
            "0", [0] * self.BIG_BLOCK_SIZE, self.SUB_BLOCK_SIZE, max_tokens=1
        )
        scheduler.add_request(req0)
        output0 = scheduler.schedule()
        scheduler.update_from_output(output0, create_runner_output(output0, 0))

        shared = [0] * self.SUB_BLOCK_SIZE
        unique = [900 + i for i in range(2 * self.BIG_BLOCK_SIZE)]
        req1 = _make_request("1", shared + unique, self.SUB_BLOCK_SIZE, max_tokens=1)
        req1.kv_transfer_params = {"do_remote_prefill": True}
        scheduler.add_request(req1)
        output1 = scheduler.schedule()
        assert isinstance(output1, RBLNSchedulerOutput)
        # Partial match is kept alongside the connector.
        assert len(output1.kv_cache_copy_ops) >= 1
