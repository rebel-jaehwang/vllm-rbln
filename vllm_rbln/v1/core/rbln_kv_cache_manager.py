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

"""Sub-block prefix caching for RBLN KV cache management.

See docs/sub_block_prefix_caching.md for design overview and rationale.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    SlidingWindowSpec,
)

from vllm_rbln.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# Attention spec types whose KV cache stores per-token data and can be
# partially copied at sub-block granularity.
_SUB_BLOCK_ELIGIBLE_SPECS: tuple[type[KVCacheSpec], ...] = (
    FullAttentionSpec,  # includes MLAAttentionSpec (subclass)
    SlidingWindowSpec,
    ChunkedLocalAttentionSpec,
)

logger = init_logger(__name__)


@dataclass
class KVCacheCopyOp:
    """Describes a KV cache copy between big blocks for one KV cache group.

    Both src and dst are big-block IDs.  ``num_tokens`` is the amount of
    data to copy from the start of the source big block.

    NOTE: Currently ``runtime._copy_kv_cache`` copies all layers at once,
    so ``group_id`` is unused.  It exists for future per-group copy support.
    """

    group_id: int
    src_big_block_id: int
    dst_big_block_id: int
    num_tokens: int


# ---------------------------------------------------------------------------
# BigBlockPool
# ---------------------------------------------------------------------------


class BigBlockPool:
    """Manages big-block-level allocation on top of a sub-block BlockPool.

    The upstream ``BlockPool`` has ``N * R`` sub-block entries.  This class
    adds:

    * Per-request reserves: when a big block is allocated, only the
      first sub-block is returned immediately; the remaining ``R − 1``
      sub-blocks are kept in a reserve and served on subsequent calls.
    * Free big-block tracking: a big block is "free" when all R
      sub-blocks have ``ref_cnt == 0``.  We maintain a deque for fast
      allocation.
    * Atomic eviction: all R sub-blocks are evicted together
      (installed as a hook on ``_maybe_evict_cached_block``).
    """

    def __init__(self, block_pool: BlockPool, sub_blocks_per_big_block: int) -> None:
        self.pool = block_pool
        self.R = sub_blocks_per_big_block
        self.N = block_pool.num_gpu_blocks // self.R

        # -- Handle null block (block 0) ------------------------------------
        # Block 0 is the pool's null block.  Big block 0 (sub-blocks 0..R-1)
        # is permanently unusable.  Remove orphaned siblings 1..R-1 from the
        # free queue so they never get allocated.
        for i in range(1, self.R):
            blk = self.pool.blocks[i]
            self.pool.free_block_queue.remove(blk)
            blk.ref_cnt = 1  # prevent allocation

        # -- Free big-block tracking ----------------------------------------
        self._free_big_blocks: deque[int] = deque()
        self._free_big_block_set: set[int] = set()
        for big_id in range(1, self.N):
            self._free_big_blocks.append(big_id)
            self._free_big_block_set.add(big_id)

        # -- Per-request reserves -------------------------------------------
        self._req_reserves: dict[str, list[KVCacheBlock]] = defaultdict(list)

        # Save unhooked evict for use in _pop_big_block.
        self._original_evict = block_pool._maybe_evict_cached_block

        # -- Install hooks --------------------------------------------------
        self._install_free_hook()
        self._install_eviction_hook()

    # -- allocation ---------------------------------------------------------

    def allocate_for_request(
        self, num_blocks: int, request_id: str
    ) -> list[KVCacheBlock]:
        """Return *num_blocks* sub-blocks for *request_id*.

        Serves from the per-request reserve first.  When the reserve is
        exhausted, allocates a whole big block (R sub-blocks), returns one,
        and puts the rest in the reserve.
        """
        result: list[KVCacheBlock] = []
        reserve = self._req_reserves[request_id]

        try:
            while len(result) < num_blocks:
                if reserve:
                    result.append(reserve.pop(0))
                else:
                    big_subs = self._allocate_big_block()
                    result.append(big_subs[0])
                    reserve.extend(big_subs[1:])
        except RuntimeError:
            # Put partial result back into reserve to avoid leaking blocks.
            reserve[:0] = result
            raise

        return result

    def _allocate_big_block(self) -> list[KVCacheBlock]:
        """Find a free big block and pop all R sub-blocks."""
        # Fast path: try big blocks from the deque.
        while self._free_big_blocks:
            big_id = self._free_big_blocks.popleft()
            self._free_big_block_set.discard(big_id)
            if self._is_big_block_free(big_id):
                return self._pop_big_block(big_id)

        # TODO: wtf is this.
        # Slow path: scan all big blocks.
        for big_id in range(1, self.N):
            if self._is_big_block_free(big_id):
                self._free_big_block_set.discard(big_id)
                return self._pop_big_block(big_id)

        # NOTE: We must use exception because this is called by upstream
        # allocate_slots and there's no way to return an error code.
        # TODO: Make a more specific exception type for this case.
        raise RuntimeError("No free big blocks available for allocation")

    def _is_big_block_free(self, big_id: int) -> bool:
        base = big_id * self.R
        return all(self.pool.blocks[base + off].ref_cnt == 0 for off in range(self.R))

    def _pop_big_block(self, big_id: int) -> list[KVCacheBlock]:
        """Remove all R sub-blocks of *big_id* from the free queue."""
        subs: list[KVCacheBlock] = []
        for offset in range(self.R):
            blk = self.pool.blocks[big_id * self.R + offset]
            self.pool.free_block_queue.remove(blk)
            # Clear cached hash (use unhooked evict to avoid sibling recursion).
            self._original_evict(blk)
            blk.ref_cnt = 1
            subs.append(blk)
        return subs

    # -- freeing ------------------------------------------------------------

    def free_request_reserves(self, request_id: str) -> None:
        """Release any reserved (unused) sub-blocks for a request.

        Reserves are keyed by ``{request_id}:{group_id}``.  This method
        frees all matching keys.
        """
        # Collect all matching keys to avoid mutating dict during iteration.
        prefix = f"{request_id}:"
        to_free: list[KVCacheBlock] = []
        keys_to_remove = [
            k for k in self._req_reserves if k == request_id or k.startswith(prefix)
        ]
        for k in keys_to_remove:
            to_free.extend(self._req_reserves.pop(k))
        if to_free:
            self.pool.free_blocks(to_free)

    def get_num_reserved(self, request_id: str) -> int:
        prefix = f"{request_id}:"
        return sum(
            len(v)
            for k, v in self._req_reserves.items()
            if k == request_id or k.startswith(prefix)
        )

    # -- hooks --------------------------------------------------------------

    def _install_free_hook(self) -> None:
        """Wrap ``BlockPool.free_blocks`` to track big-block state."""
        original_free = self.pool.free_blocks
        R = self.R
        blocks = self.pool.blocks
        free_set = self._free_big_block_set
        free_deque = self._free_big_blocks

        def tracked_free_blocks(ordered_blocks: Iterable[KVCacheBlock]) -> None:
            blocks_list = list(ordered_blocks)
            original_free(blocks_list)

            checked: set[int] = set()
            for blk in blocks_list:
                big_id = blk.block_id // R
                if big_id == 0 or big_id in checked:
                    continue
                checked.add(big_id)
                if big_id not in free_set:
                    if all(blocks[big_id * R + off].ref_cnt == 0 for off in range(R)):
                        free_deque.append(big_id)
                        free_set.add(big_id)

        self.pool.free_blocks = tracked_free_blocks  # type: ignore[assignment]

    def _install_eviction_hook(self) -> None:
        """Wrap ``_maybe_evict_cached_block`` to evict all siblings."""
        original_evict = self._original_evict
        R = self.R
        blocks = self.pool.blocks

        def evict_with_siblings(block: KVCacheBlock) -> bool:
            result = original_evict(block)
            if result:
                big_id = block.block_id // R
                for offset in range(R):
                    sub_id = big_id * R + offset
                    if sub_id != block.block_id:
                        sibling = blocks[sub_id]
                        if sibling.block_hash is not None:
                            original_evict(sibling)
            return result

        self.pool._maybe_evict_cached_block = evict_with_siblings  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# RBLNKVCacheManager
# ---------------------------------------------------------------------------


@dataclass
class _PendingPartialMatch:
    """State between get_computed_blocks and allocate_slots.

    Records a partial big-block cache hit so that allocate_slots can
    allocate a fresh destination big block per group, swap the tail
    sub-blocks, and schedule copy ops.
    """

    request_id: str
    num_tail_sub_blocks: int
    # One entry per KV cache group.
    per_group: list[_PerGroupSource]


@dataclass
class _PerGroupSource:
    """Per-group source info for a partial big-block cache hit."""

    src_big_block_id: int
    src_ref_block: KVCacheBlock


class RBLNKVCacheManager(KVCacheManager):
    """KVCacheManager with sub-block prefix caching.

    The upstream manager works at sub-block granularity (``block_size =
    sub_block_size``).  This subclass adds big-block-aware allocation,
    atomic big-block eviction, and copy-based reuse of partial big-block
    cache hits.
    """

    @staticmethod
    def can_use_sub_block_caching(
        kv_cache_config: KVCacheConfig,
        big_block_size: int,
        sub_block_size: int,
    ) -> bool:
        if sub_block_size <= 0 or big_block_size <= sub_block_size:
            return False
        if big_block_size % sub_block_size != 0:
            return False
        for group in kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if not isinstance(spec, _SUB_BLOCK_ELIGIBLE_SPECS):
                return False
            if spec.block_size != sub_block_size:
                return False
        return True

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        big_block_size: int,
        sub_block_size: int,
        **kwargs,
    ) -> None:
        # ``cache_config.block_size`` must already be ``sub_block_size``
        # (set by the platform's ``check_and_update_config``).
        super().__init__(
            kv_cache_config=kv_cache_config,
            max_model_len=max_model_len,
            hash_block_size=sub_block_size,
            enable_caching=True,
            **kwargs,
        )

        self.big_block_size = big_block_size
        self.sub_block_size = sub_block_size
        self.R = big_block_size // sub_block_size

        # Wrap the upstream block pool.
        self.big_block_pool = BigBlockPool(self.block_pool, self.R)

        # Patch each SingleTypeKVCacheManager's allocate_new_blocks to use
        # big-block-aware allocation.
        for group_id, manager in enumerate(self.coordinator.single_type_managers):
            self._patch_allocator(manager, group_id)

        # Pending partial match state (set by get_computed_blocks, consumed
        # by allocate_slots).
        self._pending_partial: _PendingPartialMatch | None = None

        # Copy operations accumulated during a scheduling step; the scheduler
        # drains this list via drain_pending_copy_ops().
        self.pending_copy_ops: list[KVCacheCopyOp] = []

    def _patch_allocator(
        self, manager: SingleTypeKVCacheManager, group_id: int
    ) -> None:
        big_pool = self.big_block_pool
        block_size = manager.block_size

        def allocate_new_blocks(request_id: str, num_tokens: int) -> list[KVCacheBlock]:
            req_blocks = manager.req_to_blocks[request_id]
            num_required = -(-num_tokens // block_size)  # ceil div
            num_new = num_required - len(req_blocks)
            if num_new <= 0:
                return []
            # Use (request_id, group_id) as the reserve key so each group
            # gets its own contiguous big-block allocation.
            reserve_key = f"{request_id}:{group_id}"
            new_blocks = big_pool.allocate_for_request(num_new, reserve_key)
            req_blocks.extend(new_blocks)
            return new_blocks

        manager.allocate_new_blocks = allocate_new_blocks

    # -- overrides ----------------------------------------------------------

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Find cached blocks, detecting partial big-block tail matches.

        If the cache hit doesn't end on a big-block boundary, the tail
        sub-blocks are recorded as a pending partial match.  allocate_slots
        will later allocate a fresh destination big block per group, swap
        the tail sub-blocks, and schedule copy ops.
        """
        # Release stale pending partial from a prior get_computed_blocks
        # that was never followed by allocate_slots.
        self._release_and_clear_pending_partial()

        computed_blocks, num_computed_tokens = super().get_computed_blocks(request)

        if num_computed_tokens == 0:
            return computed_blocks, num_computed_tokens

        tail_count = (num_computed_tokens % self.big_block_size) // self.sub_block_size
        if tail_count == 0:
            # Exact big-block boundary — no partial match.
            return computed_blocks, num_computed_tokens

        # Identify source big blocks and hold refs for each group.
        per_group: list[_PerGroupSource] = []
        for blk_list in computed_blocks.blocks:
            if len(blk_list) < tail_count:
                # Shouldn't happen, but guard against it.
                # Release any refs already acquired.
                for pg in per_group:
                    pg.src_ref_block.ref_cnt -= 1
                    if pg.src_ref_block.ref_cnt == 0:
                        self.block_pool.free_block_queue.append(pg.src_ref_block)
                return computed_blocks, num_computed_tokens

            src_block = blk_list[-tail_count]
            src_big_block_id = src_block.block_id // self.R

            # The first tail sub-block must be at offset 0 within its big
            # block, because BigBlockPool always fills from offset 0.
            assert src_block.block_id % self.R == 0, (
                f"Tail sub-block {src_block.block_id} is not at offset 0 "
                f"within big block {src_big_block_id} (R={self.R})"
            )

            # Hold a ref on the source block to prevent eviction.
            if src_block.ref_cnt == 0:
                self.block_pool.free_block_queue.remove(src_block)
            src_block.ref_cnt += 1

            per_group.append(_PerGroupSource(src_big_block_id, src_block))

        self._pending_partial = _PendingPartialMatch(
            request_id=request.request_id,
            num_tail_sub_blocks=tail_count,
            per_group=per_group,
        )

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Sub-block partial match: request=%s, tail=%d sub-blocks, "
                "src_big_blocks=%s",
                request.request_id,
                tail_count,
                [pg.src_big_block_id for pg in per_group],
            )

        return computed_blocks, num_computed_tokens

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        partial = self._take_pending_partial(request.request_id)

        # Per-group Z blocks (one list of sub-blocks per group).
        all_z_blocks: list[list[KVCacheBlock]] | None = None

        if partial is not None and new_computed_blocks is not None:
            tail_count = partial.num_tail_sub_blocks
            try:
                all_z_blocks = self._swap_tail_to_fresh_big_block(
                    new_computed_blocks,
                    tail_count,
                    request.request_id,
                )
            except RuntimeError:
                # Can't allocate a big block for the copy destination.
                # Fall back to truncation: drop the partial tail.
                self._truncate_tail(new_computed_blocks, tail_count)
                num_new_computed_tokens -= tail_count * self.sub_block_size
                num_new_tokens += tail_count * self.sub_block_size
                self._release_partial_ref(partial)
                partial = None

        try:
            result = super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens,
                new_computed_blocks,
                num_lookahead_tokens,
                delay_cache_blocks,
                num_encoder_tokens,
            )
        except RuntimeError as e:
            if "No free big blocks" in str(e):
                logger.warning(
                    "Big-block allocation failed for request %s: %s",
                    request.request_id,
                    e,
                )
                result = None
            else:
                raise

        if result is None:
            if all_z_blocks is not None:
                self._undo_z_allocation(all_z_blocks, request.request_id)
            if partial is not None:
                self._release_partial_ref(partial)
            return None

        if all_z_blocks is not None:
            assert partial is not None
            # Compensate for the extra touch that super().allocate_slots()
            # applied to the z_blocks (they entered as computed blocks).
            # _pop_big_block set ref_cnt=1, touch incremented to 2.
            # We want ref_cnt=1 (one ref for the request).
            for z_blocks in all_z_blocks:
                self.block_pool.free_blocks(z_blocks)

            num_copy_tokens = partial.num_tail_sub_blocks * self.sub_block_size
            for group_id, (z_blocks, pg) in enumerate(
                zip(all_z_blocks, partial.per_group)
            ):
                dst_big_block_id = z_blocks[0].block_id // self.R
                self.pending_copy_ops.append(
                    KVCacheCopyOp(
                        group_id=group_id,
                        src_big_block_id=pg.src_big_block_id,
                        dst_big_block_id=dst_big_block_id,
                        num_tokens=num_copy_tokens,
                    )
                )
            # Source ref is now owned by the copy op; released in drain.

        return result

    def drain_pending_copy_ops(self) -> list[KVCacheCopyOp]:
        """Return and clear all pending copy operations.

        Releases the source block references held to prevent eviction.
        """
        ops = self.pending_copy_ops
        self.pending_copy_ops = []
        # Release source refs held since get_computed_blocks.
        # The refs are on the _pending_partial's src_ref_block, but by the
        # time we drain, the partial has been consumed.  The ref is still
        # held on the block though (we incremented ref_cnt in
        # get_computed_blocks and haven't decremented).  We use the copy op's
        # src_big_block_id to find the block and release the ref.
        for op in ops:
            src_block = self.block_pool.blocks[op.src_big_block_id * self.R]
            src_block.ref_cnt -= 1
            if src_block.ref_cnt == 0:
                self.block_pool.free_block_queue.append(src_block)
        return ops

    def free(self, request: Request) -> None:
        self.big_block_pool.free_request_reserves(request.request_id)
        super().free(request)

    def reset_prefix_cache(self) -> bool:
        result = super().reset_prefix_cache()
        if result:
            self.big_block_pool._req_reserves.clear()
            self._release_and_clear_pending_partial()
            # Release source refs held by pending copy ops before clearing.
            for op in self.pending_copy_ops:
                src_block = self.block_pool.blocks[op.src_big_block_id * self.R]
                src_block.ref_cnt -= 1
                if src_block.ref_cnt == 0:
                    self.block_pool.free_block_queue.append(src_block)
            self.pending_copy_ops.clear()
        return result

    # -- partial match helpers ----------------------------------------------

    def _swap_tail_to_fresh_big_block(
        self,
        new_computed_blocks: KVCacheBlocks,
        tail_count: int,
        request_id: str,
    ) -> list[list[KVCacheBlock]]:
        """Allocate ``tail_count`` sub-blocks from a fresh big block *per
        group* and swap them into the tail of ``new_computed_blocks``.

        Returns a list of Z sub-block lists, one per group.  Each list
        contains the freshly allocated sub-blocks at offsets 0..tail_count-1
        of their new big block.

        Raises RuntimeError if a big block cannot be allocated.  On failure
        any already-allocated Z blocks for prior groups are released and the
        original tail blocks are restored.
        """
        all_z_blocks: list[list[KVCacheBlock]] = []
        saved_tails: list[list[KVCacheBlock]] = []
        try:
            # TODO: blk_list type is Sequence, so should not mutate? When is it not a list?
            for group_id, blk_list in enumerate(new_computed_blocks.blocks):
                saved_tails.append(list(blk_list[-tail_count:]))
                reserve_key = f"{request_id}:{group_id}"
                z_blocks = self.big_block_pool.allocate_for_request(
                    tail_count, reserve_key
                )
                del blk_list[-tail_count:]
                blk_list.extend(z_blocks)
                all_z_blocks.append(z_blocks)
        except RuntimeError:
            # Undo already-swapped groups: remove z_blocks, restore originals.
            for i, z_blocks in enumerate(all_z_blocks):
                blk_list = new_computed_blocks.blocks[i]
                del blk_list[-tail_count:]
                blk_list.extend(saved_tails[i])
                self.block_pool.free_blocks(z_blocks)
            self.big_block_pool.free_request_reserves(request_id)
            raise
        return all_z_blocks

    def _truncate_tail(
        self, new_computed_blocks: KVCacheBlocks, tail_count: int
    ) -> None:
        """Drop the last ``tail_count`` sub-blocks from computed blocks."""
        for blk_list in new_computed_blocks.blocks:
            if len(blk_list) >= tail_count:
                del blk_list[-tail_count:]

    def _undo_z_allocation(
        self, all_z_blocks: list[list[KVCacheBlock]], request_id: str
    ) -> None:
        """Release per-group z_blocks after a failed super().allocate_slots().

        NOTE: If the failure occurred after ``touch`` was called (i.e. inside
        ``allocate_new_blocks`` rather than at the free-blocks check), the
        z_blocks have ref_cnt=2 and this single ``free_blocks`` only brings
        them to 1.  The blocks remain in ``req_to_blocks`` with an inflated
        ref_cnt until the request is eventually freed.  This edge case is
        benign in practice because the upstream free-blocks check covers the
        same resources as BigBlockPool.
        """
        for z_blocks in all_z_blocks:
            self.block_pool.free_blocks(z_blocks)
        self.big_block_pool.free_request_reserves(request_id)

    def _take_pending_partial(self, request_id: str) -> _PendingPartialMatch | None:
        """Consume the pending partial match, releasing it if stale."""
        partial = self._pending_partial
        self._pending_partial = None
        if partial is not None and partial.request_id != request_id:
            self._release_partial_ref(partial)
            return None
        return partial

    def _release_partial_ref(self, partial: _PendingPartialMatch) -> None:
        """Release the source block refs held by a pending partial."""
        for pg in partial.per_group:
            blk = pg.src_ref_block
            blk.ref_cnt -= 1
            if blk.ref_cnt == 0:
                self.block_pool.free_block_queue.append(blk)

    def _release_and_clear_pending_partial(self) -> None:
        if self._pending_partial is not None:
            self._release_partial_ref(self._pending_partial)
            self._pending_partial = None
