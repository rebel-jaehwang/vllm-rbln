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
from collections.abc import Sequence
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


class BigBlockExhaustedError(Exception):
    """Raised when no free big blocks are available."""


# ---------------------------------------------------------------------------
# BigBlockPool
# ---------------------------------------------------------------------------


class _FreeBigBlockNode:
    """Doubly-linked list node for big-block LRU tracking."""

    __slots__ = ("big_id", "prev", "next")

    def __init__(self, big_id: int) -> None:
        self.big_id = big_id
        self.prev: _FreeBigBlockNode | None = None
        self.next: _FreeBigBlockNode | None = None


class _FreeBigBlockList:
    """LRU-ordered doubly-linked list of free big blocks.

    Head = LRU (oldest / evict-first), Tail = MRU (newest).
    O(1) append (tail), popleft (head), and remove (by node).
    """

    def __init__(self) -> None:
        self._head = _FreeBigBlockNode(-1)  # sentinel
        self._tail = _FreeBigBlockNode(-1)  # sentinel
        self._head.next = self._tail
        self._tail.prev = self._head
        self.count = 0

    def append(self, node: _FreeBigBlockNode) -> None:
        """Insert *node* at the tail (MRU end)."""
        last = self._tail.prev
        assert last is not None
        last.next = node
        node.prev = last
        node.next = self._tail
        self._tail.prev = node
        self.count += 1

    def remove(self, node: _FreeBigBlockNode) -> None:
        """Remove *node* from the list."""
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None
        self.count -= 1

    def popleft(self) -> _FreeBigBlockNode:
        """Pop from the head (LRU end)."""
        node = self._head.next
        assert node is not self._tail and node is not None
        self.remove(node)
        return node

    def __len__(self) -> int:
        return self.count


class BigBlockPool:
    """Manages big-block-level allocation on top of a sub-block BlockPool.

    The upstream ``BlockPool`` has ``N * R`` sub-block entries.  This class
    adds:

    * Per-request reserves: when a big block is allocated, only the
      requested sub-blocks are returned; the remaining go into a reserve
      and are served on subsequent calls for the same (request, group).
    * Free big-block tracking with LRU eviction order:
      A doubly-linked list (``_free_list``) tracks big blocks where all R
      sub-blocks have ``ref_cnt == 0``.  A big block enters the tail
      (MRU end) when its last sub-block is freed, and allocation pops
      from the head (LRU end).  When any sub-block is touched (prefix
      cache hit), its big block is removed from the list.  This gives
      proper big-block-level LRU with O(1) operations.
    * Atomic hash eviction: a hook on ``_maybe_evict_cached_block``
      clears the cached hashes of all R siblings when any one is evicted
      (used by ``evict_blocks`` from the KV connector path).
    """

    def __init__(
        self, block_pool: BlockPool, sub_blocks_per_big_block: int, num_groups: int
    ) -> None:
        self.pool = block_pool
        self.R = sub_blocks_per_big_block
        self.N = block_pool.num_gpu_blocks // self.R
        self.num_groups = num_groups

        # -- Handle null block (block 0) ------------------------------------
        # Block 0 is the pool's null block.  Big block 0 (sub-blocks 0..R-1)
        # is permanently unusable.  Remove orphaned siblings 1..R-1 from the
        # free queue so they never get allocated.
        for i in range(1, self.R):
            blk = self.pool.blocks[i]
            self.pool.free_block_queue.remove(blk)
            blk.ref_cnt = 1  # prevent allocation

        # -- Free big-block tracking (LRU-ordered) ----------------------------
        # Doubly-linked list: head = LRU (evict first), tail = MRU.
        # A big block enters the tail when all R sub-blocks become free
        # (via the tracked_free_blocks hook).  Allocation pops from the
        # head.  Touch removes from the list; re-freeing re-appends at tail.
        self._free_list = _FreeBigBlockList()
        self._big_block_nodes: list[_FreeBigBlockNode | None] = [
            None
        ] * self.N  # index by big_id
        for big_id in range(1, self.N):
            node = _FreeBigBlockNode(big_id)
            self._big_block_nodes[big_id] = node
            self._free_list.append(node)

        # request_id ↦ per-group reserve deques
        num_groups_ = num_groups
        self._req_reserves: dict[str, tuple[deque[KVCacheBlock], ...]] = defaultdict(
            lambda: tuple(deque() for _ in range(num_groups_))
        )

        # Save unhooked evict for use in _pop_big_block.
        self._original_evict = block_pool._maybe_evict_cached_block

        # -- Install hooks --------------------------------------------------
        self._install_free_hook()
        self._install_touch_hook()
        self._install_eviction_hook()

    # -- allocation ---------------------------------------------------------

    def allocate_for_request(
        self, num_blocks: int, request_id: str, group_id: int
    ) -> list[KVCacheBlock]:
        """Return *num_blocks* sub-blocks for *request_id* / *group_id*.

        Serves from the per-request reserve first.  When the reserve is
        exhausted, allocates a whole big block (R sub-blocks), returns one,
        and puts the rest in the reserve.
        """
        result: list[KVCacheBlock] = []
        reserve = self._req_reserves[request_id][group_id]

        try:
            while len(result) < num_blocks:
                if reserve:
                    blk = reserve.popleft()
                else:
                    big_subs = self._allocate_big_block()
                    blk = big_subs[0]
                    reserve.extend(big_subs[1:])
                blk.ref_cnt = 1
                result.append(blk)
        except BigBlockExhaustedError:
            # _allocate_big_block failed mid-loop.  The blocks already
            # popped from the reserve (in `result`) must go back so
            # they aren't leaked.  Prepend to preserve offset order.
            for blk in result:
                blk.ref_cnt = 0
            reserve.extendleft(reversed(result))
            raise

        return result

    def _allocate_big_block(self) -> list[KVCacheBlock]:
        """Pop the LRU free big block and return all R sub-blocks.
        Raises BigBlockExhaustedError if no free big block is available."""
        if len(self._free_list) == 0:
            raise BigBlockExhaustedError
        node = self._free_list.popleft()
        return self._pop_big_block(node.big_id)

    def _pop_big_block(self, big_id: int) -> list[KVCacheBlock]:
        """Remove all R sub-blocks of *big_id* from the free queue.

        The returned sub-blocks have ``ref_cnt = 0`` and are **not** in the
        upstream free queue.  The caller (``allocate_for_request``) is
        responsible for setting ``ref_cnt = 1`` on blocks that are actually
        assigned to a request.
        """
        subs: list[KVCacheBlock] = []
        for offset in range(self.R):
            blk = self.pool.blocks[big_id * self.R + offset]
            self.pool.free_block_queue.remove(blk)
            # Clear cached hash (use unhooked evict to avoid sibling recursion).
            self._original_evict(blk)
            subs.append(blk)
        return subs

    # -- freeing ------------------------------------------------------------

    def free_request_reserves(self, request_id: str) -> None:
        """Release all reserved sub-blocks for *request_id* across all groups.

        Reserves have ``ref_cnt = 0`` (not allocated to any request).  They
        are re-added to the upstream free queue directly (no ``ref_cnt``
        decrement), and the big-block free list is updated if applicable.
        """
        groups = self._req_reserves.pop(request_id, None)
        if groups is None:
            return
        to_free: list[KVCacheBlock] = []
        for group_reserve in groups:
            to_free.extend(group_reserve)
        if not to_free:
            return
        self.pool.free_block_queue.append_n(to_free)
        self._check_big_blocks_free(to_free)

    def get_num_reserved(self, request_id: str) -> int:
        groups = self._req_reserves.get(request_id)
        if groups is None:
            return 0
        return sum(len(d) for d in groups)

    # -- hooks --------------------------------------------------------------

    def _check_big_blocks_free(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Add big blocks to the free list whose sub-blocks are all free.

        A sub-block is considered free when ``ref_cnt == 0`` **and** it is
        present in the upstream free queue (``prev_free_block is not None``).
        The queue-membership check prevents false positives when some
        sub-blocks are still held in reserves (``ref_cnt == 0`` but not in
        the queue).
        """
        R = self.R
        pool_blocks = self.pool.blocks
        free_list = self._free_list
        nodes = self._big_block_nodes
        checked: set[int] = set()
        for blk in blocks:
            big_id = blk.block_id // R
            if big_id == 0 or big_id in checked:
                continue
            checked.add(big_id)
            node = nodes[big_id]
            if node is not None and node.prev is None:
                if all(
                    pool_blocks[big_id * R + off].ref_cnt == 0
                    and pool_blocks[big_id * R + off].prev_free_block is not None
                    for off in range(R)
                ):
                    free_list.append(node)

    def _install_free_hook(self) -> None:
        """Wrap ``BlockPool.free_blocks`` to maintain the big-block LRU list.

        When all R sub-blocks of a big block reach ``ref_cnt == 0`` and are
        back in the upstream free queue, the big block is appended to the
        **tail** (MRU end) of the free list.
        """
        original_free = self.pool.free_blocks
        check_big_blocks_free = self._check_big_blocks_free

        def tracked_free_blocks(ordered_blocks: Iterable[KVCacheBlock]) -> None:
            blocks_list = list(ordered_blocks)
            original_free(blocks_list)
            check_big_blocks_free(blocks_list)

        self.pool.free_blocks = tracked_free_blocks  # type: ignore[assignment]

    def _install_touch_hook(self) -> None:
        """Wrap ``BlockPool.touch`` to remove big blocks from the free list.

        When a sub-block is touched (prefix cache hit), its big block is
        no longer fully free and must be removed from the LRU list.  When
        it later becomes fully free again, the free hook re-appends it at
        the tail (MRU end), preserving LRU order.
        """
        original_touch = self.pool.touch
        R = self.R
        free_list = self._free_list
        nodes = self._big_block_nodes

        def tracked_touch(
            blocks: tuple[Sequence[KVCacheBlock], ...],
        ) -> None:
            original_touch(blocks)
            for blocks_per_group in blocks:
                for blk in blocks_per_group:
                    big_id = blk.block_id // R
                    node = nodes[big_id]
                    # Remove from free list if present (node.prev is not None
                    # when linked).
                    if node is not None and node.prev is not None:
                        free_list.remove(node)

        self.pool.touch = tracked_touch  # type: ignore[assignment]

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
        num_groups = len(self.coordinator.single_type_managers)
        self.big_block_pool = BigBlockPool(self.block_pool, self.R, num_groups)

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
            new_blocks = big_pool.allocate_for_request(num_new, request_id, group_id)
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
                self.block_pool.free_blocks([pg.src_ref_block for pg in per_group])
                return computed_blocks, num_computed_tokens

            src_block = blk_list[-tail_count]
            src_big_block_id = src_block.block_id // self.R

            # The first tail sub-block must be at offset 0 within its big
            # block, because BigBlockPool always fills from offset 0.
            assert src_block.block_id % self.R == 0, (
                f"Tail sub-block {src_block.block_id} is not at offset 0 "
                f"within big block {src_big_block_id} (R={self.R})"
            )

            # Hold a temporary ref on the source block to prevent eviction.
            # Released via _release_partial_ref → block_pool.free_blocks,
            # which keeps BigBlockPool's free list in sync.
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
            except BigBlockExhaustedError:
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
        except BigBlockExhaustedError:
            # The patched allocator inside super().allocate_slots() could
            # not find a free big block.  Treat as allocation failure.
            logger.warning(
                "Big-block allocation failed for request %s",
                request.request_id,
            )
            result = None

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
            # allocate_for_request set ref_cnt=1, touch incremented to 2.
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
        src_blocks = [
            self.block_pool.blocks[op.src_big_block_id * self.R] for op in ops
        ]
        if src_blocks:
            self.block_pool.free_blocks(src_blocks)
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
            src_blocks = [
                self.block_pool.blocks[op.src_big_block_id * self.R]
                for op in self.pending_copy_ops
            ]
            if src_blocks:
                self.block_pool.free_blocks(src_blocks)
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

        Raises BigBlockExhaustedError if a big block cannot be allocated.
        On failure any already-allocated Z blocks for prior groups are
        released and the original tail blocks are restored.
        """
        all_z_blocks: list[list[KVCacheBlock]] = []
        saved_tails: list[list[KVCacheBlock]] = []
        try:
            # KVCacheBlocks.blocks is typed as tuple[Sequence[...], ...] but
            # the runtime type is always list.
            for group_id, blk_list in enumerate(new_computed_blocks.blocks):
                assert isinstance(blk_list, list)
                saved_tails.append(list(blk_list[-tail_count:]))
                z_blocks = self.big_block_pool.allocate_for_request(
                    tail_count, request_id, group_id
                )
                del blk_list[-tail_count:]
                blk_list.extend(z_blocks)
                all_z_blocks.append(z_blocks)
        except BigBlockExhaustedError:
            # Undo already-swapped groups: remove z_blocks, restore originals.
            for i, z_blocks in enumerate(all_z_blocks):
                blk_list = new_computed_blocks.blocks[i]
                assert isinstance(blk_list, list)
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
        blocks = [pg.src_ref_block for pg in partial.per_group]
        if blocks:
            self.block_pool.free_blocks(blocks)

    def _release_and_clear_pending_partial(self) -> None:
        if self._pending_partial is not None:
            self._release_partial_ref(self._pending_partial)
            self._pending_partial = None
