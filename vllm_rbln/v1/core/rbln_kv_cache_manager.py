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

import contextlib
import logging
from collections import OrderedDict
from collections.abc import Generator, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

# Attention spec types whose KV cache stores per-token data and can be
# partially copied at sub-block granularity.
_SUB_BLOCK_ELIGIBLE_SPECS: tuple[type[KVCacheSpec], ...] = (
    FullAttentionSpec,  # includes MLAAttentionSpec (subclass)
    SlidingWindowSpec,
    ChunkedLocalAttentionSpec,
)

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubBlockCacheLayout:
    """Resolved geometry for sub-block prefix caching."""

    big_block_size: int
    sub_block_size: int

    @property
    def ratio(self) -> int:
        return self.big_block_size // self.sub_block_size


def resolve_sub_block_cache_layout(
    *,
    big_block_size: int,
    sub_block_size: int,
) -> SubBlockCacheLayout | None:
    """Validate geometry and return the sub-block cache layout.

    Returns ``None`` when ``big_block_size == sub_block_size`` (sub-block
    caching provides no benefit).  Raises ``ValueError`` for invalid
    geometry (non-positive sizes, big not a multiple of sub).

    This is a pure geometry check.  Feature flags and KV cache spec
    eligibility are the caller's responsibility.
    """

    if big_block_size <= 0:
        raise ValueError(
            "VLLM_RBLN_ATTN_BLOCK_SIZE must be greater than 0 when "
            "sub-block prefix caching is enabled."
        )

    if big_block_size < sub_block_size:
        raise ValueError(
            f"VLLM_RBLN_ATTN_BLOCK_SIZE ({big_block_size}) must be greater "
            f"than or equal to --block-size ({sub_block_size})."
        )

    if big_block_size == sub_block_size:
        return None

    if big_block_size % sub_block_size != 0:
        raise ValueError(
            f"VLLM_RBLN_ATTN_BLOCK_SIZE ({big_block_size}) must be a multiple "
            f"of --block-size ({sub_block_size})."
        )

    return SubBlockCacheLayout(
        big_block_size=big_block_size,
        sub_block_size=sub_block_size,
    )


def get_sub_block_cache_candidate_specs(
    kv_cache_config: KVCacheConfig,
) -> tuple[KVCacheSpec, ...] | None:
    """Return candidate non-encoder specs, or ``None`` if any group is unsupported.

    Encoder-only groups are ignored because they do not allocate KV cache.
    UniformTypeKVCacheSpecs is treated as a single candidate when its wrapped
    per-layer specs are all sub-block eligible.
    """

    candidate_specs: list[KVCacheSpec] = []
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, EncoderOnlyAttentionSpec):
            continue
        if isinstance(spec, UniformTypeKVCacheSpecs):
            wrapped_specs = tuple(spec.kv_cache_specs.values())
            if not wrapped_specs:
                return None
            if not all(
                isinstance(wrapped_spec, _SUB_BLOCK_ELIGIBLE_SPECS)
                for wrapped_spec in wrapped_specs
            ):
                return None
            spec = wrapped_specs[0]
        if not isinstance(spec, _SUB_BLOCK_ELIGIBLE_SPECS):
            return None
        candidate_specs.append(spec)
    return tuple(candidate_specs)


def get_sub_block_cache_single_spec(
    kv_cache_config: KVCacheConfig,
) -> KVCacheSpec | None:
    """Return the single eligible non-encoder KV cache spec, if one exists."""

    candidate_specs = get_sub_block_cache_candidate_specs(kv_cache_config)
    if candidate_specs is None or len(candidate_specs) != 1:
        return None
    return candidate_specs[0]


# ---------------------------------------------------------------------------
# BigBlockPool
# ---------------------------------------------------------------------------


def _is_in_free_queue(block: KVCacheBlock) -> bool:
    """Check if a block is in the upstream FreeKVCacheBlockQueue.

    After ``remove()``, both prev/next pointers are set to ``None``.
    Blocks in the queue always have at least one non-None pointer
    (connected to neighbors or the fake head/tail sentinels).
    """
    return block.prev_free_block is not None or block.next_free_block is not None


class BigBlockPoolExhaustedError(Exception):
    """Raised when a big-block-aware allocation cannot be satisfied."""


class BigBlockPool(BlockPool):
    """Block pool managing sub-blocks with big-block contiguity constraints.

    Physical memory is organized as *big blocks*, each containing *R*
    contiguous sub-blocks.  Sub-block *i* lives at
    ``big_block[i // R]``, offset ``i % R``.

    **Allocation invariant**: each request's consecutive sub-blocks come
    from the same big block.  When the current big block is full, a new
    one is allocated.

    **Position-offset invariant**: within a request's block list, the
    sub-block at position ``N`` lives at offset ``N % R`` of its
    containing big block -- i.e. ``block_id % R == N % R``.  This is what
    makes cross-big-block cache-hit resolution work: a cached sub-block
    carrying the position-chained hash ``h_N`` is guaranteed to sit at
    offset ``N % R``, so siblings at other offsets of the anchor's big
    block correspond to positions whose ``% R`` matches those offsets.
    Maintained by (a) sequential offset-0 allocation for new requests
    with no null prefix, and (b) null-prefix-aware first-claim offset
    (see ``request_context`` ``first_block_offset``) when a sliding-window
    or chunked-local null prefix shifts the correspondence.

    **Free queue invariant**: a non-null sub-block is in ``free_block_queue``
    ↔ its big block is in ``_free_big_blocks``.
    Sub-blocks enter/leave the upstream free queue only as a complete big-block.

    Maintaing the free queue invariant breaks an implicit upstream invariant
    ``ref_cnt == 0 ↔ in free_block_queue``.
    Specifically, a sub-block can have ``ref_cnt == 0`` yet NOT be in
    ``free_block_queue`` (e.g. one sub-block freed while its sibling still has
    ref_cnt > 0). However, upstream does not exploit that property, so it's
    fine to break it.

    **Eviction**: at big-block granularity via ``_claim_big_block``.
    ``_free_big_blocks`` maintains LRU ordering.
    """

    def __init__(
        self,
        num_big_blocks: int,
        sub_blocks_per_big_block: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        self._num_big_blocks = num_big_blocks
        self._R = sub_blocks_per_big_block
        num_sub_blocks = num_big_blocks * sub_blocks_per_big_block

        # Initialize upstream BlockPool with all sub-blocks.
        super().__init__(
            num_gpu_blocks=num_sub_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
        )

        # --- Reserve big block 0 (contains the null block) ---
        # The null block is self.blocks[0].  Sub-blocks 1..R-1 in big
        # block 0 are permanently removed from the free queue and marked
        # null so they're never allocated or cached.
        for offset in range(1, self._R):
            block = self.blocks[offset]
            self.free_block_queue.remove(block)
            block.is_null = True

        # --- Per big-block tracking ---
        # Count of sub-blocks with ref_cnt > 0 in each big block.
        self._big_block_refcount: list[int] = [0] * num_big_blocks
        self._big_block_refcount[0] = self._R  # big block 0 is reserved

        # LRU-ordered free queue of big blocks (first = LRU, last = MRU).
        # A big block is in this queue iff: big_id != 0, refcount == 0,
        # and not claimed by any request.  See the free queue invariant
        # in the class docstring.
        self._free_big_blocks: OrderedDict[int, None] = OrderedDict()
        for big_id in range(1, num_big_blocks):
            self._free_big_blocks[big_id] = None

        # --- Per-request allocation state ---
        self._req_to_big_block: dict[str, int] = {}
        self._req_to_next_offset: dict[str, int] = {}
        # Reverse map: big_id → request_id for O(1) claimed-check.
        self._big_block_to_req: dict[int, str] = {}

        # See ``request_context()``.
        self._current_request_id: str | None = None
        # Offset within the first big block claimed for the current request.
        # Non-zero when a sliding-window / chunked-local null prefix shifts
        # the position-to-offset correspondence; see
        # ``RBLNKVCacheManager.allocate_slots``.  Sub-blocks at offsets
        # ``[0 .. _first_block_offset - 1]`` of that big block are left
        # dead (never referenced by the request, never hashed).
        self._first_block_offset: int = 0

    # -- request context -----------------------------------------------------

    @contextlib.contextmanager
    def request_context(
        self, request_id: str, first_block_offset: int
    ) -> Generator[None]:
        """Set the current request for contiguous big-block allocation.

        We need this because ``get_new_blocks`` and ``get_num_free_blocks``
        should refer to the current request ID but they don't take it as an
        argument.

        ``first_block_offset`` shifts the start offset of the first big
        block claimed for this request (null-prefix-aware allocation).
        Has no effect once the request already has a big block.
        """
        assert 0 <= first_block_offset < self._R
        self._current_request_id = request_id
        self._first_block_offset = first_block_offset
        try:
            yield
        finally:
            self._current_request_id = None
            self._first_block_offset = 0

    def clear_request(self, request_id: str) -> None:
        """Clear per-request big-block tracking.

        Call this *before* freeing the request's blocks so that
        ``free_blocks`` can correctly detect when the big block
        becomes fully free.
        """
        big_id = self._req_to_big_block.pop(request_id, None)
        self._req_to_next_offset.pop(request_id, None)
        if big_id is not None:
            self._big_block_to_req.pop(big_id, None)
            self._try_enter_free_queue(big_id)

    # -- overrides -----------------------------------------------------------

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate *num_blocks* sub-blocks with big-block contiguity."""
        if num_blocks > self.get_num_free_blocks():
            raise BigBlockPoolExhaustedError(
                f"Cannot get {num_blocks} free blocks from the pool"
            )

        request_id = self._current_request_id
        result: list[KVCacheBlock] = []

        for _ in range(num_blocks):
            # Try to use the current big block for this request.
            if request_id is not None and request_id in self._req_to_big_block:
                big_id = self._req_to_big_block[request_id]
                offset = self._req_to_next_offset[request_id]
                if offset < self._R:
                    block = self.blocks[big_id * self._R + offset]
                    self._req_to_next_offset[request_id] = offset + 1
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self._big_block_refcount[big_id] += 1
                    if self.metrics_collector:
                        self.metrics_collector.on_block_allocated(block)
                    result.append(block)
                    continue

            # Need a new big block.  Start offset is ``_first_block_offset``
            # for a request's first claim (null-prefix-aware allocation);
            # zero for all subsequent claims (positions are R-aligned by
            # then, so offset 0 preserves the invariant).
            is_first_claim = (
                request_id is not None and request_id not in self._req_to_big_block
            )
            start_offset = self._first_block_offset if is_first_claim else 0

            big_id = self._claim_big_block()
            if request_id is not None:
                # Remove old big block from reverse map before overwriting.
                old_big = self._req_to_big_block.get(request_id)
                if old_big is not None:
                    self._big_block_to_req.pop(old_big, None)
                self._req_to_big_block[request_id] = big_id
                self._big_block_to_req[big_id] = request_id
                self._req_to_next_offset[request_id] = start_offset + 1

            block = self.blocks[big_id * self._R + start_offset]
            block.ref_cnt = 1
            self._big_block_refcount[big_id] += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
            result.append(block)

        return result

    def _claim_big_block(self) -> int:
        """Pop the LRU big block, evict its cached sub-blocks, and remove
        its sub-blocks from the upstream free queue."""
        if not self._free_big_blocks:
            raise BigBlockPoolExhaustedError("No free big blocks available")

        big_id, _ = self._free_big_blocks.popitem(last=False)  # LRU
        base = big_id * self._R

        for offset in range(self._R):
            block = self.blocks[base + offset]
            if block.is_null:
                continue
            self._maybe_evict_cached_block(block)
            # Remove from upstream free queue (all sub-blocks have ref_cnt=0
            # and are in the queue because the big block was fully free).
            self.free_block_queue.remove(block)

        return big_id

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free sub-blocks and update big-block tracking.

        Unlike the upstream ``BlockPool.free_blocks`` which adds freed blocks
        back to the ``free_block_queue`` immediately, this override defers
        re-adding until the *entire* big block becomes free (via
        ``_try_enter_free_queue``).  Individual sub-blocks within a
        partially-used big block are never in the upstream free queue — they
        are managed through the per-request allocation state instead.
        """
        blocks_list = list(ordered_blocks)
        big_blocks_to_check: set[int] = set()

        for block in blocks_list:
            if block.is_null:
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                big_id = block.block_id // self._R
                self._big_block_refcount[big_id] -= 1
                big_blocks_to_check.add(big_id)

        for big_id in big_blocks_to_check:
            self._try_enter_free_queue(big_id)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch blocks increases their ref counts and updates big-block
        tracking.  Called when cached blocks are reused by a new request."""
        big_blocks_withdrawn: set[int] = set()

        for block in blocks:
            if block.ref_cnt == 0 and not block.is_null:
                big_id = block.block_id // self._R

                # If the big block was in our free queue, withdraw it:
                # remove from big-block queue and remove ALL sibling
                # sub-blocks from the upstream free queue.
                if (
                    big_id in self._free_big_blocks
                    and big_id not in big_blocks_withdrawn
                ):
                    del self._free_big_blocks[big_id]
                    base = big_id * self._R
                    for offset in range(self._R):
                        b = self.blocks[base + offset]
                        if not b.is_null and _is_in_free_queue(b):
                            self.free_block_queue.remove(b)
                    big_blocks_withdrawn.add(big_id)

                self._big_block_refcount[big_id] += 1

            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict cached hashes at big-block granularity.

        External users such as KV connectors operate on block IDs. When any
        sub-block in a big block is externally evicted, all siblings must leave
        the prefix cache together so the big block is never partially reusable
        after an external invalidation.
        """
        big_ids: set[int] = set()
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            big_ids.add(block_id // self._R)

        for big_id in big_ids:
            base = big_id * self._R
            for offset in range(self._R):
                block = self.blocks[base + offset]
                if not block.is_null:
                    self._maybe_evict_cached_block(block)

    def get_num_free_blocks(self) -> int:
        """Return the number of sub-blocks available for allocation.

        By default it reports the number of sub-blocks in fully free big blocks,
        reflecting internal fragmentation.
        During allocation for a request, it also counts the remaining slots in
        the current big block since they are effectively free for that request.
        """
        num_blocks = len(self._free_big_blocks) * self._R
        request_id = self._current_request_id
        if request_id is not None:
            if request_id in self._req_to_big_block:
                # Add remaining slots in the current request's partial big block.
                offset = self._req_to_next_offset[request_id]
                num_blocks += self._R - offset
            else:
                # Not yet claimed.  The first claim will start at
                # ``_first_block_offset``, so those leading slots are dead.
                num_blocks -= self._first_block_offset
        return max(num_blocks, 0)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache with big-block awareness."""
        if self._req_to_big_block:
            logger.warning(
                "Failed to reset prefix cache: %d requests still active",
                len(self._req_to_big_block),
            )
            return False

        expected_free = self._num_big_blocks - 1  # minus big block 0
        if len(self._free_big_blocks) != expected_free:
            num_used = expected_free - len(self._free_big_blocks)
            logger.warning(
                "Failed to reset prefix cache: %d big blocks still in use",
                num_used,
            )
            return False

        self.cached_block_hash_to_block = BlockHashToBlockMap()
        for block in self.blocks:
            block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        if self.enable_kv_cache_events:
            from vllm.distributed.kv_events import AllBlocksCleared

            self.kv_event_queue.append(AllBlocksCleared())

        logger.info("Successfully reset prefix cache")
        return True

    # -- internal helpers ----------------------------------------------------

    def _try_enter_free_queue(self, big_id: int) -> None:
        """Add big block to the free queue if fully free and unclaimed.

        Maintains the free queue invariant: adding the big block to
        ``_free_big_blocks`` requires adding all its sub-blocks to
        ``free_block_queue``.
        """
        if big_id == 0 or big_id in self._free_big_blocks:
            return
        if self._big_block_refcount[big_id] > 0:
            return
        # Check not claimed by any active request (O(1) via reverse map).
        if big_id in self._big_block_to_req:
            return

        # All sub-blocks are free.  Add them back to the upstream free
        # queue and add the big block to our LRU queue.
        base = big_id * self._R
        blocks_to_add = []
        for offset in range(self._R):
            block = self.blocks[base + offset]
            if not block.is_null and not _is_in_free_queue(block):
                blocks_to_add.append(block)
        if blocks_to_add:
            self.free_block_queue.append_n(blocks_to_add)

        self._free_big_blocks[big_id] = None  # MRU end


# ---------------------------------------------------------------------------
# RBLNKVCacheManager
# ---------------------------------------------------------------------------


@dataclass
class KVCacheCopyOp:
    """Describes a sub-block KV cache copy from a cached block to a new block.

    While pending, a ref count is held on the source block to prevent eviction.
    """

    group_id: int
    src_block_id: int
    dst_block_id: int


@dataclass(slots=True)
class _PerGroupPartialMatch:
    """Per-group partial big-block match info."""

    # Source sub-blocks from the cache (to copy from).
    src_blocks: list[KVCacheBlock]
    # Index in the request's block list where the destination big block starts.
    dst_block_start_index: int


@dataclass(slots=True)
class PartialBigBlockMatch:
    """Result of a partial big-block match detection.

    Caller must pass to ``apply_partial_match`` (to create copy ops)
    or ``release_partial_match`` (to free source-block refs).
    """

    request: Request
    num_tokens: int
    num_sub_blocks: int
    group_matches: tuple[_PerGroupPartialMatch, ...]


@dataclass(slots=True)
class _PendingPartialInfo:
    """Trailing sub-blocks from ``get_computed_blocks`` that may form a
    partial big-block match.  Stored internally until consumed by
    ``get_partial_big_block_match``."""

    # Per-group lists of trailing sub-blocks (cache-hit blocks).
    trailing_blocks_per_group: tuple[list[KVCacheBlock], ...]
    # Number of sub-blocks in complete R-aligned groups preceding the
    # trailing blocks.
    num_valid_sub_blocks: int


class RBLNKVCacheManager(KVCacheManager):
    """KVCacheManager with sub-block prefix caching for RBLN.

    Upstream KVCacheManager operates at sub-block granularity (block_size =
    sub_block_size).  A ``BigBlockPool`` ensures contiguous allocation at
    big-block granularity.  Prefix cache hits are validated for big-block
    consistency, and partial matches generate copy operations.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        layout: SubBlockCacheLayout,
        **kwargs,
    ) -> None:
        self.big_block_size = layout.big_block_size
        self.sub_block_size = layout.sub_block_size
        self._R = layout.ratio

        # Upstream init creates a standard BlockPool.
        super().__init__(
            kv_cache_config=kv_cache_config,
            max_model_len=max_model_len,
            hash_block_size=layout.sub_block_size,
            enable_caching=True,
            **kwargs,
        )

        # Replace the standard BlockPool with our BigBlockPool.
        self._install_big_block_pool()

        # Copy ops accumulated during a scheduling step.
        self.pending_copy_ops: list[KVCacheCopyOp] = []

        # Per-request partial-match info stored as a side effect of
        # ``get_computed_blocks`` for use by ``get_partial_big_block_match``.
        self._pending_partial_info: dict[str, _PendingPartialInfo] = {}

        # Track requests that already had stats recorded in
        # ``get_computed_blocks``.  When a waiting request fails allocation
        # and retries in a subsequent step, suppress duplicate stats recording.
        # TODO: This is a workaround for the upstream problem of double
        # counting prefix cache stats on alloc failure/retry, which happens
        # because stat recording is done in get_computed_blocks() instead of
        # schedule().
        self._stats_recorded_requests: set[str] = set()

    def _install_big_block_pool(self) -> None:
        """Replace the upstream BlockPool with a BigBlockPool.

        The upstream ``super().__init__()`` creates a standard ``BlockPool``
        which is discarded here.  This is unavoidable since the upstream
        ``KVCacheManager`` does not expose a factory method for the pool.
        """
        old_pool: BlockPool = self.block_pool  # type: ignore[has-type]
        num_sub_blocks = old_pool.num_gpu_blocks
        R = self._R
        # Round down to a multiple of R.
        num_big_blocks = num_sub_blocks // R
        if num_big_blocks < 2:
            raise ValueError(
                f"Not enough blocks ({num_sub_blocks}) for big_block_size "
                f"ratio R={R}.  Need at least 2 big blocks (2*R={2 * R} sub-blocks)."
            )

        big_pool = BigBlockPool(
            num_big_blocks=num_big_blocks,
            sub_blocks_per_big_block=R,
            enable_caching=old_pool.enable_caching,
            hash_block_size=old_pool.hash_block_size,
            enable_kv_cache_events=old_pool.enable_kv_cache_events,
            metrics_collector=old_pool.metrics_collector,
        )

        # Replace references in all components.
        self.block_pool: BigBlockPool = big_pool
        self.coordinator.block_pool = big_pool
        for mgr in self.coordinator.single_type_managers:
            mgr.block_pool = big_pool
            mgr._null_block = big_pool.null_block

    # -- computed blocks (cache hit) -----------------------------------------

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Override: validate big-block consistency of cache hits.

        Returns only full-big-block cache hits.  Any trailing partial
        match (< R sub-blocks) is stored internally in
        ``_pending_partial_info`` for retrieval by a subsequent
        ``get_partial_big_block_match`` call (which consumes and clears
        the stored info).
        """
        # When a waiting request fails allocation and retries in the next
        # scheduling step, get_computed_blocks is called again (because
        # num_computed_tokens is still 0).  Suppress duplicate stats
        # recording in that case.
        is_retry = request.request_id in self._stats_recorded_requests
        if is_retry:
            saved: bool = self.log_stats  # type: ignore[has-type]
            self.log_stats = False
        try:
            blocks, num_tokens = super().get_computed_blocks(request)
        finally:
            if is_retry:
                self.log_stats = saved
        if not is_retry:
            self._stats_recorded_requests.add(request.request_id)

        if num_tokens == 0:
            self._pending_partial_info.pop(request.request_id, None)
            return blocks, 0

        num_valid, num_trailing = self._resolve_big_block_consistency(blocks)
        valid_tokens = num_valid * self.sub_block_size

        # Store trailing sub-blocks for partial match detection.
        if num_trailing > 0:
            self._pending_partial_info[request.request_id] = _PendingPartialInfo(
                trailing_blocks_per_group=tuple(
                    list(bl[num_valid : num_valid + num_trailing])
                    for bl in blocks.blocks
                ),
                num_valid_sub_blocks=num_valid,
            )
        else:
            self._pending_partial_info.pop(request.request_id, None)

        if valid_tokens < num_tokens:
            truncated = self.create_kv_cache_blocks(
                tuple(list(bl[:num_valid]) for bl in blocks.blocks)
            )
            return truncated, valid_tokens

        return blocks, num_tokens

    def _resolve_big_block_consistency(
        self, computed_blocks: KVCacheBlocks
    ) -> tuple[int, int]:
        """Resolve R-aligned groups of cache hits for big-block consistency.

        When consecutive sub-blocks come from different big blocks (e.g.,
        from different requests' cached copies of the same prefix), this
        method normalizes each group by anchoring on its **last** sub-block.
        The last sub-block is the most selective — cached by the request with
        the longest prefix — so its big block must also contain all preceding
        sub-blocks with matching hashes.

        **Mutates** ``computed_blocks.blocks`` in place: sub-blocks that are
        inconsistent with the anchor's big block are replaced by the
        anchor's sibling at the correct offset (same content hash).

        Returns ``(num_valid, num_trailing)`` where:

        * ``num_valid`` — number of sub-blocks in complete, resolved
          R-aligned groups (always a multiple of R).
          TODO: rename. num_complete_hits
        * ``num_trailing`` — number of sub-blocks in one trailing
          group (0 < num_trailing < R), or 0 if none.
        * ``num_valid + num_trailing <= total matched sub-blocks``.
          Sub-blocks beyond this range in the lists are stale.
          TODO: "stale"

        TODO: redundant?
        After return, for every group ``[i*R .. (i+1)*R-1]`` within
        ``[0 .. num_valid-1]``, the sub-blocks in each block list form
        a contiguous slice of one big block (the big-block contiguity
        invariant).  The trailing group ``[num_valid .. num_valid +
        num_trailing - 1]`` likewise sits at offsets ``0 .. num_trailing-1``
        of a single big block.
        """
        R = self._R
        all_block_lists = computed_blocks.blocks
        if not all_block_lists:
            return 0, 0
        num_matched = min(len(bl) for bl in all_block_lists)

        num_valid = 0
        num_trailing = 0
        for group_start in range(0, num_matched, R):
            group_end = min(group_start + R, num_matched)
            group_size = group_end - group_start
            is_trailing = group_size < R

            # Sliding-window / chunked-local cache hits come as ``[null*K, hit*N]``.
            # The null prefix covers positions outside the attention window and
            # the attention kernel never reads from those positions.
            # Therefore, null sub-blocks are "don't care" for big-block contiguity
            # within an R-group whose hits all come from the cache: we skip them
            # when validating.
            resolved = True
            group_has_hit = False
            for block_list in all_block_lists:
                # Find the last non-null within the group; anchor on it.
                last_j = -1
                for j in range(group_size - 1, -1, -1):
                    if not block_list[group_start + j].is_null:
                        last_j = j
                        break
                if last_j >= 0:
                    group_has_hit = True
                if last_j == -1:
                    # All-null for this block_list: nothing to validate.
                    continue

                last = block_list[group_start + last_j]
                if last.block_id % R != last_j:
                    logger.warning(
                        "Unexpected _resolve_big_block_consistency failure: "
                        "anchor block at group_start=%d, position=%d has "
                        "offset %d (expected %d). block_id=%d, R=%d. "
                        "Truncating cache hit to %d sub-blocks.",
                        group_start,
                        last_j,
                        last.block_id % R,
                        last_j,
                        last.block_id,
                        R,
                        num_valid,
                    )
                    resolved = False
                    break

                target_big = last.block_id // R
                for j in range(last_j):
                    current = block_list[group_start + j]
                    if current.is_null:
                        continue
                    expected_id = target_big * R + j
                    if current.block_id == expected_id:
                        continue
                    replacement = self.block_pool.blocks[expected_id]
                    if (
                        replacement.block_hash is not None
                        and replacement.block_hash == current.block_hash
                    ):
                        block_list[group_start + j] = replacement  # type: ignore[index]
                    else:
                        logger.warning(
                            "Unexpected _resolve_big_block_consistency "
                            "failure: sibling at big_block=%d offset=%d "
                            "not cached with expected hash %s (got %s). "
                            "group_start=%d, R=%d. Truncating cache hit "
                            "to %d sub-blocks.",
                            target_big,
                            j,
                            current.block_hash,
                            replacement.block_hash,
                            group_start,
                            R,
                            num_valid,
                        )
                        resolved = False
                        break
                if not resolved:
                    break

            if not resolved:
                break
            if is_trailing:
                # All-null trailing is not a real match -- no copy ops would
                # be generated and the null positions are already represented
                # in upstream's ``num_skipped_blocks``.  Mixed trailing
                # (null prefix + hits in the same R-group) is accepted:
                # ``RBLNKVCacheManager.allocate_slots`` arranges for the
                # fresh big block to start at the correct offset so the
                # invariant is preserved.
                if group_has_hit:
                    num_trailing = group_size
                break
            num_valid = group_end

        return num_valid, num_trailing

    # -- partial big-block match ---------------------------------------------

    def get_partial_big_block_match(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> PartialBigBlockMatch | None:
        """Detect a partial big-block match from a preceding ``get_computed_blocks``.

        Consumes the trailing sub-block info stored by
        ``get_computed_blocks`` in ``_pending_partial_info``.  Must be
        called at most once per ``get_computed_blocks`` call; a second
        call for the same request returns ``None``.

        Returns a ``PartialBigBlockMatch`` handle (caller must pass to
        ``apply_partial_match`` or ``release_partial_match``), or ``None``.
        """
        info = self._pending_partial_info.pop(request.request_id, None)
        if info is None:
            return None

        num_trailing = min(len(bl) for bl in info.trailing_blocks_per_group)
        if num_trailing == 0:
            return None

        # Cap to preserve "must recompute last token" invariant.
        max_extra_tokens = (request.num_tokens - 1) - num_computed_tokens
        max_extra_sub_blocks = max_extra_tokens // self.sub_block_size
        num_trailing = min(num_trailing, max_extra_sub_blocks)
        if num_trailing <= 0:
            return None

        extra_tokens = num_trailing * self.sub_block_size

        group_matches: list[_PerGroupPartialMatch] = []
        all_src_blocks: list[KVCacheBlock] = []
        for bl in info.trailing_blocks_per_group:
            src_blocks = list(bl[:num_trailing])
            all_src_blocks.extend(src_blocks)
            group_matches.append(
                _PerGroupPartialMatch(
                    src_blocks=src_blocks,
                    dst_block_start_index=info.num_valid_sub_blocks,
                )
            )

        # Touch only non-null source blocks to prevent eviction during
        # allocation.  Nulls in the trailing group come from sliding-window /
        # chunked-local prefixes and have no KV data to protect;
        # ``free_blocks`` already skips them, so filtering here keeps ref
        # counting symmetric.
        self.block_pool.touch([b for b in all_src_blocks if not b.is_null])

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Partial big-block match for request %s: %d sub-blocks (%d tokens)",
                request.request_id,
                num_trailing,
                extra_tokens,
            )

        return PartialBigBlockMatch(
            request=request,
            num_tokens=extra_tokens,
            num_sub_blocks=num_trailing,
            group_matches=tuple(group_matches),
        )

    def apply_partial_match(self, match: PartialBigBlockMatch) -> None:
        """Create copy ops from a partial big-block match.

        Call after ``allocate_slots`` succeeds.  Source-block refs are
        transferred to the pending copy ops.
        """
        request = match.request
        blocks = self.coordinator.get_blocks(request.request_id)

        for group_idx, gm in enumerate(match.group_matches):
            block_list = blocks[group_idx]
            if gm.dst_block_start_index + len(gm.src_blocks) > len(block_list):
                raise IndexError(
                    f"apply_partial_match: dst out of range for "
                    f"request {request.request_id}, group {group_idx}. "
                    f"dst_block_start_index={gm.dst_block_start_index}, "
                    f"num_src_blocks={len(gm.src_blocks)}, "
                    f"block_list_len={len(block_list)}, "
                    f"request.num_tokens={request.num_tokens}, "
                    f"request.num_computed_tokens={request.num_computed_tokens}, "
                    f"R={self._R}, sub_block_size={self.sub_block_size}"
                )
            for i, src_block in enumerate(gm.src_blocks):
                if src_block.is_null:
                    # Null sources come from the null prefix of a mixed
                    # trailing R-group (sliding window / chunked local);
                    # the corresponding destination is also null.  Nothing
                    # to copy.
                    continue
                dst_idx = gm.dst_block_start_index + i
                dst_block = block_list[dst_idx]
                self.pending_copy_ops.append(
                    KVCacheCopyOp(
                        group_id=group_idx,
                        src_block_id=src_block.block_id,
                        dst_block_id=dst_block.block_id,
                    )
                )

    def release_partial_match(self, match: PartialBigBlockMatch) -> None:
        """Release source-block refs held by a partial match handle."""
        all_src = []
        for gm in match.group_matches:
            all_src.extend(gm.src_blocks)
        self.block_pool.free_blocks(all_src)

    # -- allocation ----------------------------------------------------------

    def _compute_first_block_offset(
        self,
        request: Request,
        num_new_computed_tokens: int,
        new_computed_blocks: KVCacheBlocks | None,
        num_external_computed_tokens: int,
    ) -> int:
        """Compute the offset within the first fresh big block for this request.

        Maintains the position-offset invariant (see ``BigBlockPool``
        docstring) when a sliding-window / chunked-local null prefix
        shifts the position-to-offset correspondence.  The offset equals
        ``position % R`` where ``position`` is ``len(req_blocks)`` right
        before ``allocate_new_blocks`` runs:

        - Upstream ``allocate_new_computed_blocks`` appends
          ``num_skipped_blocks`` nulls followed by the local hits (which
          are R-aligned), so ``position = max(num_skipped_blocks,
          num_local_hit_blocks)`` when it runs.
        - It is skipped when there are no local hits and no external
          tokens, leaving ``req_blocks`` empty (``position = 0``).

        Returns 0 for multi-group managers -- spec-aware offset arithmetic
        for hybrid groups is out of scope (sub-block caching is gated to
        single-group configs in production by
        ``get_sub_block_cache_single_spec``).
        """
        single_type_managers = self.coordinator.single_type_managers
        if len(single_type_managers) != 1:
            return 0

        num_local_hit_blocks = (
            len(new_computed_blocks.blocks[0])
            if new_computed_blocks is not None and new_computed_blocks.blocks
            else 0
        )
        # Upstream skips ``allocate_new_computed_blocks`` when there are no
        # local hits and no external tokens.  In that case, ``req_blocks``
        # is empty at first-fresh-allocation time: position 0 → offset 0.
        if num_local_hit_blocks == 0 and num_external_computed_tokens == 0:
            return 0

        mgr = single_type_managers[0]
        total_computed = (
            request.num_computed_tokens
            + num_new_computed_tokens
            + num_external_computed_tokens
        )
        num_skipped_blocks = (
            mgr.get_num_skipped_tokens(total_computed) // self.sub_block_size
        )
        return max(num_skipped_blocks, num_local_hit_blocks) % self._R

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        """Override: set request context and cache only computed blocks.

        Always passes ``delay_cache_blocks=True`` to the upstream ``allocate_slots``
        to prevent it from caching newly allocated blocks whose KV data
        has not been written yet. When called with ``delay_cache_blocks=False``,
        overrides caches only blocks within the already-computed token range
        (prefix cache hits and externally loaded tokens).

        Blocks beyond ``num_computed`` are never cached here because their KV
        data doesn't exist yet.  If another request in the same scheduling step
        found such a block via ``get_computed_blocks``, it could produce a
        partial big-block match whose copy source has no KV data ("phantom
        cache hit"). Copying such a block corrupts the KV cache.

        Newly allocated blocks get cached later via an explicit
        ``cache_blocks`` call (e.g. the scheduler's finalization loop).
        """
        first_block_offset = self._compute_first_block_offset(
            request,
            num_new_computed_tokens,
            new_computed_blocks,
            num_external_computed_tokens,
        )
        with self.block_pool.request_context(request.request_id, first_block_offset):
            try:
                result = super().allocate_slots(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens,
                    new_computed_blocks,
                    num_lookahead_tokens,
                    num_external_computed_tokens,
                    delay_cache_blocks=True,
                    num_encoder_tokens=num_encoder_tokens,
                )
            except BigBlockPoolExhaustedError:
                logger.debug(
                    "Big-block-aware allocation exhausted for request %s",
                    request.request_id,
                )
                return None

        if result is not None and not delay_cache_blocks:
            # Cache only blocks whose KV data already exists.
            num_computed = min(
                request.num_computed_tokens
                + num_new_computed_tokens
                + num_external_computed_tokens,
                self.max_model_len,
            )
            self.coordinator.cache_blocks(request, num_computed)

        return result

    # -- free ----------------------------------------------------------------

    def free(self, request: Request) -> None:
        """Override: clear big-block tracking before freeing blocks."""
        self._pending_partial_info.pop(request.request_id, None)
        self._stats_recorded_requests.discard(request.request_id)
        self.block_pool.clear_request(request.request_id)
        super().free(request)

    # -- copy op management --------------------------------------------------

    def drain_pending_copy_ops(self) -> list[KVCacheCopyOp]:
        """Return and clear all pending copy operations.

        Source-block refs are retained until ``release_copy_ops``.
        """
        ops = self.pending_copy_ops
        self.pending_copy_ops = []
        return ops

    def release_copy_ops(self, ops: list[KVCacheCopyOp]) -> None:
        """Release source-block refs held by previously drained copy ops."""
        if ops:
            self.block_pool.free_blocks(
                [self.block_pool.blocks[op.src_block_id] for op in ops]
            )

    # -- prefix cache reset --------------------------------------------------

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache including big-block state."""
        result = self.block_pool.reset_prefix_cache()
        if result:
            self._pending_partial_info.clear()
            self.pending_copy_ops.clear()
            self._stats_recorded_requests.clear()
        return result
