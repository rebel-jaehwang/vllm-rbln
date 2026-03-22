# Sub-Block Prefix Caching

Upstream vLLM prefix caching operates at the granularity of fully filled blocks.
However, RBLN attention kernel uses large KV cache blocks (1k–4k tokens),
leading to large missed prefix cache hits at the last (partially filled) block.

Sub-block prefix caching solves this with a custom KV cache manager that
* allocates in the unit of small blocks ("sub-blocks"),
  so that the prefix cache can match at sub-block granularity,
    * TODO: mention we expose sub-block as `KVCacheBlock`
* while ensuring each group of `R` consecutive sub-blocks
  in a request's block table are physically contiguous,
  so that the attention kernel can still operate on big block granularity.

TODO: To achieve this,
* atomic eviction
* prefix cache hit ... d2d copy for tails

TODO: eligibility.

## Terminology

* `big_block_size`: Physical block size (e.g., 1024 tokens).
  What the attention kernel sees.
* `sub_block_size`: Logical block size (e.g., 128 tokens).
  What the upstream KV cache manager and prefix cache hash table see.
* `R`: `big_block_size / sub_block_size` (e.g., 8).
  Sub-blocks per big block.
* `N`: Number of physical big blocks (determined by available KV cache memory).
* `big_block_id`: Index of a physical big block (0 … N−1).
* `sub_block_id`: Index of a logical sub-block (0 … N·R−1).
  Sub-block `s` belongs to big block `s // R`, at offset `s % R`.

## Key Components

```
┌─────────────────────────────────────────────────┐
│              Upstream vLLM                      │
│  block_size = sub_block_size (128)              │
│  N×R virtual blocks,  hash-based prefix cache   │
│  BlockPool ─── free queue, hash table           │
└──────────────────┬──────────────────────────────┘
                   │  allocation / eviction hooks
┌──────────────────▼──────────────────────────────┐
│                BigBlockPool                     │
│  per-request reserves,  LRU free big-block list │
│  hooks: free_blocks, touch, evict               │
└──────────────────┬──────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────┐
│              RBLNKVCacheManager                 │
│  wraps KVCacheManager                           │
│  detects partial big-block hits → copy ops      │
│  patches allocator for big-block contiguity     │
└──────────────────┬──────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────┐
│             Model Runner                        │
│  sub-block → big-block block table conversion   │
│  execute copy ops via runtime._copy_kv_cache    │
└─────────────────────────────────────────────────┘
```

The upstream `BlockPool` has `N × R` entries,
each representing one sub-block of `sub_block_size` tokens.
Physical KV cache memory remains `N` big blocks × `big_block_size` tokens.
The attention kernel sees only big-block IDs.

### 1. BigBlockPool

(File: `vllm_rbln/v1/core/rbln_kv_cache_manager.py`)

TODO: the key data structure that

* Per-request reserves (`_req_reserves`: `request_id` ↦ per-group deques):
  When a big block is allocated, only the requested sub-blocks are returned;
  the remaining sub-blocks go into a per-group reserve deque.
  Subsequent allocations for the same request and group draw from the
  reserve first, so that TODO.
* Free big-block tracking (LRU):
  A doubly-linked list (`_FreeBigBlockList`) of free big blocks in LRU order.
  Head = LRU (evict first), tail = MRU (evict last).
  A big block enters the tail when all R sub-blocks are free (`ref_cnt == 0`)
  **and** present in the upstream free queue
  (via `_check_big_blocks_free`, called from the `free_blocks` hook
  and `free_request_reserves`).
  The queue-membership check prevents false positives when some sub-blocks
  are still held in reserves (`ref_cnt == 0` but not in the queue).
  Allocation pops from the head.
  When any sub-block is touched (prefix cache hit on a free big block),
  the big block is removed from the list (via a hook on `BlockPool.touch`);
  when it later becomes fully free again, it re-enters at the tail,
  preserving proper LRU ordering.
* Atomic hash eviction:
  A hook on `BlockPool._maybe_evict_cached_block` ensures that
  evicting any sub-block's cached hash also clears all its siblings'
  hashes in the same big block.
  (This hook is used by the KV connector's `evict_blocks` path;
  the normal allocation path evicts hashes directly in `_pop_big_block`.)

### 2. RBLNKVCacheManager

(File: `vllm_rbln/v1/core/rbln_kv_cache_manager.py`)

Subclass of `KVCacheManager`, with:
* `_patch_allocator`:
  Replaces each `SingleTypeKVCacheManager`'s `allocate_new_blocks`
  with a version that routes through `BigBlockPool.allocate_for_request`,
  enforcing big-block contiguity.
* `get_computed_blocks` override:
  After the upstream returns matched sub-blocks,
  checks whether the tail sits on a big-block boundary.
  If not, records a `_PendingPartialMatch` describing the partial hit and
  holds a reference on the source block to prevent eviction.
* `allocate_slots` override:
  Consumes the pending partial, allocates a fresh destination ("Z") big block,
  swaps the tail sub-blocks in `new_computed_blocks` from the source to Z,
  then delegates to `super().allocate_slots()`.
  After the super call, it compensates the ref_cnt of the Z blocks and records a `KVCacheCopyOp`.
  Falls back to truncation (recompute) if Z allocation fails.
    * TODO: wtf is "compensate"
* `drain_pending_copy_ops`:
  Called by the scheduler after building `SchedulerOutput`.
  Returns the list of copy ops and releases source block references.

### 3. Config Interception

(File: `vllm_rbln/platform.py`)

In `check_and_update_config`, when sub-block caching is enabled
(`VLLM_RBLN_SUB_BLOCK_SIZE` is set and smaller than the cache `block_size`):

1. Saves the original `block_size` as `big_block_size`.
2. Sets `block_size = sub_block_size`
   (in `cache_config` and each KV cache spec).
3. Multiplies `num_blocks` by `R`.

This makes the upstream see `N×R` sub-blocks of `sub_block_size` tokens.

### 4. Scheduler Changes

(File: `vllm_rbln/v1/core/rbln_scheduler.py`)

- Creates `RBLNKVCacheManager` when sub-block caching is eligible.
- Builds `RBLNSchedulerOutput` which extends `SchedulerOutput`
  with the `kv_cache_copy_ops` list drained from the manager.

### 5. Model Runner Changes

(File: `vllm_rbln/v1/worker/rbln_model_runner.py`)

- Block table conversion (`_sub_to_big_block_ids`, `_sub_to_big_new_block_ids`):
  Every group of R sub-block IDs is collapsed to one big-block ID.
  Used in `append_row` / `add_request`.

- Copy op execution (`_process_kv_cache_copy_ops`):
  Before the forward pass, iterates over `scheduler_output.kv_cache_copy_ops` and
  calls `runtime._copy_kv_cache(src, dst, num_tokens)` for each.

## Partial Big-Block Cache Hit: Detailed Flow

When a new request partially matches a cached big block
(e.g., 3 of 8 sub-blocks match from cached big block Y):

1.  `get_computed_blocks`
    * `super()` returns `[full_blocks..., Y_sub0, Y_sub1, Y_sub2]`
    * Detect `tail_count = 3`  (`num_computed_tokens % big_block_size != 0`)
    * Hold ref on Y's first tail sub-block (prevent eviction)
    * Record `_PendingPartialMatch(src_big_block_id=Y, tail=3)`
2.  `allocate_slots`
    * Consume pending partial
    * `_swap_tail_to_fresh_big_block`:
        * Allocate big block Z from `BigBlockPool`
        * Replace tail in new_computed_blocks: `[full_blocks..., Z_sub0, Z_sub1, Z_sub2]`
        * Remaining Z_sub3..Z_sub7 go to request's reserve
    * Call `super().allocate_slots()`
        * `touch(computed_blocks)`  →  Z blocks ref_cnt becomes 2
            * TODO: why 2?
        * `allocate_new_blocks()`  →  uses Z_sub3..Z_sub7 from reserve
    * Compensate: `free_blocks(z_blocks)`  →  ref_cnt: 2 → 1
    * Record `KVCacheCopyOp(src=Y, dst=Z, num_tokens=3 × sub_block_size)`
3.  `drain_pending_copy_ops`
    * Return ops list
    * Release source ref on Y
4.  `execute_model`
    * `runtime._copy_kv_cache(Y, Z, num_tokens)`
    * Forward

### Fallback to Truncation

If `BigBlockPool` cannot allocate a big block for Z (memory pressure),
the partial tail sub-block matches are discarded:
* `new_computed_blocks` is truncated to the last big-block boundary.
* `num_new_computed_tokens` decreases; `num_new_tokens` increases.
* The tail tokens are recomputed instead of copied.

### ref_cnt Lifecycle

Sub-blocks have three states:

| State | ref_cnt | In free queue? | Description |
|---|---|---|---|
| Free | 0 | Yes | Available in upstream free queue |
| Reserved | 0 | No | Managed by BigBlockPool reserves; not yet assigned to a request |
| Allocated | ≥1 | No | In use by one or more requests |

`_pop_big_block` removes all R sub-blocks from the free queue but does
**not** change `ref_cnt` — they remain at 0 (reserved state).
`allocate_for_request` sets `ref_cnt = 1` only on the sub-blocks it
actually returns (allocated state).  The rest stay in reserves at
`ref_cnt = 0`.

`free_request_reserves` returns reserved sub-blocks to the upstream free
queue directly (no `ref_cnt` decrement needed since they are already 0).

For Z blocks specifically:

```
_pop_big_block            → ref_cnt = 0  (removed from free queue)
allocate_for_request      → ref_cnt = 1  (assigned to request)
super() touch             → ref_cnt = 2
free_blocks (compensate)  → ref_cnt = 1  (one ref for the request)
request completes         → ref_cnt = 0  (block returned to free queue)
```

## Multi-Group Support

`RBLNKVCacheManager` supports models with multiple KV cache groups
(e.g., hybrid model with full attention + sliding-window attention).

All the above mechanics apply per group:
* Reservation:
  `BigBlockPool._req_reserves` maps `request_id` to a tuple of per-group
  deques.  Each group fills its own big blocks sequentially,
  ensuring sub-block contiguity within each group.
* Source protection:
  `get_computed_blocks` holds a ref on each group's source block (`_PerGroupSource`).
  All refs are released together in `drain_pending_copy_ops`
  or on failure in `_release_partial_ref`.
* Z-block allocation:
  `_swap_tail_to_fresh_big_block` allocates a separate destination big block per group.
  On allocation failure, already-swapped groups are rolled back
  (original tail blocks restored).
    * TODO: do it more cleanly without rollback?
* Copy ops:
  `allocate_slots` generates one `KVCacheCopyOp` per group.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `VLLM_RBLN_SUB_BLOCK_SIZE` | 128 | Sub-block size in tokens.  Set to 0 or unset to disable. |

Sub-block caching activates when all of the following hold:

1. `VLLM_RBLN_SUB_BLOCK_SIZE` > 0
2. `sub_block_size` < `block_size` (the big block size)
3. `big_block_size % sub_block_size == 0`
4. All KV cache group specs are eligible types
   (FullAttention, SlidingWindow, ChunkedLocalAttention)

## Limitations

* KV cache copy implementation (`_copy_kv_cache`)
    * **Per-tensor copy not yet implemented.**
      Currently it copies for all layers, so it is not applicable to multi-group.
    * **Synchronous.**
      Currently it is blocking.
* Full-attention-only models tested.
  While the code checks for eligible spec types, thorough testing with sliding
  window or chunked local attention has not been done.
    * TODO: do it
* Memory overhead of reserves.
  When a request uses only `k` of R sub-blocks in its last big block,
  the remaining `R − k` sub-blocks are reserved (unavailable to other requests) until the request completes.
  This is a form of internal fragmentation.
