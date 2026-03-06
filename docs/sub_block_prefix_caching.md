# Sub-Block Prefix Caching

Upstream vLLM prefix caching operates at the granularity of fully filled blocks.
However, RBLN uses large KV cache blocks (1k–4k tokens),
leading to large missed prefix cache hits at the last (partially filled) block.

Sub-block prefix caching solves this by exposing smaller logical
blocks ("sub-blocks") to vLLM while keeping physical memory at the big-block
granularity required by the kernel.

## Terminology

| Term | Description |
|---|---|
| **big_block_size** | Physical block size (e.g. 1024 tokens).  What the attention kernel sees. |
| **sub_block_size** | Logical block size (e.g. 128 tokens).  What the upstream KV cache manager and prefix cache hash table see. |
| **R** | `big_block_size / sub_block_size` (e.g. 8).  Sub-blocks per big block. |
| **N** | Number of physical big blocks (determined by available KV cache memory). |
| **big_block_id** | Index of a physical big block (0 … N−1). |
| **sub_block_id** | Index of a logical sub-block (0 … N·R−1).  Sub-block `s` belongs to big block `s // R`, at offset `s % R`. |

## High-Level Design

```
┌─────────────────────────────────────────────────┐
│              Upstream vLLM                      │
│  block_size = sub_block_size (128)              │
│  N×R virtual blocks,  hash-based prefix cache   │
│  BlockPool ─── free queue, hash table           │
└──────────────────┬──────────────────────────────┘
                   │  allocation / eviction hooks
┌──────────────────▼──────────────────────────────┐
│            BigBlockPool (new)                   │
│  per-request reserves,  free big-block deque    │
│  atomic eviction: all R sub-blocks together     │
└──────────────────┬──────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────┐
│          RBLNKVCacheManager (new)               │
│  wraps KVCacheManager                           │
│  detects partial big-block hits → copy ops      │
│  patches allocator for big-block contiguity     │
└──────────────────┬──────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────┐
│   Model Runner (existing, with additions)       │
│  sub-block → big-block block table conversion   │
│  execute copy ops via runtime._copy_kv_cache    │
└─────────────────────────────────────────────────┘
```

The upstream `BlockPool` is configured with `N × R` entries, each entry
representing one sub-block of `sub_block_size` tokens.  Physical KV cache
memory remains `N` big blocks × `big_block_size` tokens.  The attention
kernel sees only big-block IDs.

## Key Components

### 1. BigBlockPool

**File:** `vllm_rbln/v1/core/rbln_kv_cache_manager.py`

Sits between `RBLNKVCacheManager` and the upstream `BlockPool`.  It
provides three things:

**Per-request reserves.**  When a big block is allocated, only the
requested sub-blocks are returned; the remaining `R − k` sub-blocks go
into a reserve list.  Subsequent allocations for the same request draw
from the reserve first.  This guarantees that all sub-blocks assigned to a
request come from contiguous big blocks — the kernel requires this.

**Free big-block tracking.**  A deque of big-block IDs whose R sub-blocks
all have `ref_cnt == 0`.  Updated by a hook on `BlockPool.free_blocks`.

**Atomic eviction.**  A hook on `BlockPool._maybe_evict_cached_block`
ensures that evicting any sub-block also evicts all its siblings in the
same big block.

#### Null-block handling

Block 0 in the upstream pool is a null/sentinel block.  Big block 0
(sub-blocks 0 … R−1) is permanently marked as used so it is never
allocated.

### 2. RBLNKVCacheManager

**File:** `vllm_rbln/v1/core/rbln_kv_cache_manager.py`

Subclass of `KVCacheManager`.  Adds:

- **`_patch_allocator`**: Replaces each `SingleTypeKVCacheManager`'s
  `allocate_new_blocks` with a version that routes through
  `BigBlockPool.allocate_for_request`, enforcing big-block contiguity.

- **`get_computed_blocks`** override: after the upstream returns matched
  sub-blocks, checks whether the tail sits on a big-block boundary.  If
  not, records a `_PendingPartialMatch` describing the partial hit and
  holds a reference on the source block to prevent eviction.

- **`allocate_slots`** override: consumes the pending partial, allocates a
  fresh destination ("Z") big block, swaps the tail sub-blocks in
  `new_computed_blocks` from the source to Z, then delegates to
  `super().allocate_slots()`.  After the super call, it compensates the
  ref_cnt of the Z blocks and records a `KVCacheCopyOp`.  Falls back to
  truncation (recompute) if Z allocation fails.

- **`drain_pending_copy_ops`**: called by the scheduler after building
  `SchedulerOutput`.  Returns the list of copy ops and releases source
  block references.

### 3. Config Interception

**File:** `vllm_rbln/platform.py`

In `check_and_update_config`, when sub-block caching is enabled
(`VLLM_RBLN_SUB_BLOCK_SIZE` is set and smaller than the cache
`block_size`):

1. Saves the original `block_size` as `big_block_size`.
2. Sets `block_size = sub_block_size` (in `cache_config` and each
   KV cache spec).
3. Multiplies `num_blocks` by `R`.

This makes the upstream see `N×R` sub-blocks of `sub_block_size` tokens.

### 4. Scheduler Changes

**File:** `vllm_rbln/v1/core/rbln_scheduler.py`

- Creates `RBLNKVCacheManager` (instead of `KVCacheManager`) when
  sub-block caching is eligible.
- After building the `SchedulerOutput`, wraps it in `RBLNSchedulerOutput`
  which carries the `kv_cache_copy_ops` list drained from the manager.

### 5. Model Runner Changes

**File:** `vllm_rbln/v1/worker/rbln_model_runner.py`

- **Block table conversion** (`_sub_to_big_block_ids`,
  `_sub_to_big_new_block_ids`):  every group of R sub-block IDs is
  collapsed to one big-block ID.  Used in `append_row` / `add_request`.

- **Copy op execution** (`_process_kv_cache_copy_ops`): before the forward
  pass, iterates over `scheduler_output.kv_cache_copy_ops` and calls
  `runtime._copy_kv_cache(src, dst, num_tokens)` for each.

- **Runtime holder**: `self.runtime_holder` list is populated during
  `torch.compile` via the `_runtime_holder` compile option.
  `self.runtime_holder[0]` provides access to the RBLN runtime at
  inference time.

- **`mark_static_address`**: now passes a `name` parameter
  (`f"kv_cache_{i}"`) so the runtime can identify KV cache tensors for the
  copy API.

## Partial Big-Block Cache Hit: Detailed Flow

When a new request partially matches a cached big block (e.g. 3 of 8
sub-blocks match from cached big block Y):

```
Step 1: get_computed_blocks
  super() returns [full_blocks..., Y_sub0, Y_sub1, Y_sub2]
  Detect tail_count = 3  (num_computed_tokens % big_block_size ≠ 0)
  Hold ref on Y's first tail sub-block (prevent eviction)
  Record _PendingPartialMatch(src_big_block_id=Y, tail=3)

Step 2: allocate_slots
  Consume pending partial
  _swap_tail_to_fresh_big_block:
    Allocate big block Z from BigBlockPool
    Replace tail in new_computed_blocks:
      [full_blocks..., Z_sub0, Z_sub1, Z_sub2]
    Remaining Z_sub3..Z_sub7 go to request's reserve

  Call super().allocate_slots()
    touch(computed_blocks)  →  Z blocks ref_cnt becomes 2
    allocate_new_blocks()   →  uses Z_sub3..Z_sub7 from reserve

  Compensate: free_blocks(z_blocks)  →  ref_cnt: 2 → 1
  Record KVCacheCopyOp(src=Y, dst=Z, num_tokens=3 × sub_block_size)

Step 3: drain_pending_copy_ops  (called by scheduler)
  Return ops list
  Release source ref on Y

Step 4: execute_model  (model runner)
  runtime._copy_kv_cache(Y, Z, num_tokens)
  Forward pass (Z now has the copied data)
```

### Fallback to Truncation

If `BigBlockPool` cannot allocate a big block for Z (memory pressure), the
partial tail sub-blocks are simply dropped:

- `new_computed_blocks` is truncated to the last big-block boundary.
- `num_new_computed_tokens` decreases; `num_new_tokens` increases.
- The tail tokens are recomputed instead of copied.

### ref_cnt Lifecycle for Z Blocks

```
_pop_big_block         → ref_cnt = 1  (removed from free queue)
super() touch          → ref_cnt = 2
free_blocks (compensate) → ref_cnt = 1  (one ref for the request)
request completes      → ref_cnt = 0  (block returned to free queue)
```

## Multi-Group Support

Models with multiple KV cache groups (e.g. hybrid full-attention +
sliding-window) are fully supported at the data-structure level.  Each
group independently:

- **Reserves**: `BigBlockPool` uses `{request_id}:{group_id}` as the
  reserve key.  Each group fills its own big blocks sequentially, ensuring
  sub-block contiguity within each group.

- **Source protection**: `get_computed_blocks` holds a ref on each group's
  source block via `_PerGroupSource`.  All refs are released together in
  `drain_pending_copy_ops` or on failure in `_release_partial_ref`.

- **Z-block allocation**: `_swap_tail_to_fresh_big_block` allocates a
  separate destination big block per group.  On allocation failure, already-
  swapped groups are rolled back (original tail blocks restored).

- **Copy ops**: `allocate_slots` generates one `KVCacheCopyOp` per group.
  Each op has a distinct `group_id`, `src_big_block_id`, and
  `dst_big_block_id`.

### Current runtime limitation

`runtime._copy_kv_cache` copies all layers at once, so the per-group
`group_id` in `KVCacheCopyOp` is **unused** today.  This is correct for
full-attention-only models (single group).  For hybrid models, per-tensor
copy support is needed in the runtime — see Limitations below.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `VLLM_RBLN_SUB_BLOCK_SIZE` | 128 | Sub-block size in tokens.  Set to 0 or unset to disable. |

Sub-block caching activates when all of the following hold:

1. `VLLM_RBLN_SUB_BLOCK_SIZE` > 0
2. `sub_block_size` < `block_size` (the big block size)
3. `big_block_size % sub_block_size == 0`
4. All KV cache group specs are eligible types (FullAttention,
   SlidingWindow, ChunkedLocalAttention)

## Limitations

- **Per-tensor copy not yet implemented.**  `runtime._copy_kv_cache`
  copies all layers at once.  For hybrid models with mixed attention types,
  it should be changed to copy only the layers relevant to each KV cache
  group.

- **Full-attention-only models tested.**  While the code checks for
  eligible spec types, thorough testing with sliding window or chunked
  local attention has not been done.

- **Memory overhead of reserves.**  When a request uses only `k` of R
  sub-blocks in its last big block, the remaining `R − k` sub-blocks are
  reserved (unavailable to other requests) until the request completes.
  This is a form of internal fragmentation.

- **Async runtime not supported.**  Copy operations execute synchronously
  on the host before each forward pass.
