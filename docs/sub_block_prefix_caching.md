# Sub-Block Prefix Caching

Upstream vLLM prefix caching works only at the granularity of fully filled blocks.
However, RBLN uses large KV cache blocks (1k–4k tokens) for attention kernels,
which can cause substantial prefix cache misses in the last, partially filled block.

To address this,
prefix caching should be done at a smaller granularity,
while maintaining the big block granularity for the attention kernels.
**Sub-block prefix caching** does this by splitting each big block into *R* smaller
sub-blocks and matching the prefix cache at sub-block granularity:
* Matches that cover a full big block are reused directly.
* Matches that cover only a *prefix* of a big block (the trailing partial group)
  are serviced by a device-to-device copy: the matched sub-blocks are copied
  into freshly allocated sub-blocks of a new big block owned by the requesting
  request, so the new request can continue writing into that big block without
  disturbing the cached source.

## Implementation challenge

Two naive designs are unsatisfying:
* **Expose sub-blocks, let everything operate on them.** Upstream prefix
  caching, KV events, and KV connectors work out of the box, but the attention
  kernel would have to fetch at sub-block granularity — which is exactly what
  RBLN uses large blocks to avoid.
* **Hide sub-blocks, keep big blocks as vLLM's block unit.** The attention
  kernel is happy, but prefix caching, KV events, and KV connectors all have
  to be re-implemented on a private sub-block manager, because upstream's
  hashing, eviction, and connector callbacks all key off `KVCacheBlock`.

**v2** gets both: sub-blocks are exposed to vLLM as `KVCacheBlock` objects
(so upstream prefix caching / KV events / KV connectors keep working
unchanged), and a custom `BigBlockPool` hides the big-block contiguity
constraint inside the block pool. Each group of *R* (= big block size /
sub block size) consecutive sub-blocks in a request's block table comes from
the same big block at consecutive offsets, so the attention kernel compresses
the block table down to big-block IDs and operates at big-block granularity.
This is like `kernel_block_size` of upstream, but in the reverse direction
(merge small blocks into big blocks).


TODO: define big-block consistency


## Design

Sub-block prefix caching exposes **sub-blocks as native `KVCacheBlock` objects**
at a smaller granularity (e.g., 128 tokens), so that upstream vLLM's prefix caching,
KV events, and KV connectors all work at sub-block granularity natively.

A custom **`BigBlockPool`** replaces the upstream `BlockPool` and ensures that
each group of R consecutive sub-blocks in a request's block table is physically
contiguous, so the RBLN attention kernel can still operate on big-block granularity.

## Configuration

* Enabling:
  Enable prefix caching (`--enable-prefix-caching`, default on), and
  set env var `VLLM_RBLN_SUB_BLOCK_CACHE=1` (default on, `0` to disable).
  The below configurations are only relevant when sub-block prefix caching is enabled.
* Big block size: Set env var `VLLM_RBLN_ATTN_BLOCK_SIZE` (default `4096`).
  Must be a strict multiple of sub-block size.
* Sub-block size: Set `--block-size` CLI arg (e.g., 128).
  Must be equal to the prefill chunk size (`--max-num-batch-tokens`)
  so that prefill chunks are block-aligned.

Sub-block prefix caching is active only when
* it is enabled, and
* the model uses a single *eligible* non-encoder KV cache group.

A KV cache group is *eligible* if it stores per-token KV data, i.e.,:
if the KV cache tensor has a token dimension that can be sliced for partial copying.
* Eligible: `FullAttentionSpec`, `SlidingWindowSpec`, `ChunkedLocalAttentionSpec`
* Ineligible
    * `MambaSpec`: It stores one accumulated SSM state per block
      (the checkpoint after processing `block_size` tokens).
      This is not per-token data.
    * `CrossAttentionSpec`: Prefix caching is entirely disabled for this.


## Key invariants

**Big-block contiguity.**  In any request's block table, every group of
R consecutive sub-blocks at R-aligned positions (0..R-1, R..2R-1, ...)
must be physically contiguous — i.e., they must come from the same big
block with consecutive sub-block IDs `[B*R, B*R+1, ..., B*R+R-1]`.  This
is what lets the block table compress to big-block granularity for the
attention kernel.

**Position-offset.**  A cached sub-block holding position-chained hash
`h_N` satisfies `block_id % R == N % R` — the N-th position of a
request's block list lives at sub-block offset `N % R` of its
containing big block.  This is a direct consequence of contiguous
allocation plus position-chained hashing: a fresh big block is filled
at offsets 0, 1, …, R−1 in order, so position N lands at offset
`N % R`, and `cache_blocks` hashes position N with `h_N`.  When a
sliding-window or chunked-local null prefix shifts the
position-to-offset correspondence, `BigBlockPool` preserves the
invariant by starting the request's first big block at a matching
offset (see the sliding-window / chunked-local section below).

Cross-big-block cache-hit resolution depends on this invariant: given
an anchor sub-block caching `h_{group_start + last_j}`, its siblings at
offsets `0..R-1` of the same big block correspond to positions
`group_start..group_start + R - 1` — so the manager can substitute a
sibling at offset `j` for any cached sub-block whose content hash
matches `h_{group_start + j}`.

## Memory layout

KV cache tensor shape: `(2, num_big_blocks, H, 1, big_block_size, D)`
* TODO: this is only for full attn group?

R consecutive sub-blocks are contiguous in memory within a big block.
The attention kernel reads big blocks; copy ops and slot mapping index into
the same memory using sub-block offsets within big blocks.

## Key components

```
┌─────────────────────────────────────────────────────────┐
│  RBLNScheduler                                          │
│  ┌───────────────────────────────────────────────────┐  │
│  │  RBLNKVCacheManager (extends KVCacheManager)      │  │
│  │  ┌───────────────────────────────────────────┐    │  │
│  │  │  BigBlockPool (extends BlockPool)         │    │  │
│  │  │  • Per-request contiguous allocation      │    │  │
│  │  │  • Big-block LRU eviction                 │    │  │
│  │  │  • R sub-blocks per big block             │    │  │
│  │  └───────────────────────────────────────────┘    │  │
│  │  • Cache hit validation (big-block consistency)   │  │
│  │  • Partial match detection + copy ops             │  │
│  └───────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────┐  │
│  │  KV Connector (optional)                          │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
              │  RBLNSchedulerOutput (kv_cache_copy_ops)
              ▼
┌─────────────────────────────────────────────────────────┐
│  RBLNModelRunner                                        │
│  • Block table compression: sub-block IDs → big-block   │
│  • Copy ops: sub-block copies within big-block tensor   │
│  • KV cache tensor: big-block shape for kernel          │
└─────────────────────────────────────────────────────────┘
```

* `vllm_rbln.v1.core.rbln_kv_cache_manager`
   * `BigBlockPool` (extends `BlockPool`):
     Manages sub-blocks with big-block contiguity constraints.
     Allocates contiguous sub-blocks per request, evicts at big-block
     granularity, and maintains the big-block LRU free queue.
   * `RBLNKVCacheManager` (extends `KVCacheManager`):
     Replaces the upstream `BlockPool` with `BigBlockPool` after
     `super().__init__()`. Overrides `get_computed_blocks` to validate
     big-block consistency, provides `get_partial_big_block_match` and
     `apply_partial_match` for trailing sub-block matches.
   * `KVCacheCopyOp`: `(group_id, src_block_id, dst_block_id)` — describes
     a full sub-block copy. Block IDs are sub-block IDs.
        * TODO: should this be in big block ids and num tokens?
* `vllm_rbln.v1.core.rbln_scheduler`
   * `RBLNSchedulerOutput`: Extends `SchedulerOutput` with `kv_cache_copy_ops`.
   * `RBLNScheduler`: Creates `RBLNKVCacheManager` when eligible. Calls
     `get_partial_big_block_match` after `get_computed_blocks`, applies partial
     match after `allocate_slots`, drains copy ops into `RBLNSchedulerOutput`.
* `vllm_rbln.v1.worker.rbln_model_runner`
   * Block table compression: sub-block IDs → big-block IDs (`blk_table[:, ::R] // R`)
   * Copy ops: sub-block copies within the big-block-shaped KV cache tensor
   * KV cache tensor reshaped to big-block shape for the attention kernel

## How it works

### Allocation

When a request allocates a block:
1. If the current big block has room (next sub-block offset < R):
   return the next sub-block from the same big block.
2. Otherwise: claim a new big block from the big-block free queue (LRU),
   evict any cached sub-blocks within it, set as the request's current
   big block, return the first sub-block.

Different requests always get different big blocks.

### Cache hit (prefix caching)

Upstream's `get_computed_blocks` operates at sub-block granularity natively.
`RBLNKVCacheManager.get_computed_blocks` post-validates the hits:

1. Group matched sub-blocks into R-aligned groups.
2. For each group: check if its sub-blocks form a valid big block
   (consecutive IDs from the same big block). If not, try to **resolve**
   the inconsistency by finding an alternative big block that has cached
   copies of all needed sub-blocks (same content hashes). This handles the
   multi-turn case where different turns cache the same prefix into
   different big blocks. If no single big block covers all positions,
   truncate.
3. Trailing partial group (< R sub-blocks) is stored for partial match handling.

### Partial match

`get_partial_big_block_match` processes the trailing sub-blocks:
- Touches source blocks (prevents eviction during copy).
- Returns a `PartialBigBlockMatch` handle with `num_tokens`.

After `allocate_slots`, `apply_partial_match` generates copy ops
(src sub-block → dst sub-block). The model runner executes these before
the forward pass.

### Eviction

All eviction is at big-block granularity. When a big block is evicted,
all R sub-blocks are removed from the prefix cache hash table.

## Current limitation: hybrid KV cache groups

Sub-block prefix caching is currently enabled only for a **single KV cache
group**.

Hybrid / multi-group models are intentionally gated off for now because
`runtime._copy_kv_cache(src_big, dst_big, num_tokens)` copies all KV cache
groups together. Partial big-block reuse needs a copy primitive that can target
one KV cache group independently.

### How hybrid support should be implemented

1. Keep the manager/scheduler contract group-aware:
   `KVCacheCopyOp` should continue to carry `group_id`.
2. Add a runtime copy API that targets exactly one KV cache group (or one set
   of backing tensors), e.g. a group-aware variant of `_copy_kv_cache`.
3. Update the model runner to batch copy ops by
   `(group_id, src_big_block_id, dst_big_block_id)` and dispatch them through
   that group-aware runtime API.
4. Re-enable multi-group eligibility only after the runner/runtime copy path is
   correct end-to-end and covered by integration tests.


# Interaction with Sliding-Window / Chunked-Local Attention

This section discusses how sub-block prefix cache v2 interacts with upstream KV cache
specs that produce a **null prefix** in their cache-hit result
(`SlidingWindowSpec`, `ChunkedLocalAttentionSpec`), the invariant it breaks,
why it breaks, and options for handling it.

## Notation

| Symbol           | Meaning                                                                                                                   |
|------------------|---------------------------------------------------------------------------------------------------------------------------|
| `S`              | `sub_block_size` (tokens per sub-block)                                                                                   |
| `R`              | `big_block_size / sub_block_size` (sub-blocks per big block)                                                              |
| `W`              | `sliding_window` (tokens), for sliding-window specs                                                                       |
| `chunk_size`     | `attention_chunk_size` (tokens), for chunked-local specs                                                                  |
| `sliding_contig` | `cdiv(W - 1, S)` — sub-blocks of consecutive hits needed for a sliding-window cache match                                 |
| `h_N`            | position-chained content hash for request position `N`                                                                    |
| `block_id`       | global sub-block id assigned by `BigBlockPool`; `block_id = B * R + off` where `B` is the big-block id and `off ∈ [0, R)` |
| `K`              | length of the null prefix returned by `find_longest_cache_hit`                                                            |
| `num_matched`    | length of the list returned by `find_longest_cache_hit` (nulls + hits)                                                    |
| `bb_X`, `bb_Y`   | placeholder big-block ids used in worked examples                                                                         |
| `null_block`     | the reserved sub-block at `block_id = 0` used as an out-of-window placeholder                                             |


## The null prefix

For full attention, `FullAttentionManager.find_longest_cache_hit` returns a
contiguous list of hit blocks, no nulls.

For sliding window and chunked local, the returned list has the shape
`[null * K, hit * N]`:

- **Sliding window.** The scan walks from right to left looking for
  `sliding_contig = cdiv(W-1, S)` consecutive hits. On match it trims the
  trailing tail (`del computed[i + sliding_contig:]`) but leaves the leading
  nulls from the initial `[null * max_num_blocks]` buffer untouched. Result:
  `K = i` leading nulls followed by the last `sliding_contig` hits.
- **Chunked local.** The list is initialized with `null * local_attention_start_block_idx`
  and then appends consecutive hits starting at that index, stopping at the
  first miss. Result: `K = local_attention_start_block_idx` leading nulls
  followed by a variable-length hit run.

The null prefix represents positions that lie outside the current attention
window: the kernel will never read KV from those positions (sliding window
masks them; chunked local starts a new chunk). Their block-table entries are
`null_block` placeholders.


## The position-offset invariant

`_resolve_big_block_consistency` (and by extension the rest of the manager's
cross-big-block replacement logic) assumes:

> A cached sub-block holding hash `h_N` has `block_id % R == N % R`.

In words: the N-th position of a request's block list is stored at
**sub-block offset `N % R`** of its containing big block.

This holds naturally under `BigBlockPool`'s allocation discipline. A new
request's first big block is claimed fresh and filled at offsets 0, 1, …,
R-1 in order; then the next big block from offset 0 again. So position N
always lands at offset `N % R` of some big block. `cache_blocks` hashes each
block with the position-chained hash `h_N`, and that hash is stored at a
block whose offset matches `N % R`. The invariant is the direct consequence
of contiguous allocation plus position-chained hashing.

`_resolve` uses the invariant in two places:

1. **Anchor-offset check.** For an R-group `[group_start .. group_start +
   group_size - 1]`, anchor on the last non-null sub-block at position
   `group_start + last_j`. Its hash is `h_{group_start + last_j}`. If the
   invariant holds, `last.block_id % R == last_j`. If not, something is
   inconsistent and the manager truncates defensively.
2. **Sibling replacement.** If another sub-block in the group has a
   different `big_id` than the anchor (multi-turn "same prefix cached into
   different big blocks"), `_resolve` replaces it with
   `all_blocks[target_big * R + j]` — i.e., the sibling at offset `j` of
   the anchor's big block. For the replacement to be valid, that sibling
   must hold hash `h_{group_start + j}`, which follows from the invariant.

If an entry in the cache ever violates the invariant, `_resolve`'s anchor
check (or replacement's hash check) fails and the defensive truncation path
fires. That entry becomes effectively unusable as a prefix-cache hit.


## The problem: mixed trailing + fresh allocation

"Mixed trailing" is a trailing R-group (`group_size < R`) that contains both
null-prefix positions and real hit positions. This occurs iff
`sliding_contig < num_matched % R` (similar condition for chunked local),
which in turn requires `W < big_block_size` (for sliding window) or
`chunk_size < big_block_size` (for chunked local). In configs where the
window/chunk is at least one big block, mixed trailing cannot arise and the
rest of this section does not apply.

### Worked example

Setup:

- `sub_block_size = 4`, `big_block_size = 16`, so `R = 4`.
- Single sliding-window group with `W = 5` tokens, so
  `sliding_contig = cdiv(4, 4) = 1`.

Warm request, 8 tokens (2 sub-blocks). `BigBlockPool` claims `bb_Y` and
allocates position 0 → `bb_Y off 0`, position 1 → `bb_Y off 1`.
`cache_blocks` caches:

- `h_0 → bb_Y*4 + 0` (offset 0, position 0 ✓)
- `h_1 → bb_Y*4 + 1` (offset 1, position 1 ✓)

Warm is freed. Hashes remain.

Test request, 12 tokens (3 sub-blocks). First 8 tokens match warm; last 4
are unique.

`find_longest_cache_hit` initializes `computed = [null, null]` (length
`(12-1)//4 = 2`). Scan from `i=1`: `h_1` hit, `num_contig = 1 >=
sliding_contig = 1`, match. `del computed[1+1:]` is a no-op. Returns
`[null, bb_Y*4+1]`. So `num_matched = 2`, one R-group, trailing,
`group_size = 2`, mixed: 1 null + 1 hit.

If `_resolve` accepts this as a partial match (`num_trailing = 2`):

1. Scheduler folds partial tokens into `num_new_computed_tokens = 0 + 8 = 8`
   and calls `allocate_slots` with `num_new_tokens = 4`,
   `new_computed_blocks = empty`.
2. Upstream `allocate_new_computed_blocks`:
   `num_skipped = max(0, 8 - 5 + 1) = 4 → num_skipped_blocks = 1`.
   `req_blocks` extended by `[null]`.
3. `allocate_new_blocks` needs `cdiv(12, 4) - 1 = 2` fresh sub-blocks.
   `BigBlockPool.get_new_blocks(2)` for a *new request* claims a fresh big
   block `bb_X` and allocates **starting at offset 0**: returns
   `[bb_X off 0, bb_X off 1]`.
4. `req_blocks` ends up as:

   | Position | Sub-block    | `block_id` | `block_id % R` |
   |----------|--------------|------------|----------------|
   | 0        | `null`       | 0          | 0              |
   | 1        | `bb_X off 0` | `bb_X*4+0` | 0              |
   | 2        | `bb_X off 1` | `bb_X*4+1` | 1              |

5. `apply_partial_match` emits two copy ops. The second is
   `(src = bb_Y*4+1, dst = bb_X*4+0)`: warm's position-1 KV data gets
   copied into `bb_X off 0`.
6. End-of-schedule `cache_blocks(req, 12)`. `num_cached_block = 1`,
   `num_full_blocks = 3`, so `bb_X off 0` and `bb_X off 1` get
   `block_hash = h_1` and `h_2` respectively.

The insertion `h_1 → bb_X off 0` violates the invariant: `bb_X off 0` has
`block_id % R = 0`, but `h_1`'s expected offset is `1 % 4 = 1`.

### Why it happens

The null prefix at position 0 shifted the position-to-offset correspondence
for the request, but `BigBlockPool` is position-unaware. It always allocates
fresh sub-blocks sequentially starting at offset 0 of a newly-claimed big
block. Position 1's fresh sub-block therefore lands at `bb_X off 0` rather
than the `bb_X off 1` the invariant expects.

`cache_blocks` itself is position-faithful — it assigns `h_N` to the block
at request position `N` regardless of that block's offset within its big
block — so the mismatch is exposed exactly as an invariant violation at
insertion time.

### What it costs

The polluted entry is never useful:

- A future request matching `h_1` may hit `bb_X*4+0` (or `bb_Y*4+1` — the
  hash table supports multiple blocks per hash). For the `bb_X*4+0` case,
  `_resolve`'s anchor check sees `block_id % R = 0, last_j = 1, 0 != 1`,
  logs a warning, and truncates.
- Within an R-group, `_resolve` cannot use the polluted entry as a sibling
  replacement either (its hash is at the wrong offset relative to its big
  block).

So the entry occupies space in the cache without ever resolving cleanly.
The warm-sourced `bb_Y*4+1` entry, if still present, continues to work.
This is cache pollution / performance loss, not a correctness bug: the
defensive branch keeps the manager internally consistent.


## Resolution: null-prefix-aware allocation in `BigBlockPool`

`BigBlockPool.get_new_blocks` starts the first big block claimed by a
request at offset ``first_block_offset`` (passed via
`BigBlockPool.request_context`) instead of 0.
`RBLNKVCacheManager.allocate_slots` computes it as the position of the
first fresh sub-block:

```
position = max(num_skipped_blocks, num_local_hit_blocks) + num_external_blocks
first_block_offset = position % R
```

where `num_skipped_blocks` is the null prefix length in sub-blocks
(`spec.get_num_skipped_tokens(total_computed) // sub_block_size`), and
`num_local_hit_blocks` is the length of the truncated hit list returned
by `RBLNKVCacheManager.get_computed_blocks`.  When upstream skips
`allocate_new_computed_blocks` entirely (no local hits and no external
tokens), `req_blocks` stays empty and `first_block_offset = 0`: position
0 → offset 0, so the invariant holds naturally.

Positions `[big_block_start .. first_block_offset - 1]` of the fresh big
block become dead memory -- the request never references them, they are
never hashed, and they return to the free queue with the big block once
the request frees its blocks.  Up to `R - 1` dead sub-blocks per request
with a non-R-aligned null prefix; bounded and typically small.

The guard in `_resolve_big_block_consistency` is gone -- mixed trailing
(null + hit in the same R-group) is accepted, and positions land at the
correct offsets so `cache_blocks` never inserts an invariant-violating
entry.  `apply_partial_match` skips null sources (nothing to copy for
out-of-window positions).

## References

- `vllm_rbln/v1/core/rbln_kv_cache_manager.py:_compute_first_block_offset`
  — offset computation.
- `vllm_rbln/v1/core/rbln_kv_cache_manager.py:BigBlockPool.get_new_blocks`
  — null-prefix-aware first claim.
- `vllm_rbln/v1/core/rbln_kv_cache_manager.py:_resolve_big_block_consistency`
  — mixed-trailing acceptance.
- `third_party/vllm/vllm/v1/core/single_type_kv_cache_manager.py:SlidingWindowManager.find_longest_cache_hit`
  — null-prefix construction.
- `third_party/vllm/vllm/v1/core/single_type_kv_cache_manager.py:ChunkedLocalAttentionManager.find_longest_cache_hit`
  — null-prefix construction.
