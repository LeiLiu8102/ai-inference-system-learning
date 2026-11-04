# 🔬 Code deep-dives (sglang)

Code-level stuff that came up while going through `flags.md` but is really about *how the system is built*, not about a specific flag. Organized by topic, cross-referenced from `flags.md` where relevant.

## Contents

- [1. KV cache: where data actually lives vs. where indices live](#1-kv-cache-where-data-actually-lives-vs-where-indices-live)
- [2. `ReqToTokenPool` — the per-request flat index table](#2-reqtotokenpool--the-per-request-flat-index-table)
- [3. The radix tree — same kind of indices, shared across requests](#3-the-radix-tree--same-kind-of-indices-shared-across-requests)
- [4. Decode-time retraction — exact check/evict/retract order](#4-decode-time-retraction--exact-checkevictretract-order)
- [5. CUDA graph capture batch sizes](#5-cuda-graph-capture-batch-sizes)
- [6. Prefill vs. decode scheduling — why chunked prefill stalls running decode](#6-prefill-vs-decode-scheduling--why-chunked-prefill-stalls-running-decode)
- [7. How SWA KV cache actually works (write vs. read, and eviction)](#7-how-swa-kv-cache-actually-works-write-vs-read-and-eviction)
- [8. The overlap scheduler: FutureMap, and why launch-before-read is safe](#8-the-overlap-scheduler--futuremap-and-why-launch-before-read-is-safe)
- [9. Dynamic chunking: why profiling one variable is enough](#9-dynamic-chunking-why-profiling-one-variable-is-enough)

---

## 1. KV cache: where data actually lives vs. where indices live

three separate structures, easy to conflate. the mental split that actually matches the code:

| structure | stores | keyed by | lifetime |
|---|---|---|---|
| **`MHATokenToKVPool`** (`memory_pool.py:2183`) | the actual K/V **vectors** | opaque physical slot number (`loc`) — no token id, no request id | whole server lifetime, fixed size |
| **`ReqToTokenPool`** (`memory_pool.py:375`) | physical slot **indices** (int32), not data | `(req_pool_idx, logical position)` | per-request, as long as it's in the running batch |
| **radix tree `TreeNode`** (`radix_cache.py:250`) | physical slot **indices** (int32), not data | actual token-id sequence (`RadixKey.token_ids`) | as long as the prefix is cached / not evicted |

the KV data tensor itself is dumb flat storage: `k_buffer`/`v_buffer` are lists of per-layer tensors shaped `(pool_size + page_size, head_num, head_dim)` (`memory_pool.py:2622-2630`), and every read/write just indexes by `loc` (`memory_pool.py:2884`). it has **zero awareness of which token or request owns a slot** — that association lives entirely in the other two structures.

so the "token_to_kv_pool" name is misleading if you read it as a key→value map. it's not a dictionary — `token_to_kv_pool_allocator.alloc(n)` is a plain free-list allocator (like `malloc`): give it a count, get back `n` free slot numbers, no identity attached.

---

## 2. `ReqToTokenPool` — the per-request flat index table

shape: `(max_running_requests+1, max_context_len)`, int32 (`memory_pool.py:387-409`). row 0 is a dummy padding row.

- **row** = `req.kv.req_pool_idx` — a running-batch slot id, handed out from a free-list on admission, returned to the free-list on finish/retraction (`memory_pool.py:418-459`)
- **column** = logical 0-indexed token position within that request's own sequence (0..seq_len-1)
- **value** = a physical slot index into `token_to_kv_pool`'s real K/V tensors — the exact integer `token_to_kv_pool_allocator.alloc(num_tokens)` returns (`allocation.py:152-159`), written in with `req_to_token_pool.write(...)` (`allocation.py:97-104` for prefill/extend, `allocation.py:663-665` for decode append)

it holds the request's **entire** history (prompt + generated so far), not just new tokens, because every decode step the attention backend re-reads the whole thing fresh: `req_to_token_pool.req_to_token[req_pool_indices, :seq_len]` becomes the page table handed to the attention kernel (`flashattention_backend.py:1190-1192`). that's the whole point of this table — O(1) flat array read on the hot path, no tree walk per step.

### why it's a real memory cost, not "just indices so it's free"

`max_context_len` isn't the actual sequence length in use — it's the **model's full derived max context length** (rope-scaled max position embeddings, so 32K/128K/256K+ for long-context models) (`model_config.py:1291-1329`, via `kv_cache_configurator.py:1692` etc: `max_context_len = model_config.context_len + extra_max_context_len`, where `extra_max_context_len` is a small spec-decoding pad, low tens). every request slot pre-allocates a full row sized for the *worst case*.

example: `max_running_requests=4096`, 128K-context model → `4097 × 131072 × 4 bytes ≈ 2 GB` for this one tensor. scales linearly with both dimensions.

**and it's not accounted for in the `mem_fraction_static` budget.** `rest_memory`/`max_total_num_tokens` (the KV cache token budget) is computed first, in `_profile_available_bytes` (`kv_cache_configurator.py:2958-3028`), purely from `available_gpu_memory - slack_gb - mm_reservation_gb`. `ReqToTokenPool`'s actual tensor is only allocated *afterward* in `_init_pools` — its byte size is never subtracted from that formula. so it silently competes with the activation-memory slack that `mem_fraction_static` is supposed to protect (see `flags.md` §1) — worse for long-context models + high `max_running_requests`.

on top of the memory cost, it's also a **structural ceiling**: fixed row count = `max_running_requests`, allocated once at startup. no free row → no new request admitted, independent of whether there's "enough memory" by any other measure.

---

## 3. The radix tree — same kind of indices, shared across requests

`TreeNode` (`radix_cache.py:250-271`):

```python
self.key: RadixKey = None               # RadixKey.token_ids: array[int] -- the actual token-id sequence for this node/edge
self.value: Optional[torch.Tensor] = None  # physical KV slot indices for those tokens -- same kind of int as req_to_token_pool's values
self.lock_ref = 0
self.last_access_time = time.monotonic()
```

key insight: `TreeNode.value` holds the **same kind of physical slot index** that `req_to_token_pool` holds, not a reference to the tensor, not a pointer to a node. it's a plain data copy in both directions:

- **cache hit → tree to request**: `path_device_indices(node)` walks the matched path, concatenates `node.value` tensors (`radix_cache.py:641-649`), and that flat array gets copied into the new request's `req_to_token_pool` row (`allocation.py:97-104`)
- **checkpoint → request to tree**: when a prefix is retained for future reuse, the physical indices are read straight out of the request's row (`radix_cache.py:460-462`) and inserted as a new node's `value`

so the KV **data** is written exactly once, by the attention layer during the forward pass, directly into `token_to_kv_pool`. nothing about checkpointing or cache-hit-reuse ever moves or recomputes that data — only the index bookkeeping gets duplicated between the two index structures that both point at it.

### why a running request's KV can't just be "freed" to make room

eviction (`RadixCache.evict()`, `radix_cache.py:552-580`) only considers `self.evictable_leaves`. `_update_leaf_status` (`radix_cache.py:790-803`) unconditionally strips any node with `lock_ref > 0` out of that set — eviction's LRU heap literally never sees it, not just deprioritizes it.

a running request's current KV path is continuously re-locked every step via `tree_cache.lock(...)` inside `checkpoint()` (`radix_cache.py:541-543`), because that data is future reads the request still needs for its own next forward pass. the lock is about **ownership of future work**, not about recency of access. the only way to drop the lock is `release_req` → `tree_cache.unlock(req.lock)` — i.e. retraction (see §4).

---

## 4. Decode-time retraction — exact check/evict/retract order

not caused by prefill failing — it's about the static KV **pool** (token-cell capacity) running out during decode, because output length is unknown at admission time (unlike prefill, which is bounded by known prompt length so admission control can just refuse up front).

cheapest-first order, confirmed in code:

1. `ScheduleBatch.check_decode_mem()` (`schedule_batch.py:3455-3472`) → `allocator.check_decode_capacity()` (`allocator/base.py:171-184`) → **always** calls `evict_to_free_tokens(tree_cache, num_tokens)` (`allocator/base.py:155-168`) first, which evicts unlocked/idle radix leaves via `tree_cache.evict_for_alloc(...)` before ever answering yes/no
2. only if still short on tokens after that → `update_running_batch` in `scheduler.py` (~line 4460-4488) calls `retract_decode()`
3. `retract_decode()` (`schedule_batch.py:3474-3533`) loops: pop the lowest-priority running request, call `release_req` → re-check `check_decode_mem()` (which retries eviction again) → repeat until enough room or no requests left to pop

the retracted request's KV is **discarded, not preserved**: `release_req` calls `release_kv_cache(req, tree_cache, checkpoint=False)` (`schedule_batch.py:2412`), and with `checkpoint=False`, `release_kv_cache` (`common.py:395-434`) skips the tree-insert step entirely and just frees the rows — comment in the code literally says *"release memory and don't insert into the tree because we need the space instantly"* (`schedule_batch.py:3510` area). so a retracted request has to **redo its prefill from scratch** when it's re-admitted — this is wasted compute + a latency spike, not a graceful eviction.

---

## 5. CUDA graph capture batch sizes

decode-mode CUDA graphs are captured for a fixed list of batch sizes, computed in `get_batch_sizes_to_capture` (`base_cuda_graph_runner.py:65-110`):

```python
capture_bs = list(get_exec().graph.cuda_graph_config.decode.bs)
num_max_requests = model_runner.req_to_token_pool.size   # == max_running_requests
...
capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]   # hard cap
```

so the largest captured decode batch size can never exceed `max_running_requests` (via `req_to_token_pool.size`).

at runtime, `can_run_graph()` (`decode_cuda_graph_runner.py:845-891`) checks `cuda_graph_bs <= self.max_bs`. if the actual running batch size ever exceeds the largest *captured* size, that step falls off graph replay entirely and `ModelRunner.forward` (`model_runner.py:1991-2019`) falls through to a live eager forward pass instead — a **discrete latency jump**, not a smooth degradation. some cookbook pages (DeepSeek-V4, MiniMax-M3.1) explicitly warn to keep `--cuda-graph-bs-decode`'s max ≥ `--max-running-requests` so every batch the scheduler can form actually gets a captured-graph replay.

---

## 6. Prefill vs. decode scheduling — why chunked prefill stalls running decode

`Scheduler.get_next_batch_to_run` (`scheduler.py:3889-4020`) submits **at most one batch per iteration**, and prefill is explicitly prioritized:

```python
if new_batch is not None:
    # Run prefill first if possible
    ret = new_batch
else:
    # Run decode (skip for prefill-only batches)
    if not running_batch.is_empty() and not running_batch.is_prefill_only:
        decode_batch = self.update_running_batch(running_batch)
        ...
```
(`scheduler.py:3987-3998`)

so whenever `get_new_batch_prefill` (`scheduler.py:4047`) succeeds in admitting a prefill or prefill-chunk, that forward pass **excludes** all currently-running decode requests for that round — decode only runs when there's no new prefill batch to admit. by default, nothing stops prefill from winning this check on every single iteration.

`enable_mixed_chunk` (`schedule.py:208-211`) is what allows decode tokens into the *same* forward pass as a prefill chunk: `self.is_mixed_chunk = chunked_prefill_size is not None and get_schedule().enable_mixed_chunk` (`scheduler.py:1374-1375`). when set, the currently-running decode requests (`running_bs` rows) get passed into the `PrefillAdder` as `num_mixed_decode_tokens` (`scheduler.py:4159-4160`), and after the chunk is built, decode rows are appended via `new_batch.mix_with_running(running_batch)` (`scheduler.py:4388-4391`). without the flag, this whole block is skipped (`scheduler.py:4406-4407`) and decode/prefill-chunk tokens never share a kernel call.

net effect: in default (non-mixed) mode, a larger `chunked_prefill_size` directly means a longer single forward pass during which every running decode request is **completely idle** — not slower, zero progress. `prefill_decode_interval`/`prefill_decode_interval_min_bs` (`schedule.py:56-66`) exist specifically to force N decode rounds between prefill admissions, because the default scheduler has no other brake on this.

**explicit confirmation of intent**, from sglang's own Ascend tuning doc (`docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx:746`):
> "Breaks large prefill computations into smaller, fixed-size chunks for better scheduling interleaving with decode batches. This prevents long prefill requests from blocking decode latency."

---

## 7. How SWA KV cache actually works (write vs. read, and eviction)

cross-referenced from `flags.md` §6. this is the part of sliding window attention (SWA) that's easy to get backwards — I did, twice.

### 7.1 the window only restricts *reads*, never *writes*

every token's K/V vector is a linear projection of that token's own hidden state entering the layer — it doesn't depend on which other positions a later attention step will read. so the act of *writing* a token's K/V into the cache is identical whether the layer is full attention or SWA. confirmed in `update_sliding_window_buffer` (`triton_backend.py:2845-2885`): all it does is compute a narrower *read* range —

```python
window_kv_lens = torch.minimum(seq_lens, torch.tensor(sliding_window_size))   # triton_backend.py:2869-2872
window_kv_start_idx = seq_lens - window_kv_lens                                # triton_backend.py:2879
```

— and hands that narrower `[window_kv_start_idx, seq_lens)` range to the attention kernel as the set of cached K/V to gather for this step's softmax. it's a view into the *same* underlying cache that full attention would read from in full; nothing about storing K/V is SWA-aware.

### 7.2 so prefix matching does NOT shrink to "just the last `W` tokens"

my (wrong) intuition: "if a SWA layer at position 51 with `W=50` only reads tokens 1..51, surely you only need to match the last 50 tokens of the prefix to reuse its cache — not all the way back to t0."

this breaks for two reasons:

1. **hybrid models** (the normal case — full + SWA layers interleaved) have full-attention layers mixed in. a full layer at an earlier point in the stack reads the *entire* history when computing its output at position *i* — that output becomes the input a later SWA layer's K/V projection is computed from. so a SWA layer's K/V can still carry information that traces back to t0, just indirectly, through an earlier full layer. two requests that only match the last 50 tokens but diverge before that could have genuinely different hidden states at position 51 even in a "SWA" layer, because the full layers upstream saw different history. matching has to start from the root (t0) — radix-tree matching for SWA layers is not special-cased, same `match_at` walk as full attention (`radix_cache.py:182-220`, same `page_aligned`/floor-to-`page_size` logic discussed in `flags.md`'s page_size section applies identically here).
2. **even in a hypothetical pure-SWA stack** (no full layers at all), stacking `L` SWA layers grows the effective receptive field with depth — like dilated-conv receptive field accumulation — so it's not even capped at exactly `W`, it's closer to `L * (W - 1) + 1`. "match the last `W` tokens" would still be insufficient.

the one place the code *does* truncate what it caches by window is the genuinely pure-SWA case, flagged explicitly in a comment: `# Pure-SWA trees never cache what the window already evicted.` (`radix_cache.py:514`). `RadixCache.checkpoint()` computes a `key_limit` from `req.kv.swa_evict_floor` and passes it into `_insert_cache` (`radix_cache.py:510-520`, `_insert_cache`'s `key_limit` param at `radix_cache.py:455-470`) so the tree simply never gets offered the dead prefix span to insert in the first place. for ordinary hybrid models this `key_limit` is `None` — full prefix gets inserted and matched normally.

### 7.3 what the window actually buys you: eviction eligibility, not matching looseness

once a request has decoded past position `t`, any token older than `t - W` is *structurally guaranteed* to never be read again **by that request's own future decode steps** — nothing about matching changes, but it becomes safe to reclaim that physical SWA slot *for that request's own private continuation*.

the catch (and the thing I got wrong before correcting it): that slot might not be private — it might still be a **shared, radix-tree-owned** span that some other, shorter-lived request could still match against (e.g. request B just started and only needs tokens 0..10, which are well within *its own* window even though request A, much further along, has long since slid past them). so a request is not free to evict purely based on its own window position.

`ReqKvInfo` (`schedule_batch.py:975-1024`) encodes exactly this split:

```python
cache_protected_len: int = 0   # [0, here): tree-owned (matched or inserted) — other reqs may still need it
swa_evict_floor: int = 0       # [0, here): never window-evicted (prefill-aware SWA safety floor)

def swa_dead_lo(self, page_size: int) -> int:
    # lowest SWA position *this request* may free itself: above the tree-owned
    # prefix AND above the eviction shield, page-aligned upward.
    lo = max(self.cache_protected_len, self.swa_evict_floor)
    ...
```
(`schedule_batch.py:982, 990, 1018-1024`)

i.e. a request's own "my window moved past this, I can free it" logic only ever applies **above** `cache_protected_len` — the part of its KV row the shared tree doesn't own. anything the tree still owns is left alone by this mechanism entirely; it only gets reclaimed later via the tree's own global eviction policy (`evict_for_alloc`, same LRU-style mechanism as the full-attention side, scoped to the SWA pool's own — much smaller — capacity, see `flags.md` §6's `swa_full_tokens_ratio`/`swa_prefix_tails`). `swa_evict_floor` itself is a separate prefill-time safety net: set to `req.extend_end` right after a prefill chunk for `prefill_aware_swa` models (`scheduler.py:4354-4356`), so freshly-prefilled tokens can't be window-evicted before the tree even gets a chance to register/checkpoint them.

so: **window position decides what's dead to you; the radix tree's ownership and its own eviction policy decide what's actually freed.** those are two separate gates, and conflating them is the bug I almost wrote into the notes.

---

## 8. The overlap scheduler: `FutureMap`, and why launch-before-read is safe

cross-referenced from `flags.md` §7 (`disable_overlap_schedule`).

### 8.1 the two event loops, side by side

`event_loop_normal` (`scheduler.py:2021-2053`) is the straightforward loop: launch the batch, then immediately call `process_batch_result` on it — which reads the GPU's sampled tokens back to the CPU to decide what the next batch should even contain (who finished, what's the new last token). No request B's scheduling can begin until request A's GPU work is both done *and* inspected.

`event_loop_overlap` (`scheduler.py:2056-2120`) restructures this around a one-iteration-deep `result_queue`:

```python
# Launch the current batch
if batch:
    batch_result = self.run_batch(batch)
    self._apply_war_barrier()
    self.result_queue.append((batch.copy(), batch_result))
...
# Process the last batch
if self.last_batch:
    if not disable_overlap_for_batch:
        pop_and_process()   # processes batch N-1's results, AFTER batch N was already launched
```
(`scheduler.py:2102-2115`)

so by the time the scheduler gets around to reading batch N-1's actual output tokens, batch N's forward pass has *already been launched* on the GPU. the CPU work for "what goes into batch N" never waited on batch N-1's results landing.

### 8.2 `FutureMap`: how batch N can be built without batch N-1's real output values

this only works because batch N's *launch* doesn't actually need batch N-1's token values on the CPU side. `FutureMap` (`overlap_utils.py:281-306`) is a small set of GPU-resident buffers indexed by `req_pool_idx` (stable per running-request slot, same indexing as `ReqToTokenPool` — see §2):

- **publish** (`overlap_utils.py:649`) — after a forward pass samples a token for a request, the kernel writes it directly into the request's `req_pool_idx` slot in `FutureMap`'s output buffer. this is a GPU-side write; nothing crosses to host.
- **resolve_forward_inputs** (`overlap_utils.py:113`) — when building the *next* forward's input tensor, instead of needing the CPU to already know "request R's next token is value V," it just builds a tensor of **indices** (which `req_pool_idx` each request occupies) and lets the next forward's embedding lookup gather straight from `FutureMap`'s buffer by index, GPU-side. the CPU only ever handles the *indices* (which are known immediately — they're just which requests are in the batch), never the *values* (which are still in flight on the GPU).

this is also why `enable_skip_finishing_decode = True` gets set specifically inside `event_loop_overlap` (`scheduler.py:2058`): whether a request hit EOS is itself a value that only exists on the GPU until the lagged `pop_and_process()` reads it back, so the scheduler has to tolerate keeping an already-finished request in the running batch for one extra (wasted but harmless) step.

### 8.3 the synchronization still isn't free — and isn't uniform across hardware

the publish happens-before-resolve ordering still needs an actual GPU-side ordering primitive — a CUDA event — not just "GPU buffers happen to work out". `overlap_utils.py:600-612`:

```python
if self.publish_ready is not None and stream_ordered:
    self._publish_fresh = False
elif self.publish_ready is not None:
    ...
    if _is_hip:
        # Temporary workaround: Event.wait() regresses TPOT on AMD MI355.
        self.publish_ready.synchronize()
    else:
        self.publish_ready.wait()
```

`.wait()` is a pure stream-to-stream wait (the consuming stream waits on the event without blocking the CPU) — the intended fast path. `.synchronize()` blocks the CPU until the event fires — normally the *slower* option, used here as a deliberate workaround because `.wait()` measured worse on AMD MI355. a reminder that "overlap scheduling is strictly faster" is a generalization that can flip on specific hardware.

### 8.4 overlap is a per-batch decision, not a global on/off switch

even with `disable_overlap_schedule=False`, `is_disable_overlap_for_batch` (`scheduler.py:2131-2151`) can force the non-overlapped path for a specific pair of batches — concretely, two back-to-back prefill/extend batches, gated behind `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP`. the comment in the code states the tradeoff directly: this protects the first prefill batch's TTFT (no lagged processing delaying when its result is actually read) at a small cost to aggregate throughput. so "overlap enabled" doesn't mean every single iteration overlaps — the scheduler opts out per batch-pair when it judges the latency cost isn't worth it.

---

## 9. Dynamic chunking: why profiling one variable is enough

cross-referenced from `flags.md` §9 (`enable_dynamic_chunking`). prefill time for one chunk genuinely depends on *two* numbers — the chunk's own size (`extend_len`) and how much history already precedes it (`prefix_len`/`history_len`). `DynamicChunkSizer` (`scheduler_components/dynamic_chunk_sizer.py`) only ever profiles *one* variable, `l`. this section is about why that's not a missing dimension — it's a deliberate encoding of both.

### 9.1 what `l` actually is during profiling

`_profile_prefill_latency` (`dynamic_chunk_sizer.py:133-264`) builds synthetic requests that are each prefilled **from scratch, in a single forward call** — `req.init_next_round_input(self.tree_cache)` on a fresh `Req` with no matched prefix, `extend_end = len(input_ids)`. so for sample `i`, `seq_lens[i] = l` is simultaneously "this chunk's size" *and* "the cumulative length so far" — the two numbers coincide only because `prefix_len = 0` for every sample. `f(l)` is fit as a cumulative, from-zero cost curve: "cost of prefilling a brand-new sequence of total length `l` in one shot," not "cost of a chunk of size `l`" in the general sense.

### 9.2 why a from-zero cumulative curve is enough to derive any chunk-with-prefix cost

causal attention makes this exact, not approximate: query position `i`'s attention cost only depends on keys at positions `≤ i` — never on anything after it, and never on whether the sequence was computed in one call or several. so the total attention FLOPs for processing tokens `1..L+x` is identical whether you:

- do it in one call (what `f(L+x)` measures), or
- do `1..L` in one call, then `L+1..L+x` as a second call reading `L` tokens of cache as prefix

both decompose to `Σ_{i=1}^{L} cost(i) + Σ_{i=L+1}^{L+x} cost(i)` — the *sum* doesn't care where you cut it. so:

```
f(L+x) - f(L)  ==  the cost of extending an already-L-long sequence by x more tokens
```

this is why `predict_next_chunk_size` (`dynamic_chunk_sizer.py:351-420`) never evaluates `f` at a bare chunk size — it only ever evaluates it at two *cumulative* positions and takes the difference:

```python
# f(L+x) - f(L) = T expands to a*x^2 + (2aL + b)*x - T = 0
B = 2 * self.quadratic_coeff_a * history_len + self.linear_coeff_b   # dynamic_chunk_sizer.py:370
```

`history_len` (passed in from `scheduler.py:4139`, `self.chunked_req.prefix_len`) is always the *cumulative* length processed so far — never the chunk's own size. the chunk size `x` is the unknown being solved for: the gap between two points on the cumulative curve whose heights differ by exactly `target_latency`.

### 9.3 the one thing this hides: per-call fixed overhead doesn't compound

`f(l) = a·l² + b·l + c` — the constant `c` (kernel-launch/Python scheduling overhead for one forward call) cancels out of every difference (`f(L+x) - f(L)`, and `target_latency = f(base) - f(0)`). that's an implicit assumption: splitting a sequence into more chunks is assumed to add essentially nothing beyond the attention/MLP cost captured by `a·l² + b·l` — the fixed per-call overhead `c` is charged once in the model, not once per actual chunk. in reality each additional chunk really does pay its own kernel-launch/scheduling overhead, so the model slightly undercounts cost as the number of chunks grows; this is accepted because `c` is small relative to the `O(l²)` attention term the model is actually trying to track.
