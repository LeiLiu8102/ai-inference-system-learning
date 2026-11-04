# 🚩 Flags in `python/sglang/srt/arg_groups/fields/schedule.py`

going through these one by one, writing down my own understanding (updated after discussing w/ claude)

deeper code-level stuff (KV cache internals, retraction mechanics, cuda graph capture) got split out into [code-deep-dive.md](code-deep-dive.md) so this file stays flag-focused.

metric vocabulary (TTFT/TPOT/throughput/goodput/MFU/...) is in [metrics.md](metrics.md).

## Checklist

- [x] `mem_fraction_static`
- [x] `max_running_requests`
- [ ] `max_queued_requests`
- [ ] kv_cache related *(no single flag — see [§3](#3-kv_cache-related----turns-out-theres-no-single-dedicated-flag))*
- [x] `chunked_prefill_size` / `max_prefill_tokens`
- [x] `prefill_decode_interval` / `prefill_decode_interval_min_bs`
- [x] `enable_dynamic_chunking`
- [ ] `prefill_max_requests`
- [x] `max_total_tokens`
- [x] `schedule_policy`
- [x] `page_size` / `c128_page_size`
- [x] `disable_hybrid_swa_memory` / `swa_full_tokens_ratio` / `swa_prefix_tails`
- [ ] `prefill_only_disable_kv_cache`
- [ ] `disable_chunked_prefix_cache`
- [x] `disable_overlap_schedule`
- [ ] `num_continuous_decode_steps`
- [ ] `scheduler_recv_interval`
- [ ] `enable_mixed_chunk`
- [ ] `mamba_full_memory_ratio` / `max_mamba_cache_size`
- [ ] `enable_prefill_delayer` + `prefill_delayer_*`
- [ ] `min_free_slots_delay`

---

## 1. `mem_fraction_static` ✅

> memory used for **static allocation**: model weights + KV cache

### 🏋️ Model weights — 3 major sources, large → small: MLP, attention, LM_head

| source | size | notes |
|---|---|---|
| **MLP** | `∝ n_layer * C²` | **dominant** term — `intermediate_size` is usually ~2.7–4x `C` |
| **attention: qkv_proj** | `∝ C * (2*n_kv_head + n_q_head) * head_size` | falls back to `3C²` when `n_kv_head = n_q_head` (MHA) |
| **attention: c_proj (o_proj)** | `C²` always | **not** reduced by GQA/MQA shrinking `n_kv_head` |
| **RMSNorm** | `~2C` / layer | negligible |
| **LM_head** | `(V, C)` | |

- with TP, attention + LM_head weights are sharded per GPU (`n_q_head_local` / `n_kv_head_local` fraction), but summed across the whole TP group it's still `∝ n_layer * C²` — **not related to batch size / seq len**

### 📦 KV cache

```
total KV cache size = 2 * n_tokens * n_kv_heads * head_size * n_layer   (x dtype bytes)
```

- larger KV cache → can cache more tokens → better prefix cache hit rate in prefill → less tokens need to be prefilled → **TTFT reduced**
- when KV cache is full → can't write new cache → evict leaf node, **LRU rule**
  - ✅ confirmed in code: `radix_cache.py` `evict()`, default policy = LRU on `last_access_time`, pluggable via `--radix-eviction-policy` (lfu/fifo/mru/etc)
- once full, no more TTFT improvement from caching (hit rate caps out)

### ⚠️ What "`mem_fraction_static` too high" actually risks

actual formula (`kv_cache_configurator.py`):

```
slack_gb    = pre_model_load_memory * (1 - mem_fraction_static)
              # pre_model_load_memory = free mem measured BEFORE weights loaded
rest_memory = available_gpu_memory - slack_gb - mm_reservation_gb
              # available_gpu_memory = free mem AFTER weights loaded
              # rest_memory = the KV budget

# simplifies to:
weights + KV budget = pre_model_load_memory * mem_fraction_static
```

KV pool greedily fills whatever's left (`max_total_num_tokens = available_bytes // per_token_cell_size`) — weights use their fixed size, KV eats the rest.

> **raising `mem_fraction_static` → bigger KV pool → tends to *raise* the auto-estimated `max_running_requests` cap, not lower it.**

The **real** risk of setting it too high: not enough slack left over for transient/activation memory of a forward pass (see below) → **raw CUDA OOM crash risk during warmup / CUDA graph capture** — not a graceful "fewer requests" degradation.

- 🔧 there *is* an opt-in flag that does the graceful version: `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING` (default off) — measures real peak mem **after** CUDA graph capture, then backs the KV pool + shrinks `max_running_requests` to fit. just not the default path.

> **side note:** `mem_fraction_static` is **not** "fraction of total GPU memory" — it's fraction of `pre_model_load_memory` (free mem snapshot right before weight loading starts). these differ if something already ate GPU memory before that snapshot (colocated draft model, CUDA context overhead, disaggregated P/D setups, etc) — so the same `mem_fraction_static` value = different absolute GB depending on what else is on the card.

### 💨 Transient / activation memory (why too-high `mem_fraction_static` can actually OOM)

intermediate tensors that only exist during **one forward call**, freed/reused right after — NOT in the static weight or KV tensors:

- MLP intermediate projection output `(n_tokens_in_batch, intermediate_size)` — biggest one
- attention score/softmax buffers (if backend doesn't fuse, non-flash path)
- prefill logits tensor `(n_tokens, vocab_size)`
- residual stream copies, RoPE buffers, norm scratch

size scales with **n_tokens in that one forward call** → driven by `chunked_prefill_size` / `max_prefill_tokens`, not by `n_layer` (buffers get reused across layers) and not by KV pool size.

peak usually hit during **CUDA graph capture** (first time real forward passes at various batch sizes actually run) — this is why an OOM from too-high `mem_fraction_static` tends to show up at warmup/capture time specifically.

### 🔁 Decode-time retraction — separate mechanism, don't confuse with eviction above

**not** caused by "prefill failing". it's about the static KV **pool** (token-cell capacity) running out — unrelated to per-step transient/activation memory.

- every decode step, ALL running requests extend their KV by 1 token simultaneously (continuous batching) → pool occupancy only grows during decode, never shrinks on its own
- why this happens: output length is unknown at admission time. prefill is bounded/predictable (prompt length known up front, so admission control can just refuse before starting). decode has no such foresight — a request admitted when the pool had room can still be generating when 50 more requests pile in behind it.

check order, **cheapest first** (confirmed in code):

1. `ScheduleBatch.check_decode_mem()` → `allocator.check_decode_capacity()` → **always** tries `tree_cache` eviction first (LRU over unlocked/idle radix leaves) before answering yes/no
2. only if still short → scheduler calls `retract_decode()` — pauses/evicts lowest-priority **running** requests, re-checking eviction after every pop

---

## 2. `max_running_requests` ✅

> hard cap on how many requests can be in the running (decode) batch at the same time

### why we need this knob — resources gated by it

| resource | why it scales with `max_running_requests` |
|---|---|
| **KV cache occupancy** | every running request's full KV history has to stay resident in the pool until it's done decoding — more concurrent requests = more KV pool occupied |
| **transient/activation memory per decode step** | decode batch size ≈ `max_running_requests` (~1 token/request/step) → activation buffer size scales with it directly |
| **tokenizer/detokenizer, request bookkeeping** | generally cheap, not usually the bottleneck |
| **`ReqToTokenPool` size** *(easy to miss)* | a **fixed-size** tensor `(max_running_requests+1, max_context_len)` allocated once at startup — a hard structural ceiling on concurrency, independent of actual memory pressure |
| **CUDA graph capture coverage** *(easy to miss)* | captured decode batch sizes are capped at `req_to_token_pool.size`, i.e. `max_running_requests` — this caps which batch sizes get fast graph replay |

### 🗂️ `ReqToTokenPool` isn't "just indices, so it's free" — it's a real and *unbudgeted* memory cost

my assumption was: it only stores int32 physical-slot indices per token (not KV data itself), so it should be cheap enough to make arbitrarily large. wrong — the catch is the column dimension.

- shape = `(max_running_requests+1, max_context_len)`, and `max_context_len` is the **model's full max context length** (rope-scaled max position embeddings — 32K/128K/256K+ for long-context models), not the actual sequence length in use. every request slot pre-allocates a full row sized for the *worst case*, whether or not that request ever gets that long.
- example: `max_running_requests=4096`, 128K-context model → `4097 × 131072 × 4 bytes ≈ 2 GB` for this one int32 tensor. doubling either dimension doubles it.
- and it's **not accounted for** in the `mem_fraction_static` budget: `rest_memory`/`max_total_num_tokens` (the KV cache size) is computed first, purely from `available_gpu_memory - slack_gb - mm_reservation_gb` — `ReqToTokenPool`'s own tensor is only allocated *afterward*, in `_init_pools`, with its byte size never subtracted from that formula.

> so raising `max_running_requests` to dodge the structural row-count ceiling directly makes this *unbudgeted* cost worse — it silently eats into the same activation-memory slack that `mem_fraction_static` is supposed to protect (see §1), especially for long-context models.

### 📈 the TTFT / TPOT curve as you raise it — not a smooth "both get smaller, then plateau"

my first pass ("bigger batch → both TTFT and TPOT get smaller, then plateaus from FLOPs saturation, then retraction") had the right instinct but the wrong mechanism/shape. corrected:

1. **low concurrency (memory-bandwidth-bound decode)**: TPOT stays roughly **flat** — it doesn't shrink. each decode step reads the same weights from HBM regardless of batch size, so extra concurrent requests are close to free. throughput (tokens/sec) scales up almost linearly instead.
2. **TTFT improving here is mostly a queueing-delay effect, not compute getting faster**: with a low cap, a new request can't even start until a running one frees a slot, so *observed* TTFT is inflated by queueing. raising the cap removes that wait — the actual prefill compute time per chunk doesn't change.
3. **compute-bound region**: once batch size is big enough that FLOPs (not bandwidth) dominate, TPOT genuinely starts **rising**, not just plateauing.
4. **a sharp, discrete cliff — not a smooth curve — at the CUDA graph boundary**: if the running batch size ever exceeds the largest *captured* graph batch size, that step falls off graph replay entirely and runs eager → a latency jump, not gradual degradation. some cookbook pages explicitly warn to keep `--cuda-graph-bs-decode`'s max ≥ `--max-running-requests` to avoid this.
5. **retraction, once the KV pool genuinely can't hold everyone**: costlier than "some requests get evicted" sounds — `retract_decode` discards the retracted request's KV entirely (`checkpoint=False`, not reinserted into the tree), so that request has to **redo its prefill from scratch** when re-admitted. wasted compute + a latency spike, not a graceful dip.

> real shape: **flat TPOT + falling (queueing-driven) TTFT** → **rising TPOT** (compute-bound) → **discrete jump** at the CUDA-graph ceiling if `max_running_requests` exceeds captured batch sizes → **retraction thrashing** (wasted re-prefill work) once the KV pool is the true bottleneck.

---

## 3. `kv_cache` related — turns out there's no single dedicated flag

what I was actually thinking of maps to a few different flags:

| flag | what it does |
|---|---|
| `max_total_tokens` | see ✅ below |
| `page_size` | tokens per KV cache page |
| `disable_hybrid_swa_memory` / `swa_full_tokens_ratio` | hybrid sliding-window + full-attention KV pool split |
| `--radix-eviction-policy` *(lives in `memory.py`, not `schedule.py`)* | default `lru`, also lfu/fifo/mru/filo/priority/tlru/slru |
| `retraction_policy` | `"length"` (default, retracts short-output/long-input reqs first) vs `"priority"` |

*(rest haven't gotten a full pass yet)*

### `max_total_tokens` ✅ — basically a manual clamp on top of §1's math

same "memory pool" as §1: the KV cache data pool (`token_to_kv_pool`), not `req_to_token_pool`. no new mechanism here — `_profile_available_bytes` from §1 always runs first and computes the real memory-derived `token_capacity`; `max_total_tokens` is then applied as `token_capacity = min(token_capacity, max_total_tokens)` — a **ceiling you can only lower, never raise** past what memory actually allows (setting it higher than the profiled value just logs a warning and gets ignored).

why use this instead of just lowering `mem_fraction_static` to shrink the KV cache for a test: `mem_fraction_static` is indirect (depends on `pre_model_load_memory`, which varies by GPU/model/what else is on the card — not reproducible) and conflates two things at once (shrinking it also *grows* the activation-memory slack from §1). `max_total_tokens` is an exact, portable token count applied after all of that's settled, so it only touches KV size — a cleaner single-variable knob for dev/debug, matching the field's own help text.

### 🗺️ architecture: how one request's tokens actually get into the KV cache + radix tree ✅

four separate objects, each with its own index space — the thing that confused me was treating any two of them as "the same array":

| object | file | what it stores | index space |
|---|---|---|---|
| `KVCache` (e.g. `MHATokenToKVPool`) | `memory_pool.py:2004` / `:2183` | the actual K/V values | flat **token slot** → `(layer, head, head_dim)` tensor |
| `PagedTokenToKVPoolAllocator` | `allocator/paged.py:136` | free-page freelist | hands out **slot indices** into the `KVCache` above |
| `ReqToTokenPool` | `memory_pool.py:375` | per-request token→slot map | `(req_pool_idx, position in this request)` → **slot index** (into `KVCache`) |
| `RadixCache` / `TreeNode` | `radix_cache.py:250` | shared-prefix cache | `token_ids` (key) → **slot indices** (value), same numbering as `KVCache` |

**1. the pool itself** — `KVCache.size` (`memory_pool.py:2024`) = `max_total_num_tokens` (§1's budget). per-layer buffer shape (`memory_pool.py:2566`):
```
[size + page_size, head_num, head_dim]      # +1 page reserved for padding/dummy-token writes, real slots start at index 1
```
one flat slot space shared by **every** request and **every** layer — not per-request.

**2. allocator hands out slots for new tokens** — `PagedTokenToKVPoolAllocator.alloc_extend()` (`allocator/paged.py:204`), called from `alloc_for_extend` (`allocation.py:374`). page math, via `get_num_new_pages` (`utils/common.py:4835`):
```
num_new_pages = ceil(seq_len / page_size) - ceil(prefix_len / page_size)   # NOT ceil(new_tokens/page_size) in general
```
only reduces to `ceil(new_tokens/page_size)` when `prefix_len` is already page-aligned (always true for anything that came out of the radix cache — see point 4). returns a flat `out_cache_loc` tensor: one `KVCache` slot index per new token.

**3. `ReqToTokenPool` — the translation table between "request's own token position" and "KVCache slot"** ✅ confirmed in code, full write path:
```
req_to_token = torch.zeros((max_running_requests+1, max_context_len), dtype=int32)   # memory_pool.py:405
```
`req_to_token[req_pool_idx, pos]` = which `KVCache` slot holds token `pos` of that request. **not** the KV data itself — just int32 indices (but see §2's note: this tensor is itself a real, unbudgeted memory cost at long `max_context_len`).

written in two pieces per prefill/extend, via `write_cache_indices` (`allocation.py:56`):
```python
req_to_token_pool.write((req_idx, slice(0, prefix_len)), prefix_tensors[i])             # allocation.py:97 — copied from the radix-tree-matched prefix's existing slots
req_to_token_pool.write((req_idx, slice(prefix_len, seq_len)), out_cache_loc[pt:pt+extend_len])  # allocation.py:101 — newly allocated slots from step 2
```
decode steps append one column at a time, all running requests in one call: `batch.req_to_token_pool.write((batch.req_pool_indices, locs), out_cache_loc)` (`allocation.py:663`).

**4. radix tree insert reads the row back out** — `_insert_cache` (`radix_cache.py:450`):
```python
kv_indices = req_to_token_pool.req_to_token[req.kv.req_pool_idx, :len(token_ids)]   # pull the whole token->slot row
values = kv_indices[:key_len].to(torch.int64, copy=True)
self.insert(InsertParams(key=radix_key, value=values, ...))                         # becomes TreeNode.value
```
`TreeNode.key` = `RadixKey.token_ids` (actual token ids), `TreeNode.value` = parallel tensor of `KVCache` slot indices — same length, same slot numbering as step 1.

**node splitting is prefix-mismatch-driven, not a fixed page-size chunking scheme** — this was my main misconception. `RadixKey.match()` (`radix_cache.py:220`) finds the longest shared prefix between the inserted sequence and existing tree content, then **floors** it to a multiple of `page_size`:
```
matched = (matched_tokens // page_size) * page_size    # floor — opposite direction from step 2's ceil
```
if `matched < len(existing_node.key)`, `_split_node` (`radix_cache.py:677`) cuts the existing node at that point. so node boundaries come from **where sequences actually diverge relative to what's already in the tree** — `page_size` only forces those divergence points to land on page boundaries (so a shared prefix never ends mid-page, since the tail of a partial page isn't safely shareable); it does not pre-chunk every sequence into page-sized nodes. with `page_size == 1` this constraint is vacuous and splits can happen at any token.

> **gap in my understanding, now fixed: sharing granularity is a whole page, not "match up to the mismatch point."** a mismatch *inside* a page means **zero** sharing for that entire page — not partial credit for however many tokens at the front still matched. this isn't a rounding detail, it's enforced structurally, one layer *before* `match()` even runs: child selection walks a dict keyed by `RadixKey.child_key()` (`radix_cache.py:222`), which packs the **whole `page_size`-token page** into one tuple used as the dict key (`radix_cache.py:655,658` — `child_key = key.child_key(page_size)`; `child_key in node.children.keys()`). tuple equality is all-or-nothing, so if even one token inside that page differs, the lookup misses entirely and that child is never entered — `match()`'s floor-division never gets a chance to find "10 out of 15 tokens matched." the new sequence falls through to building a **brand-new sibling node from scratch**, recomputing KV for the *whole* page, including the tokens that were actually identical.
> — `match()`'s floor-to-page-size only matters *after* a child has already been entered (i.e. its first page matched exactly), to find where a *later* page within that node diverges. it's never what decides whether the *first* page of a candidate child is shared at all.
> — practical implication: bigger `page_size` → larger "all-or-nothing" unit → one differing token early in a long shared conversation can silently cost a full page's worth of wasted recompute that smaller `page_size` would have still partially cached.

**full pipeline for one request's extend step:**
```
PagedTokenToKVPoolAllocator.alloc_extend()
  → out_cache_loc (new tokens' KVCache slots)
write_cache_indices()
  → req_to_token[req_pool_idx, :] = [prefix slots (from matched tree node)] + [out_cache_loc]
request/chunk finishes
  → RadixCache._insert_cache() reads req_to_token[req_pool_idx, :len] back out
  → inserted as TreeNode.value, split point chosen by prefix match (floored to page_size), not by a fixed page grid
```

---

## 4. `chunked_prefill_size` / `max_prefill_tokens` ✅

> `chunked_prefill_size`: max tokens in one prefill chunk. `-1` disables chunked prefill — a long prompt otherwise gets split into pieces processed over several scheduler iterations instead of one giant forward pass.

### why we chunk — re-ranked from my first guess

my first instinct was "kernels have a batch-size limit, optimized for certain sizes" — not really the driving reason (kernels generally scale fine with token count). the two real reasons, in order:

1. **bound per-step transient/activation memory** (same mechanism as §1) — bigger chunk = more tokens through one forward call = bigger activation buffers = more OOM risk if `mem_fraction_static` leaves too little slack.
2. **(the actual #1 reason) stop a long prefill from completely starving already-running decode requests.** confirmed in sglang's own tuning docs: *"Breaks large prefill computations into smaller, fixed-size chunks for better scheduling interleaving with decode batches. This prevents long prefill requests from blocking decode latency."*

### the mechanism — default mode runs prefill and decode as mutually exclusive batches

`Scheduler.get_next_batch_to_run` builds **at most one batch per iteration**, and prefill always wins the priority check ("run prefill first if possible"). so by default, **every currently-running decode request sits fully idle (zero tokens generated) for the entire duration of a prefill-chunk round.** `--enable-mixed-chunk` (separate checklist item) is the opt-in that instead bundles decode tokens into the *same* forward pass as the chunk, so decode isn't fully blocked — but that combined step now costs more. `prefill_decode_interval`/`prefill_decode_interval_min_bs` (separate checklist items) exist specifically to force N decode rounds between prefill admissions, because nothing in the default scheduler otherwise stops prefill from being scheduled every single iteration.

### what happens as you increase `chunked_prefill_size` from 1 — corrected

- **"larger batch size in decode step" is a conflation** — `chunked_prefill_size` doesn't touch decode batch size at all, that's `max_running_requests`'s job (§2). the two are orthogonal; prefill chunks and decode batches don't even run together by default (see above).
- **TTFT for the prefilling request does drop early on, but the mechanism is the MFU/roofline curve ([metrics.md](metrics.md)), not "fewer queueing requests"**: at tiny chunk sizes, a prefill step is bandwidth-bound just like low-batch decode (pays almost the full HBM weight-read cost for very little compute), so growing the chunk is nearly free — fewer total chunks/rounds needed to clear one prompt, less per-step overhead amortized per useful token.
- **TPOT impact isn't "monotonically worse" — mean and tail move differently.** corrected:

| chunk size | TTFT (prefilling request) | aggregate/avg TPOT (other running requests) | tail/worst-case TPOT (other running requests) |
|---|---|---|---|
| small → growing | drops (fewer rounds, bandwidth-bound, nearly free) | **improves** (less total overhead accumulated) | stays low (many small, cheap interruptions) |
| hits compute-bound | plateaus | **plateaus at a floor** (total compute work is fixed) | **starts rising** (each chunk now takes real time, one unlucky request eats the whole thing) |

see [metrics.md](metrics.md) for **goodput** — this is exactly a raw-prefill-throughput-vs-decode-tail-latency tradeoff, not a throughput-vs-average-TPOT one.

### related flags

- `max_prefill_tokens`: hard cap (default `16384`), "real bound is max of this and model's max context length"
- `prefill_max_requests`: cap on # of requests packed into one prefill batch

---

## 5. `schedule_policy` ✅

| dimension | governed by |
|---|---|
| prefill vs. decode (which phase runs this round) | **not** `schedule_policy` — see §4's "run prefill first if possible" |
| within-prefill, request vs. request | `schedule_policy` — its only job |
| within-decode, request vs. request | doesn't exist (all running reqs decode together every step); eviction-under-pressure order is `retraction_policy` instead, a separate flag |

| policy | one-sentence meaning |
|---|---|
| `fcfs` | first come first served, arrival order |
| `lpm` | longest prefix match — sorts by live matched-length against the current radix cache, maximizing hit rate |
| `lof` | longest output first — sorts by client-requested `max_new_tokens` (the only forward-looking length signal available, since true output length is unknown) |
| `shortest-prefill-first` | SJF on uncached prefill work (prompt + output-so-far − matched prefix), minimizes average queueing delay; experimental, requires prefix caching |
| `hrrn` | highest response ratio next — `1 + waited_tokens/uncached_len`, ages out long-prompt starvation under LPM/SJF-style policies |
| `dfs-weight` | tree-topology-aware ordering from the radix cache itself (groups by shared branch), not just scalar prefix length like `lpm` |
| `routing-key` | sticky routing by an explicit client-supplied key, prioritizing keys with already-running instances |
| `priority` | **not actually functional** as a `schedule_policy` value — passing it literally errors at startup; real priority scheduling is `--enable-priority-scheduling` layered on `fcfs` or `lof` |

---

## 6. `disable_hybrid_swa_memory` / `swa_full_tokens_ratio` / `swa_prefix_tails` ✅

> only matters for hybrid models that mix full-attention layers with **sliding window attention (SWA)** layers (Gemma2/3, gpt-oss-style, DeepSeek-V4, ...)

**SWA**: a per-layer restriction — computing attention at position `i`, only look back at the last `W` tokens (`sliding_window_size`), not the whole history. models interleave a few full-attention layers with many SWA layers to save compute/memory without losing too much quality.

### why these flags exist — SWA layers need way less KV memory per request

- full-attention layer: KV cache need grows **linearly** with how long the request has gotten — has to keep everything back to t0.
- SWA layer: caps out at `W` tokens per request no matter how long the conversation gets — anything further back is structurally guaranteed to never be read by that layer again.

sizing both layer types' pools the same way wastes a lot of memory on the SWA side, so sglang splits them into two independently-sized pools:

| flag | what it controls |
|---|---|
| `swa_full_tokens_ratio` (fallback `0.8`; DeepSeek-V4 overrides to `0.1`, `pool_configurator.py:1042`) | SWA pool capacity as a fraction of the full pool's: `swa_tokens = align_page_size(full_tokens * ratio)` (`pool_configurator.py:876-878`) |
| `swa_prefix_tails` | alternate sizing mode for DeepSeek-V4-family + radix cache (`SWARequestCapPoolConfigurator`): size the SWA pool off `max_running_requests` live windows, plus N extra "tails" (one window + one page each) kept around so shared prefixes stay reusable instead of getting evicted the instant they're generated. default `4 * max_running_requests` per attn-DP rank; `0` when radix cache is disabled (nothing to reuse) |
| `disable_hybrid_swa_memory` | escape hatch — turns off the split, SWA layers get sized exactly like full layers (simpler, wastes memory). forced on for some model families via model-specific overrides (Gemma2/Gemma3, OLMo2, ExaOne) |

### the part that actually confused me: does a smaller window mean *looser* prefix matching?

my first guess: "if SWA only looks back `W` tokens, surely you don't need to match the *whole* prefix from t0 to reuse cache — just the last `W` tokens before the current position?" — **wrong**, and worth being precise about why. full writeup in [code-deep-dive.md §7](code-deep-dive.md#7-how-swa-kv-cache-actually-works-write-vs-read-and-eviction).

short version: the window only restricts which cached K/V get *read* during attention; every token's K/V still gets *written* once, the same way, regardless of window. and because attention is causal + the window only looks backward, an exact-match prefix from t0 already guarantees identical K/V at every position in every layer (SWA or not) — so radix-tree matching for SWA layers works exactly like full attention, always from the root. the window buys you a **memory** optimization (old entries outside every possible future window are safe to evict), not a looser matching rule — and even that eviction has to respect whether the radix tree still shares that span with other requests (see the deep dive).

---

## 7. `disable_overlap_schedule` ✅

> flips between two different scheduler event loops: `event_loop_normal` vs `event_loop_overlap` (the default)

### the difference: when does the CPU build "what's next" relative to GPU compute

| | `event_loop_normal` (`disable_overlap_schedule=True`) | `event_loop_overlap` (default) |
|---|---|---|
| ordering | `run_batch()` → **block, read GPU results back** → decide next batch | launch batch N+1's forward → process batch N's results **one iteration late**, off a `result_queue` |
| CPU idle time | scheduling for step N+1 can't start until step N's output tokens are copied back from GPU and inspected | scheduling for step N+1 overlaps with GPU still computing step N — CPU overhead hidden behind GPU compute |

(`scheduler.py:2021` `event_loop_normal`, `scheduler.py:2056` `event_loop_overlap`)

### the trick that makes "launch before reading results" safe: `FutureMap`

launching step N+1 before even knowing what token step N sampled sounds impossible — step N+1's input token *is* step N's output. the fix: that value never has to visit the CPU to be used. `FutureMap` (`overlap_utils.py:281-306`) is a GPU-resident buffer indexed by `req_pool_idx` — the forward pass writes its sampled token directly into this buffer (`publish`/`stash`, `overlap_utils.py:649,680`), and the *next* forward reads its input token straight out of it by index (`resolve_forward_inputs`, `overlap_utils.py:113`) — entirely GPU-side. the CPU only needs to know *which slot* to read, not *what value* is in it, so launching the next batch needs no GPU→CPU sync at all. the real token ids only get copied back to the CPU (for detokenizing/streaming/finish-checking) one iteration later, concurrently with the next forward already running — this is also why `enable_skip_finishing_decode` gets set under overlap (`scheduler.py:2058`): "did this request finish" is itself a GPU-side value that lags by a step.

overlap isn't all-or-nothing even when enabled, either: `is_disable_overlap_for_batch` (`scheduler.py:2131-2151`) forces the non-overlapped path for two back-to-back prefill/extend batches specifically to protect TTFT of the first one (gated by `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP`) — a per-batch decision, not a global switch.

### why you'd actually turn it off

- the GPU-side publish/read handoff still needs a CUDA event to guarantee happens-before ordering, and that event's wait primitive isn't free or uniform across hardware: `overlap_utils.py:609` has a workaround where `Event.wait()` (pure stream-to-stream wait, no CPU block) **regresses TPOT on AMD MI355**, so that path falls back to `.synchronize()` (a real CPU block) on HIP instead. "overlap is strictly faster" isn't universally true.
- some code paths only have a synchronous implementation — e.g. spec decode's allocation-size formula branches on `elif get_schedule().disable_overlap_schedule:` for a distinct "spec-v1" sizing path, separate from the overlap-aware default.
- it's the simplest lever when debugging something that smells like a scheduling race: normal mode fully resolves one batch before even starting to think about the next, no lagged `result_queue` to reason about.

see [code-deep-dive.md §8](code-deep-dive.md#8-the-overlap-scheduler--futuremap-and-why-launch-before-read-is-safe) for the fuller mechanism walkthrough.

---

## 8. `prefill_decode_interval` / `prefill_decode_interval_min_bs` ✅

- default: prefill has the highest priority, can run before any pending decode batch
- `prefill_decode_interval`: run N decode batches before running 1 prefill
- `prefill_decode_interval_min_bs`: only enforce the above once the running decode batch has >= this many requests (small batch → let prefill in every round so it fills up)

---

## 9. `enable_dynamic_chunking` ✅

> only matters when pipeline parallelism (PP) is on (`pp_size > 1`); no-op otherwise

### PP vs TP — a different axis, not an alternative — they multiply together

- **TP**: splits *each layer's weights* across GPUs; every GPU computes every layer, all-reduce after each one. needs fast interconnect (NVLink) — scales great inside a node, badly across nodes (every layer pays a cross-node sync).
- **PP**: splits the *layers themselves* across GPUs/nodes — GPU0 holds layers 1-8, GPU1 holds 9-16, etc. a token's forward relays sequentially stage → stage. communication only happens at stage *boundaries* (pass hidden states once), not every layer — much cheaper over a slow/cross-node link.
- not mutually exclusive — they multiply: `world_size = dp_size * tp_size * pp_size` (`server_args.py:589`). standard big-model multi-node pattern: TP inside a node (NVLink), PP across nodes. sglang's own example: DeepSeek-V3.1 @ 128K context across 4 nodes uses `--tp 8 --pp-size 4`.

### why PP has bubbles — and it's mostly not about network latency

a chunk doubles as a PP *micro-batch* — like a car moving through assembly-line stations. to keep the line full, every micro-batch should take the same **time** at each stage, not the same token count.

sglang's own PP doc (`pipeline_parallelism.mdx`) is explicit about where the real cost is:
- inter-stage transfer is already async/non-blocking (overlapped with the next micro-batch's compute) — engineered to not be the bottleneck.
- the actual cost: prefill attention is ~`O(seq_len²)`, so a *fixed-token-count* chunk takes longer in wall-clock time the deeper it is into a long prompt — chunk #10 (huge prefix) takes way longer than chunk #1 (prefix 0) despite identical token count. later stages wait on it → bubble. doc's own words: these bubbles "significantly degrade the scale efficiency of larger pp ranks."

### the fix: size each chunk by *time budget*, not token count

profile a quadratic latency model once at startup (`DynamicChunkSizer._profile_prefill_latency`, PP rank 0 only, broadcast to all ranks so every stage's predictor agrees): run synthetic from-scratch prefills of varying length `l`, fit `f(l) = a·l² + b·l + c` (attention's `O(n²)` forces `a > 0` — checked explicitly in code, fit is rejected otherwise).

target latency = `f(chunked_prefill_size) - f(0)` — whatever the *first*, statically-sized chunk takes. every later chunk, for a request already `history_len` tokens deep, solves `f(history_len + x) - f(history_len) = target_latency` for `x` — chunk size shrinks as history grows, so every chunk costs about the same wall-clock time no matter how deep into the prompt it is.

see [code-deep-dive.md §9](code-deep-dive.md#9-dynamic-chunking-why-profiling-one-variable-is-enough) for why profiling only one variable (`l`, always a *cumulative* position, never the chunk's own size) is mathematically sufficient to capture both chunk size and history length.