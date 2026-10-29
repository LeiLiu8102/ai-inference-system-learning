# Dimension changes for a typical Llama model

## No batching, prefill

```text
Request: idx                     # (T,)           T = sequence_length
tok_emb: wte(idx)                # wte (V, C) -> (T, C)

for each transformer block:
  RMSnorm                        # weights only (C,), applied per-token

  attn:
    x @ c_attn                   # c_attn: (C, (2*n_kv_heads + n_q_heads) * hs)
                                  # -> (T, (2*n_kv_heads + n_q_heads) * hs)
    split -> q, k, v              # q: (T, n_q_heads,  hs)
                                  # k,v: (T, n_kv_heads, hs)
```

`q @ k^T` is shorthand — not a literal matmul on those shapes. `(T, n_q_heads, hs)`
and `(T, n_kv_heads, hs)` can't be multiplied as-is (dims don't line up). Two
things happen first:

```text
    transpose q:   (T, n_q_heads, hs)  -> (n_q_heads, T, hs)   # heads become the batch dim

    GQA repeat k:  (T, n_kv_heads, hs) -> (n_kv_heads, T, hs)
                   -> repeat_interleave each kv head (n_q_heads / n_kv_heads) times
                   -> (n_q_heads, T, hs)                       # match q's head count
                                  # broadcast: a group of consecutive q heads shares one kv head

    att_score = q @ k^T           # batched matmul per head:
                                  # (n_q_heads, T, hs) @ (n_q_heads, hs, T) -> (n_q_heads, T, T)

    softmax(att_score, causal mask)   # still (n_q_heads, T, T)
    weighted sum: att_score @ v       # (n_q_heads, T, hs)
    combine                           # reshape only, no weights: 
                                      # full model: (T, n_q_heads * hs) = (T, C)
                                      # per TP rank: (T, n_q_heads_local * hs)
    o_proj: combine @ W_o^T           # W_o: (C, C) full model; (n_q_heads_local*hs, C) per TP rank
                                       # -> (T, C)   <-- THIS is the matmul that needs all_reduce under TP,

  RMSNorm
  swiglu:
    scale up:   (T, C)  -> (T, H)    # weights: (C, H)   H = intermediate_size
    silu(gate)
    scale down: (T, H) -> (T, C)
```

> `H` (`intermediate_size`), not `4C`: the old "4x hidden size" rule is a
> GPT-2-era convention, not a law. Llama's MLP is gated (SwiGLU: separate
> `gate`/`up` projections, multiplied), which needs fewer params per unit of
> H to match a plain MLP's param count, so real models pick H independently —
> e.g. Llama-3-8B: C=4096, H=14336 (~3.5x); Qwen3-0.6B: C=1024, H=3072 (3x).
> `H` is just `config.intermediate_size`, unrelated to C by any fixed formula.

> **T² blowup**: both q and k have length T (full sequence), so each head's
> score matrix is `T x T` — not `T x n_kv_heads` like I originally wrote.
> GQA only changes *which* k is reused across a group of q heads; it doesn't
> change the `T x T` shape.

**sample** (= LM head): `(T, C) @ (V, C) -> (T, V)`, but only the **last**
position's logits get sampled (that's the 1st generated token). The other
`T-1` positions' logits are computed but thrown away — their hidden states
were only needed to produce K/V for the attention above, not to generate a
token. (See TP section below for how this step splits under TP.)

## KV cache

Suppose we can store `num_tokens` in memory:

```text
cache size = 2 * num_tokens * n_kv_heads * hs * n_layers
```

### Paged attention

Split `num_tokens` into multiple pages:

```text
cache size = 2 * num_pages * page_size * n_kv_heads * hs * n_layers
```

Why? To avoid allocating one large contiguous block per request (not fully
clear yet — revisit).

Store the `(token_id -> position in page)` mapping in a **radix tree**:

- Cache can be used only when the sequence matches from the 1st token.
- No need to store each request separately — requests can share common
  prefix tokens, which is why a tree structure fits perfectly.
- Each tree node = a *sequence* of tokens, not a single token (isolated
  per-token nodes would waste node metadata and slow down traversal).
- Prefill writes to cache when done. **Decode does not write every step
  either** — writing requires a full tree walk from root (cost scales with
  current sequence length), so doing it every decode step (which only adds
  1 token) would be wasteful for little reuse payoff (decode output is
  sampled, so there's near-zero chance another request generates the exact
  same continuation). Instead: write once, when the **whole request
  finishes** (prompt + everything it generated, inserted as one chunk).

If not allocate by page on demand, we end up with either wasting memory or fragemnted memory

```text
cache size = 2 * num_pages * page_size * n_kv_heads_local * hs * n_layers
```

`n_kv_heads -> n_kv_heads_local`: heads are distributed across TP (GPUs).

## No batching, decode, with KV cache

FLOPs are proportional to the new-token count (here, 1 token per step).

```text
for each transformer block:
  RMSnorm                        # token-wise

  attn:
    k,v cache: (T-1, n_kv_heads, hs)   # already computed, read from cache, not recomputed
    only compute: last token's q, k, v  # q,k,v each: (1, n_*_heads, hs)
```

Same transpose + GQA repeat as prefill, just with `T=1` for q:

Note that we don't need to cache q, because q of previous tokens are not used anymore

```text
    transpose q:               (1, n_q_heads, hs) -> (n_q_heads, 1, hs)
    GQA repeat k (cached+new): (n_kv_heads, T, hs) -> (n_q_heads, T, hs)

    att_score = q @ k^T        # (n_q_heads, 1, hs) @ (n_q_heads, hs, T) -> (n_q_heads, 1, T)
```

> This is where decode avoids the T² blowup: q has length 1 (only the new
> token), k has length T (cache + this new one) -> **linear** in T, not
> quadratic. This is the whole point of the KV cache.

```text
    weighted sum: att_score @ v   # (n_q_heads, 1, hs)
    combine                       # (1, C)   C = n_q_heads * hs

  RMSNorm
  swiglu: all operations are token-wise, only computed for the last token
```

**sample**: only need to sample for the last token.

## Continuous batching

No batch dimension like `(B, T, C)`. Instead, sequences are combined into one
dimension: `(T1+T2+T3, C)`. Each sequence should only see the **prior tokens
in its own part**, not the whole concatenated blob — enforced via
`cu_seqlens` (cumulative sequence-length boundaries, e.g.
`[0, T1, T1+T2, T1+T2+T3]`) passed as metadata into the attention kernel, not
by materializing an actual block-diagonal mask tensor. The kernel uses these
boundaries to know where each request's tokens start/end and only attends
within that range.

In mini-sglang, **prefill and decode batches are fully separate** — never
mixed in the same forward pass. `batch.phase` is one or the other for the
*whole* batch (not per-request), so one scheduling round runs either an
all-prefill batch or an all-decode batch, never both.

**Decode batching**: easy to picture. **Each request contributes exactly 1 new
token**, so `(T, C) -> (T_total, C)` where `T_total = batch_size` (number of
requests in the batch).

**Dummy-request padding** (`pad_batch` in `graph.py`) is *not* a general
"pad to fill a batch" mechanism — I had this wrong. It exists only to let a
decode batch reuse a pre-captured CUDA graph:

- CUDA graphs are captured ahead of time for a fixed, discrete list of batch
  sizes (e.g. `[1, 2, 4, 8, 16, ...]`), because graph replay requires input
  memory addresses/shapes to exactly match what was captured -> batch size
  must equal one of the captured sizes, not just "big enough."
- So if the real decode batch has 5 requests, there's no graph captured at
  `bs=5` -> borrow the `bs=8` graph, pad with 3 `dummy_req` to reach 8.
- `can_use_cuda_graph(batch)` requires `batch.is_decode` (`graph.py:149-150`).
  `pad_batch()` only pads when `can_use_cuda_graph(batch)` is true; otherwise
  it returns `batch.size` unchanged (`graph.py:160-166`).

**Prefill batching is not like decode here — prefill is never padded**:

- Total tokens in a prefill batch = sum of each request's chunk length,
  which depends on how many requests are queued, their prompt lengths, and
  the remaining `token_budget` this round -> effectively continuous /
  unbounded, not a small enumerable set of values like decode's `batch_size`.
- Can't pre-capture a graph for every possible total -> prefill never uses
  CUDA graph at all -> no reason to pad.

So: decode *sometimes* pads (dummy reqs, only for CUDA graph reuse), prefill
*never* pads. The `(T_total, C)` collapse into one dimension happens the same
way in both cases — what differs is only whether extra dummy rows get
appended on top of the real tokens.

## TP (tensor parallelism)

Transformer-block workload is spread across multiple TP ranks (GPUs).

**Rule for whether a split needs communication**: matmul `Y = X @ W` sums
over the shared dim K (`Y[i,j] = sum_k X[i,k] * W[k,j]`).

| Split dim | Result on each GPU | Communication |
|---|---|---|
| K (the summed / input dim) — **row split** | only a partial sum | `all_reduce` required |
| output dim (not summed) — **column split** | already a complete, correct slice | none |

What each TP rank carries (Llama naming: `qkv_proj`/`o_proj`,
`gate_up_proj`/`down_proj`):

| Weight | Local shape | Split | Comm after |
|---|---|---|---|
| RMSNorm | full `(C,)`, not split | — | none (input already complete per-GPU, post `all_reduce` from prior layer) |
| `qkv_proj` (= c_attn) | `(C, (2*n_kv_heads_local + n_q_heads_local) * hs)` | column (by head) | none — local attention (`q@k^T`, softmax, `@v`) runs entirely on this GPU's own heads |
| `o_proj` | `(n_q_heads_local * hs, C)` | row (input = this GPU's local attn output) | **`all_reduce`** — every GPU gets back the complete hidden state before the next RMSNorm |
| `gate_up_proj` (scale up) | `(C, 2 * H / num_gpus)` | column | none — `silu_and_mul` is elementwise, stays local |
| `down_proj` (scale down) | `(H / num_gpus, C)` | row | **`all_reduce`** — same reason as `o_proj` |
| LM head (`W_emb`, the "sample" step) | `(V/num_gpus, C)` | split along **V** (vocab), not C — a different case, see note below | **`all_gather`** — concatenate vocab slices, not sum them |

So per transformer block: exactly **2 `all_reduce` calls** (after `o_proj`,
after `down_proj`). Everything else (`qkv_proj`, attention itself,
`gate_up_proj`, `silu_and_mul`, RMSNorm) runs purely locally, no cross-GPU
communication.

**KV heads**: `n_kv_heads_local = n_kv_heads / num_gpus` when
`num_gpus <= n_kv_heads` (even split). If `num_gpus > n_kv_heads`, a kv head
gets **replicated** across the GPUs that own query heads mapped to it
(`n_kv_heads_local = 1` on each, same kv head computed redundantly on
multiple GPUs) — requires `num_gpus % n_kv_heads == 0`. Query heads
(`n_q_heads_local`) are always evenly split, never replicated.

**LM head is `all_gather`, not `all_reduce` — different split axis.** The LM
head is just `x @ W_emb^T` — a dot product between the final hidden state and
every token's embedding row (`W_emb: (V, C)`). All the weights above split
along **C** (the summed dim) or the output dim of a per-GPU-head slice; the
LM head instead splits along **V** (vocab_size) — each rank stores embeddings
for only a slice of the vocabulary. `x` going in is already complete (fully
`all_reduce`d after the last `down_proj`), so each rank computes
`logits_local = x @ W_emb_local^T` -> `(T, V/num_gpus)`, a **different slice
of the vocabulary's logits**, not a partial sum of the same thing. Summing
these would produce garbage (each rank's numbers refer to different vocab
IDs) — concatenating them (`all_gather`) is what's correct. After that, every
rank holds the full `(T, V)` logits, identical across ranks, and sampling
(`argmax`/softmax/top-k/top-p) runs independently and locally on each rank
with no further communication — same input + same seed + same call order ->
same sampled token everywhere. `engine/sample.py`'s `Sampler.sample()` has
zero TP-aware code; it assumes the logits it receives are already complete.
