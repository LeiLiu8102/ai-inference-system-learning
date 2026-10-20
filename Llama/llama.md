## RoPE

Token `m`, `n`, `ith` dimension pair (i.e., idx `2i` and `2i+1` within one head):
token m rotate: m * theta_i
token n rotate: n * theta_i
theta_i = base^(-2i/d)  i=0, 1, ..., d/2 - 1   (d/2 pairs)
* `d` here is the head dim `hs`, not `n_embd`. Each head rotates independently
* base = 10000 in the paper and Llama 2, 500000 in Llama 3
* low i -> large angles -> rotate fast
* high i -> small angles -> rotate slow
Relative diff: (n - m)* theta_i

Rotation matrix:
Rm​=((cosmθ, -sinmθ),
    (​sinmθ, cosmθ​))
* over all d dims: block-diagonal, one 2x2 block per pair
* orthogonal -> `||Rx|| = ||x||`, position never changes a vector's norm
* R_0 = I, so position 0 is unrotated
* which dims pair up is a *convention*: paper/Meta use `(2i, 2i+1)`, HF uses
  `(i, i+d/2)`. Same math, but HF permutes W_q/W_k at checkpoint conversion
  -> mismatched convention gives wrong logits with no shape error

Applied to `q` and `k` only, never `v`. Applied *after* the W projection
(multiplicative), not added to the token embedding (additive, like `wpe`).

`q_m^T k_n = x_m^T W_q^T R_(n-m) W_k x_n`
* absolute positions cancel because `R_m^T R_n = R_(n-m)`
* -> cache the **rotated** k. It stays correct as the query position advances,
  so cached entries never need re-rotating. This is what makes a KV cache legal.
* also -> sliding-window eviction is not free: retained keys were rotated by
  positions they no longer occupy

Long-term decay: with theta_i = base^(-2i/d) the score decays as |m-n| grows,
but the proof bounds an upper bound and Fig. 2 is non-monotonic. It is a decaying
envelope, not a guarantee about any given pair.


## GQA

MHA: multi-head attention, kv:q n_head : n_head
GQA: grouped-query attention, kv:q  n_kv_head:n_q_head, n_kv_head < n_q_head
* KV cache: (B, n_kv_head, T, hs), reduce the size by `K = n_q_head / n_kv_head`
  * linear in K, **not** squared: only the head count shrinks, hs is unchanged
MQA: multi-query attention, kv:q 1:n_head

Only K and V shrink. Q keeps all n_q_head heads, so the fused qkv projection is
`n_embd + 2 * n_kv_head * hs`, not `3 * n_embd`.

### back of envelope calculation
* KV cache size reduced to 1/K
  * Allow larger batch size and throughput
* No change on FLOPs of QK^T and AV
  * queries still all attend; K/V get expanded back to n_q_head (`repeat_kv`)
  * so the saving is in cache **bytes**, not in attention compute
* K/V projection FLOPs do shrink by K. Q and the output projection do not
* `KV bytes/token = 2 * n_layer * n_kv_head * hs * dtype_size`  (2 = K and V)

## RMSNorm

y = x / sqrt(mean(x^2) + eps) * weight
* No substraction and bias (not re-centered). only re-scaled
* params 2C -> C
* compute mean(x^2) in fp32: summing C=4096 squares overflows fp16, loses bf16 precision

| | |
| --- | --- |
| bytes read + written | `3C` (read x, read weight, write y; `~2C` if weight is amortized across tokens) |
| FLOPs | `4C` |

vs LayerNorm's 8C FLOPs / 4C bytes. Both are memory-bound (intensity ~1-2), so
RMSNorm is chosen for stability and simplicity, not speed.


## SwiGLU

`down( silu(gate(x)) * up(x) )`, elementwise product. HF names: gate/up/down_proj.
* replaces GELU. one branch makes values, the other a learned per-element multiplier
* 3 matrices instead of 2 -> hidden H = `8C/3` to keep params equal to GPT's 4C MLP
  * then round up to a multiple of 256 (Llama-3-8B: 1024, x1.3 -> H=14336)
* FLOPs 3*C*H = 8C^2 per token, same as the 2-matrix 4C MLP
* so: same params, same FLOPs, buys a gate. Costs 3 smaller GEMMs vs 2 larger ones


## KV Cache
explain why, without a KV cache, decode cost grows quadratically in sequence length, and what GQA does to KV cache size for Llama-3-8B vs. 70B.

Without a KV cache, each decode step need to process the whole sequence.
For a sequence of length T, we need to process 2NT FLOPs (N is the parameter number in the model)
Summing up all steps together: `2N + 4N + ... + 2TN ~ O(NT^2)`

With a KV cache: each step processes 1 token -> `2N` per step, `O(NT)` total.
* attention itself is still `O(t)` per step -> `O(T^2)` total *even with* the cache.
  The cache removes the redundant re-projection, not the quadratic attention.
* without the cache attention is `O(T^3)` total.
* measured (28.8M model, mps, batch 1, 248 tokens): only 1.20x faster.
  The cache removed ~130x the arithmetic and bought 20%, because one forward pass
  costs 2.85ms at T=1 and 4.57ms at T=256 -> launch/dispatch bound, not compute
  bound. Re-measure on cuda with a real model.

GQA on KV cache size, BF16 (`2 * n_layer * n_kv_head * hs * 2` bytes/token):

| | n_layer | n_head | n_kv_head | hs | KV/token | MHA equiv | saving |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3-8B | 32 | 32 | 8 | 128 | 128 KiB | 512 KiB | 4x |
| Llama-3-70B | 80 | 64 | 8 | 128 | 320 KiB | 2560 KiB | 8x |

* n_kv_head stays at 8 while n_head grows 32 -> 64, so the saving grows with scale
* 70B has ~8.75x the params of 8B but only 2.5x the KV/token. GQA is what stops
  the cache from growing as fast as the model.
* at 8K context, 70B: 320 KiB * 8192 = 2.5 GiB per sequence. Without GQA, 20 GiB.

每次 forward 都是：计算 [cached_len, device_len) 这段 token，attention 看 [0, device_len)。

情况	cached_len	extend_len
普通 prefill，无命中	0	整个 prompt
prefill，前缀命中 10	10	prompt − 10
chunked prefill 的第二块	第一块的长度	第二块的长度
decode	之前所有 token	1

https://kipp.ly/p/transformer-inference-arithmetic