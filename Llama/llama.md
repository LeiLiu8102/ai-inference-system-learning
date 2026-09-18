## RoPE

Token `m`, `n`, `ith` dimension piar (i.e., idx `2i` and `2i+1` on the embedding):
token m rotate: m * theta_i
token n rotate: n * theta_i
theta_i = 10000^(-2i/d)  i=0, 1, ..., d/2
* low i -> large angles -> rotate fast
* high i -> small angles -> rotate slow
Relative diff: (n - m)* theta_i

Rotation matrix:
Rm​=((cosmθ, -sinmθ),
    (​sinmθ, cosmθ​))


## GQA

MHA: multi-head attention, kv:q n_head : n_head
GQA: grouped-query attention, kv:q  n_kv_head:n_q_head, n_kv_head < n_q_head
* KV cache: (B, n_kv_head, T, hs), reduce the size by (n_q_head / n_kv_head)^2
MQA: multi-query attention, kv:q 1:n_head

### back of envelope calculation
* KV cache size reduced to 1/K
  * Allow larger batch size and throughput
* No change on FLOPs of QK^T and AV

## RMSNorm

y = x / sqrt(mean(x^2)) * weight
* No substraction and bias (not re-centered). only re-scaled

| | |
| --- | --- |
| bytes read + written | `4C` |
| FLOPs | `4C` |


explain why, without a KV cache, decode cost grows quadratically in sequence length, and what GQA does to KV cache size for Llama-3-8B vs. 70B.

Without a KV cache, each decode step need to process the whole sequence.
For a sequence of length T, we need to process 2NT FLOPs (N is the parameter number in the model)
Summing up all steps together: `2N + 4N + ... + 2TN ~ O(NT^2)`

