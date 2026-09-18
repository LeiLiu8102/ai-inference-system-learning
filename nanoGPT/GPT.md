### Why fusing operators

Take LayerNorm as example, per token:

| | |
| --- | --- |
| bytes read + written | `4C` (2 bytes per parameter for FP16) |
| FLOPs | `8C` |

It costs a full read + full write of the activation tensor if LayerNorm runs as its own
kernel. That is why `torch.compile` fusing `residual add → LayerNorm → linear` is a real
speedup, and why every production engine ships hand-fused `add_rms_norm` kernels.


### Weight initialization

`self._init_weights`:

* `Linear` / `Embedding`: `normal(0, 0.02)`, `bias = 0`

**Why use `std = 0.02/sqrt(2 * n_layer)`?**

Variance accumulates across layers. We have `n_layer`, each layer is `sigma^2`,
then it's `n_layer * sigma^2`.

**Why only the `c_proj.weight` are initialized with `1/sqrt(2N)`?**

`c_proj` is the only weight whose scale controls how much a branch adds to the residual
stream. The purpose is to make each layer's relative influence on the residual stream
uniform across depth, and as a side effect keep the stream's total magnitude near constant
instead of growing as `sqrt(N)`.


### Num of params:

Worked example -- C=384, V=50304, block_size=256, n_layer=6:

| Component | Formula | Count | What it is |
| --- | --- | ---: | --- |
| 6 blocks | `6 x (12C^2 + 2C)` | 10,621,440 | per block: `c_attn` 3C^2 + `c_proj` C^2 (attn) + `c_fc` 4C^2 + `c_proj` 4C^2 (mlp) + `ln_1`/`ln_2` 2C. Sum up to 12LC^2|
| `wte` | `V x C` | 19,316,736 | token -> vector lookup|
| `wpe` | `B x C` | 98,304 | position -> vector lookup|
| `ln_f` | `C` | 384 | final norm before the output projection |
| `lm_head` | tied to `wte` | 0 | same tensor as `wte`, reused as the vector -> logits matmul. Counted once |
| **Total** | | **30,036,864** | every tensor with `requires_grad` |
| **Printed** (- `wpe`) | | **29,938,560** -> `29.94M` | what `get_num_params()` reports: non-embedding count |

Two things the table encodes:

* `lm_head` costs 0 because of weight tying (`wte.weight = lm_head.weight`). The input
  embedding and the output projection are the same tensor
* `get_num_params()` subtracts `wpe` by default -> reports *non-embedding* params.
  Rule is not "exclude embeddings", it is **exclude params that are only looked up, never
  multiplied**. `wpe` is a pure table lookup. `wte` would be excluded too, except tying makes
  it a real weight matrix in the final matmul, so it does real FLOPs and stays in.
  Matters because `estimate_mfu` uses 6N FLOPs/token, only valid for matmul params.
  Also the Kaplan scaling-law convention: loss is a clean power law in non-embedding N only.
* For large models, the block parameters (mlp, c_attn etc) dominate over other parameters


## Model structure

All shapes below use my run: `B=32, T=256, C=384, V=50304, nh=6, hs=C/nh=64, n_layer=6`

### 1. Whole model -- GPT.forward()

```
  idx (B,T) int64                       token ids straight out of train.bin
   |                                    (32, 256)
   |     wte[idx]          wpe[0..T-1]
   |     (B,T,C)     +     (T,C)        <- broadcast over batch
   v
  x = drop(tok_emb + pos_emb)           (32, 256, 384)
   |
   |   +-------------------------+
   +-->|  Block                  |  x 6   <-- shape NEVER changes in here
   |   +-------------------------+
   v
  ln_f(x)                               (32, 256, 384)
   |
   v
  lm_head : Linear(C,V)  [tied to wte]
   |
   v
  logits                                (32, 256, 50304)
   |
   v
  cross_entropy(logits.view(-1,V), targets.view(-1))
   |
   v
  loss                                  scalar
```

Key idea: `(B,T,C)` goes in the stack and `(B,T,C)` comes out. Every block is the same
shape in and out, which is why you can stack 6 or 96 of them without changing anything else.
Only the first step (lookup) and the last step (lm_head) touch the vocab dimension `V`.

### 2. One Block -- pre-norm + 2 residual adds

```
      x ──────────────┐
      │               │  residual highway: identity, never touched
      ▼               │
    ln_1              │
      ▼               │
    attn              │   <-- mixes ACROSS tokens (the ONLY place tokens talk w/ each other)
      ▼               │
     (+) ◄────────────┘
      │
      ├───────────────┐
      ▼               │
    ln_2              │
      ▼               │
    mlp               │   <-- mixes WITHIN a token (each position independent)
      ▼               │
     (+) ◄────────────┘
      │
      ▼   (B,T,C) -- same shape as input
```

### 3. Inside attn -- `CausalSelfAttention.forward()`

```
  x                    (B, T, C)        (32, 256, 384)
   │
   ▼  c_attn : Linear(C, 3C)            one fused matmul instead of 3
  qkv                  (B, T, 3C)       (32, 256, 1152)
   │  .split(C, dim=2)
   ▼
  q , k , v            (B, T, C) each   (32, 256, 384)
   │  .view(B,T,nh,hs).transpose(1,2)   <-- RESHAPE ONLY, zero params, zero FLOPs
   ▼
  q , k , v            (B, nh, T, hs)   (32, 6, 256, 64)
   │
   ▼  q @ k.transpose(-2,-1) / sqrt(hs)
  att                  (B, nh, T, T)    (32, 6, 256, 256)   <-- the T^2 blowup
   │  mask upper triangle to -inf
   │  softmax over last dim (each row sums to 1)
   ▼
  att @ v              (B, nh, T, hs)   (32, 6, 256, 64)
   │  .transpose(1,2).view(B,T,C)       <-- merge heads back
   ▼
  y                    (B, T, C)        (32, 256, 384)
   │
   ▼  c_proj : Linear(C, C)
  y                    (B, T, C)
```

The causal mask, T=4:

```
          k0    k1    k2    k3
    q0 [  .   -inf  -inf  -inf ]   token 0 sees only itself
    q1 [  .     .   -inf  -inf ]
    q2 [  .     .     .   -inf ]
    q3 [  .     .     .     .  ]   token 3 sees everything before it
```

`att[b,h,i,j]` = how much query token `i` attends to key token `j`.
Masking to `-inf` before softmax makes those weights exactly 0 -- no peeking at the future.
This is what lets ONE forward pass produce a next-token prediction at all T positions at once.

### 4. Inside mlp -- MLP.forward()

```
  x        (B,T,C)     384
   │
   ▼  c_fc : Linear(C, 4C)
           (B,T,4C)    1536    <-- expand 4x
   │
   ▼  GELU                     <-- the only nonlinearity in the whole block
           (B,T,4C)
   │
   ▼  c_proj : Linear(4C, C)
           (B,T,C)     384     <-- contract back
```

No token ever looks at another token in here. Position `t` is computed purely from position
`t`. All the cross-token communication already happened in attn.

### Summary: FLOPs

Overall, suppose we have N parameters and T tokens,
* forward: 2N*T intuitively every parameter have one multiplication operation adn one add operation on each token
    * ignore attention
    * For `y = x @ W` with `W` of shape `(Cin, Cout)`: each output element is a dot product of length Cin, so one multiply + one add per weight, per token → 2 · Cin · Cout = 2N FLOPs per token
* backward: 4N*T

### Forward FLOPs, step by step

`B=32, T=256, C=384, V=50304, L=6, nh=6, hs=64`

| # | Step | Scope | FLOPs | Kind | % |
| --- | --- | --- | --- | --- | ---: |
| 1 | `wte[idx]`, `wpe[pos]` | once | **0** | lookup | 0.00 |
| 2 | `tok_emb + pos_emb` | once | `BTC` | elementwise | 0.00 |
| 3 | `ln_1` | x L | `~5BTC` | elementwise | 0.02 |
| 4 | `c_attn` `(C)@(C,3C)` | x L | **`6BTC^2`** | matmul, params | 8.51 |
| 5 | `q @ k^T` | x L | **`2BCT^2`** | matmul, **no params** | 1.89 |
| 6 | `softmax` | x L | `~5B*nh*T^2` | elementwise | 0.07 |
| 7 | `att @ v` | x L | **`2BCT^2`** | matmul, **no params** | 1.89 |
| 8 | `attn.c_proj` `(C)@(C,C)` | x L | **`2BTC^2`** | matmul, params | 2.84 |
| 9 | residual add x2 | x L | `2BTC` | elementwise | 0.01 |
| 10 | `ln_2` | x L | `~5BTC` | elementwise | 0.02 |
| 11 | `c_fc` `(C)@(C,4C)` | x L | **`8BTC^2`** | matmul, params | 11.35 |
| 12 | `GELU` | x L | `~8BT*4C` | elementwise | 0.12 |
| 13 | `mlp.c_proj` `(4C)@(4C,C)` | x L | **`8BTC^2`** | matmul, params | 11.35 |
| 14 | `ln_f` | once | `~5BTC` | elementwise | 0.00 |
| 15 | `lm_head` `(C)@(C,V)` | once | **`2BTCV`** | matmul, params | **61.94** |

Subtotals (dropping all elementwise, which is `O(BTC)` -- smaller by a factor of C):

| Group | Steps | Per block | Per token, all layers |
| --- | --- | --- | --- |
| matmuls **with** params, in blocks | 4, 8, 11, 13 | `24BTC^2` | `24LC^2 = 2 * (12LC^2) = 2*N`|
| matmuls **without** params (attn) | 5, 7 | `4BCT^2` | `4LCT` |
| `lm_head` | 15 | -- | `2VC` |

So forward per token = `2N + 4LCT`, and x3 for fwd+bwd = **`6N + 12LCT`** = what `estimate_mfu` uses.
* the `2N` half: steps 4/8/11/13/15. Cost tracks the *parameter count*
* the `12LCT` half: steps 5/7 only. Activation x activation, no weights, so no function of N
  can capture it. Only term containing T -> the one that explodes at long context
* `12 = 2 matmuls * 2 (FLOPs/MAC) * 3 (fwd+bwd)`;  `H*Q = nh*hs = C`

Two things the % column shows for *my* config:
* **`lm_head` alone is 62% of forward FLOPs.** A real model has V << the block cost, so this shrinks a lot
* attention (steps 5+7) is only 3.8%, because T=256 is small. At T=32k it would be ~31%


### TODO

* In week 2, implement a prefix + dcode version of the GPT model