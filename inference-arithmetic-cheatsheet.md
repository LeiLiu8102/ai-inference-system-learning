# Inference Arithmetic Cheat Sheet — Llama-3-8B

Keep extending this across phases: BF16 now (Week 3), FP8/INT4 rows later (Week 16), KV-cache dtype variants (Week 18).

## 1. Architecture constants (pull these from your own `llama.py` / HF config — don't guess)

| symbol | meaning | value |
|---|---|---|
| `N_layers` | number of transformer blocks | 32 |
| `d_model` | hidden size | 4096 |
| `n_heads` | attention heads (query) | 32 |
| `n_kv_heads` | KV heads (GQA — fewer than `n_heads`) | 8 |
| `head_dim` | `d_model / n_heads` | 128 |
| `d_ff` | SwiGLU intermediate size | 14336 |
| `vocab_size` | | 128256 |
| `N_params` | total parameter count | ≈8.03B (8,030,261,248) |

(source: `meta-llama/Meta-Llama-3-8B` `config.json` — worth pulling up your own copy from Week 2 and diffing against this, in case you loaded a different checkpoint, e.g. Llama-3.1 changes `rope_theta`/context length but not these core dims)

## 2. GPU constants (look up your spec sheet)

| symbol | meaning | value |
|---|---|---|
| `peak_flops_bf16` | peak BF16 TFLOP/s (dense, no sparsity) | 989T |
| `peak_flops_fp8` | peak FP8 TFLOP/s (dense, no sparsity) — look this up separately, it's not the same ratio to BF16 on every GPU | 1,979 T |
| `peak_bw` | HBM/GDDR bandwidth, GB/s | 3,350 |

## 3. Formulas — fill in the "BF16" column yourself

Weight-only INT4 means the GEMM itself still runs at BF16 rate (dequant happens in registers, then it's a normal BF16 multiply-accumulate) — so its ridge point would use `peak_flops_bf16`, not a separate INT4 peak. Dropped the INT4 column for now since H100 doesn't have native INT4 tensor cores to benchmark against — but note this doesn't actually block weight-only INT4 on H100 (that's exactly what Marlin/AWQ/GPTQ kernels do: dequant INT4→BF16 in registers, then run the matmul on BF16 tensor cores). Revisit this column in Week 19 when you write the dequant-fused Triton kernel.

| quantity | formula | BF16 | FP8 |
|---|---|---|---|
| bytes per weight element | — | 2 | 1|
| weight memory | `N_params × bytes_per_weight` | 16B | 8B|
| KV cache bytes / token | `2 × N_layers × n_kv_heads × head_dim × bytes_per_kv_elem` (the leading 2 is K and V) | `2*32*8*128*2 = 131072`| 65536 *(see note below — this assumes you're also quantizing KV cache to FP8, which is actually a separate Week 18 decision, not implied by weight dtype)*|
| FLOPs / decode token | `2 × (N_params − N_embedding)` — unchanged from BF16 for weight-only quant; only drops if activations are also quantized | 15.01B| 15.01B (unchanged)|
| bytes read / decode token (batch=1) | `weight_memory + KV_cache_bytes_per_token × current_seq_len` |`16B + 131072 * 1000 = 16B` |8B |
| arithmetic intensity | `FLOPs_per_token / bytes_per_token` | 1 | 2|
| ridge point (FLOPs/byte where compute-bound starts) | `peak_flops_{bf16 or fp8} / peak_bw` — pick the FLOPs rate that actually applies (see note above) | 295| 590|
| batch size where decode flips to compute-bound (naive, ignoring KV scaling with batch) | `FLOPs_per_token × B / weight_memory = ridge_point` | 16B × B / 16B = 295 → B = 295|16B × B / 8B = 590 → 2 × B = 590 → B = 295|

**On the FP8 crossover row:**  same crossover batch as BF16. That's not a coincidence: FP8 doubles the ridge point (590 vs 295) *and* doubles the AI gained per unit of batch (slope 2 vs 1, since bytes per batch unit halved), so the two effects cancel and the required batch is unchanged. On this GPU, going to FP8 weights buys you memory savings and prefill speed, but it doesn't move *where* decode batching stops being memory-bound.

## 4. Self-check against the Week 3 exit test
Once the BF16 column is filled, you should be able to answer, from the table alone:
- Why is decode memory-bound at batch=1, and roughly at what batch size does that stop being true?
- What does GQA buy you here — recompute the KV cache row with `n_kv_heads = n_heads` (MHA) and compare.

### Worth chasing down: the "295" crossover ignores that KV bytes scale with B too
Full equation: `FLOPs_per_token × B / (weight_memory + B × KV_cache_bytes_per_token × seq_len) = ridge_point`.

As `B → ∞`, `weight_memory` drops out and this reduces to:
`FLOPs_per_token / (KV_cache_bytes_per_token × seq_len) = 15.01e9 / (131072 × 1000) ≈ 114.5` FLOPs/byte.

That's the AI ceiling batching can ever reach at `seq_len=1000` — and it's *below* the ridge point (295). So decode here never actually goes compute-bound no matter how large B gets; it asymptotes to a KV-bandwidth-bound ceiling instead. (Same check for FP8: `15.01e9 / (65536 × 1000) ≈ 229`, still below its ridge point of 590.) Try the same calc at `seq_len = 100 / 4000 / 32000` to see where the conclusion flips.

## 5. Extending to FP8 / INT4 (Week 16)
When you add these rows, most of the architecture constants above don't change — only these do:
- `bytes_per_weight`: FP8 = 1, INT4 = 0.5
- `bytes_per_kv_elem` (if you also quantize KV cache, Week 18): independent choice from weight dtype
- `peak_flops_*`: FP8 has a *different, higher* peak TFLOPs on tensor cores than BF16 — look it up separately, don't assume it's the BF16 number
- `FLOPs_per_decode_token`: unchanged by weight-only quantization (INT4 weight-only still dequants to BF16/FP16 compute) — only changes if activations are also quantized (FP8 W+A matmul uses the FP8 FLOPs rate)

This is exactly the asymmetry behind the Week 16 exit test question (why INT4 weight-only speeds up decode but not prefill, why FP8 activations help prefill): write out the FP8 and INT4 columns next to BF16 and the answer should fall out of which numbers moved and which didn't.
