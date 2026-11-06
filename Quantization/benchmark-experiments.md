# Week 15/16 benchmark experiments — validating the roofline predictions

Goal: check whether real SGLang serving matches the [inference-arithmetic-cheatsheet.md](../inference-arithmetic-cheatsheet.md) roofline predictions.

Deployment: `sglang/prod/sglang-inference` Helm chart, G5 (A10G) node, `my-cluster` / `my-namespace`. Model: `NousResearch/Meta-Llama-3-8B-Instruct` (Exp 1) / `bartowski/Meta-Llama-3-8B-Instruct-AWQ` (Exp 2) — same architecture as the cheat sheet (32 layers, 8 KV heads, 128 head_dim, ~8.03B params).

## A10G numbers (cheat sheet used H100 — redone here)
- ridge_point = 70.05 TFLOPS / 600 GB/s ≈ **116.75 FLOPs/byte** (H100: 295)
- FLOPs_per_token = 15.01e9, weight_memory (BF16) = 16.06e9 bytes, KV_bytes/token = 131,072
- simplified crossover ≈ ridge × weight_mem / FLOPs_per_token ≈ **125**
- full equation (KV scales with batch) @ seq_len=500 → AI ceiling ≈229 FLOPs/byte > ridge (116.75) → finite crossover exists → **B ≈ 255** @ seq_len=500, **≈172** @ seq_len=270 → knee predicted in **~170-255** band

## Experiment 1 — TPOT vs concurrency, BF16

**First attempt (input=output=50) failed:** short request lifetime -> constant new arrivals need prefill -> most scheduler iterations are prefill not decode -> TPOT (client-side wall clock) absorbs prefill queueing delay -> memory-bound plateau masked, TPOT rises monotonically from c=1.

**Fix:** input=20, output=500 -> decode-dominated -> prefill iteration fraction drops -> interference drops.

**Result** ([csv](results/experiment1-tpot-vs-concurrency-decodeheavy.csv)):

| concurrency | TPOT (ms) | tok/s | TTFT (ms) |
|---:|---:|---:|---:|
| 1   | 32.80 | 30   | 43 |
| 4   | 34.95 | 106  | 98 |
| 16  | 38.20 | 333  | 101 |
| 64  | 45.47 | 1062 | 128 |
| 128 | 47.93 | 1412 | 4,378 |
| 256 | 49.93 | 1543 | 17,614 |
| 384 | 50.05 | 1538 | 26,748 |
| 512 | 50.23 | 1514 | 42,415 |

TPOT flat->climbs c=64-128->flattens c=256+ (49.93→50.05→50.23) -> tok/s climbs then hard-plateaus at c=256 (1543, then flat/slightly down) -> TTFT explodes past the knee (128ms→42s, pure queueing) -> knee lands in predicted ~172-255 band. tok/s plateau = cleanest compute-bound signal (flat tok/s ⇒ FLOPs-rate pegged).

**Not fully proven**: could be weight-BW-bound flipping to KV-cache-BW-bound instead of true compute-bound (both memory-bound, different byte source) — needs `ncu`/`nsys` SM-util/DRAM-util to fully confirm.

## Experiment 2 — same sweep, AWQ (W4A16) instead of FP8

FP8 not viable: A10G (sm_86) has no native FP8 tensor cores -> would just remeasure weight-only story under a confusing label. Used `bartowski/Meta-Llama-3-8B-Instruct-AWQ` + `--quantization awq_marlin` instead. Confirmed via load log: `quant=awq, bits=4` — genuine W4A16, dequant-to-BF16-then-matmul.

**Prediction:** weight_memory 4x smaller (4.02e9 vs 16.06e9 bytes) -> ridge_point/FLOPs_per_token/KV_bytes unchanged ->
- simplified crossover ≈ **31** (vs BF16's 125)
- full eq crossover: **≈43** @ seq_len=270, **≈64** @ seq_len=500 (vs BF16's 172-255)
- low-c: TPOT should drop (fewer bytes to move)
- high-c: ceiling should match BF16 (matmul is still BF16 compute either way)

**Result** ([csv](results/experiment2-tpot-vs-concurrency-awq.csv)):

| concurrency | AWQ TPOT | AWQ tok/s | BF16 TPOT | BF16 tok/s |
|---:|---:|---:|---:|---:|
| 1   | 10.63  | 93   | 32.80 | 30   |
| 4   | 11.17  | 326  | 34.95 | 106  |
| 16  | 13.13  | 976  | 38.20 | 333  |
| 64  | 27.70  | 1955 | 45.47 | 1062 |
| 128 | 45.22  | 2337 | 47.93 | 1412 |
| 256 | 81.84  | 2676 | 49.93 | 1543 |
| 384 | 107.51 | 2755 | 50.05 | 1538 |
| 512 | 102.74 | 2785 | 50.23 | 1514 |

- ✅ low-c: AWQ ~3x faster than BF16 (10.63 vs 32.80ms @ c=1) — fewer weight bytes -> matches prediction.
- ✅ knee earlier: steep rise between c=16→64 (13→28ms), inside predicted ~43-64 band (vs BF16's ~128-256).
- ❌ **ceiling NOT equal**: BF16 ~1540 tok/s vs AWQ ~2750-2890 tok/s — **~1.8x higher, unexplained**. Same BF16 matmul either way should mean same FLOPs rate -> same ceiling. It doesn't.

**Candidate explanations (unverified):**
- `awq_marlin` fused dequant+GEMM kernel simply more efficient than baseline BF16 GEMM kernel (implementation gap, not roofline effect)
- INT4 weights 4x smaller -> more of weight matrix stays resident in L2 cache during tiled GEMM -> cuts effective HBM traffic even at high batch (simple HBM-bandwidth roofline doesn't model this)
- AWQ uses ~5.35GB weights vs BF16 ~16GB -> far more headroom for KV cache / larger batch -> BF16 may have been partially KV-cache/scheduling constrained, not purely FLOPs-bound

### Confound found: decode CUDA graph capture range
Decode CUDA graph only captured for bs ≤48 by default (`cuda_graph_max_bs_decode`) -> c=64-512 all fall back to eager execution (`cuda_graph_passes_total{mode="decode_none"}`) -> slower per-step from kernel-launch overhead, **independent of roofline physics** -> knee observed above could be partly this artifact, not pure physics.

**Controlled for it:** redeployed `--cuda-graph-max-bs-decode 512` (52 batch sizes captured, confirmed via log) -> reran full sweep ([csv](results/experiment2b-tpot-vs-concurrency-awq-fullgraph.csv)):

| concurrency | TPOT Δ | tok/s Δ |
|---:|---:|---:|
| 1-16  | ~0%    | ~0%   |
| 64    | -11.3% | +9.5% |
| 128   | -4.9%  | +3.9% |
| 256   | -4.1%  | +3.6% |
| 384   | -1.4%  | +2.1% |
| 512   | -1.9%  | +1.8% |

c=1-16 unchanged (already in old graph range, sanity check) -> c=64 improved most (closest to old 48 boundary) -> confound real but small -> **knee position and the 1.8x ceiling gap survive essentially unchanged** -> gap is NOT a CUDA-graph artifact -> kernel-efficiency / L2-cache / KV-headroom hypotheses still open, still need `ncu`/`nsys`.

## Experiment 3 — fixed batch, sweep seq_len

```
B_crossover = ridge_point × weight_memory / (FLOPs_per_token − ridge_point × KV_bytes_per_token × seq_len)
```
Denominator shrinks as seq_len grows -> past `seq_len_threshold = FLOPs_per_token / (KV_bytes_per_token × ridge_point) ≈ 981 tokens`, goes to zero/negative -> knee doesn't just move later, it **disappears entirely** (decode never reaches compute-bound at any batch, for any model/quant — threshold doesn't depend on weight_memory).

**Setup:** AWQ, fixed concurrency=64 (chosen because B_crossover(seq_len=500)≈64 for AWQ — puts the fixed batch right on the predicted knee partway through the sweep). Varied `randomInputLen` = [20,100,200,300,400,500,700,900], fixed `randomOutputLen=400` (decode-dominated, avoids Exp 1's prefill-interference confound). Context grows during generation, so x-axis is `effective_seq_len = input_len + output_len/2`.

Predicted B_crossover(eff_seq_len) for AWQ: 220→40, 300→45, 400→53, 500→**64 (=c, the knee)**, 600→80, 700→109, 900→379, 1100→**beyond threshold (981), no crossover exists**.

**Result** ([csv](results/experiment3-tpot-vs-seqlen-fixed-batch.csv)):

| input_len | eff_seq_len | TPOT (ms) | tok/s | TTFT (ms) |
|---:|---:|---:|---:|---:|
| 20  | 220  | 26.24 | 2089 | 96  |
| 100 | 300  | 26.92 | 2037 | 95  |
| 200 | 400  | 29.16 | 1933 | 166 |
| 300 | 500  | 32.64 | 1814 | 216 |
| 400 | 600  | 32.36 | 1672 | 387 |
| 500 | 700  | 34.85 | 1577 | 429 |
| 700 | 900  | 50.19 | 1303 | 533 |
| 900 | 1100 | 59.37 | 1001 | 965 |

c=64 fixed -> B_crossover(seq_len) rises with seq_len -> margin (c − B_crossover) shrinks continuously -> TPOT climbs the whole way, not flat-then-knee (roofline's "sharp corner" is idealized; real curve is smooth) -> decline rate clearly **accelerates** past input_len=500-700 (tok/s drop per step: -2.5%,-5%,-6%,-8%,-6%,-17%,-23%) -> matches crossing `seq_len_threshold≈981` between eff_seq=900 and 1100, where no batch size can stay compute-bound anymore -> ✅ confirms the "context length tax": decode throughput degrades with growing context even at a fixed batch size, independent of concurrency, and degrades faster once the threshold is crossed.

**Caveat:** TPOT is averaged over all 400 decode steps of each request, each step at a different (growing) context length — `effective_seq_len` is an approximation, not a point measurement at one fixed context.

## Open items
- [x] A10G ridge point + architecture constants
- [ ] FP8 on A10G — confirmed not viable (no native tensor cores), pivoted to AWQ
- [x] Benchmark client: `sglang.bench_serving --max-concurrency` (closed-loop)
- [x] tpSize=1 (avoid NCCL confound)
- [x] Experiment 3 — fixed batch, sweep seq_len: done, confirms context-length tax + threshold
- [ ] `ncu`/`nsys` SM-util vs DRAM-util to settle: true compute-bound vs KV-cache-BW-bound (Exp 1), and the AWQ/BF16 ceiling gap (Exp 2)
