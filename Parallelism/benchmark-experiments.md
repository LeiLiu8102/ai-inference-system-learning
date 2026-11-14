# Week 20/21 benchmark experiments — TP, NCCL bandwidth, EP+DP attention

Goal: validate the TP/PP/EP fundamentals from `node.md` against real measurements, continuing the Week 15/16 roofline work in [Quantization/benchmark-experiments.md](../Quantization/benchmark-experiments.md).

Deployment: `sglang/prod/sglang-inference` Helm chart, `my-cluster` / `my-namespace`, node group `gpu-node-pool` — g5.12xlarge, 4x A10G, PCIe Gen4 x16 interconnect, **no NVLink**. Model: `NousResearch/Meta-Llama-3-8B-Instruct` (dense, Exp 1/4). EP's MoE model and sweeps live in [ep-benchmark-experiments.md](ep-benchmark-experiments.md).

## Experiment 1 — TP scaling sweep (TP=1 / 2 / 4)

**Setup:** reuse the Week 15/16 decode-heavy bench config (`randomInputLen=20`, `randomOutputLen=500`), sweep `concurrency` for each of `tpSize ∈ {1, 2, 4}`. `engine.resources.*.nvidia.com/gpu` must match `tpSize` each time.

**Prediction:** (fill in before each tpSize run)
- weight memory / KV cache per GPU ≈ 1/tpSize (layernorm/RMSNorm params not split) → decode TPOT should drop, but by less than 1/tpSize because of the all-reduce after attention and after MLP each layer
- FLOPs per GPU ≈ 1/tpSize → prefill/compute-bound regime should scale faster per-GPU, independent of the memory-headroom effect on max concurrency
- at TP=4, no NVLink → all-reduce cost should be noticeably worse relative to TP=2 (more hops / more bytes over the same PCIe fabric)

**Result:** (fill in — TP=2 point 1 is c=1, in progress)

| tp_size | concurrency | num_prompts | TPOT (ms) | tok/s | TTFT (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1   | 8   | 32.80 (from Exp1 BF16) | 30      | 43     |
| 1 | 64  | 192 | 45.47 (from Exp1 BF16) | 1062.28 | 127.58 |
| 1 | 256 | 512 | 49.93 (from Exp1 BF16) | 1543    | 17,614 |
| 2 | 1   | 20  | 18.31 | 54.32   | 38.19  |
| 2 | 64  | 192 | 39.56 | 1308.28 | 141.25 |
| 2 | 256 | 512 | 92.64 | 2286.72 | 293.10 |
| 4 | 1   | 20  | 10.63 | 93.05   | 35.17  |
| 4 | 64  | 192 | 31.74 | 1701.73 | 181.84 |
| 4 | 256 | 512 | 85.43 | 2554.10 | 292.81 |

**Methodology bug found and fixed:** the chart's `benchmark.numPrompts` default (20) is fixed, but the original Exp1 (TP=1) sweep scaled `num_prompts` with concurrency (8/24/64/192/256/512/576/768 for c=1/4/16/64/128/256/384/512) to actually *sustain* the target concurrency rather than just burst it once. The first TP=2 c=64 attempt used `numPrompts=20` — since 20 < 64, `max_concurrency=64` never bound, peak concurrent requests was stuck at 20 (confirmed via `num_running_reqs` sampling), and the resulting "TPOT better but throughput worse" numbers were an artifact of comparing a true 192-prompt/64-concurrency steady state (TP=1) against an unintended 20-prompt burst (TP=2), not a real TP effect. Rerun with `numPrompts=192` (matching TP=1's methodology) is the corrected row above.

**TP=2 @ c=64 (corrected) vs c=1:** the TP=2 advantage shrinks a lot going from c=1 to c=64 — TPOT ratio (TP2/TP1) goes from 0.56 at c=1 to 0.87 at c=64 (much closer to "no benefit" than the ideal 0.5), tok/s ratio goes from 1.81 to 1.23, and TTFT flips from TP=2 being *better* (38.19 vs 43) to TP=2 being *worse* (141.25 vs 127.58). Consistent with the no-P2P/no-NVLink communication tax: the per-layer all-reduce payload (`batch_size * seq_len * hidden_size` per all-reduce, 2 all-reduces/layer) scales with batch size, while the fixed per-GPU compute/memory-bandwidth benefit from TP does not grow with it — so TP's win shrinks (and can reverse on TTFT) as the batch gets bigger. Needs Experiment 2's busbw numbers to confirm quantitatively whether this is purely a bandwidth story or has a fixed per-call latency tax (NCCL launch overhead) mixed in too.

**TP=2 @ c=256 — TPOT and TTFT move in opposite directions vs TP=1:** TPOT is now *worse* at TP=2 (92.64 vs 49.93, ~1.86x), but tok/s is *better* (2286.72 vs 1543, ~1.48x) and TTFT is dramatically better (293.10 vs 17,614 — TP=1 was deep in queueing collapse at this point, past its compute-bound ceiling; TP=2 isn't). `sglang.bench_serving`'s own `Concurrency: 205.64` field (its measured achieved average concurrency, not the `--max-concurrency` setting) is probably the key to reconciling this: TPOT is a per-step cost that scales with how many sequences are actually decoding together each step, so a config that avoids queueing collapse and therefore sustains a genuinely larger running batch will show *worse* TPOT even while being the better system overall (higher throughput, far lower tail latency). TP=1's historical run didn't capture this field — need to check whether TP=1 was actually running a smaller realized batch (throttled by its own queueing) to confirm this reconciles the numbers, rather than comparing TPOT across configs that silently ran different realized batch sizes.

**TP=2 note:** `mem_fraction_static=0.85` OOM'd during decode CUDA graph capture at tpSize=2 (custom allreduce setup failed — "peer access is not supported between these two devices", no CUDA P2P between these A10Gs, fell back to NCCL, whose comm buffers didn't fit the thin post-KV-cache headroom alongside the bs=512 graph capture workspace). Dropped to `0.80` to fix, kept `cuda_graph_max_bs_decode=512` for a clean comparison with the tpSize=1 baseline. Same `0.80` value carried over to tpSize=4 with no further OOM — so whatever headroom the fallback-NCCL comm buffers need didn't grow (much) going from 2 to 4 ranks.

**TP=4 — did NOT reverse like TP=1→2 did at c=256:** the original hypothesis (line 14, "no NVLink → all-reduce cost should be noticeably worse at TP=4 than TP=2") predicted TP=4 might be *worse* than TP=2 at high concurrency, maybe even worse than TP=1. That's not what happened — TP=4 beats TP=2 on both TPOT and tok/s at **every** concurrency point:

| concurrency | TPOT ratio (TP4/TP2) | tok/s ratio (TP4/TP2) | TTFT (TP4 vs TP2) |
|---:|---:|---:|---:|
| 1   | 0.58 | 1.71 | 35.17 vs 38.19 (TP4 better) |
| 64  | 0.80 | 1.30 | 181.84 vs 141.25 (TP4 worse) |
| 256 | 0.92 | 1.12 | 292.81 vs 293.10 (~tied) |

The TPOT ratio climbing toward 1.0 (0.58→0.80→0.92) is the same "TP's win shrinks as batch grows" pattern seen going from TP=1→2, but it never crosses 1.0 and reverses the way TP=1→2's TPOT did at c=256 (49.93→92.64, a regression).

**Update after running the 4-GPU nccl-tests (Experiment 2):** the "busbw is N-independent" guess above was wrong — measured peak busbw is ~3.89 GB/s at N=4 vs ~4.66 GB/s at N=2, about 16% lower, not flat. So TP=4's all-reduces really do move data more slowly per byte than TP=2's, not just "more hops of the same speed." That makes the TTFT story cleaner: TP=4 being worse than TP=2 at c=64 (181.84 vs 141.25ms) is consistent with a real, measured bandwidth deficit, not noise. What's still open is why this doesn't show up as clearly in TPOT at c=256 (TP=4 still *beats* TP=2 there) — most likely the queueing-collapse-avoidance benefit (TP=4's extra memory headroom sustaining a larger realized batch without falling into TP=1-style TTFT blowup) and the compute-parallelism benefit (4x vs 2x FLOPs/GPU) are large enough at c=256 to outweigh the ~16% slower comm path. See Experiment 2 for the measured busbw numbers behind this.

## Experiment 2 — NCCL / PCIe bandwidth (`nccl-tests all_reduce_perf`)

**Setup:** standalone job on the same g5 node (not through sglang), 2-GPU and 4-GPU all-reduce, sweep message size.

**Prediction:** compare measured `busbw` (not `algbw` — remember the `2*(n-1)/n` ring correction) against PCIe Gen4 x16 theoretical: 31.5 GB/s single-direction, 63 GB/s duplex. Expect busbw to land meaningfully under the theoretical ceiling (protocol overhead + no NVLink to fall back on).

**Result — 2-GPU** (job: [nccl-test-job.yaml](nccl-test-job.yaml), verified via `nvidia-smi -L` that the 2 scheduled GPUs were physically distinct — this node has time-slicing enabled, `nvidia.com/gpu.replicas=2` on top of 4 physical A10Gs, so this isn't guaranteed and must be checked every run):

| size | algbw (GB/s) | busbw (GB/s) |
|---:|---:|---:|
| 32KB | 1.51 | 1.51 |
| 256KB | 3.14 | 3.14 |
| 1MB | 4.37 | 4.37 |
| 8MB | 4.57 | 4.57 |
| 128MB | 4.66 | 4.66 |
| 1GB | 4.48 | 4.48 |

Plateau busbw ≈ **4.5-4.7 GB/s** at large message sizes. Avg bus bandwidth (nccl-tests' own summary, averaged across the whole size sweep): **2.30 GB/s**.

**Vs. prediction — worse than expected:**
- Peak busbw: ~4.66 GB/s.
- PCIe Gen4 x16 theoretical bandwidth: 31.5 GB/s (single direction).
- The measured value is only ~15% of the theoretical value.
- Normal protocol overhead does not explain this gap. Real P2P transfers usually reach 80-90% of the theoretical value.
- Cause: Experiment 1's engine log shows this error: `Custom allreduce failed ... peer access is not supported`. No GPU has direct P2P access to another GPU on this node.
- Without P2P, NCCL sends data through host memory: GPU → host → GPU. This path crosses the PCIe link twice. It also adds CPU copy overhead.
- This explains the large slowdown. Protocol overhead alone does not.

**Result — 4-GPU** (job: `nccl-test-4gpu`, same [nccl-test-job.yaml](nccl-test-job.yaml) with `-g 4` + a 4Gi `/dev/shm` emptyDir — default container `/dev/shm` (64Mi) was too small for the 4-rank SHM fallback path and crashed the test with "unhandled system error" before this fix; verified 4 distinct physical GPU UUIDs via `nvidia-smi -L`, topology still all-PHB, no NVLink):

| size | algbw (GB/s) | busbw (GB/s) |
|---:|---:|---:|
| 32KB | 0.99 | 1.48 |
| 256KB | 1.86 | 2.79 |
| 1MB | 2.44 | 3.66 |
| 8MB | 2.57 | 3.86 |
| 128MB | 2.60 | 3.89 |
| 1GB | 2.45 | 3.67 |

Plateau busbw ≈ **3.86-3.89 GB/s** at large message sizes. Avg bus bandwidth (nccl-tests' own summary): **2.02 GB/s**.

**2-GPU vs 4-GPU — busbw is NOT N-independent, it's lower at N=4:** peak busbw drops from ~4.66 GB/s (N=2) to ~3.89 GB/s (N=4), about **16% lower**, not flat as the simple ring-all-reduce theory predicts (the `2(N-1)/N` correction converges toward 2 for both — the theory says the *corrected* busbw should land in the same ballpark regardless of N, because the correction is designed to cancel out the extra hops). It doesn't fully cancel out here: going from 2→4 ranks doubles the hop count (`2(N-1)` = 2 steps at N=2, 6 steps at N=4), and some of that cost isn't a pure bandwidth tax — the log shows every hop going through `SHM/direct` (NCCL's shared-memory fallback path, confirming no CUDA P2P again), which likely carries a small fixed per-hop cost (extra kernel launch / sync / copy overhead) that a true point-to-point DMA path wouldn't have. More hops through that path means more of this fixed tax, even at message sizes large enough that the pure-bandwidth term should otherwise dominate.

This is a real, measured reason — not just speculation — for why **TP=4's TTFT was worse than TP=2's at c=64** in Experiment 1 (181.84ms vs 141.25ms): TP=4's all-reduces are moving through a genuinely slower (not just "more hops of the same speed") communication path than TP=2's.

**Connects to Experiment 1 — reconciling the TP=2 c=256 TPOT gap:** per-layer communication byte count is `batch_size * seq_len * hidden_size * 2` bytes per all-reduce, 2 all-reduces/layer, 32 layers, hidden_size=4096 for this model.

- Payload per all-reduce: use Experiment 1's measured *achieved* average concurrency (205.64, sglang's own `Concurrency` field, not the `--max-concurrency=256` setting) as the decode-step batch size, seq_len=1 for a decode step → `205.64 * 1 * 4096 * 2 bytes ≈ 1.68 MB`.
- Time per all-reduce: 1.68MB falls between the 1MB (4.37 GB/s) and 8MB (4.57 GB/s) busbw buckets measured above — interpolate to **~4.4 GB/s**. Using busbw (not algbw) here is the point: busbw already folds in the ring algorithm's `2(N-1)/N` correction, so `time = payload / busbw` is directly the wall-clock cost of one all-reduce, no extra factor needed. `1.68MB / 4.4GB/s ≈ 0.38ms`.
- All-reduces per decode step: 2/layer × 32 layers = 64.
- Estimated communication time per decode step: `64 × 0.38ms ≈ 24.5ms`.
- Against the measured TPOT (92.64ms, ≈ one decode step in steady state): communication explains **≈ 26%** of it. The remaining ~75% (~68ms) isn't communication — likely compute/memory-bandwidth limits on the GPU itself, sglang-side scheduling, and/or a fixed per-call tax from 64 kernel launches (Experiment 2's log shows these going through the `SHM/direct` NCCL fallback path, not direct P2P, which likely carries fixed per-hop overhead beyond pure bandwidth).

Caveats on this estimate, not yet tightened: (1) 205.64 is a run-average concurrency, actual per-step batch size fluctuates; (2) the 1MB-8MB busbw interpolation is linear, not measured at exactly 1.68MB — could re-run `nccl-tests` with `-b`/`-e` bracketing this size directly instead of interpolating; (3) TPOT ≈ one decode step is an approximation, not an exact equivalence. Net conclusion: communication is a real but minority contributor to the TP=2 c=256 TPOT regression — the original "no NVLink → comm tax" hypothesis (Experiment 1, line 14) is only partially right; something else (likely compute/scheduling-bound) accounts for most of the slowdown and hasn't been identified yet.

## Experiment 3 — Expert Parallelism (EP)

Moved to its own file: [ep-benchmark-experiments.md](ep-benchmark-experiments.md). EP requires swapping to a MoE model (Mixtral-8x7B-AWQ), so its numbers aren't directly comparable to this file's dense-model TP sweep (Exp 1) — different model, different FLOPs/params per token, different memory footprint. That file has its own experiment numbering (Exp 1 = pure EP sweep, Exp 2 = attention-DP + EP, Exp 3 = expert placement comparison).

## Experiment 4 — Pipeline Parallelism (PP) sweep, directly comparable to Experiment 1

**Setup:** same model (`NousResearch/Meta-Llama-3-8B-Instruct`, dense) and same Helm chart as Exp 1 — this is the point: reuse Exp 1's exact decode-heavy bench config (`randomInputLen=20`, `randomOutputLen=500`) and the identical concurrency/`numPrompts` sweep points (c=1/`numPrompts`=20, c=64/192, c=256/512), so every row lines up against the matching TP row in Exp 1's table for a true apples-to-apples comparison, not just a qualitative one. Sweep `ppSize ∈ {2, 4}` with `tpSize=1` (pure PP, no TP mixed in) — same GPU-request pairing rule as Exp 1 (`engine.resources.*.nvidia.com/gpu` must equal `ppSize`, or sglang requests more ranks than the Pod gets scheduled).

The chart currently only wires `--tp-size`/`--dp-size` into `statefulset.yaml` (see the `dpSize` conditional block) — needs the same treatment for `--pp-size`/`--pipeline-parallel-size` before this can run. Also check `--pp-max-micro-batch-size` (default unset) and `--pp-async-batch-depth` (default 0): with only `numPrompts`-worth of requests in flight, too few in-flight micro-batches at the low end of the concurrency sweep (c=1) could mean the pipeline never fills, so the bubble is maximal almost by construction there — worth noting in the result write-up rather than treating c=1's number as representative of PP's steady-state behavior.

**Prediction:** (fill in before each ppSize run)
- unlike TP, PP's cross-GPU communication is just activation hand-off at stage boundaries (point-to-point send/recv of the hidden state), not an all-reduce — no NVLink/no-P2P tax should hit as hard per-layer as it did for TP's all-reduce in Exp 1/2
- but PP introduces a pipeline bubble: at low concurrency (c=1) there's no second micro-batch to fill the bubble while stage 1 waits on stage 0, so TPOT/TTFT at c=1 should be *far worse* than TP=2/4's c=1 numbers in Exp 1 — the opposite ranking from what communication-cost reasoning alone would suggest
- at high concurrency (c=256), once enough requests are in flight to keep every stage busy, the bubble cost amortizes away and PP should start looking more competitive with TP on tok/s (ideal case: near-linear throughput scaling with no comm tax), though TPOT won't improve the way TP's did (each micro-batch still passes through all `ppSize` stages serially, so the latency floor doesn't shrink the way TP's all-reduce-but-parallel-compute floor does)
- per-GPU memory: each rank holds a contiguous slice of layers (not a slice of every layer's weights, like TP) — KV cache for a given sequence is split by layer-ownership the same way, so the memory-headroom story should look different from TP's "every GPU holds 1/tpSize of everything" story; worth checking whether this changes the max sustainable concurrency

**Result:** (fill in — pull the ppSize=4 vs tpSize=4 comparison out explicitly once both are in: same GPU count, same model, same bench config, only the parallelism axis differs)

## Open items
- [x] Confirm `tpSize`/GPU-request pairing doesn't collide with the time-slicing risk noted in NOTES.txt (verify `nvidia-smi -L` UUIDs differ across ranks)
- [x] Exp 1 — TP=1/2/4 sweep
- [x] Exp 2 — nccl-tests busbw vs PCIe theoretical (2-GPU and 4-GPU both done)
- [x] Exp 2 — reconcile TP=2 c=256 TPOT gap against measured busbw (communication ≈26% of TPOT, majority still unexplained — see analysis under Exp 2)
- [ ] Exp 3 — EP: moved to [ep-benchmark-experiments.md](ep-benchmark-experiments.md), see that file's own Open items
- [ ] Exp 4 — PP=2/4 sweep against Exp 1's exact bench config/concurrency points; needs `--pp-size` wired into `statefulset.yaml` first (not yet added, only `tp-size`/`dp-size` are)
