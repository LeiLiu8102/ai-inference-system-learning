# Week 20/21 benchmark experiments — TP, NCCL bandwidth, EP+DP attention

Goal: validate the TP/PP/EP fundamentals from `node.md` against real measurements, continuing the Week 15/16 roofline work in [Quantization/benchmark-experiments.md](../Quantization/benchmark-experiments.md).

Deployment: `sglang/prod/sglang-inference` Helm chart, `my-cluster` / `my-namespace`, node group `gpu-node-pool` — g5.12xlarge, 4x A10G, PCIe Gen4 x16 interconnect, **no NVLink**. Model: `NousResearch/Meta-Llama-3-8B-Instruct` (Exp 1), TBD MoE model for Exp 3.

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
| 4 | 1   | 20  | | | |
| 4 | 64  | 192 | | | |
| 4 | 256 | 512 | | | |

**Methodology bug found and fixed:** the chart's `benchmark.numPrompts` default (20) is fixed, but the original Exp1 (TP=1) sweep scaled `num_prompts` with concurrency (8/24/64/192/256/512/576/768 for c=1/4/16/64/128/256/384/512) to actually *sustain* the target concurrency rather than just burst it once. The first TP=2 c=64 attempt used `numPrompts=20` — since 20 < 64, `max_concurrency=64` never bound, peak concurrent requests was stuck at 20 (confirmed via `num_running_reqs` sampling), and the resulting "TPOT better but throughput worse" numbers were an artifact of comparing a true 192-prompt/64-concurrency steady state (TP=1) against an unintended 20-prompt burst (TP=2), not a real TP effect. Rerun with `numPrompts=192` (matching TP=1's methodology) is the corrected row above.

**TP=2 @ c=64 (corrected) vs c=1:** the TP=2 advantage shrinks a lot going from c=1 to c=64 — TPOT ratio (TP2/TP1) goes from 0.56 at c=1 to 0.87 at c=64 (much closer to "no benefit" than the ideal 0.5), tok/s ratio goes from 1.81 to 1.23, and TTFT flips from TP=2 being *better* (38.19 vs 43) to TP=2 being *worse* (141.25 vs 127.58). Consistent with the no-P2P/no-NVLink communication tax: the per-layer all-reduce payload (`batch_size * seq_len * hidden_size` per all-reduce, 2 all-reduces/layer) scales with batch size, while the fixed per-GPU compute/memory-bandwidth benefit from TP does not grow with it — so TP's win shrinks (and can reverse on TTFT) as the batch gets bigger. Needs Experiment 2's busbw numbers to confirm quantitatively whether this is purely a bandwidth story or has a fixed per-call latency tax (NCCL launch overhead) mixed in too.

**TP=2 @ c=256 — TPOT and TTFT move in opposite directions vs TP=1:** TPOT is now *worse* at TP=2 (92.64 vs 49.93, ~1.86x), but tok/s is *better* (2286.72 vs 1543, ~1.48x) and TTFT is dramatically better (293.10 vs 17,614 — TP=1 was deep in queueing collapse at this point, past its compute-bound ceiling; TP=2 isn't). `sglang.bench_serving`'s own `Concurrency: 205.64` field (its measured achieved average concurrency, not the `--max-concurrency` setting) is probably the key to reconciling this: TPOT is a per-step cost that scales with how many sequences are actually decoding together each step, so a config that avoids queueing collapse and therefore sustains a genuinely larger running batch will show *worse* TPOT even while being the better system overall (higher throughput, far lower tail latency). TP=1's historical run didn't capture this field — need to check whether TP=1 was actually running a smaller realized batch (throttled by its own queueing) to confirm this reconciles the numbers, rather than comparing TPOT across configs that silently ran different realized batch sizes.

**TP=2 note:** `mem_fraction_static=0.85` OOM'd during decode CUDA graph capture at tpSize=2 (custom allreduce setup failed — "peer access is not supported between these two devices", no CUDA P2P between these A10Gs, fell back to NCCL, whose comm buffers didn't fit the thin post-KV-cache headroom alongside the bs=512 graph capture workspace). Dropped to `0.80` to fix, kept `cuda_graph_max_bs_decode=512` for a clean comparison with the tpSize=1 baseline.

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

**Vs. prediction — much worse than expected:** peak busbw (~4.66 GB/s) is only **~15% of the PCIe Gen4 x16 single-direction theoretical (31.5 GB/s)**, not just "meaningfully under" it. This is too large a gap to be protocol overhead alone (real P2P over this link would typically still reach 80-90% of theoretical). Matches the custom-allreduce failure from Experiment 1's engine logs (`Setup Custom allreduce failed ... peer access is not supported`) — with no CUDA P2P, NCCL most likely routes through host-pinned memory (GPU→host→GPU, crossing the PCIe link twice plus CPU-side copy overhead) instead of direct device-to-device DMA, which would explain a multi-x slowdown beyond simple protocol tax.

**Result — 4-GPU:** not yet run (needs all 4 physical GPUs free — currently 2 are held by the TP=2 engine pod).

**Connects to Experiment 1 (TODO — reconcile the TP=2 c=256 TPOT gap):** per-layer communication byte count is `batch_size * seq_len * hidden_size * 2` bytes per all-reduce, 2 all-reduces/layer, 32 layers, hidden_size=4096 for this model. At TP=2 c=256, the achieved average concurrency was 205.64 (Experiment 1) — use that as the decode-step batch size, seq_len=1 for a decode step, to get the per-all-reduce payload, look up the matching busbw bucket above, and multiply out across 64 all-reduces (2 × 32 layers) to estimate total communication time per decode step. Compare that estimate against the measured TPOT (92.64ms) to see how much of the TP=2 slowdown at high concurrency is explained by communication alone vs. something else.

## Experiment 3 — Attention DP + MoE EP

**Setup:** swap to a MoE model (Mixtral-8x7B-AWQ fits in 4x24GB; alternative: a Qwen-MoE variant) and bring up EP across the 4 A10Gs. Need to verify this sglang version's actual flags first (`--ep-size`, `--enable-dp-attention` — check `python3 -m sglang.launch_server --help` before trusting these names).

**Prediction:** (fill in once the EP/DP-attention mechanics are worked through — why does DeepSeek-style serving replicate attention via DP instead of also tensor-splitting it, when the FFN experts are split via EP?)

**Result:** (fill in — also capture expert routing stats if the engine exposes them)

## (optional) PP bubble demo

Single-node 4-GPU PP=4 vs TP=4 at matched global batch size — mostly to *feel* the pipeline bubble, not a rigorous sweep, since PP's real use case is cross-node.

## Open items
- [ ] Confirm `tpSize`/GPU-request pairing doesn't collide with the time-slicing risk noted in NOTES.txt (verify `nvidia-smi -L` UUIDs differ across ranks)
- [ ] Exp 1 — TP=1/2/4 sweep
- [ ] Exp 2 — nccl-tests busbw vs PCIe theoretical
- [ ] Exp 3 — verify EP/DP-attention flag names against this sglang version, then MoE run
- [ ] Decide whether to bother with the PP bubble demo
