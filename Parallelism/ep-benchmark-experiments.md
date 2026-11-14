# EP (Expert Parallelism) benchmark experiments

Split out from [benchmark-experiments.md](benchmark-experiments.md): EP necessarily changes the model (MoE instead of dense Llama-3-8B), so its numbers are **not directly comparable** to that file's Experiment 1 TP sweep — different model, different FLOPs/params per token, different memory footprint. Keeping EP's own experiment numbering here rather than forcing it into the TP/PP sequence.

Deployment: same `sglang/prod/sglang-inference` Helm chart, `my-cluster` / `my-namespace`, node group `gpu-node-pool` — g5.12xlarge, 4x A10G, PCIe Gen4 x16 interconnect, **no NVLink** (same hardware as benchmark-experiments.md's Exp 1/2, so Experiment 2's measured busbw numbers there are still the right reference for "what does this fabric cost," even though the collective shape differs for EP). Model: `Qwen/Qwen1.5-MoE-A2.7B-Chat` (60 experts/layer, top_k=4, plus a shared expert; 14.3B total params but only ~2.7B activated/token; unquantized BF16, ~28.6GB total, but EP at tpSize=2 only needs ~14.3GB/GPU for the expert shard).

Two earlier attempts failed for unrelated reasons, in order: (1) `TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ` (8 experts/layer, top_k=2) — its ~11.6GB/GPU weight footprint at tpSize=2 left too little headroom for decode CUDA graph capture (bs up to 512), repeated CUDA-level kills (illegal memory access / OOM) even after dropping `memFractionStatic`. (2) `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` — a real sglang v0.5.22 loader bug, not a memory issue: that checkpoint packs a (zero-valued, architecturally absent) bias tensor per expert's `down_proj`, and `qwen2_moe.py`'s `load_weights()` only skips "extra GPTQ bias" in its non-expert weight-mapping branches — the `expert_params_mapping` branch has no such guard, so every rank crashed with `KeyError: 'model.layers.0.mlp.experts.w2_bias'`. Settled on the unquantized BF16 checkpoint above, which sidesteps the loader bug entirely and still fits comfortably once EP-sharded. 60 experts divides evenly by `epSize ∈ {2, 4}` (not by 1 — see Experiment 1's note on why `epSize=1` is still skipped).

Bench config reused from benchmark-experiments.md's Exp 1 methodology for internal consistency across EP's own sweep points (not for cross-file comparison): decode-heavy (`randomInputLen=20`, `randomOutputLen=500`), concurrency/`numPrompts` pairs c=1/20, c=64/192, c=256/512.

Confirmed against this chart's pinned image (`lmsysorg/sglang:v0.5.22`, `python/sglang/srt/arg_groups/fields/parallel.py`) that the flags are `--ep-size` (aliases `--expert-parallel-size`, `--ep`) and `--attn-dp-size` (current, non-deprecated spelling — `--enable-dp-attention` still works but is slated for removal after 2026-12-31).

How EP shards this model (confirmed in `python/sglang/srt/models/qwen2_moe.py`, `fused_moe_triton/layer.py`, `runtime_context.py`): `tp_size` is the width of the rank group, not a TP-exclusive knob — `attn_tp_size = tp_size // attn_dp_size // attn_cp_size` and `moe_tp_size = tp_size // ep_size // moe_dp_size` both carve up the *same* ranks along different axes. With `attn_dp_size=1` (default), attention is sharded as plain TP (weights sliced, all-reduce per layer, identical mechanism to benchmark-experiments.md Exp 1) on the same ranks that hold EP-sharded experts (whole experts per rank, no per-expert TP-slicing when `ep_size == tp_size`). So in Experiment 1 below, attention and experts coexist on one GPU group but communicate via two different collectives per layer: all-reduce for attention, all-to-all dispatch/combine for MoE token routing.

## Experiment 1 — Pure EP sweep (MoE, attention stays plain TP)

**Setup:** sweep `epSize ∈ {2, 4}` with `tpSize = epSize`, `attn_dp_size=1` (leave unset). `epSize=1` (single A10G) is skipped as a baseline: at `ep_size=1` all 60 experts land on one rank, so the full unquantized checkpoint (~28.6GB BF16) would need to fit on a single 24GB A10G — it doesn't, unlike the dense Llama-3-8B (BF16, ~16GB) used at TP=1 in benchmark-experiments.md Exp 1. `epSize=2` is this experiment's effective baseline (EP enabled at the smallest viable width) rather than "EP disabled vs. enabled." This makes `moe_tp_size = tp_size // ep_size // moe_dp_size = 1` at every point — experts are fully EP-sharded with no additional TP-slicing of any single expert, while attention keeps running as plain TP. Deliberately *not* mixing in DP-attention yet — that's Experiment 2 below.

**Prediction:** (fill in before each epSize run)
- EP's communication is token dispatch/combine (all-to-all), not all-reduce — a fundamentally different byte pattern than TP's per-layer all-reduce, so benchmark-experiments.md Experiment 2's busbw numbers (measured for all-reduce) only partially transfer; expect the no-NVLink/no-P2P tax to still apply, just via a different collective
- weight memory per GPU for the expert FFN blocks ≈ 1/epSize (unlike TP, each GPU holds whole experts, not slices of every expert) — attention/KV-cache memory does *not* shrink with epSize since attention stays full-TP-replicated, so the memory-headroom benefit on max concurrency should be smaller than the TP sweep saw
- at low concurrency, routing imbalance (some experts getting most of the tokens) could make EP's effective speedup worse than the ideal 1/epSize, independent of the comm tax — worth checking expert routing stats if the engine exposes them

**Result:** (in progress)

| ep_size | concurrency | num_prompts | TPOT (ms) | tok/s (output) | TTFT (ms) |
|---:|---:|---:|---:|---:|---:|
| 2 | 1   | 20  | 7.21  | 132.78  | 89.85    |
| 2 | 64  | 192 | 48.62 | 1076.77 | 408.75   |
| 2 | 256 | 512 | 64.23 | 1778.16 | 11404.24 |
| 4 | 1   | 20  | 5.55  | 169.20  | 98.57    |
| 4 | 64  | 192 | 37.81 | 1459.90 | 229.75   |
| 4 | 256 | 512 | 76.02 | 2834.81 | 300.90   |

Both epSize=2 and epSize=4 sweeps complete.

**epSize=4 vs epSize=2, same concurrency points:** epSize=4 beats epSize=2 on TPOT and tok/s at every point (TPOT ratio 4/2: 0.77 at c=1, 0.78 at c=64, 1.18 at c=256 — crosses over and gets *worse* at c=256, unlike benchmark-experiments.md's TP=4 vs TP=2 comparison, which never crossed 1.0). TTFT is dramatically better at epSize=4 across the board, most strikingly at c=256 (300.90ms vs. epSize=2's 11404.24ms — epSize=2 is deep in queueing collapse at this concurrency, epSize=4 isn't, same qualitative pattern as benchmark-experiments.md's TP=1-at-c=256 collapse). Two candidate explanations for the TPOT crossover at c=256, not yet distinguished: (1) at epSize=4 each rank holds only 15 experts (60/4) vs. epSize=2's 30 (60/2) — less routing-imbalance exposure per rank could mean a smaller tail, but the *measured* P99 TPOT at c=256 is actually higher for epSize=4 (95.31ms) than epSize=2 (74.39ms), cutting against that theory; (2) more likely, this is the same "realized batch size" effect noted in benchmark-experiments.md Exp 1 (TP=2 c=256) — epSize=4's measured `Concurrency: 210.07` (its actual realized average batch) is higher than epSize=2's `Concurrency: 197.16`, so epSize=4 is sustaining more genuinely-decoding sequences per step, which inflates per-step TPOT even while throughput and TTFT are both better. Needs the same reconciliation Experiment 2 in benchmark-experiments.md did for TP — not yet done for EP's all-to-all communication pattern.

## Experiment 2 (follow-up) — Attention DP + MoE EP combined

**Setup:** same MoE model as Experiment 1, add `--attn-dp-size` on top of Experiment 1's best/representative `epSize` point, comparing attention-as-TP (Exp 1) against attention-as-DP at the same total GPU count.

**Prediction:** (fill in once Experiment 1's EP-alone numbers are in — the question to answer is why DeepSeek-style serving replicates attention via DP instead of also tensor-splitting it, when the FFN experts are split via EP)

**Result:** (fill in)

## Experiment 3 (follow-up) — Expert placement/layout comparison

**Setup:** fixed at Experiment 1's representative `epSize` point (no sweep over epSize here — the variable under test is *how* experts are placed, not how many ranks). Confirmed in `python/sglang/srt/eplb/expert_location.py` / `fused_moe_triton/layer.py` (v0.5.22) that the **default placement is deterministic, not random**: `init_trivial()` assigns experts to ranks by contiguous index blocks (8 experts / epSize=4 → rank0={0,1}, rank1={2,3}, rank2={4,5}, rank3={6,7}, same split every layer) — there's no per-request randomness to account for. Compare three placements, same bench config/concurrency points as Experiment 1 each time:

1. **Trivial (baseline)** — `--init-expert-location trivial` (the default Experiment 1 already used, no change needed)
2. **EPLB-rebalanced** — `--enable-eplb --eplb-algorithm auto` with `--expert-distribution-recorder-mode stat` turned on first to capture real per-expert hit rates under this workload's traffic, then let EPLB move hot experts/add redundant copies (`--ep-num-redundant-experts`) based on the recording
3. **(optional) Hand-authored skew** — feed a deliberately bad static mapping via `--init-expert-location <path-to-json>` (e.g. cluster several historically-hot experts onto the same rank) to get a worst-case data point, confirming the direction of the effect rather than just EPLB's best case

The random synthetic prompts `bench_serving` generates won't naturally produce real routing skew (no semantic content to concentrate on specific experts) — if trivial vs. EPLB-rebalanced come out ~identical, that's the likely reason, not evidence EPLB doesn't matter; note this as a limitation rather than a negative result.

**Prediction:** (fill in before each placement run)
- under this benchmark's synthetic random-token traffic, routing is probably close to uniform across experts already, so trivial-vs-EPLB may show little difference — the real-world case EPLB targets is skewed *topic* traffic (e.g. code vs. natural language tokens hitting different experts at different rates), which a synthetic `randomInputLen`/`randomOutputLen` sweep doesn't reproduce
- the hand-authored-skew mapping should be the one place a clear regression shows up (some ranks overloaded, others idle) — useful as a sanity check that the measurement setup can detect a placement-quality difference at all, before trusting a "no difference" result from the other two
- EPLB's rebalancing has its own overhead (recording + occasional live expert-weight moves) — expect a small tax even in the best case, worth isolating from the placement-quality benefit itself

**Result:** (fill in — also capture `expert_distribution_recorder` output per placement to show the actual load distribution behind the TPOT/tok/s numbers, not just the aggregate)

## Open items
- [x] Exp 1 — pure EP sweep (epSize=2/4, attention stays TP; epSize=1 skipped, see Exp 1 setup note)
- [ ] Exp 1 — reconcile the epSize=4 c=256 TPOT crossover (see note under the results table) the same way benchmark-experiments.md Experiment 2 did for TP, but for EP's all-to-all pattern instead of all-reduce
- [ ] Exp 2 — attention DP + MoE EP combined, once Exp 1 is in
- [ ] Exp 3 — expert placement comparison (trivial vs. EPLB-rebalanced vs. hand-authored skew), once Exp 1's baseline point is in
