# 📏 Serving metrics glossary

vocabulary used throughout `flags.md` / `code-deep-dive.md` when talking about the effect of a flag. not flag-specific — a reference to link back to.

## per-request latency metrics

- **TTFT (time to first token)**: wall clock from request arrival to its first generated token.
  > `TTFT = queueing_delay + prefill_compute_time (+ scheduling stalls, e.g. stuck behind someone else's chunk)`
  under load, **queueing_delay often dominates** — that's why raising `max_running_requests` (flags.md §2) improves TTFT mostly by cutting queueing, not by making prefill compute faster.

- **TPOT / ITL (time per output token / inter-token latency)** — same concept, two names (TPOT more common in sglang/vLLM docs, ITL more common in benchmarking papers / sgl-eval output). avg wall clock between consecutive generated tokens during decode.

- **E2E (end-to-end) latency**: total wall time for one request.
  > `E2E ≈ TTFT + TPOT * (num_output_tokens - 1)`
  useful because it tells you which component (TTFT vs TPOT) actually dominates for a given workload — short-output workloads are TTFT-dominated, long-output workloads are TPOT-dominated.

- **tail latency (p50 / p90 / p99 of TTFT or TPOT)**: the mean hides exactly the kind of thing we keep finding — chunked-prefill decode-stalls (flags.md §4), the CUDA-graph eager-mode cliff (flags.md §2), decode-time retraction forcing a re-prefill (code-deep-dive.md §4). these are all **spikes for a minority of requests/steps**, not smooth degradation, so production SLOs are almost always set on p99, not the mean.

## system-wide throughput metrics

- **token throughput (tokens/sec)**: aggregate tokens produced across all concurrent requests per second. usually split into:
  - **prefill throughput** — tokens/sec while processing prompts (what a bigger `chunked_prefill_size` improves, via better arithmetic intensity per forward call)
  - **decode throughput** — tokens/sec while generating (what a bigger `max_running_requests` improves, by keeping the GPU fed past the bandwidth-bound region)

- **request throughput (req/sec)**: completed requests per second. diverges from token throughput when output length varies a lot across requests (e.g. one giant summarization request vs ten short chat replies) — matters for anything billed or SLO'd per-request rather than per-token.

- **goodput**: throughput counting **only** requests that meet a latency SLA (e.g. TTFT < X ms *and* TPOT < Y ms). this is the metric that actually matters for capacity planning — raw token throughput can look great while silently violating every user-facing latency guarantee. the chunked-prefill tradeoff (flags.md §4) is exactly a raw-throughput-vs-goodput tradeoff: bigger chunks raise prefill throughput/MFU but can tank decode goodput by stalling running requests past their TPOT SLA.

## the mechanism underneath all of the above

- **MFU (model FLOPs utilization)** / **arithmetic intensity**: fraction of the GPU's theoretical peak FLOPs actually achieved for a given forward call. this is the real quantity behind the "memory-bandwidth-bound vs compute-bound" roofline argument used repeatedly in these notes:
  - small batch (decode, flags.md §2) or small chunk (prefill, flags.md §4) → low MFU, GPU mostly idle waiting on HBM reads for the weights, extra tokens are nearly free
  - large batch/chunk → MFU rises toward a ceiling, extra tokens start costing real wall-clock time
  - **everything above (TTFT dropping then plateauing, TPOT staying flat then rising, throughput scaling then flattening) is a symptom of this one underlying curve.**

- **concurrency (number of requests in flight)**: not a performance metric itself, but the x-axis every throughput-latency tradeoff curve above is plotted against — "throughput vs. TPOT as concurrency increases" is the standard way to characterize a serving config, and it's literally tracing out the MFU curve from the bandwidth-bound region into the compute-bound region.
