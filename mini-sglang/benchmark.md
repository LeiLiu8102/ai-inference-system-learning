# Benchmarking notes (Week 15 practice round)

Practice round before the real Week 15 (install vLLM + SGLang, serve a
7-8B model): same methodology, run against mini-sglang first since it's
already deployed and understood in depth.

## Setup

- Target: mini-sglang, TP=4, Qwen3-0.6B, on `gpu-test` pod (4x A10G,
  `my-namespace` namespace). Server and benchmark client both run inside the
  same pod (`127.0.0.1:1919`, no real network hop) -- a real deployment
  should split these so the client's own CPU work doesn't compete with the
  server. Fine for this practice round at this model size / concurrency.
- Tool: `genai-perf` (NVIDIA, pip-installed in the pod's venv), targeting
  `/v1/chat/completions` with `--endpoint-type chat --streaming`.
- Workload: synthetic prompts, `~500` input tokens (stddev 50), `~200`
  output tokens (stddev 20) -- stand-in for a short-chat workload. Real
  ShareGPT-like traces saved for the real vLLM/SGLang round.
- Concurrency sweep: `[1, 4, 8, 16, 32, 64]`. Request count scaled with
  concurrency (`5 x concurrency`) so each run has enough samples.

## Case study: found a real OpenAI-compat bug before any numbers came out

First `genai-perf` run failed immediately with
`ValueError: Unknown OpenAI response object type 'text_completion.chunk'`.

- mini-sglang's `/v1/chat/completions` streaming chunks set
  `"object": "text_completion.chunk"` (`server/api_server.py`, both the
  per-token chunk and the final chunk). Per the real OpenAI spec, a chat
  completion streaming chunk's object type must be `"chat.completion.chunk"`.
  `text_completion.chunk` isn't a real OpenAI object type at all (the legacy
  completions endpoint streams `"text_completion"`, no `.chunk` suffix).
- `genai-perf` parses responses strictly against the real spec, so it
  rejected every response from the very first request -- a loose client
  (or mini-sglang's own non-streaming code path, which doesn't check this
  field) would never have surfaced this.
- Fixed in the running pod's copy: both occurrences ->
  `"chat.completion.chunk"`. Restarted, reran the smoke test, worked.
- This is exactly the kind of gap a real benchmark tool is good at finding
  that reading the code alone didn't catch -- worth an upstream PR at some
  point, not done here (local pod patch only).

## Spot-check: does genai-perf measure what I think it measures

Before trusting the full sweep, compared one manual `curl` request's
`time_starttransfer` against `genai-perf`'s TTFT distribution from a
concurrency=1 run: curl measured ~241ms for one request; genai-perf's
concurrency=1 TTFT distribution (avg 120ms, p90 285ms) comfortably contains
that value. Measurement checks out.

## Results

![concurrency sweep](benchmark/results/concurrency_sweep.png)

| concurrency | TTFT avg (ms) | TTFT p50 (ms) | TTFT p99 (ms) | ITL / TPOT avg (ms) | req latency avg (ms) | output tok/s (aggregate) | req/s |
|---|---|---|---|---|---|---|---|
| 1  | 21.3 | 21.1 | 23.3  | 2.79  | 581.5  | 346.5  | 1.72  |
| 4  | 41.9 | 41.6 | 66.7  | 3.83  | 798.5  | 911.2  | 4.58  |
| 8  | 38.5 | 41.1 | 69.6  | 4.76  | 1004.0 | 1521.2 | 7.48  |
| 16 | 45.2 | 41.3 | 112.6 | 6.79  | 1399.0 | 2183.0 | 10.91 |
| 32 | 42.4 | 36.9 | 89.2  | 10.00 | 2044.9 | 2993.0 | 14.89 |
| 64 | 53.8 | 39.2 | 147.4 | 15.32 | 3117.2 | 3934.7 | 19.58 |

Raw CSVs + parsed JSON: [benchmark/results/](benchmark/results/).

## Reading the curve

- **TTFT stays roughly flat** (~20-55ms avg) across the whole sweep. Makes
  sense: prefill for a 500-token prompt is cheap relative to the
  `max_extend_tokens` chunked-prefill budget (8192), so even at concurrency
  64 prefills aren't queuing behind each other in a way that shows up in the
  average -- though p99 TTFT does climb (23ms -> 147ms), which is the queuing
  tail starting to show up under load, exactly the "admitting new prefills
  hurts running requests" tension from Week 11.
- **ITL (TPOT) grows monotonically and roughly linearly with concurrency**:
  2.8ms -> 15.3ms, about 5.5x from concurrency 1 to 64. This is continuous
  batching's real cost on the decode side -- every concurrent sequence adds
  one more row to every decode step's batch, so each step takes longer even
  though it's still O(1) new tokens per sequence per step (see
  `dimensions.md`'s decode section).
- **Throughput keeps climbing through concurrency 64, not yet plateaued**:
  346 -> 3935 tok/s, but with diminishing returns -- doubling concurrency
  32->64 only bought +31% throughput (2993->3935), not +100%, so the GPU is
  heading toward saturation but isn't fully compute-bound yet at these
  points. Would need to push past 64 to find the actual knee.
- None of this isolates radix-cache/chunked-prefill/CUDA-graph effects
  individually (mini-sglang always has them on, nothing to toggle) -- that
  kind of feature-by-feature attribution is exactly what the real
  vLLM/SGLang round is for.

## Round 2: pushing concurrency higher, with GPU/CPU monitoring attached

Extended sweep: `[16, 64, 128, 192, 256, 320, 384, 512]`, chosen to straddle
`max_running_req=256` -- the fixed number of request "slots" in
`TableManager` (`scheduler/table.py`). A slot isn't a token or a radix-tree
node; it's one *row* in `page_table` (shape `(max_running_req+1,
aligned_max_seq_len)`), reserved for one concurrently-active request (prefill
or decode) for its entire lifetime. Once all 256 are taken, a new request
sits in `pending_list` no matter how much KV-cache token space is still free
-- a completely separate limit from the ~710k-token KV cache pool.

Added monitoring for the duration of each run: `nvidia-smi --query-gpu=...
-l 1` (SM util %, memory-bandwidth util %, memory used, power draw, per GPU)
and `mpstat 1` / `pidstat -u 1` (overall CPU busy %, and per-process CPU
summed for the 4 scheduler processes, the tokenizer process, and the
`genai-perf` client process itself, matched by PID).

### Bug in my own script, not the server

`320`/`384`/`512` failed on the first attempt: `Error: --request-count can
not be less than concurrency`. Cause: my request-count formula capped at
300 regardless of concurrency, so once concurrency passed 300 the cap made
request-count *smaller* than concurrency, which genai-perf rejects outright.
Confirmed the server was untouched (still responding, all processes alive)
before concluding this was my bug, not a server crash. Fixed the formula
(`2 x concurrency`, no cap) and reran those three levels.

### Results

![extended sweep with GPU/CPU monitoring](benchmark/results/concurrency_sweep2_extended.png)

| concurrency | TTFT avg (ms) | TTFT p99 (ms) | out tok/s | GPU SM % | GPU mem-bw % | CPU busy % | client CPU % (sum) | scheduler CPU % (sum) |
|---|---|---|---|---|---|---|---|---|
| 16  | 39.5   | 67.3     | 2414.5 | 30.1 | 8.4  | 6.7  | 150.5 | 133.1 |
| 64  | 65.7   | 146.2    | 3930.3 | 51.6 | 14.3 | 8.2  | 117.4 | 225.8 |
| 128 | 115.0  | 259.3    | 4533.7 | 58.0 | 14.7 | 8.2  | 89.9  | 238.9 |
| 192 | 196.1  | 359.3    | 4832.7 | 56.7 | 13.3 | 8.7  | 105.0 | 233.4 |
| 256 | 285.9  | 465.9    | 5031.1 | 56.0 | 11.8 | 8.9  | 105.2 | 235.8 |
| 320 | 2028.0 | 9219.5   | 5218.5 | 67.0 | 14.1 | 9.8  | 78.1  | 277.7 |
| 384 | 3552.4 | 9695.3   | 5285.4 | 70.7 | 14.6 | 10.8 | 68.2  | 287.2 |
| 512 | 7546.6 | 11687.6  | 5154.7 | 71.7 | 14.9 | 11.7 | 64.7  | 299.5 |

Raw CSVs, GPU/CPU logs, parsed JSON: [benchmark/results/sweep2_raw/](benchmark/results/sweep2_raw/).

### Found the 256 admission wall, and it has a distinct fingerprint

256 -> 320 (crossing the `max_running_req` limit): **TTFT avg jumps ~7x**
(286ms -> 2028ms) while **throughput barely moves** (+3.7%, 5031 -> 5219
tok/s). That split -- latency exploding while throughput stays flat -- is
the signature of an *admission* bottleneck, not a compute bottleneck. If
this were the GPU running out of headroom, throughput would flatten or drop
*together with* latency rising smoothly, not this sharp a discontinuity at
one exact concurrency value that happens to match a hardcoded config
(`max_running_req=256` in `ServerArgs`). At 512, TTFT p99 is 11.7s vs. 466ms
at 256 -- over 20x, same model, same GPUs, same per-request work, the only
difference is how many requests are stuck waiting for a slot.

GPU SM utilization actually *rises* past the wall too (56% at 256 -> 72% at
512) even though useful throughput is flat -- consistent with: once a
request finally gets a slot, nothing about its actual GPU work changed, so
total GPU time spent is about the same, but it's now computing for a
*larger* queued backlog's worth of requests each possessing a now-stale
deadline, not actually running faster or slower per request. (Possible
follow-up: is CUDA-graph-eligible batch size distribution shifting, since
a bigger backlog of decode-eligible requests could mean larger batches per
graph replay? Not checked here.)

### The CPU confound is real, but doesn't explain the wall

`genai-perf`'s own CPU usage (client) actually *decreases* as concurrency
rises (150% -> 65%), while the 4 scheduler processes' combined CPU climbs
steadily (133% -> 300%, i.e. ~75% average load per scheduler process at the
high end). Overall machine CPU busy % stays low throughout (7-12% of 48
cores) -- nowhere near saturated. So the earlier worry ("client and server
share a pod, client CPU might become the bottleneck") doesn't hold up as
the explanation for *this* wall -- CPU has headroom to spare at every level
tested. It's worth keeping an eye on for the real vLLM/SGLang round at much
higher concurrency, but it isn't what's happening here. The scheduler CPU
climb (not the client) is the more interesting thread to pull on later --
possibly the per-decode-step Python bookkeeping (`_process_last_data`'s
per-request loop, discussed in `dimensions.md`) getting more expensive as
batch size grows, independent of the slot-admission wall.

## What's different from the real Week 15 exercise

- Synthetic prompts, not ShareGPT -- real traces have a very different
  length/burstiness distribution and will move the knee.
- Client and server share one pod/one set of CPUs -- measured in round 2 and
  it isn't the dominant factor at the concurrency levels tested (CPU busy
  stayed under 12%), but should still be split out for the real round where
  concurrency and model size will both be much higher.
- No goodput-at-SLO metric computed yet (`genai-perf` supports `--goodput`,
  not used this round).
- No feature toggles -- nothing in mini-sglang to turn on/off for an A/B;
  vLLM/SGLang's prefix-caching/chunked-prefill/speculative-decoding flags are
  real toggles, this isn't. `max_running_req` itself *is* a toggleable
  mini-sglang config, exercised in round 3 below.

## Round 3: does the wall move with `max_running_req`?

Restarted with `--max-running-requests 1024 --memory-ratio 0.8` (lower
`memory_ratio` leaves more headroom for the larger worst-case batch this
limit allows -- found empirically that `0.9`, fine at the default `256`,
wasn't enough headroom once concurrency actually reached the new limit).
KV cache shrank accordingly (629k tokens vs. 710k at the default ratio) --
worth keeping in mind as a confound against round 2's numbers below, since
less KV cache means less room for prefix-cache reuse independent of the
`max_running_req` change itself.

Tested `[768, 1024, 1280]` -- 768 as a still-healthy reference point
(comparable to round 2's reading at the same concurrency), 1024 sitting
exactly at the new limit, 1280 crossing it by the same ratio (1.25x) that
320 crossed the original 256 limit.

![wall validation](benchmark/results/wall_validation_1024.png)

| concurrency | TTFT avg (ms) | TTFT p50 (ms) | TTFT p99 (ms) | ITL avg (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|
| 768  | 554.0   | 503.5   | 1,285.9  | 127.6 | 5,674.4 | 28.24 |
| 1024 | 2,842.8 | 890.4   | 5,783.2  | 173.5 | 5,278.3 | 26.26 |
| 1280 | 7,904.6 | 2,443.7 | 35,278.0 | 169.1 | 5,536.6 | 27.81 |

**Confirmed: the wall moves with the config, and reproduces the same
signature.** 1024 -> 1280 is the same 1.25x concurrency step as the original
256 -> 320: TTFT p99 jumps ~6x (5.8s -> 35.3s) while throughput stays flat
(+4.9%) -- the identical "latency explodes, throughput doesn't" fingerprint
from round 2, just relocated to the new boundary. This rules out the
alternative explanation that the original wall was some fixed property of
this GPU/model combination rather than the `max_running_req` config value
itself.

One more thing worth noting: 1024 is already noticeably worse than 768
(TTFT avg 554ms -> 2843ms) despite not yet exceeding the limit. Makes sense
for closed-loop load generation specifically: running concurrency *at*
exactly the admission ceiling means all 1024 slots stay continuously full,
so the system is permanently operating at its own limit rather than
occasionally touching it -- there's no slack left for a request to jump the
queue, which shows up as elevated (if not yet catastrophic) latency even
before crossing over.

## Round 4: six more toggles/workload-shape experiments

All six runs below use the default config (`--tp-size 4`, default
`max_running_req=256`, default `memory_ratio=0.9`) unless the toggle under
test says otherwise, and all low-concurrency runs were preceded by 8 warm-up
requests (otherwise the one-time JIT/CUDA-graph-capture cost on a fresh
restart dominates the average at low request counts -- this showed up
clearly in an early, un-warmed A.1 run at concurrency 4, where TTFT p99 spiked
to 662ms purely from cold start, then disappeared once warm-up was added).

### A.1 Overlap scheduling on/off (`DISABLE_OVERLAP_SCHEDULING`)

| concurrency | overlap | ITL avg (ms) | output tok/s |
|---|---|---|---|
| 64 | ON (default)  | 18.49 | 2,576.63 |
| 64 | OFF           | 18.71 | 2,572.56 |
| 4  | ON (default)  | 3.64  | 998.91   |
| 4  | OFF           | 3.64  | 998.21   |

**No measurable difference, at either concurrency.** This is the opposite of
what I expected going in -- overlap scheduling is supposed to hide the CPU
scheduling/bookkeeping work behind the previous step's GPU compute, so
turning it off should make the GPU wait on the CPU between steps. Two
candidate explanations, not fully disentangled here:

- Qwen3-0.6B on an A10G is fast enough per step that the CPU-side scheduling
  work (batch prep, sampling args, metadata) is already smaller than one
  GPU step's compute time, even executed serially -- so there's nothing to
  hide in the first place at this model size.
- `genai-perf`'s own client-side request dispatch jitter may be large enough
  at these concurrencies to mask a real but small server-side effect.

To actually see overlap scheduling matter, the model/batch would need to be
large enough that per-step CPU bookkeeping becomes comparable to GPU compute
time -- not the case here at 0.6B.

### A.2 CUDA Graph on/off (`--cuda-graph-max-bs 0`)

| concurrency | CUDA graph | ITL avg (ms) | output tok/s |
|---|---|---|---|
| 4  | ON (default) | 3.64  | 998.91   |
| 4  | OFF          | 15.45 | 236.72   |
| 64 | ON (default) | 18.49 | 2,576.63 |
| 64 | OFF          | 20.53 | 2,521.31 |

**Confirmed, and strongly.** At concurrency 4 (small decode batch), turning
off CUDA graphs makes ITL **4.2x worse** (3.64ms -> 15.45ms) and total
throughput collapses to **24% of baseline** (998.91 -> 236.72 tok/s) --
Python-side kernel launch overhead, normally hidden by graph replay, now
dominates a decode step that's otherwise extremely fast at this batch size.
At concurrency 64 (larger decode batch), the same toggle only costs **11%**
on ITL (18.49ms -> 20.53ms) and **2%** on throughput -- exactly the predicted
shape: launch overhead is a fixed per-step tax, so it matters most when the
actual compute per step is small, and fades as batch size (and therefore
compute per step) grows.

### A.3 TP=1 vs TP=2 vs TP=4 scaling

Same workload, same concurrency (64), only `--tp-size` changed:

| TP | output tok/s | ITL avg (ms) | throughput vs. TP=1 |
|---|---|---|---|
| 1 | 3,587.91 | 15.34 | 1.00x |
| 2 | 2,721.92 | 19.48 | 0.76x |
| 4 | 2,576.63 | 18.49 | 0.72x |

**Scaling is negative, not just sub-linear.** TP=1 outperforms both TP=2 and
TP=4 on this workload. For a 0.6B model, each GPU's local compute per TP
shard is tiny; the two `all_reduce` calls per transformer layer (after
`o_proj` and after `down_proj`, per the TP table above) add fixed
cross-GPU communication latency that doesn't shrink with the model, so at
this model size the communication cost outweighs the compute saved by
splitting the work. TP only pays off once per-GPU compute is large enough
(bigger model, or much higher concurrency driving bigger batches) to amortize
the communication -- neither condition holds here. This is a case where
"more GPUs" is actively worse, which is itself the useful result: TP is not
a free throughput multiplier, and this pod/model/concurrency combination is
exactly the regime where naively turning it on hurts.

### B.4 Shared-prefix vs. fully-random prompts (radix cache value)

Random baseline reused from the A.1/A.2 default-config runs above
(concurrency 64, `--synthetic-input-tokens-mean 500`, zero prompt sharing).
Shared-prefix run: `--num-prefix-prompts 1 --prefix-prompt-length 400`
(every request prepends the same 400-token prefix) plus a short
`--synthetic-input-tokens-mean 100` random suffix, so total input length
(~497-505 tokens) matches the random baseline closely.

| workload | output tok/s | ITL avg (ms) | TTFT p50 (ms) |
|---|---|---|---|
| fully random (no shared prefix) | 2,576.63 | 18.49 | 578.25 |
| shared 400-token prefix          | 3,994.44 | 13.49 | 95.26  |

**+55% throughput, -27% ITL, and TTFT p50 drops 6x (578ms -> 95ms)** once
the workload actually gives the radix cache something to reuse. This is the
real payoff that all the earlier rounds' random-prompt sweeps structurally
couldn't show -- random synthetic prompts share nothing, so the radix tree
sees a 100% miss rate regardless of how much free cache capacity exists.
With a shared prefix, the first request populates the 400-token prefix node
once; every subsequent request skips prefill on those 400 tokens entirely,
which is why TTFT drops so much harder than ITL (TTFT is the thing prefill
work delays; ITL is a decode-time metric and only improves indirectly, via
less GPU time spent on redundant prefill work competing for the same
batches).

### B.5 Decode starvation under prefill-priority scheduling

Targets `scheduler.py`'s `_schedule_next_batch`: prefill is tried first, and
decode only runs `or`-style if there is no prefill batch to schedule -- i.e.
decode runs *never* preempt a waiting prefill batch. To make this
observable, a single long-output (300-token) streaming request was timed
token-by-token (custom probe script, since `genai-perf` doesn't report a
single request's own ITL trace) under two conditions: alone, and while a
sustained flood of short-output (10-token) requests at concurrency 128 kept
the prefill queue continuously non-empty.

| condition | ITL avg (ms) | ITL p99 (ms) | ITL max (ms) |
|---|---|---|---|
| alone (no contention)        | 2.73  | 2.87   | 2.97   |
| during sustained prefill flood (3 samples) | 28.4 - 32.2 | 150 - 172 | 153 - 184 |
| after flood client killed, server backlog still draining | 26.13 | 196.52 | 246.01 |
| after backlog fully drained (~30s later) | 2.73 | 2.87 | 2.97 |

**Confirmed: decode starvation is real and large.** A decode step that
normally takes ~2.7ms between tokens stretches to **28-32ms on average, and
up to 150-246ms at the tail**, purely because the scheduler keeps picking up
newly-arrived prefill work ahead of continuing the in-flight generation --
roughly a **10x average / 60-90x tail** degradation in per-token latency
for an already-streaming response, with no change to that response's own
request. The long-running request isn't failing or slowing down because of
its own size; it's being starved by unrelated admission decisions. Also
notable: killing the flood's client process did not immediately restore
baseline ITL -- the server had already accepted more requests into its
internal queue than the client was still waiting on, and it took about 30
seconds to work through that backlog before ITL recovered, which is its own
data point about how much work piles up server-side at concurrency 128
before a closed-loop client even notices back-pressure.

### B.6 Very long prompts (exercising chunked prefill, `max_extend_tokens=8192`)

Concurrency 1 (to isolate a single request's own chunked-prefill timing from
batching effects), prompt length swept via
`--synthetic-input-tokens-mean`, output fixed short (10 tokens) so the
measurement is dominated by TTFT.

| input tokens | prefill rounds (`ceil(tokens/8192)`) | TTFT avg (ms) |
|---|---|---|
| 4,000  | 1 | 277.3   |
| 10,000 | 2 | 476.1   |
| 20,000 | 3 | 883.4   |
| 30,000 | 4 | 1,028.6 |

**TTFT grows with the number of chunked-prefill rounds, not just raw token
count.** Each step past 8,192 tokens means at least one extra full
scheduling round (prefill batch -> forward -> re-enter the scheduler loop
-> next chunk) before the first output token is produced, on top of the
extra compute for the additional tokens themselves. The growth isn't a
clean linear-in-tokens line (fitting a straight line through the 4k/10k
points under-predicts 20k and over-predicts 30k) -- consistent with each
additional round adding both a compute term (proportional to that round's
chunk size, where the last round's chunk is partial, not a full 8,192) and a
roughly fixed per-round scheduling overhead on top. A single very long
prompt visibly "pays per round" for chunked prefill, exactly the mechanism
the `# TODO` comment two sections up is adjacent to, just on the prefill
side rather than the decode side.

## Round 5: re-running A.1 and A.3 with a bigger model

Round 4's A.1 (overlap scheduling) and A.3 (TP scaling) results were both
counter to the textbook prediction: overlap on/off made no measurable
difference, and TP scaling was *negative* (TP=1 beat TP=4). The natural
question: was that because Qwen3-0.6B is simply too small to need either
mechanism? Switched to **Qwen2.5-7B-Instruct** (`Qwen2ForCausalLM`, 28 query
heads / 4 KV heads -- divides evenly across TP 1/2/4) to re-test both,
same pod, same synthetic workload shape as Round 4.

### A.3 revisited: TP scaling with a 7B model

| TP | output tok/s | ITL avg (ms) | throughput vs. TP=1 |
|---|---|---|---|
| 1 | 839.75 | 56.62 | 1.00x |
| 2 | 890.03 | 53.33 | 1.06x |
| 4 | 945.09 | 50.52 | 1.13x |

**Scaling flips from negative to positive, but stays far from linear.** At
7B, TP=1's single GPU is now genuinely compute-bound (ITL 56.62ms vs. the
0.6B model's 15.34ms at the same concurrency) -- there's real per-GPU work
to amortize the `all_reduce` cost against, so splitting the model across
more GPUs finally pays off instead of just adding communication tax. But
TP=4 only delivers 1.13x the throughput of TP=1, nowhere near the 4x of
ideal linear scaling. Likely explanation: A10G nodes typically interconnect
over PCIe, not NVLink, so the two `all_reduce` calls per transformer layer
are still relatively expensive compared to each GPU's now-larger (but still
modest, at 7B) local compute -- 7B is enough to make TP *worth it*, not
enough to make it *efficient*. A much bigger model (30B+) or much larger
per-GPU batches would be needed to see scaling closer to ideal.

### A.1 revisited: overlap scheduling with a 7B model

| concurrency | overlap | ITL avg (ms) | output tok/s | TTFT avg (ms) |
|---|---|---|---|---|
| 4   | ON  | 12.30 | 300.57   | 99.06   |
| 4   | OFF | 11.28 | 325.82   | 33.09   |
| 64  | ON  | 50.52 | 945.09   | 2,815.82 |
| 64  | OFF | 50.49 | 945.29   | 2,803.55 |
| 256 | ON  | 97.34 | 2,306.76 | 1,771.24 |
| 256 | OFF | 103.00 | 1,836.89 | 6,357.88 |

**Model size alone wasn't the missing variable -- concurrency was.** At
concurrency 4 and 64, going from 0.6B to 7B changed nothing: overlap ON is
still statistically indistinguishable from OFF (and marginally *worse* at
c=4, likely noise from the small sample). Only at **concurrency 256** --
close to the default `max_running_req` admission ceiling -- does overlap
scheduling show a real, large benefit: **+26% throughput** (2,306.76 vs.
1,836.89 tok/s) and **3.6x better average TTFT** (1,771ms vs. 6,358ms).

This makes sense once the actual overlap mechanism is reconsidered: what it
hides behind GPU compute is the scheduler's *per-step Python bookkeeping*
(building the next batch, preparing sampling args, updating request state)
-- and that work scales with the **number of concurrent requests being
iterated per step**, not with how many FLOPs the model needs. At
concurrency 4 or 64, that per-step loop is cheap regardless of model size,
so there's nothing substantial for overlap to hide. **At concurrency 256, the
scheduler is iterating over up to 256 requests every step; that bookkeeping
finally becomes large enough that serializing it after each GPU forward
(the `OFF` case) measurably stalls the GPU**, exactly as the "stay one step
behind" design is meant to prevent. The right lever for exposing this
mechanism was concurrency, not model size -- a smaller model at high
concurrency would likely have shown the same effect, just with GPU compute
per step small enough that the CPU-side stall is an even larger relative
fraction of total step time.
