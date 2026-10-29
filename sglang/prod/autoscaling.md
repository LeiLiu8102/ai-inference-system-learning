# Autoscaling for LLM Serving

## Classic ML serving baseline

- Use VPA and HPA
- Metrics: QPS, P99 latency, CPU utilization

---

## 1. Why classic metrics don't work for LLMs

- **Workload varies a lot per request** — prompt length, output length, prefix-cache hit/miss. Same QPS can mean very different GPU cost, so QPS isn't a stable unit of capacity.
- **CPU utilization is near-meaningless** — the bottleneck is GPU, not CPU. Low CPU util doesn't mean headroom; high CPU util doesn't mean saturation (could just be Python/scheduling overhead).
- **P99 latency hides two different failure modes** — TTFT (waiting to even start) vs TPOT (competing inside the running batch). Combining them into one P99 number loses the signal of *which one* is degrading.

---

## 2. Core metrics

Causal order: **queue builds up → KV pressure → preemption → TTFT/TPOT visibly degrade.** Earlier in this chain = earlier warning. Split into two roles: fast leading triggers (resource-level, instantly readable gauges) vs. lagging guardrails (outcome-level, only measurable after something finishes).

### 2a. Primary (leading) triggers

#### Waiting queue depth / queue time
Number of requests that haven't started prefill. Earliest signal in the chain, and a **gauge** — readable at any instant, no need to wait for an event to complete. But its sensitivity is **not constant**:

- Queue length behaves like `ρ/(1-ρ)` where `ρ = arrival_rate / service_rate`.
  - Near saturation (`ρ → 1`): a small drop in service rate makes the queue blow up almost instantly.
  - Far from saturation (`ρ ~ 0.5`): the same drop barely moves the queue.
- So "how early" this signal fires depends on how close to capacity the system was *already* running before the degradation hit, plus arrival burstiness (Poisson variance can cause transient spikes even when average `ρ < 1`).

#### KV cache utilization
Pool size is pre-allocated once at engine startup (a profiling pass decides `num_blocks`) and is fixed for the process lifetime — that memory can't be reclaimed for anything else, used or not.

- `utilization = blocks allocated / total blocks`, **not** `tokens written / token capacity`. Block granularity means a sequence's last (partially-filled) block is still fully reserved → internal fragmentation.
- Must split:
  - **active** blocks — in use by running requests
  - **cached but evictable** blocks — finished requests kept around for prefix-cache reuse, only freed under LRU pressure
  - Total utilization can look high purely from prefix-cache hoarding with zero real pressure — a false alarm if these two aren't reported separately.
- If KV cache is full → preempt running requests.

#### Preemption / eviction rate
Direct symptom of KV pressure. Fires before TTFT/TPOT visibly degrade for users.

### 2b. Guardrail / confirmation signals (lagging — deliberately not primary triggers)

Both TTFT and TPOT measure *outcomes*, not capacity. By the time either has visibly regressed, users already felt it — so they're layered on top of the 2a triggers as a smoothed, longer-window SLO-compliance check ("goodput"), used to catch blind spots (see #3) rather than to fire first.

#### TTFT regression
Structurally redundant with queue depth, and slower to observe it:

- **Causally downstream of queue depth** — a request's TTFT = time waiting in queue + its own prefill time. If queue depth is already rising, TTFT for new requests necessarily rises too; it's not independent information, just a delayed readout of the same thing.
- **Event-driven, not a gauge** — unlike queue depth (readable at any instant), TTFT can only be computed *after* a request finishes prefill and emits its first token. A request stuck in queue contributes no TTFT data point until it clears — a structural measurement lag on top of the causal one.
- Track the *trend* vs. a low-load baseline, not the absolute value — absolute P99 TTFT has high variance just from the prompt-length distribution, and computing a reliable trend needs enough completed samples (more waiting).

#### TPOT / ITL
Most *direct* measurement of decode compute saturation, but still not the primary fast trigger:

- **Noisy** — depends on batch composition at that step, which prefill chunks got interleaved, MoE routing jitter. Needs heavy smoothing, and smoothing reintroduces the lag it was supposed to avoid.
- **Causally ambiguous** — can regress from noisy neighbors, GC pauses, network jitter, not just real capacity shortage. Resource-level signals (KV util, queue depth, `running_requests / max_num_seqs`) map to "scale or not" more directly.

---

## 3. Blind spot: decode compute saturation at low baseline utilization

Queue depth and KV utilization can both look "fine" when:

- the running-batch size caps out (`max_num_seqs`) due to pure compute/MLP cost that's independent of KV usage (e.g. many short-context concurrent requests), **and**
- the system was running at low utilization before saturation hit → queue takes a while to visibly build (see the `ρ/(1-ρ)` point above)

**Mitigation:** also track a direct, instantaneous saturation signal that doesn't need to "build up" to be visible — e.g. `running_requests / max_num_seqs`, or iteration time vs. baseline.

---

## 4. Cold start problem

Scale-up lag is more severe than in classic ML serving systems:

- Node scheduling, image pull
- Weight download and loading (tens of GB → tens of seconds to minutes)
- CUDA graph capture / `torch.compile` warmup
- KV cache profiling + allocation on startup
- Prefix cache starts cold on a new replica — no warm hit rate until it's served traffic for a while

**Implication:** reactive "threshold → scale → wait for ready" (classic HPA stabilization window) is too slow when cold start itself is minutes long. Need **predictive/proactive scaling** (forecast from historical traffic pattern) or a **warm standby pool** — trading idle GPU cost for lower scale-up lag.

---

## 5. Disaggregated prefill/decode — autoscaling is no longer one loop

Two independent autoscaling loops, different signals:

| Pool | Bottleneck | Primary trigger | Guardrail |
|---|---|---|---|
| Prefill | compute-bound | queue depth | TTFT regression |
| Decode | KV-bound | KV utilization / preemption rate | TPOT / ITL |

The two pools' cold-start lag differs too (decode replicas carry more KV state to warm up) → their scaling cadences can desync, a common production pitfall.

---

## 6. Scale-down is harder than scale-up

Can't just kill a replica mid-decode — a request may be seconds to minutes from finishing. Standard approach: **cordon then drain** — remove the replica from the router's available list (no new requests), let in-flight requests finish naturally, then terminate. Scale-down time isn't constant: it's bounded by the longest in-flight generation at the moment you cordon.

## 7. Two response layers: fast config knobs vs. slow replica scaling

Autoscaling (adding replicas) is minute-scale. Before it kicks in, the system needs second-scale levers to hold the line:

- admission control — lower `max_num_seqs`, shrink chunked-prefill chunk size, queue new requests instead of stuffing them into the batch
- backpressure — queue, reject, or preempt by priority when overloaded

These buy time for the slow outer loop (replica scaling) rather than being a substitute for it.
