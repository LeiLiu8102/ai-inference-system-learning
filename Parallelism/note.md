# MoE

MoE: hidden state -> Router -> weighted experts -> weighted sum of expert results

**Why not "mixture of attention"?**
Also possible in theory (select partial heads per token), but attention has cross-token
dependency across heads. E.g. token A uses head 1~5, token B uses head 6~10 — if token B
needs to attend to token A via head 6~10, but token A never computed head 6~10, that KV
isn't available. Routing attention heads would need to account for KV cache availability,
which routing FFN experts doesn't.
Note: "Mixture-of-Attention-Heads" papers do exist, but they dodge this problem by still
computing K/V for every head on every token — only the *output* (which heads' results get
combined) is routed. The KV-availability issue above only shows up if you try to route the
K/V computation itself, not just the output combination.

**Routing**
- One router per layer. Input: hidden state from the previous layer. Output: a probability
  per expert, then select top-K.
- Need to balance load across experts — avoid hot-spot experts (see EPLB below).

---

# Parallelism

| Strategy | How it splits |
|---|---|
| **TP — Tensor Parallelism** | Split one big matrix/op across GPUs |
| **PP — Pipeline Parallelism** | Put different layers on different GPUs |
| **EP — Expert Parallelism** | Put different experts on different GPUs |
| **DP — Data Parallelism** | Same model replicated, different data on each GPU |

### DP
Pure DP isn't much different from pod replication — each GPU just processes its own
requests independently.

### TP
See the `## TP (tensor parallelism)` section in `mini-sglang/dimensions.md`.

### EP

1. Expert placement
   - static: expert 0~1 -> GPU 0; expert 2~3 -> GPU 1
   - offline profiling + static configuration
     - Benchmark with representative traffic, get the expert activation frequency, distribute the busy experts across GPUs
   - EPLB: allow multiple replicas of experts across GPUs. Recompute periodically (e.g. every N requests) based on recent load
   - expert affinity: find out the co-activation pattern in the experts. put the experts that are usually activated at the same time on the same GPU

2. Routing
   - Vanilla Top-K Softmax Gating: router scores all experts, picks the top-K highest
   - Top-K + auxiliary load-balancing loss: a plain top-K router tends to keep preferring the same few experts, causing unbalanced load. The aux loss penalizes over-used experts during training to spread load more evenly
   - etc


### TP vs EP vs DP

| Question | TP | EP | DP |
|---|---|---|---|
| How are weights split? | Same matrix sliced across GPUs | Different experts placed on different GPUs | Full model replicated on every GPU |
| Who computes a given token? | All GPUs jointly (each does a slice of the op) | Whichever GPU holds the selected expert(s) | The GPU that owns that request |
| Main communication? | Aggregating partial results, e.g. all-reduce | Dispatch/combine of token activations | None across GPUs |
| Which models can use it? | Both dense and MoE | Only models with expert structure | Mostly dense |

### Cross-GPU communication

**NCCL** is the comm library for cross-GPU communication, same-node or cross-node. It
picks the fastest available transport underneath:

Same node:
- NVLink: high-speed direct GPU-GPU link (fastest)
- PCIe: fallback when NVLink isn't available (GPU<->CPU, CPU<->CPU, GPU<->NIC)

Across nodes:
- InfiniBand (or RoCE) via the NIC, often with GPUDirect RDMA so the NIC reads/writes GPU
  memory directly without staging through host memory

---

# Communication backends

**Communication patterns**
- all-reduce / all-gather: fixed communication pattern.
  - NCCL moves data GPU<->GPU directly when it can (NVLink same-node, GPUDirect RDMA
    cross-node); it only falls back to staging through host memory when direct GPU access
    isn't available.
- EP dispatch: NOT fixed — fully depends on the router's decision at each layer, every
  forward pass.

**Backends**
- **DeepEP**: optimized for MoE dispatch — sparse, unpredictable communication. Only
  sends the tensors that are actually needed to each GPU, not everything.
- **plain NCCL**: no special backend needed — NCCL's built-in all-reduce / all-gather
  already handles the regular, fixed-pattern case optimally.

**Why doesn't TP need this kind of specialized backend?**
In TP, every token is computed on every GPU — the communication pattern (size/shape of
data moved) is fully predictable ahead of time. It's always all-reduce, so plain NCCL
all-reduce is already the right tool.

---

# Overlap: async two-phase dispatch/combine

EP's dispatch/combine is split into an async **issue** phase and a **wait** phase, so
communication time can be hidden behind useful compute instead of blocking the GPU.

- **TBO (Two-Batch Overlap)**: split one big batch into two micro-batches A and B.
  Flow becomes: issue A's dispatch (don't wait) -> run B's attention compute -> come back
  and collect A's dispatch result -> run A's expert compute -> issue A's combine (don't
  wait) -> run some of B's compute -> ... and so on, alternating. The idea: hide A's
  communication time behind B's compute time, and vice versa, so the GPU is almost never
  idle waiting on communication.
- **SBO (Single-Batch Overlap)**: don't split into two batches — instead, within the same
  batch, find work that doesn't depend on the dispatch result (e.g. the shared-expert
  compute, which doesn't need routing output) and schedule it into the dispatch's waiting
  window. Same idea — use compute to hide communication — just without a second batch.

---

# Ring All-Reduce walkthrough (reduce-scatter + all-gather)

4 GPUs form a ring, each only talks to its right neighbor: `A -> B -> C -> D -> (back to A)`.

Initial state — every GPU locally has 4 chunks (its own locally-computed values; same
position, different value across GPUs — this difference is exactly why all-reduce is
needed):

| | chunk0 | chunk1 | chunk2 | chunk3 |
|---|---:|---:|---:|---:|
| A | 1 | 2 | 3 | 4 |
| B | 10 | 20 | 30 | 40 |
| C | 100 | 200 | 300 | 400 |
| D | 1000 | 2000 | 3000 | 4000 |

Goal: every GPU ends up with the cross-GPU sum at every position: chunk0=1111,
chunk1=2222, chunk2=3333, chunk3=4444.

**Phase 1 — Reduce-Scatter** (N-1 = 3 steps; all 4 links move a different chunk every
step in parallel, no link ever idle)

```
step0:  A──chunk0──▶B    B──chunk1──▶C    C──chunk2──▶D    D──chunk3──▶A
step1:  B──chunk0──▶C    C──chunk1──▶D    D──chunk2──▶A    A──chunk3──▶B
step2:  C──chunk0──▶D    D──chunk1──▶A    A──chunk2──▶B    B──chunk3──▶C
```

At every step, the receiving GPU **adds** the incoming value into its own slot at that
position (e.g. after step0, B.chunk0 = 10+1 = 11; after step1, C.chunk0 = 100+11 = 111;
after step2, D.chunk0 = 1000+111 = **1111**, the complete sum). After 3 steps, the 4 fully
reduced values have each "landed" on one GPU:

| GPU | Final value it holds |
|---|---|
| D | chunk0 = **1111** |
| A | chunk1 = **2222** |
| B | chunk2 = **3333** |
| C | chunk3 = **4444** |

(The other 3 slots on each GPU still hold intermediate partial sums, not final values —
they get overwritten in phase 2.)

**Phase 2 — All-Gather** (another N-1 = 3 steps; broadcast the 4 "finished" chunks around
the ring to everyone, again 4 links in parallel)

```
step0:  D──chunk0=1111──▶A    A──chunk1=2222──▶B    B──chunk2=3333──▶C    C──chunk3=4444──▶D
step1:  A──chunk0=1111──▶B    B──chunk1=2222──▶C    C──chunk2=3333──▶D    D──chunk3=4444──▶A
step2:  B──chunk0=1111──▶C    C──chunk1=2222──▶D    D──chunk2=3333──▶A    A──chunk3=4444──▶B
```

After 3 steps, A/B/C/D all hold all 4 final values: chunk0=1111, chunk1=2222,
chunk2=3333, chunk3=4444.

**Relation to the busbw formula**: both phases take N-1 steps, and at every step each
link only moves 1/N of the data (chunks, not the whole buffer). So the total data moved
per link = `2(N-1) × (S/N)` bytes — not the full buffer size `S` the application sees.
`busbw = algbw × 2(N-1)/N` is exactly this correction factor: it converts "speed computed
from S" into "how many bytes a link actually moved, over how much time." As N grows this
factor approaches 2 (it doesn't grow unbounded) — which is why ring all-reduce is called
bandwidth-optimal.
