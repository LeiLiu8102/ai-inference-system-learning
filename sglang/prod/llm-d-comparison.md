# Architecture comparison: sgl-model-gateway vs. Gateway API Inference Extension (llm-d)

Research-only, no deployment — see [system-design.md](system-design.md) for the system
this compares against. Triggered by a direct read of `sgl-model-gateway`'s source
(`~/ll-workspace/sglang/sgl-model-gateway/src/`) during the router build-out, then
asking whether the same job is better done by the Gateway API Inference Extension
(GIE) ecosystem that `llm-d` builds on. Blocked from actually deploying this in our
shared cluster: `InferencePool`/`InferenceModel` are cluster-scoped CRDs, and
`kubectl auth can-i create customresourcedefinitions` → `no`. Everything below is
read from source/docs, not run.

## 1. Architecture, in prose

**What we have today (sgl-model-gateway / "smg"):** one Rust binary, one process,
one Deployment. It terminates HTTP itself (reverse proxy, not a sidecar-assisted
gateway), holds all routing state in-process (the cache-affinity tree, the
in-flight load counters, the k8s watch), and forwards the request body itself.
Router and data plane are the same process.

**What GIE/llm-d looks like:** routing and data-plane proxying are split into two
different projects wired together by a protocol, not one binary.

```
client
  │
Gateway data plane (Envoy Gateway / kgateway / agentgateway — NOT part of this
project; you bring your own Gateway API controller)
  - owns the actual TCP/HTTP proxying
  - calls out per-request over Envoy ext_proc (gRPC, bidirectional stream) to:
  │
EPP — Endpoint Picker (now hosted in github.com/llm-d/llm-d-router, moved out of
the original gateway-api-inference-extension repo)
  - NOT a reverse proxy — a gRPC scheduler. Receives "which pod should this go
    to", returns a header (`x-gateway-destination-endpoint`), does not touch the
    request/response bodies at all.
  - Pluggable pipeline: discovery → filters → scorers (weighted sum) → picker
  - Embeds the KV-Cache Indexer as a library inside the same process (see §2) —
    not a separate deployment, contrary to what I assumed going in
  │
InferencePool (CRD) — declares which pods are in scope via a label selector,
referenced by an HTTPRoute as a backendRef, referenced by the EPP's Service via
`endpointPickerRef`
  │
engine pods (SGLang, same as today) — push KV-cache events to the EPP over ZMQ,
expose Prometheus metrics the EPP scrapes directly
```

The single biggest structural difference: **our router today is one thing;
GIE/llm-d is at minimum three** (a Gateway API controller/data-plane you don't
write, the EPP you configure, and the InferencePool/HTTPRoute wiring glueing them
together) — see §4 for the full component count.

## 2. The three mechanisms, side by side

### Cache affinity

| | sgl-model-gateway (today) | GIE/llm-d (SGLang backend) |
|---|---|---|
| Signal source | None — zero communication with the engine about cache state | Real: SGLang's own radix-tree insert/evict events |
| Mechanism | Router's own radix-style tree, built purely from **its own routing history** (`tree.insert(text, worker_url)` on every request) — a bet, not a fact. [`policies/cache_aware.rs`] | SGLang publishes KV-cache block events over ZeroMQ (`--enable-kv-cache-events --kv-events-config`); the EPP's embedded `kvevents.Pool` consumes them (sharded by FNV-1a hash of pod ID for per-pod ordering) and maintains a `kvblock.Index` — a live, pool-wide map of which blocks live on which pod |
| Freshness | Self-pruned every `eviction_interval_secs` (60s in our config) by LRU-evicting the **router's own** tree once it exceeds `max_tree_size` — no feedback from what the engine actually evicted, so router belief and engine reality can silently diverge forever | Updated on every KV event, i.e. essentially real-time; the index *is* engine reality, not a guess about it |
| Scoring | Hard branch: `match_rate > cache_threshold` → route to best match; else → shortest-queue. Binary switch, not a blend | `prefix-cache-scorer` returns a continuous [0,1] score from the index, which is one line item in a **weighted sum** with other scorers (see below) — not a hard switch |

### Load / "is there room" signal

| | sgl-model-gateway (today) | GIE/llm-d (SGLang backend) |
|---|---|---|
| What's measured | Count of requests *the router itself* currently has in flight to a worker — an `AtomicUsize`, incremented/decremented by an RAII guard (`WorkerLoadGuard`) tied to the response body's lifetime. Zero tokens, zero KV, purely "how many of my own requests haven't finished" | Real engine metrics scraped directly: `sglang:num_queue_reqs`, `sglang:num_running_reqs`, `sglang:token_usage` |
| Is it actually used by our policy? | There IS a mechanism that polls real engine state (`LoadMonitor`, hits `GET /v1/loads?include=core` every 30s, returns real `num_total_tokens`) — but it's gated to only feed the `power_of_two` policy. Our deployed `cache_aware` policy never consumes it; the 30s loop runs and does nothing for us every single tick. [`core/worker_manager.rs:376`] | `utilization-detector` filter removes pods with stale metrics (>200ms old), queue depth ≥5, or KV utilization ≥0.8 as a hard pre-filter; `load-aware-scorer` and `queue-depth-scorer` contribute to the weighted score for what survives |
| Combination logic | Hardcoded: `(max_load - min_load) > abs_threshold AND max_load > min_load * rel_threshold` → abandon cache affinity entirely, go pure shortest-queue | Declarative `SchedulingProfile`: each `WeightedScorer` contributes `score × weight` to a sum — e.g. prefix-cache weight 50 + load-aware weight N, tunable via config without a rebuild |

### Service / pod discovery

| | sgl-model-gateway (today) | GIE/llm-d |
|---|---|---|
| Mechanism | `kube-rs` `watcher()` — real k8s list-then-watch (reflector pattern): initial LIST for a `resourceVersion`, then a long-lived watch HTTP stream; apiserver pushes events, not polled. [`service_discovery.rs:334-341`] | Not pinned to one mechanism — the implementer's guide offers two options: (1) a "shadow" headless Service mirroring the InferencePool selector, reusing ordinary k8s Service/Endpoints machinery, or (2) direct controller-side pod tracking. Which one a given Gateway controller (Envoy Gateway, kgateway, …) actually uses is an implementation detail of that controller, not specified by the InferencePool spec itself |
| Server-side filtering | None — watches ALL pods in the namespace, filters client-side against `--selector` after the fact. [confirmed by reading `Config::default()` passed with no `.labels()` call] | `selector.matchLabels` on the `InferencePool` object itself defines pool membership — filtering is declared in the CRD, not reimplemented per-controller |
| Deletion detection | `pod.metadata.deletion_timestamp.is_some()` on an ordinary watch event — pod pulled from the routing table the instant k8s marks it for deletion, fully decoupled from whether the pod is still serving a request (this is the mechanism we empirically exercised in the scale-down/grace-period experiments) | Not documented at this level of detail publicly; depends on the chosen discovery option above |

## 3. SGLang-specific setup (llm-d side)

To actually plug our two engine pods into this stack, per `llm-d.ai/docs/architecture/model-servers/sglang`:

- Pod labels: `llm-d.ai/engine-type: sglang`, `llm-d.ai/inferenceServing: "true"`,
  `llm-d.ai/model`, `llm-d.ai/role` (`prefill`/`decode`/`prefill-decode`) — without
  the `engine-type` label the EPP assumes **vLLM** metric names and silently reads
  the wrong gauges.
- `--enable-kv-cache-events --kv-events-config` — turns on the ZMQ publisher for
  the precise prefix-cache path (without it, falls back to `approx-prefix-cache-producer`,
  which is architecturally the same kind of local-history approximation
  sgl-model-gateway already does — i.e. you only get the *upgrade* if you turn this on).
- `--enable-metrics` for the EPP's direct scrape of `sglang:num_queue_reqs` /
  `sglang:num_running_reqs` / `sglang:token_usage`.
- SGLang decode workers can't locally fall back to prefill, so SGLang-backed
  deployments are forced onto `always-disagg-pd-decider` in the EPP — a constraint
  specific to this engine, not a generic llm-d default.
- Disaggregation transfer backends documented: `nixl`, `mooncake` (not relevant to
  our tp=1, non-disaggregated setup today, but would matter if we ever split
  prefill/decode).

## 4. Operational footprint

| Component | sgl-model-gateway (what we tore down today) | GIE/llm-d |
|---|---|---|
| Cluster-scoped CRDs | None | Gateway API CRDs (`Gateway`, `HTTPRoute`) + `InferencePool` (+ `InferencePoolImport`) — **we don't have permission to install these in the shared cluster** |
| Data-plane proxy | N/A (router *is* the proxy) | A full Gateway API controller (Envoy Gateway / kgateway / agentgateway) — a separate project you adopt, not something this ecosystem ships for you |
| Routing/scheduling process | 1 Deployment (`inference-router`) | 1 EPP Deployment + its own Service (for `endpointPickerRef`) |
| RBAC | 1 ServiceAccount + Role + RoleBinding (get/list/watch on `pods`) | ServiceAccount + RBAC for the **gateway controller** (watch Gateways/HTTPRoutes/InferencePools/Pods-or-Services, update `InferencePool.status`) — a different, larger surface since a cluster-wide controller is now in the picture |
| k8s objects to hand-author | `values.yaml` toggle | `Gateway`, `HTTPRoute`, `InferencePool`, EPP `Deployment`+`Service`, SGLang pod relabeling, `SchedulingProfile` config, and (for the precise path) `--kv-events-config` wiring |
| Engine-side changes | None beyond `--enable-metrics` (already on) | New labels, `--enable-kv-cache-events`, possibly `always-disagg-pd-decider` |

Net: going from "one Deployment we fully own in our namespace" to "a cluster-wide
Gateway controller + CRDs we can't self-install + an EPP we configure + engine
relabeling." Categorically more moving parts, and the first blocker (CRD install
permission) means this literally cannot be stood up end-to-end in the current
sandbox without platform-team involvement — unlike every other component in this
project so far, which we self-served from `my-namespace`.

## 5. Maturity / stability

Mixed signal, worth being precise about rather than rounding to "mature" or
"experimental":

- The `gateway-api-inference-extension` repo's own docs state **"This project is
  GA'd!"** for the core API (`InferencePool`, now `inference.networking.k8s.io/v1`)
  — the CRD-level contract looks stable.
- But the **implementation** churned recently and non-trivially: the EPP,
  `InferenceObjective`, and `InferenceModelRewrite` APIs, plus the Body-Based
  Router, were all moved out of that repo into two new ones
  (`llm-d/llm-d-router`, `llm-d/llm-d-inference-payload-processor`) with an
  explicit "no new code will be accepted to these packages in this repository;
  they will be archived soon" notice (discussed in
  [gateway-api-inference-extension#2430](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/2430)).
  Any blog post or doc page older than this move describes a now-stale repo
  layout — several of the URLs that came up in search (`llm-d.ai/docs/architecture/...`)
  already 404'd while writing this.
- Config schema itself moved under our feet mid-generation: `v1alpha1`'s
  `dataLayer.discovery.pluginRef` became `v1` `dataLayer.discovery.endpoints.pluginRef`.
- A **"Light EPP" (LWEPP)** reference implementation is explicitly scoped as
  "for conformance test purposes" only, not production — the production EPP is a
  separate, actively-developed artifact in `llm-d/llm-d-router`.
- Separately, there's an open observability gap acknowledged by the project itself:
  [llm-d-router#3229](https://github.com/llm-d/llm-d-router/issues/3229) tracks
  making EPP scheduling decisions explainable (filter-elimination reasons, a
  recent-decision debug endpoint) — i.e. as of today you can't easily ask "why did
  it pick this pod" the way we could just read `sgl-model-gateway`'s `debug!` logs
  directly.

Verdict on maturity: the *API contract* (InferencePool, Gateway API itself) is
safe to build against. The *EPP implementation and its SGLang integration* is
functional and documented but still being actively reorganized — expect doc URLs
and package paths to keep moving for a while yet.

## 6. When would this actually be worth it

Not for our current setup (2 engine pods, single namespace, cache_aware policy
already validated empirically). The upgrade this buys — real KV-cache ground
truth instead of a local approximation, real engine load metrics instead of an
in-flight-request counter, and a declarative weighted-scoring config instead of a
hardcoded imbalance threshold — is genuine, but it's paid for with: a cluster-wide
Gateway controller we'd need the platform team to install, CRDs we can't
self-provision, and roughly 3x the component count for the same two pods we're
routing to today.

It becomes worth it when any of these become true:
- **Multiple model-serving teams share the cluster** and need a common Gateway
  API surface (shared rate limiting, weighted-cluster canarying, auth) rather
  than N bespoke per-team routers — the Gateway/InferencePool split is designed
  exactly for that multi-tenant case.
- **The local-approximation cache tree actually causes a measurable miss-rate
  problem** at higher replica counts/traffic — something we haven't observed yet
  with 2 replicas, but would be the concrete trigger to revisit this.
- **Disaggregated prefill/decode** becomes a real requirement — llm-d's
  `always-disagg-pd-decider` and nixl/mooncake transfer backends are built for
  exactly that topology, which `sgl-model-gateway`'s regular/PD split supports
  too but with less first-class tooling around it.
- The platform team is willing to install Gateway API + InferencePool CRDs
  cluster-wide anyway for other reasons — at that point the marginal cost of
  adopting it here drops a lot.

## Sources

- [kubernetes-sigs/gateway-api-inference-extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) — repo structure, GA status, LWEPP, repo-split notice
- [gateway-api-inference-extension#2430](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/2430) — EPP/InferenceObjective/BBR move rationale
- [InferencePool API reference](https://gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/) — selector semantics, EPP-to-pool cardinality, `endpointPickerRef` optionality, `FailOpen` behavior
- [Implementer's guide](https://gateway-api-inference-extension.sigs.k8s.io/guides/implementers/) — full deployment checklist, discovery options (shadow Service vs. direct tracking)
- [llm-d/llm-d-router](https://github.com/llm-d/llm-d-router) — EPP/Router purpose, Standalone vs. Gateway modes, directory layout
- [llm-d-router architecture.md](https://github.com/llm-d/llm-d-router/blob/main/docs/architecture.md) — plugin catalog (filters/scorers/pickers/producers/parsers), `dataLayer.discovery.endpoints.pluginRef`
- [llm-d-router#3229](https://github.com/llm-d/llm-d-router/issues/3229) — scheduling-decision explainability gap
- WebSearch summary of `pkg.go.dev/github.com/llm-d/llm-d-router/pkg/epp/scheduling` and `.../scorer/loadaware`, `.../scorer/queuedepth` — `SchedulingProfile`/`WeightedScorer` weighted-sum mechanics
- WebSearch summary covering `llm-d-kv-cache` architecture — `kvcache.Indexer`, `kvblock.Index`, `kvevents.Pool` (ZMQ, FNV-1a pod-ID sharding), EPP-embedded ZMQ SUB on `tcp://*:5557`
- [llm-d.ai SGLang model-server page](https://llm-d.ai/docs/architecture/model-servers/sglang) — SGLang-specific labels, flags, `always-disagg-pd-decider`, metric name mapping
- [llm-d.ai glossary](https://llm-d.ai/docs/api-reference/glossary) — SGLang backend description (RadixAttention prefix caching, disaggregation support)
- [Master KV cache aware routing with llm-d](https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference) — vLLM KV-Events write path (BlockStored/BlockRemoved over ZMQ, msgpack, `kvblock.Index`) used as the cross-engine reference design
- Local repo read: `~/ll-workspace/sglang/sgl-model-gateway/src/{policies/cache_aware.rs, core/worker_manager.rs, core/worker.rs, service_discovery.rs}` — sgl-model-gateway baseline, already verified against live cluster behavior earlier in this project
