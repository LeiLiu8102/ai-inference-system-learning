# System design: SGLang serving system on a shared g5.12xlarge

Goal: build a learning-scale version of a production LLM inference system — gateway,
prefix-aware load balancing, metrics-driven autoscaling — on top of a single real
GPU node, inside a large shared RKE2 cluster (hundreds of namespaces, not a
dedicated sandbox). Design doc only; see [cold-start.md](cold-start.md) for the
startup-latency experiments this builds on, [routing.md](routing.md) /
[autoscaling.md](autoscaling.md) for the concepts this applies.

## 0. Cluster facts (verified, not assumed)

- RKE2, one namespace available to us: `my-namespace` (not cluster-admin —
  `kubectl auth can-i` returns `no` for `kube-system`, `monitoring`, `ingress-nginx`,
  `istio-system`, `gpu-operator`).
- Exactly one GPU node: `<gpu-node-hostname>` (`g5.12xlarge`, 4× A10G, 48 vCPU, ~186GiB
  RAM). Tainted `dedicated=kserve-gpu-g5:NoSchedule`, labeled
  `example.com/instancegroup=gpu-node-pool`. Any pod that needs
  this node must carry the matching toleration + nodeSelector (see
  [manifests/test-pod.yaml](manifests/test-pod.yaml) for the known-working pattern).
  Confirmed with the user: this node is exclusively ours right now, no other team's
  workload competes for it.
- **GPU sharing: time-slicing, not dedicated.** Node labels:
  `nvidia.com/gpu.replicas=2`, `nvidia.com/gpu.sharing-strategy=time-slicing`,
  `nvidia.com/gpu.product=NVIDIA-A10G-SHARED`, `nvidia.com/gpu.count=4`,
  `nvidia.com/gpu.memory=23028` (MiB/physical card). Allocatable
  `nvidia.com/gpu: 8` = 4 physical cards × 2 slices. A10G is not MIG-capable and
  MPS is not enabled, so time-slicing is the only sharing mechanism available on
  this hardware — there is no stronger-isolation fallback to switch to on this node.
  **Time-slicing gives no memory or compute isolation between slices of the same
  physical card** — two pods can land on the same die and share one 23GB VRAM pool.
- Neither the k8s **scheduler** nor the NVIDIA **device plugin** guarantee spreading
  pods across distinct physical GPUs when each pod requests `nvidia.com/gpu: 1`.
  The scheduler treats `nvidia.com/gpu` as a flat countable resource (like cpu/memory)
  and only checks node-level capacity; physical-device assignment happens inside the
  device plugin's `Allocate()` call on the node, with no spread-by-physical-GPU
  objective. Requesting `nvidia.com/gpu: 2` to try to force a whole physical card is
  **not guaranteed either** per NVIDIA's own docs on time-sliced resources.
  → decided: accept this risk for now (see §2), verify empirically after first
  deploy rather than engineering around it preemptively.
- Failure mode if two replicas do collide on one physical card: **confined to those
  pods**, not the node. It's a CUDA/VRAM OOM, invisible to the scheduler (the device
  plugin only tracks slice *count*, not real free bytes) — whichever pod starts
  second either hard-crashes during weight load (CrashLoopBackOff) or boots with a
  silently shrunken KV-cache pool. Host RAM, other pods, and other physical GPUs are
  unaffected.
- Custom-metrics path already exists cluster-wide: `v1beta1.custom.metrics.k8s.io`
  is registered, backed by `ep-exporters/prometheus-adapter`. Monitoring stack is
  VictoriaMetrics (`ep-victoriametrics`, `ep-vm-operator`), with both VM-native CRDs
  (`VMServiceScrape`, `VMPodScrape`) and legacy Prometheus-Operator CRDs
  (`ServiceMonitor`, `PodMonitor`) installed. We have `create` on all of these in our
  own namespace — self-service, no platform-team ticket needed for the scrape side.
  Working reference already in our namespace: `vmservicescrape/xds` (selector on
  Service labels, scrapes `/metrics` on the `http` port every 60s).
  `~/workspace/barker-go/ci/helm/barker-go` (a real chart running in this
  cluster) shows the mechanism — `VMServiceScrape` → `VMRule` (PromQL
  recording rule) → `HPA` `type: Object` against `describedObject: {kind:
  Service}`. **Confirmed not auto-discovered, settling the question.** Tested
  both ways directly against the real HPA controller (not our own blocked
  personal query, which is a separate issue — see below):
  - `type: Object` against our VMRule's `sglang_queue_depth_avg` →
    `FailedGetObjectMetric: the server could not find the metric
    sglang_queue_depth_avg for services`.
  - `type: Pods` against the raw engine metric `sglang:num_queue_reqs`
    directly (no VMRule at all) →
    `FailedGetPodsMetric: the server could not find the metric
    sglang:num_queue_reqs for pods`.

  Same rejection both ways, so this isn't about Object-vs-Pods or raw-vs-
  recorded — the adapter's configured rules simply don't cover anything we
  define ourselves. barker-go's metrics working doesn't mean the adapter is
  generic; more likely the platform team registered rules for barker-go
  specifically. **Action: this needs a platform-team-side adapter rule
  addition** (or confirmation that one isn't needed) — not something fixable
  from our namespace. The chart's HPA is left wired up correctly and ready;
  it'll start working the moment the adapter recognizes either metric name,
  no chart change required.
  **Separate, already-resolved finding:** our own `kubectl get --raw
  .../custom.metrics.k8s.io/...` returning `Unauthorized` is a *different*,
  personal-auth-path problem — the HPA controller's own service-account calls
  reach the API fine (its errors are "metric not found", never "Unauthorized").
  Don't conflate the two.
- Cluster also has Argo Rollouts (canary, metric-gated analysis) and an OTel
  collector (`ep-otel-collector`) available platform-wide — both out of scope
  for this design (Argo Rollouts' canary strategy doesn't target StatefulSets
  anyway, see §1), noted here only as available building blocks for later.

## 1. Architecture

Implemented as a Helm chart: [sglang-inference/](sglang-inference/) (components
toggle independently via `values.yaml`, off by default except `engine`, matching
the build order in §4).

```
client (non-GPU node)
  │
Envoy gateway (non-GPU node, static bootstrap config, no Istio control plane)
  - L7 routing, rate limiting / admission control, model-name routing hook,
    future canary/weighted-cluster hook point
  │
SGLang router (Rust, cache-aware — routing.md)
  - prefix-aware LB across engine replicas, consistent hashing + load fallback
  │
┌──────────┬──────────┬──────────┬──────────┐
engine-0   engine-1   engine-2   engine-3      StatefulSet, GPU node only,
(steady)   (steady)   (HPA)      (HPA)         tp=1, nvidia.com/gpu: 1 each

Prometheus-compatible scrape: VMServiceScrape (my-namespace, self-service)
  → VMRule recording rules (raw SGLang gauges → sglang_queue_depth_avg /
    sglang_kv_usage_avg)
  → custom.metrics.k8s.io (confirmed working pattern, §0)
  → HPA on the engine StatefulSet (min 2, max 4)
```

**Placement rule, explicit per user instruction:** Envoy and any load-test client
run on ordinary (non-GPU) nodes — no nodeSelector/toleration for the GPU node pool.
Only the SGLang engine StatefulSet carries the
`example.com/instancegroup=gpu-node-pool` nodeSelector +
`dedicated=kserve-gpu-g5` toleration. The router is engine-adjacent but doesn't
need a GPU — also runs on a non-GPU node, pointed at the engine pods over the
Service network.

**Engine is a StatefulSet, not a Deployment.** The router needs to address one
*specific* replica (that's the whole point of prefix-aware routing), not
round-robin through a Service VIP — a StatefulSet + headless Service gives each
replica a stable, predictable DNS name (`engine-0.engine-headless`, `engine-1...`)
before it even exists. **This solves addressing, not discovery** — two different
problems. Nothing here tells the router *when* `engine-2`/`engine-3` come up or
go away after an HPA event; see risk #1 below, now scoped precisely against this
mechanism.

## 2. Topology decision: model, parallelism, replica ceiling

- **Model: Qwen2.5-7B-Instruct, bf16, tp=1.** Chosen over continuing with the
  14B/tp=2 config from cold-start.md because tp=1 means one replica = one
  schedulable GPU unit, which is what makes a real HPA scale-up/scale-down demo
  possible on 4 physical cards (2 steady-state → 4 max, instead of maxing out all 4
  cards with 2 tp=2 replicas and leaving the HPA nothing to scale into).
- **Accepted risk:** at bf16, 7B is ~15GB of weights alone — comfortably fits one
  23GB card, but if time-slicing collides two replicas onto the same physical card,
  15+15=30GB blows the 23GB budget. User's call: run it as-is first rather than
  pre-shrinking to a quantized/smaller model, and treat a collision as a real
  observed lesson rather than something to engineer around speculatively.
- **First verification step after deploying the 2 steady-state replicas, before
  anything else (router, metrics, load testing):**
  ```
  kubectl exec <sglang-pod> -- nvidia-smi -L        # compare GPU UUIDs across pods
  kubectl exec <sglang-pod> -- env | grep NVIDIA_VISIBLE_DEVICES
  ```
  If both replicas show the same UUID, we've collided — decide then whether to
  shrink the model, pin GPU indices some other way, or just keep going and watch
  what actually breaks under load.

## 3. Open risks to resolve during the build (not blocking the design)

1. **Router dynamic discovery.** The engine StatefulSet gives predictable
   addresses for ordinals up to the *current* replica count, rendered into the
   router's `--worker-urls` at Helm template time (static snapshot). HPA
   changing `replicas` from 2→4 does **not** by itself put `engine-2`/`engine-3`
   in front of the router — nothing watches the StatefulSet and pushes the
   update. Three ways to close this gap, not yet chosen:
   - router polls/watches the k8s API itself and reloads its worker list —
     depends on whether this SGLang version's router supports it;
   - `postStart`/`preStop` lifecycle hooks on each engine pod call the router's
     `/add_worker` / `/remove_worker` HTTP API (if this version has it) —
     needs care that a pod isn't registered before it's actually ready;
   - a small external controller watches the headless Service's
     Endpoints/EndpointSlice and pushes updates to the router — the
     llm-d/Gateway-API-Inference-Extension EPP pattern, generalized as its own
     component instead of built into the router.
   Resolve empirically at build-order step 3.
2. **Scale-down drain coordination.** autoscaling.md §6's cordon-then-drain needs
   the router (or a readiness-gate) to stop sending new requests to a pod *before*
   HPA terminates it, and the pod needs to finish in-flight generations first
   (preStop hook / grace period tuning) — not yet designed, just flagged.
3. ~~**SGLang raw metric names**~~ — **confirmed.** Checked the real `/metrics`
   output on v0.5.22: `sglang:num_queue_reqs` ("number of requests in the
   waiting queue") and `sglang:token_usage` ("the token usage") exist exactly
   as the chart's placeholders assumed, both gauges, both currently reading 0
   at idle as expected. Labeled per `engine_type`/`model_name`/`moe_ep_rank`/
   `pp_rank`/`tp_rank` (no `namespace`/`service` — those come from the
   VMServiceScrape relabeling, not the engine itself), which the VMRule's
   unqualified `avg(...)` already collapses correctly. Also hit a platform
   guardrail while wiring this up: a Kyverno policy rejects any
   `VMServiceScrape` with `interval < 60s` — chart default was 15s, corrected
   to 60s (see §1 metrics flow / `values.yaml`).
4. **GPU physical-card collision** — see §2, verify with `nvidia-smi -L` right
   after first deploy.
5. ~~**StatefulSet `replicas` omitted when HPA enabled**~~ — **found and fixed.**
   The chart originally omitted `spec.replicas` from the engine StatefulSet
   once `hpa.enabled=true`, assuming a missing field means "leave it alone."
   It doesn't: the API server resets a missing `replicas` to the schema
   default (1) on update, which briefly scaled below `minReplicas` and killed
   a pod before the HPA controller's next reconcile corrected it back up.
   Fixed by always setting `replicas` explicitly (`templates/engine/
   statefulset.yaml`) — a future `helm upgrade` can still fight the HPA back
   to `engine.replicaCount`, but that's a bounded, known annoyance instead of
   a surprise scale-to-1.

## 4. Build order

Each step is a `helm upgrade --install sglang sglang-inference/ -n my-namespace
--set <component>.enabled=true` on top of the previous step's values — see
[sglang-inference/templates/NOTES.txt](sglang-inference/templates/NOTES.txt)
for the exact verification commands at each step.

1. Deploy 2 SGLang engine replicas (Qwen2.5-7B, tp=1) on the GPU node
   (`engine.enabled=true`, the chart's default). Verify both come up healthy and
   run the GPU-collision check from §2 before moving on.
2. ~~Add the SGLang router in front~~ — **done, validated.** `sglang_router`
   (binary name `smg` internally) exists in the `v0.5.22` image — resolves half
   of risk #1 (the static-list mechanism works; dynamic discovery of
   HPA-added replicas is still untested). `/workers` confirms both replicas
   registered healthy via the headless DNS names. Prefix-aware routing
   confirmed empirically, not just assumed: two requests with an identical
   500-token prefix both landed on `engine-1`
   (`#new-token: 500, #cached-token: 1` → `#new-token: 1, #cached-token: 500`)
   — near-perfect radix-tree cache hit on the second request, exactly as
   routing.md describes. Router and gateway use an independent
   `nameOverride` (`inference-router`/`inference-gateway`) instead of the
   chart-wide fullname, specifically so renaming them doesn't force-recreate
   the engine StatefulSet (see `_helpers.tpl`/`values.yaml`).
3. Wire metrics (`metrics.enabled=true`): confirm the real `/metrics` output
   against the placeholder names in risk #3, correct `values.yaml` if needed,
   confirm `sglang_queue_depth_avg`/`sglang_kv_usage_avg` resolve under
   `custom.metrics.k8s.io`, then turn on the HPA (`hpa.enabled=true`, min 2 max
   4) and manufacture load to trigger a real scale-up — this is where risk #1
   (router discovery) gets resolved empirically.
4. Add the Envoy gateway in front of the router (`gateway.enabled=true`), on a
   non-GPU node, with the chart's basic rate-limit rule as a first gateway-layer
   feature.
5. (stretch) Exercise scale-down and observe/design around risk #2.
