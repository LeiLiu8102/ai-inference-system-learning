# Routing for LLM Serving

## Proxy vs proxyless
- **proxy**: client → proxy/sidecar (Envoy) → pod
- **proxyless**: client connects directly to pod (gRPC + xDS client-side LB), common for long-lived connections
- gRPC on HTTP/2 multiplexes many RPCs on one TCP connection → L4-only LB sticks everything to one backend. Envoy does **L7/stream-level** LB to split RPCs within one connection across backends
- **xDS = protocol**, **Istio = control plane** that compiles config (VirtualService/DestinationRule) into xDS and pushes to Envoy sidecars. xDS also usable standalone by proxyless gRPC clients, no Istio required

## Why round-robin breaks for LLM serving
- Classic ML serving: stateless → round-robin fine, no consistent-hashing need
- LLM serving: prefix cache (KV reuse) makes replica choice matter. Wrong replica = cache miss → more prefill work → worse TTFT → cascades downstream

## Prefix-aware routing options (weak → strong signal)
1. **IP hash** — weak; fails when the shared prefix (e.g. a system prompt) comes from many different IPs/users
2. **session/conversation ID hash** — good for multi-turn stickiness, doesn't catch cross-session shared prefixes
3. **content hash** (hash first K tokens / system prompt) — catches the shared-system-prompt case. Structural limit: hash = exact match on a **fixed window**, not longest-prefix match → breaks for variable-length, growing prefixes (multi-turn, agent loops)
4. **cache-aware router** (radix tree) — router tracks (approximate) per-replica cached prefixes, does longest-prefix match + load tiebreak. Most accurate, handles arbitrary-length overlap. Cost: approximate/stale (router's view lags real per-replica eviction), needs sync traffic, router itself needs to scale/HA

## Operational musts
- **Consistent hashing, not `hash % N`** — plain modulo remaps ~everything when replica count changes (autoscaling event), destroying affinity right when it's rebuilt
- **Affinity is a preference, not absolute** — must fall back to load/health when the best-match replica is overloaded or down, else creates hotspots

## Real systems
- **SGLang router** — engine-level (Rust), ships with SGLang. Cache-aware policy = approximate radix tree mirroring each worker's cache state, routes by longest-prefix match + load fallback
  - how the approximation works: router knows each worker's **capacity** (static, configured) but not real-time occupancy. It rebuilds a tree purely from its own routing history, runs a capacity-budgeted LRU locally to simulate eviction, and **corrects itself using feedback** (worker reports actual prefix-cache-hit length per completed request)
- **llm-d** — platform-level, K8s-native. Builds on the **Gateway API Inference Extension**: Gateway (Envoy/Istio/kgateway) handles generic L7, delegates per-request pod choice to a pluggable **EPP** (Endpoint Picker) that scores pods on prefix-cache fit + queue/KV load. Engine-agnostic, also drives prefill/decode disaggregation routing
  - prefix-cache-aware scoring is one of EPP's standard "well-lit path" plugins — same idea as SGLang router's policy, just generalized to the platform layer instead of tied to one engine's internals

## SGLang router vs. llm-d
| | SGLang router | llm-d |
|---|---|---|
| Layer | engine-level (bundled w/ SGLang) | platform-level (K8s, Gateway API Inference Extension) |
| Engine scope | SGLang only, tied to its radix-tree internals | engine-agnostic (vLLM today, designed to generalize) |
| Analogy | like a backend's private scheduling logic (e.g. a Triton backend's internal batching) | like Envoy/Istio + a custom EDS/LB filter, standardized as a reusable extension point |
