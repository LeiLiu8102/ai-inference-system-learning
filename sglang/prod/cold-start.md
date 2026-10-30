# ❄️ Cold start: measuring sglang's startup contributors on a g5.12xlarge

setup: k8s pod, `nodeSelector` pinned to a g5.12xlarge (4x A10G 24GB), `lmsysorg/sglang`
image from Docker Hub, serving `Qwen/Qwen2.5-14B-Instruct` bf16 with `--tp-size 4`.
No `HF_TOKEN` (unauthenticated HF Hub requests). Cold start defined as
**pod-apply timestamp → `"The server is fired up and ready to roll!"` log line**,
cross-checked against `kubectl get events`/`describe pod` timestamps and sglang's
own `Engine startup timings` summary line.

## baseline data (exp 1): where does the time go

| stage | duration | % of total |
|---|---|---|
| scheduling + **image pull** + container create | 309s | 52.7% |
| python boot → first log line | 20.2s | 3.5% |
| import sglang + HF config/tokenizer fetch + attn backend detect | 33.1s | 5.6% |
| TP/NCCL process-group init (×4 ranks) | 1.5s | 0.3% |
| CUDA context + lazy torch.jit overhead | 4.7s | 0.8% |
| **weight load** (`Load weight begin`→`end`) | 126.7s | 21.6% |
| KV cache / memory pool init | 1.2s | 0.2% |
| **CUDA graph capture — prefill** (51 shapes, 4→4096 tokens) | 74.2s | 12.7% |
| CUDA graph capture — decode (24 batch sizes, 1→160) | 5.0s | 0.9% |
| scheduler ready signal + HTTP app startup | 0.8s | 0.1% |
| first-request warmup (lazy Triton kernel JIT) | 9.6s | 1.6% |
| **total** | **586s (9m46s)** | 100% |

top 3 contributors: image pull (53%), weight load (22%), prefill CUDA graph capture (13%) — everything else is noise.

within weight load, the `Load weight begin` → `Found local HF snapshot, skipping download`
gap alone is ~123s of the 126.7s; the shard→GPU read after that is only ~3.2s
(29.54GB → ~9 GB/s, i.e. served from **page cache**, not disk — see exp 3 deep dive).
so "weight load" is really "HF Hub download" wearing a different name.

within prefill CUDA graph capture, the *first* (largest, 4096-token) shape alone
takes 32.5s of the 74.2s — the bucket list is `[4, 8, ..., 4096]`, bucketed by
total token count (not batch size) since prefill batches mix arbitrary
seqlen/request compositions; capture cost is dominated by the single largest bucket.

## exp 2 — hypothesis: smaller image tag cuts image-pull time

**hypothesis**: `lmsysorg/sglang:v0.5.22-runtime` (strips the devel/build toolchain)
is meaningfully smaller than `v0.5.22`, so switching the tag should cut the
309s pull stage.

**setup**: same pod, only `image:` changed to `v0.5.22-runtime`, same model/flags,
same node (image not previously cached on this node for either tag at start of exp 2).

**result**: image is 14.41GB vs 15.62GB — only **8% smaller** (confirmed via Docker
Hub API, not just "should be"). Actual pull per `kubectl describe pod` events:
**5m34.6s (334.6s)**, i.e. *slower* than baseline's 309s. Rest of the pipeline
matched baseline almost exactly (load_weight=131.8s, cuda_graph prefill=74.23s,
decode=4.98s — all within normal run-to-run noise). Total: 619s, *worse* than baseline.

**analysis**: hypothesis **rejected**. Most of the image's bytes are the
CUDA/torch/FlashInfer *runtime* libraries sglang actually needs to serve, not the
compiler/build toolchain the `-runtime` tag strips. Swapping tags is not a lever
here. The real fix for image-pull time is **not pulling cold at all**: pre-warm
the image onto g5 nodes (DaemonSet / node image cache) so real pods hit
`imagePullPolicy: IfNotPresent`. Also worth flagging: 15.6GB in ~309s ≈ 50MB/s,
which is low for intra-AWS traffic — possibly the JFrog registry mirror or
gzip layer decompression being the actual bottleneck, not raw network bandwidth.
That's a registry/platform question, out of scope for a pod-spec-level fix.

**production notes**: RKE2 embeds Spegel (P2P image mirror across nodes), but
only helps *after* one node in the cluster already has the layers — doesn't
cover a brand-new node joining cold. Couldn't confirm if it's enabled here:
RBAC blocks this user from `kube-system` entirely (`can-i list pods -n
kube-system` → no) — a platform-team question, not something to verify
pod-side. Real fix is the same pattern as weight-load: **eliminate the cold
case** — pre-pull the image into the node AMI or via a join-time DaemonSet, so
a real pod always lands on an already-warm node (691ms repull vs. 309s cold,
once cached). Also: use `imagePullPolicy: IfNotPresent` + a pinned tag in prod
(we used `Always` here only for experiment correctness).

## exp 3 — hypothesis: pre-cached weights remove the download from the critical path

**hypothesis**: the 126.7s "weight load" stage is ~97% HF Hub download, not disk/GPU
IO (exp 1 showed local shard→GPU load is only ~3.2s). If we persist the HF cache
on a PVC across pod restarts, a pod landing on an already-warm PVC should skip the
download and show weight-load time close to that ~3s floor.

**setup**: [`manifests/hf-cache-pvc.yaml`](manifests/hf-cache-pvc.yaml) — 40Gi
`gp3-wait-delete-default` PVC, mounted at `/root/.cache/huggingface` in
`test_pod.yaml` (kept in the sglang repo's `learnings/` dir, not mirrored here;
back on the full `v0.5.22` image). Run A: pod created against the empty PVC (expected to behave
like baseline, populating the cache). Run B: pod deleted and recreated against the
now-warm PVC, same node, same image (already cached on this node from exp 1/2 too).

**result**: run A (populating the empty PVC) behaved like a second baseline —
weight load 113.0s, in line with normal network variance. Run B (same PVC, now
warm) confirmed the download was skipped: `Found local HF snapshot` fired **0.2s**
after `Load weight begin` (vs. a ~123s gap in exp 1). But `Load weight end` still
reported **elapsed=224.3s** — *worse* than baseline's 126.7s. The 224.1s gap between
"found snapshot" and "load end" is pure PVC-read time: 29.54GB / 224.1s ≈ **125.7 MiB/s**,
which exactly matches the PVC's storage class (`gp3-wait-delete-default`,
`iops: 3000, throughput: 125`) — i.e. we hit the gp3 **baseline throughput cap** dead
on. Rest of the pipeline was unaffected (cuda_graph prefill=73.99s, decode=4.97s,
matching exp 1/2).

**analysis**: hypothesis **rejected as implemented** — and the premise was wrong.
The "~3s floor" from exp 1 was never a disk read; it was a RAM read. Deep dive below.

**deep dive — why is HF download faster than the PVC?** measured with `dd` (2GB of
one shard, `iflag=direct` to bypass cache) from inside the pods, plus the pod's
cgroup `memory.stat`:

| read path | throughput |
|---|---|
| page cache (RAM), either pod | **7.8–9.9 GB/s** |
| node root disk (container overlay), direct I/O | 299 MB/s |
| PVC (gp3, `throughput: 125`), cold / direct I/O | 140 / **133 MB/s** |
| HF Hub download via `hf-xet` (29.54GB in ~120s) | **~246 MB/s** |

- **no-PVC path never reads from disk.** `hf-xet` downloads in parallel chunks; the
  bytes land in the page cache (writeback to the node disk happens asynchronously,
  off the critical path). sglang then mmaps the shards and reads them straight
  from RAM. evidence: right after load the pod's cgroup shows `inactive_file` =
  29.76GB ≈ the 29.54GB of weights. so the effective weight-load speed =
  **network speed (~246 MB/s)**.
- **PVC path reads from a cold, throttled network block device.** a new pod mounts
  the volume freshly attached, so its page cache is empty and every byte comes off
  EBS. gp3 is network-attached storage capped by provisioning, here at
  125 MiB/s. effective weight-load speed = **EBS cap (~131 MB/s)**.
- so it's not "network beats local disk." it's **network vs. network**: HF's Xet
  CDN is on AWS, so the download is close to intra-AWS traffic at ~246 MB/s, while
  EBS gp3 is also over the network but held to 125 MiB/s. once the PVC data is in
  the page cache it reads at 9.9 GB/s like everything else; the cap only hurts on
  a cold read, which is exactly what a cold start is.
- 4 TP ranks each read all shards, but the measured 125.7 MiB/s = 29.54GB read
  **once**. the page cache dedups the concurrent reads, so there's no 4x amplification.

**what would make the PVC win**: get the cold-read throughput above ~246 MB/s,
i.e. provision gp3 throughput higher (up to 1000 MiB/s → ~30s for 29.54GB), use io2,
or use node-local NVMe instance store. the node's own root disk (299 MB/s) would
already beat HF by a little. production gotcha: PVCs restored from EBS
*snapshots* are lazily hydrated from S3 on first read, which is even slower unless
Fast Snapshot Restore is enabled.

this also surfaces the deeper reason production fleets lean on **NCCL peer-to-peer
weight broadcast from an already-warm replica** instead of PVC caching for
autoscaling:
- a `ReadWriteOnce` EBS-backed PVC is node/AZ-pinned — it only helps a pod that
  lands back on the *same* node (guaranteed here only because this cluster has
  exactly one g5.12xlarge node; false in any real multi-node pool).
- making it fleet-wide means either a shared `ReadWriteMany` filesystem (EFS-class),
  which just relocates the thundering-herd problem: N new replicas spinning up
  during a traffic spike all hit the *same* shared storage backend's throughput
  ceiling at once — the exact failure mode this experiment reproduced, multiplied
  by N.
- NCCL broadcast instead moves the bytes over the intra-cluster fabric
  (RDMA/EFA, 100+ Gbps) from a replica that already has weights resident, and can
  cascade (replica 2 becomes a source for replica 3, ...) — closer to log-scaling
  than N independent linear reads from one shared store.
- PVC/baked-in weights still make sense for *bootstrapping* the first warm replica
  in a region (nothing else to source from yet) and for small, fixed/non-autoscaling
  deployments like this test pod — just provision the storage class for the
  throughput the model actually needs.

**repeat check**: reran exp 1 exactly (no PVC, reverted `test_pod.yaml`) to make sure
224.3s > 126.7s wasn't a fluke. Got **123.2s** — right in the 113-132s band of every
other no-PVC run (113.0s, 126.7s, 131.8s), clearly separate from the PVC run's 224.3s.
HF download being faster than the default gp3 PVC here is reproducible, not noise.

## exp 4 — hypothesis: NCCL peer-to-peer (R-Fork) beats both HF download and the PVC

**hypothesis**: sglang ships `--load-format remote_instance` ("R-Fork", see
`docs/docs/advanced_features/rfork.mdx`) — a running "seed" instance broadcasts
its already-loaded weights straight to a new "client" instance's GPUs over NCCL,
skipping disk and HF entirely. Should beat both the ~125 MB/s download and the
~125 MB/s PVC by a wide margin, since it's a raw intra-node GPU-to-GPU/socket
transfer instead of pulling from an external or capacity-limited store.

**setup**: one g5.12xlarge has only 4 GPUs, so split 2+2: `sglang-seed`
([`manifests/rfork-seed-pod.yaml`](manifests/rfork-seed-pod.yaml)) and
`sglang-client` ([`manifests/rfork-client-pod.yaml`](manifests/rfork-client-pod.yaml)),
both `Qwen/Qwen2.5-14B-Instruct` bf16, `--tp-size 2` (same
parallelism required on both sides), same pod, different IPs. Seed starts
normally (plain HF-download boot — also a second TP=2 baseline). Client adds
`--load-format remote_instance --remote-instance-weight-loader-backend nccl
--remote-instance-weight-loader-seed-instance-ip <seed_pod_ip>
--remote-instance-weight-loader-seed-instance-service-port 30000
--remote-instance-weight-loader-send-weights-group-ports [31001,31002]`
(one port per TP rank — seed rank *i* talks to client rank *i* over its own
NCCL pair). Client still resolves `--model-path` itself for config/tokenizer/
architecture, only the weight bytes come from the seed.

**result**: seed's own weight load (TP=2, plain HF download): **123.37s** —
matches the TP=4 baseline band, confirming TP size doesn't change download time
(the download is shared once, not per-rank). Client's `Load weight begin` →
`Load weight end`: **elapsed=6.71s** — an **~18x speedup** over the seed's own
boot. Per-rank `mem usage=13.94GB`, so ≈27.88GB moved in 6.71s ≈ 4.15 GB/s
aggregate across the two parallel per-rank NCCL links (≈2.08 GB/s per link) —
both far above the 125 MB/s PVC cap and the ~246 MB/s HF download. Client total
cold start (pod-apply → ready): **148.4s**, the fastest full pipeline measured
across all 4 experiments (vs. 586-619s for a from-scratch pull+download+capture).
CUDA graph capture (75.7s) and the image pull (already cached, near-zero here)
are now the whole story — weight load is no longer in the top 2 contributors.

Seed-side logs during the transfer:
```
[TP0] init custom process group: ... group_rank=0, world_size=2, backend=nccl
[TP1] init custom process group: ... group_rank=0, world_size=2, backend=nccl
INFO: POST /init_weights_send_group_for_remote_instance HTTP/1.1" 200 OK
INFO: POST /send_weights_to_remote_instance HTTP/1.1" 200 OK   (6.6s later)
```
Both requests are handled through the scheduler's single request-dispatch loop
(`scheduler.py`, same table as `update_weights_from_disk`/LoRA unload) — the
same loop that runs forward passes. So the send is a **blocking call on the
seed's serving loop**, not a background/async transfer: a seed serving live
traffic would stall decode for ~6.6s per client it seeds (here with no traffic
on the seed, so no stalled request was actually observed — inferred from code
path, not measured under load).

**analysis**: hypothesis **confirmed, with a real caveat**. R-Fork is dramatically
faster than every other weight-loading path tried (18x the download, ~30x+ the
default-gp3 PVC) because it's an intra-node transfer unconstrained by HF's CDN
throughput or a provisioned storage cap. This is exactly the mechanism described
in the earlier PVC-vs-P2P discussion: a warm replica fans out weights over fast
local transport instead of N replicas hitting one slow shared store. The real
cost it introduces is **coupling a new replica's boot time to an existing
replica's serving capacity** — scale-out now competes with the seed's own
decode loop, and fans out 1:1 (each client needs its own seed-side NCCL group
per rank), so scaling to many replicas at once means either many seeds or
serializing clients through one seed's blocking loop. Production systems using
this pattern need to budget for that stall (e.g. seed from a replica taken out
of the traffic-serving pool, or cap concurrent R-Forks per seed) — it's not a
free lunch, just a much better trade than download or PVC.

**production notes — matching seed ↔ client automatically at >2 replicas**: with
`nccl`/`transfer_engine` there is **no built-in discovery or load balancing** —
verified in code (`weight_exporter.py:41-146`, `loader.py:3183-3198`): the client
is handed a hardcoded seed IP + an explicit per-TP-rank port list
(`ports_list[tp_rank]`, `world_size` fixed at 2), and the seed processes one
transfer at a time through its scheduler's single request-dispatch loop — the
same loop driving forward passes. Scaling past one manually-wired pair means
either:
- **`--remote-instance-weight-loader-backend modelexpress`** — sglang's intended
  answer: instances publish to / discover from a shared registry instead of a
  hardcoded IP. Not vendored in this repo (`github.com/ai-dynamo/modelexpress`,
  external dependency) — can't verify its selection policy (round-robin?
  load-aware?) without reading that repo directly.
- **roll your own k8s-native discovery**: headless Service + readiness-gated pod
  listing, with an entrypoint wrapper/init container that picks a seed before
  `launch_server` starts (same pattern as Cassandra/Kafka seed-node discovery).
  Two things a naive version gets wrong: (1) must spread picks across *all*
  ready replicas, not always the same one — a burst of N new replicas all
  picking one seed just serializes N blocking stalls onto it; (2) should add a
  replica to the discoverable pool as soon as *it* finishes its own R-Fork, so
  later replicas can cascade off earlier ones instead of load piling onto the
  original seed (turns a flat fan-out into roughly a broadcast tree). Neither
  backend does this for you — it's a property of however the discovery/readiness
  layer is built. Some production setups also keep a small pool of replicas
  out of the live-traffic rotation specifically to serve as always-available
  seeds, so an autoscale burst never stalls a request-handling instance.
