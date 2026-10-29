# Profiling notes

## nvidia-smi
- one-shot call = one instantaneous sample. `watch -n 0.5 nvidia-smi` shows sustained vs spiky.
- still too coarse (0.5s) to see gaps between individual kernel launches (single decode step = low single-digit ms). need nsys for that.
- idle -> util ~0%. under load -> util and memory both jump.
- util% = "was *any* kernel running in the sampling window", not "how close to peak FLOPs/bandwidth". a memory-stalled kernel still counts as busy.

## nsys
- system-wide: CPU threads + GPU (kernels, streams, memcpy) on one timeline.
- `nsys profile -o trace -- <command>`
- for a long-running server: start the server itself under nsys, send load, Ctrl-C to flush trace.
- needs GPU perf-counter access -- often blocked in unprivileged containers (needs CAP_SYS_ADMIN / perf_event_paranoid at pod/node level). same restriction applies to ncu.

## ncu
- per-kernel deep dive: occupancy, DRAM throughput %, L1/L2 hit rate, warp stall reasons.
- replays each kernel multiple times -> don't point it at a whole program, use `-k <name>` / `-c <count>`.
- same container permission caveat as nsys.

## torch.profiler
```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    ...
prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)
prof.export_chrome_trace("trace.json")  # open in ui.perfetto.dev (chrome://tracing is gone)
```
- Mac/MPS: `ProfilerActivity.MPS` doesn't exist in current torch. only CPU activity available -> table shows CPU dispatch/sync time, not real GPU kernel time. MPS profiling/compile support generally much weaker than CUDA.
- not yet tried: `record_shapes=True`, `profile_memory=True`, `with_stack=True`, `schedule()` (skip warmup, only record steady-state iters).
- adding `ProfilerActivity.CUDA` itself has overhead -- measured per-token cost went *up* slightly (6.71ms -> 7.09ms) just from turning on GPU tracing. profiler numbers = relative comparison tool, not a production latency benchmark.

## vocab: operator / launch / kernel
three layers, same matmul, different processor:
- **operator** (`aten::mm`) -- CPU-side PyTorch dispatch: picks backend, checks shapes, calls into cuBLAS etc.
- **launch** (`cudaLaunchKernel`) -- CPU hands a job to the GPU's queue (stream) and returns immediately. async -- doesn't wait.
- **kernel** (`gemv2T_kernel_val<...>`) -- the actual GPU code executing on thousands of threads.
- restaurant analogy: operator = placing the order, launch = waiter handing ticket to kitchen (doesn't wait), kernel = the cooking itself.
- diagram: [viz/operator_launch_kernel.html](../viz/operator_launch_kernel.html)

measured on A10G (`bench_decode.py`, batch=1, use_cache=True):
| name | level | calls | avg time/call |
|---|---|---|---|
| `aten::mm` | CPU | 1984 | 85.95us (incl. children) |
| `cudaLaunchKernel` | CPU | 21540 | 15.30us |
| `gemv2T_kernel_val` | GPU | 64 | 160.51us |
| `aten::mm`-attributed GPU time | GPU | 1984 | 11.74us |

## case study: top_k=1 was calling torch.topk every step
- `aten::topk`: 64 calls, 14.6ms/call avg -- way slower than `aten::linear` (1984 calls, 0.21ms/call), despite doing far less math.
- cause: fixed per-call dispatch/sync overhead, not FLOPs. same class of cost as launch overhead.
- fix: top_k=1 == argmax. swapped `topk + mask + softmax + multinomial` -> `torch.argmax(dim=-1, keepdim=True)`.
- result: per-step decode cost 4.65ms -> 2.94ms/token. topk itself: 14.6ms -> 0.18ms/call.

## case study: KV cache fill_ doesn't amortize across requests
- `aten::fill_` (from `torch.zeros` in `setup_kv_cache`): 12 calls per `generate()` (n_layer=6 * 2 tensors: k_cache, v_cache).
- calling `generate()` N times -> 12*N fill_ calls (verified: 10 calls -> 120, exactly linear).
- amortizes across more tokens *within* one `generate()` call, but NOT across separate requests -- each call tears down + rebuilds the cache.
- why real serving engines (vLLM/SGLang) keep a persistent KV cache pool instead of alloc/free per request -> motivates Phase 2 block manager.

## torch.compile + dynamo.explain (on MPS -- needs redo on CUDA)
- `dynamo.explain(model)(prompt, start_pos=0)` -> `Graph Count: 1, Graph Break Count: 0`. no graph breaks, Dynamo traced the whole forward into one graph.
- but op list inside that graph was still raw unfused ATen ops (linear, mul, sub, add, rsqrt, stack, sdpa...). profiler table/timing didn't change after compiling.
- conclusion: Dynamo (graph capture) worked fine; Inductor (the part that actually fuses kernels) likely has no real MPS backend, falls back to dispatching the same unfused ops.
- TODO: redo this comparison on the A10G pod now that CUDA is available -- expect real fusion this time.

## toy experiment: is launch overhead really ~constant regardless of work size?
script: [mini-sglang/gpu_launch_toy.py](gpu_launch_toy.py), run on A10G.

| matmul size | FLOPs | measured time/call |
|---|---|---|
| 1x1 | ~2 | 12.20us |
| 64x64 | ~524K (262144x more) | 12.32us (same!) |
| 4096x4096 | ~137.4G | 6286.81us |

- 1x1 vs 64x64: 262144x more compute, ~0% more time -> at this size, time is ~100% fixed overhead (Python -> ATen dispatch -> cudaLaunchKernel chain), real compute is sub-microsecond, invisible next to the ~12us floor.
- 4096x4096: time roughly matches A10G's FP32 peak (~31 TFLOPs) math (137.4GFLOP / 31.2TFLOPs ≈ 4.4ms, measured 6.29ms) -> now compute-bound, the 12us overhead is <0.2% of total, negligible.
- there's a crossover point between "flat, overhead-bound" and "scales with FLOPs, compute-bound" -- same shape of argument as the memory-bound/compute-bound batch-size crossover from Phase 0, just a different axis (launch overhead vs compute, instead of bandwidth vs compute).
- real `aten::linear` avg in the actual model (7-9us/call) sits in the same ballpark as the tiny/small toy numbers above -> decode-time matmuls are small enough to live in the overhead-bound regime.
