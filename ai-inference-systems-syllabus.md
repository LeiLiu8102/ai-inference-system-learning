# AI Inference Systems: 24-Week Syllabus

**Assumptions:** ~15 hrs/week · local consumer GPU (RTX 4090-class) · occasional cloud single/multi-GPU (G6 / L4) · strong background in CPU serving (gRPC, Triton, KServe, xDS) and data analysis · weak in GPU/CS systems · rough familiarity with transformers.

**Operating rules**
- ~40% reading/lectures, ~60% building and measuring. Every week has a *deliverable* and an *exit test*. Don't move on until the exit test passes; do move on even if the code is ugly.
- Keep one benchmark notebook (Jupyter or a `results/` folder of CSVs + plots) for the whole 24 weeks. Every number you measure goes in it.
- Write a short public post (500–1000 words) at the end of each phase. This is your portfolio for the decision point.
- Use an AI assistant freely for *explaining* code and papers; write the kernels and engine code yourself first, then ask for review.
- When a resource is unavailable or renamed, search for the current equivalent — this field moves fast.

---

## Phase 0 — Transformer internals, hands-on (Weeks 1–3)

**Goal:** know exactly what computation happens per token, and be able to compute FLOPs and bytes for any layer.

### Week 1 — GPT from scratch
- [x] Karpathy, *Let's build GPT: from scratch, in code* (video) + `nanoGPT` repo. Type it out, don't copy-paste.
- [ ] Train the tiny Shakespeare model on your GPU. Then read `model.py` line by line and annotate tensor shapes on every line.
- [ ] Read: Jay Alammar, *The Illustrated Transformer* (as a reference, not a primary).
- [ ] **Deliverable:** your own `gpt.py` with shape comments. Generated Shakespeare.
- [ ] **Exit test:** draw the data flow of one attention layer from memory, with shapes, for batch=B, seq=T, d_model=C, heads=H.

### Week 2 — Llama-style architecture + KV cache
- [x] Read the Llama 2 and Llama 3 papers, architecture sections only. Read the RoPE paper (Su et al.) intro and Section 3; read the GQA paper.
- [x] Convert your GPT into a Llama-style model: RMSNorm, RoPE, GQA, SwiGLU, no biases. Load real Llama-3.x-1B or Qwen weights into it and verify logits match HuggingFace within tolerance.
- [x] Add a KV cache to `generate()`. Time generation with and without it for 512 output tokens.
- [x] **Deliverable:** `llama.py` that loads HF weights and matches HF outputs; timing table (no cache vs. cache).
- [x] **Exit test:** explain why, without a KV cache, decode cost grows quadratically in sequence length, and what GQA does to KV cache size for Llama-3-8B vs. 70B.

### Week 3 — Inference arithmetic and the roofline model
- [ ] Read: kipply, *Transformer Inference Arithmetic*. Read: Horace He, *Making Deep Learning Go Brrrr From First Principles*. Read: the roofline model (Williams et al., 2009) — the concept, not the whole paper.
- [ ] Compute by hand for Llama-3-8B in BF16: parameters, KV cache bytes per token, FLOPs per decode token, bytes read per decode token, arithmetic intensity. Look up your GPU's peak BF16 TFLOPs and HBM/GDDR bandwidth. Compute the batch size at which decode transitions from memory-bound to compute-bound.
- [ ] Measure: run your `llama.py` decode at batch sizes 1, 4, 16, 64 and plot tokens/sec. Compare to your prediction.
- [ ] Read: *Fast Inference from Transformers via Speculative Decoding* (Leviathan et al.) — you now have the background for why it works.
- [ ] **Deliverable:** one-page "inference arithmetic" cheat sheet with your numbers; measured vs. predicted plot.
- [ ] **Exit test:** given any (model, GPU, batch size), predict within ~2x whether decode is memory- or compute-bound and estimate tokens/sec.
- [ ] **Phase 0 write-up:** "What I learned computing FLOPs by hand for an 8B model."

---

## Phase 1 — GPU execution model and CUDA (Weeks 4–9)

**Goal:** understand how a GPU actually runs code — threads, blocks, warps, memory hierarchy — and write kernels that reach a meaningful fraction of peak.

**Primary resources**
- [ ] Book: *Programming Massively Parallel Processors* (PMPP), 4th ed., Hwu/Kirk/El Hajj.
- [ ] Lectures: GPU MODE (formerly CUDA MODE) lecture series on YouTube — follows PMPP; also has Triton, profiling, and guest lectures.
- [ ] Blog: siboehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance* — the single best guided exercise in this phase.
- [ ] Tools: Nsight Compute (`ncu`), Nsight Systems (`nsys`), `nvidia-smi`, `torch.profiler`.

### Week 4 — Setup, C/C++ basics, first kernels
- [ ] If your C is weak: spend ~4 hours on pointers, arrays, structs, `malloc`, stack vs. heap. That's enough.
- [ ] PMPP Ch. 1–3. GPU MODE lectures 1–3.
- [ ] Write in CUDA: vector add, then RGB→grayscale, then naive matrix multiply. Verify against NumPy.
- [ ] Learn to time correctly with CUDA events; learn what `cudaDeviceSynchronize` does and why timing without it lies.
- [ ] **Deliverable:** three working kernels with correctness tests and timings.
- [ ] **Exit test:** explain grid/block/thread indexing and what happens when `N` isn't a multiple of block size.

### Week 5 — Memory hierarchy and tiled matmul
- [ ] PMPP Ch. 4–6 (architecture, memory, performance). GPU MODE lectures on memory and profiling.
- [ ] Implement shared-memory tiled matmul. Then follow siboehm's post through kernels 1–6 (naive → coalescing → shared memory → 1D/2D blocktiling → vectorized loads).
- [ ] Profile each version with `ncu`. Learn to read: achieved occupancy, DRAM throughput %, L1/L2 hit rate, warp stall reasons, shared memory bank conflicts.
- [ ] **Deliverable:** matmul progression table: kernel version → GFLOPs → % of cuBLAS.
- [ ] **Exit test:** your best kernel ≥50% of cuBLAS on 4096×4096 FP32; you can name the top stall reason from `ncu` for each version.

### Week 6 — Reductions, softmax, and the warp
- [ ] PMPP chapters on reduction and scan. Read about warp shuffles (`__shfl_down_sync`), warp divergence.
- [ ] Write: parallel sum reduction (multiple versions: naive → shared memory → warp shuffle). Write a row-wise softmax kernel; make it numerically stable (subtract max); fuse max, exp-sum, and normalize into one kernel.
- [ ] Understand memory-bound kernels: compute the bandwidth your softmax achieves vs. peak.
- [ ] **Deliverable:** reduction and softmax kernels with bandwidth-utilization numbers.
- [ ] **Exit test:** explain why a fused softmax is faster than three separate kernels, in terms of bytes moved.

### Week 7 — Triton-lang
- [ ] Work through the official Triton tutorials in order: vector add, fused softmax, matrix multiplication, (later) fused attention. GPU MODE Triton lecture.
- [ ] Reimplement your softmax and matmul in Triton. Compare performance and lines of code to your CUDA versions.
- [ ] Learn to read Triton's generated PTX/autotune output; understand what Triton does for you (tiling, coalescing, shared memory) and what it doesn't.
- [ ] **Deliverable:** Triton softmax + matmul, benchmark vs. your CUDA and vs. PyTorch.
- [ ] **Exit test:** explain the difference between the CUDA thread-level and Triton block-level programming models.

### Week 8 — Tensor cores, mixed precision, cuBLAS/cuDNN
- [ ] Read NVIDIA docs on Tensor Cores and the WMMA/`mma` API at a conceptual level. Read about FP16/BF16/FP8/TF32 formats and where accumulation happens.
- [ ] Use `torch.matmul` with FP32 vs. BF16 and measure the gap; verify it against your GPU's spec-sheet ratio.
- [ ] Optionally: write a WMMA matmul (CUDA) or use `tl.dot` in Triton and confirm it uses tensor cores via `ncu`.
- [ ] Learn CUDA streams and CUDA graphs: launch 100 tiny kernels with and without a graph; measure launch overhead. This matters enormously for LLM decode.
- [ ] **Deliverable:** precision benchmark table; CUDA-graph launch overhead measurement.
- [ ] **Exit test:** explain why small-batch decode is launch-overhead-bound and how CUDA graphs fix it.

### Week 9 — Profiling real PyTorch models
- [ ] Profile your `llama.py` decode with `nsys` and `torch.profiler`. Identify: top kernels by time, gaps between kernels (launch overhead / Python), memory copies.
- [ ] Apply `torch.compile` and re-profile. Identify which ops got fused.
- [ ] Read: PyTorch internals overview (ezyang's blog), and how dispatch reaches a CUDA kernel.
- [ ] **Deliverable:** annotated profile of one decode step before/after `torch.compile`.
- [ ] **Exit test:** you can look at an `nsys` timeline of an unknown model and say where the time goes and why.
- [ ] **Phase 1 write-up:** "From 1% to 50% of cuBLAS: what each optimization actually does to the hardware."

---

## Phase 2 — LLM inference engine internals (Weeks 10–15)

**Goal:** build a mini serving engine, then read vLLM/SGLang with understanding. Learn the batching, memory, and scheduling ideas that define modern LLM serving.

**Key papers (read in order over the phase)**
1. [ ] *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI '22) — continuous batching.
2. [ ] *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM, SOSP '23).
3. [ ] *FlashAttention* (Dao et al., 2022) and *FlashAttention-2*; skim FlashAttention-3.
4. [ ] *SGLang: Efficient Execution of Structured Language Model Programs* — RadixAttention / prefix caching.
5. [ ] *Sarathi-Serve* (OSDI '24) — chunked prefill and stall-free scheduling.
6. [ ] Speculative decoding follow-ups: *Medusa*, *EAGLE* (skim).

### Week 10 — Naive server and static batching
- [ ] Wrap your `llama.py` in a gRPC or FastAPI server (you already know this layer — go fast). Add a load generator that sends requests with a Poisson arrival process and configurable prompt/output length distributions.
- [ ] Implement static batching: wait for N requests or T ms, pad, run. Measure TTFT, TPOT (per-token latency), and throughput vs. arrival rate.
- [ ] Read Orca.
- [ ] **Deliverable:** load generator + static-batch server + first latency/throughput curves.
- [ ] **Exit test:** explain why static batching wastes GPU time (early-finishing sequences) and where the padding waste comes from.

### Week 11 — Continuous batching
- [ ] Implement iteration-level scheduling: a running batch where finished sequences are evicted and new ones are admitted every step. Handle prefill vs. decode in the same step (naively at first).
- [ ] Compare curves against Week 10. Your data-analysis background: fit the curves, find the knee.
- [ ] **Deliverable:** continuous-batching engine; before/after curves.
- [ ] **Exit test:** explain the tension between admitting new prefills (hurts TPOT of running requests) and not admitting them (hurts TTFT of waiting ones).

### Week 12 — Paged KV cache
- [ ] Read the vLLM paper carefully. Implement a block manager: fixed-size KV blocks, a block table per sequence, allocation/free, and preemption (recompute or swap) when out of memory.
- [ ] Modify your attention to read from non-contiguous blocks (a gather, or write a simple paged-attention kernel in Triton — this is the natural capstone of Phase 1).
- [ ] Measure: max concurrent sequences before vs. after paging at fixed VRAM.
- [ ] **Deliverable:** paged KV cache + block table; memory-utilization comparison.
- [ ] **Exit test:** explain internal vs. external fragmentation in KV cache and how paging trades one for the other.

### Week 13 — FlashAttention and fused kernels
- [ ] Read FlashAttention 1 and 2 properly. Derive online softmax on paper. Understand why attention is memory-bound on the N×N score matrix and how tiling avoids materializing it.
- [ ] Complete the Triton fused-attention tutorial. Benchmark vs. `torch.nn.functional.scaled_dot_product_attention` across sequence lengths.
- [ ] Understand what "decode attention" looks like (1 query, many keys) vs. prefill attention, and why they want different kernels (FlashDecoding / split-KV).
- [ ] **Deliverable:** working Triton fused attention; benchmark plot vs. SDPA.
- [ ] **Exit test:** explain online softmax to someone in five minutes with a whiteboard.

### Week 14 — Read vLLM and SGLang source
- [ ] vLLM (V1 architecture): trace one request through `EngineCore` → scheduler → KV cache manager → model runner → attention backend → sampler. Read the scheduler's admission logic and the chunked-prefill and prefix-caching code paths. Note the CUDA-graph capture code.
- [ ] SGLang: read RadixAttention / the radix tree cache, and the scheduler. Compare design choices to vLLM.
- [ ] Read Sarathi-Serve and map its ideas to the code you just read.
- [ ] **Deliverable:** a written "request lifecycle" doc for vLLM with file/function pointers, and a table of vLLM vs. SGLang design differences.
- [ ] **Exit test:** given a feature (prefix caching, chunked prefill, speculative decoding), point to where in vLLM it lives and what data structures it touches.

### Week 15 — Benchmark real engines
- [ ] Install vLLM and SGLang on your local GPU. Serve the same 7–8B model. Use each engine's benchmark tool (`vllm bench serve` or equivalent) and/or `genai-perf` with ShareGPT-like traces.
- [ ] Sweep concurrency; plot TTFT, TPOT, ITL p50/p99, throughput, goodput at an SLO. Toggle prefix caching, chunked prefill, speculative decoding (EAGLE/n-gram) and measure each.
- [ ] Compare to your own engine from Week 12. Explain every gap.
- [ ] **Deliverable:** benchmark report in your notebook; a chart you'd be happy to show an interviewer.
- [ ] **Exit test:** predict how each feature will move the throughput-latency curve *before* you flip it, then check.
- [ ] **Phase 2 write-up:** "I built a tiny vLLM. Here's what the real one does that mine doesn't."

---

## Phase 3 — Quantization (Weeks 16–19)

**Goal:** understand numeric formats, quantization algorithms, and what changes at the kernel level; quantify the speed/quality trade-off yourself.

### Week 16 — Formats and the memory argument
- [ ] Read: *LLM.int8()* (Dettmers), *SmoothQuant*, NVIDIA FP8 format overview (E4M3/E5M2), and Transformer Engine docs at a conceptual level.
- [ ] Reconnect to Phase 0 arithmetic: recompute decode bytes/token for 8B in BF16, FP8, INT4. Predict speedups for memory-bound decode.
- [ ] **Deliverable:** updated arithmetic cheat sheet with quantized rows.
- [ ] **Exit test:** explain why weight-only INT4 speeds up decode but barely helps prefill, and why FP8 activations help prefill.

### Week 17 — Weight-only quantization (GPTQ / AWQ)
- [ ] Read the GPTQ and AWQ papers. Quantize a 7–8B model with both using `llm-compressor`, `AutoAWQ`, or equivalent current tooling.
- [ ] Evaluate quality with `lm-eval-harness` (a few tasks) and perplexity on a held-out set. Evaluate speed in vLLM at batch 1, 8, 32.
- [ ] Read about the kernels that make this fast: Marlin, and the general pattern of dequant-fused GEMM. Look at one such kernel's structure (not every line).
- [ ] **Deliverable:** quality vs. speed table for BF16 / AWQ-INT4 / GPTQ-INT4.
- [ ] **Exit test:** explain what AWQ's "activation-aware" scaling protects and why per-group quantization exists.

### Week 18 — FP8 and KV-cache quantization
- [ ] Quantize weights + activations to FP8 (dynamic and static). Measure prefill and decode speed vs. BF16. Verify tensor-core FP8 usage with `ncu` on the GEMMs.
- [ ] Enable FP8 KV cache in vLLM; measure max concurrency and quality.
- [ ] Skim: KV cache compression papers (KIVI, or a recent survey) for the landscape.
- [ ] **Deliverable:** FP8 results added to your table; concurrency-vs-KV-dtype plot.
- [ ] **Exit test:** explain the difference between per-tensor, per-channel, per-token, and per-block scaling and when each is used.

### Week 19 — Write a quantized kernel
- [ ] In Triton, write a weight-only INT4 (or INT8) GEMV/GEMM: load packed weights, dequantize in registers, multiply. Benchmark vs. BF16 at batch 1 and batch 32 to observe where the crossover is.
- [ ] **Deliverable:** working dequant-fused kernel with benchmark.
- [ ] **Exit test:** explain why dequant kernels win at small batch and lose at large batch, in roofline terms.
- [ ] **Phase 3 write-up:** "Quantization speedups I predicted vs. measured, and why they differed."

---

## Phase 4 — Distributed and production LLM serving (Weeks 20–24)

**Goal:** understand multi-GPU parallelism and the emerging production serving layer, and connect it to the platform expertise you already have.

**Cloud budget:** plan for ~15–25 hours total of a 4×L4 (g6.12xlarge) or 8×L4 node in this phase; turn it off when not running experiments.

### Week 20 — Collectives and tensor parallelism
- [ ] Read: Megatron-LM paper (Shoeybi et al.) — the tensor-parallel scheme for MLP and attention. Read NCCL docs on all-reduce, all-gather, reduce-scatter; understand ring vs. tree.
- [ ] Implement TP=2 in your `llama.py` using `torch.distributed` on a 2-GPU cloud box: column-parallel then row-parallel linear, one all-reduce per MLP and per attention. Verify against single-GPU logits.
- [ ] Measure all-reduce bandwidth with `nccl-tests`. Compare PCIe-only L4 to spec.
- [ ] **Deliverable:** TP=2 implementation; NCCL bandwidth numbers.
- [ ] **Exit test:** explain why TP wants NVLink and why TP across nodes is usually a bad idea; count the communication bytes per layer.

### Week 21 — Pipeline and expert parallelism; MoE
- [ ] Read: GPipe / PipeDream (skim), and the DeepSeek-V3 technical report's infrastructure section (EP, load balancing, DeepEP-style all-to-all). Read a recent MoE inference paper or blog.
- [ ] Run vLLM with TP=2 and TP=4 on the cloud node; measure latency and throughput scaling. Run a small MoE model (Mixtral-8x7B AWQ or a Qwen-MoE) and observe expert routing stats if the engine exposes them.
- [ ] Connect back to FreeToken: the same expert-residency problem, different bandwidth regime.
- [ ] **Deliverable:** TP scaling plot; MoE observations.
- [ ] **Exit test:** explain when TP, PP, and EP each make sense, and why MoE decode is especially bandwidth-hostile.

### Week 22 — Disaggregated prefill/decode and KV transfer
- [ ] Read: *DistServe* (OSDI '24), *Splitwise*, *Mooncake*. Read NVIDIA Dynamo and llm-d docs/architecture pages. Look at LMCache or vLLM's KV connector interface.
- [ ] Run vLLM in disaggregated mode (1 prefill GPU, 1+ decode GPUs) on the cloud node using a KV connector. Measure TTFT and TPOT vs. colocated.
- [ ] **Deliverable:** disaggregated vs. colocated comparison.
- [ ] **Exit test:** explain what disaggregation buys (independent scaling, no prefill/decode interference) and what it costs (KV transfer, more GPUs idle at low load).

### Week 23 — The LLM platform layer (your home turf)
- [ ] Read: Kubernetes Gateway API Inference Extension; llm-d's KV-aware and prefix-aware routing; KServe's LLM serving path; Dynamo's planner/router. Read about autoscaling on token-based metrics (KV utilization, queue depth) rather than CPU/QPS.
- [ ] Deploy vLLM on a Kubernetes cluster (kind on your workstation with the GPU, or EKS with one G6 node) behind an inference gateway. Compare round-robin routing vs. prefix-aware routing with two replicas on repeated-prefix traffic.
- [ ] Map every concept to something you built on your CPU platform: xDS ↔ inference gateway; Triton dynamic batching ↔ continuous batching; KServe autoscaler ↔ KV-utilization autoscaler.
- [ ] **Deliverable:** working K8s LLM deployment with a gateway; routing comparison; a one-page "CPU serving → LLM serving" concept map.
- [ ] **Exit test:** design, on paper, a multi-tenant LLM platform with SLO tiers, and defend the routing, batching, and scaling choices.

### Week 24 — Capstone and decision
- [ ] Pick one: (a) a kernel — get your Triton paged/fused attention or dequant GEMM into a PR-ready state against vLLM or SGLang; (b) an engine feature — implement a scheduler policy in your mini-engine or a small change in vLLM and benchmark it; (c) a platform — a reproducible Terraform/Helm deployment of a disaggregated, autoscaled LLM stack with a benchmark report.
- [ ] Reread your four phase write-ups. Which phase did you not want to stop working on?
- [ ] **Deliverable:** capstone + a final post: "Six months into inference systems: what I'd tell myself at week 1."
- [ ] **Decision:** kernel/perf · engine · platform/infra. Then go deep.

---

## What's deliberately deferred
- **ROCm / HIP:** all concepts transfer; HIP is nearly source-compatible with CUDA. Learn it only when a job puts AMD GPUs in front of you (~2 weeks to port your kernels).
- **Training infrastructure (FSDP, ZeRO, 3D parallelism):** shares Week 20–21 ideas; a separate track if you want it later.
- **CUTLASS / CuTe, PTX-level tuning:** only if you choose the kernel path at Week 24.
- **Edge inference:** you've seen FreeToken; revisit only if the platform path leads you toward on-device.

## Interview-readiness checklist (spot-check yourself at week 24)
- [ ] Derive decode tokens/sec for any model on any GPU from first principles.
- [ ] Explain PagedAttention, continuous batching, chunked prefill, prefix caching, speculative decoding, and disaggregated serving — each with the problem it solves and its cost.
- [ ] Read an `ncu`/`nsys` profile and diagnose the bottleneck.
- [ ] Explain TP/PP/EP communication patterns and when each applies.
- [ ] Describe the quality/speed trade-offs of INT4, INT8, and FP8 with numbers you measured yourself.
- [ ] Design an LLM serving platform end-to-end and defend it.
