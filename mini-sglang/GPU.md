GPU
|
SM: streaming multiprocessor
|
  -- warp scheduler (schedule thread onto cores)
  -- CUDA cores: scalar operation (add, minus, multiply, softmax, RMSNorm, indexing)
  -- Tensor cores: matrix mul (GEMM)
  -- registry, shared memory, cache


GPU utilizaiton = SM utilization
MFU: Model FLOPs utilization, utilization of multiplication FLOPs


### GPU kernel launch overhead:

The fixed, non-productive time cost paid every time the CPU schedules and dispatches a kernel to run on GPU.
* How to mitigate
  * CUDA Graph: capture a sequence of kernel launches into a static graph. CPU only needs to submit entire workflow to GPU once. All following scheduling happens on GPU (not need CPU to schedule one by one). 
    * It doesn't change the kernel internally
    * requires fixed batch size, because it uses fixed physical address to fetch data
  * Large batch size: let GPU compute time dominate
  * Kernel fusion: combine multiple operators into single kernel. only pay the launch cost once
    * no need to write the itermediate result back to HBM frequently
    * Example: y = relu(x @ W + b) -> Gemm
    * Example：FlashAttention
    * How: torch.compile() (Inductor backend, generates Triton kernels by default)

## Concept map: SM/MFU + kernel launch overhead + fusion vs CUDA graph

```mermaid
flowchart TD
    GPU[GPU] --> SM["SM (Streaming Multiprocessor)"]
    SM --> WS[Warp scheduler]
    SM --> CC["CUDA core<br/>scalar: add/mul/softmax/RMSNorm/indexing"]
    SM --> TC["Tensor core<br/>GEMM"]
    SM --> MEM["Registers / shared mem / L1 cache"]

    SM -. measured by .-> UTIL["GPU util = SM util<br/>time with >=1 resident warp"]
    TC -. measured by .-> MFU["MFU<br/>actual matmul FLOPs throughput"]

    UTIL --> GAP{"High SM util<br/>+ low MFU ?"}
    GAP --> R1["memory-bound stall<br/>waiting on HBM read"]
    GAP --> R2["non-matmul instructions<br/>norm / softmax / indexing"]
    GAP --> R3["batch too small<br/>can't fill warp width"]

    LAUNCH["Kernel launch overhead<br/>fixed CPU->GPU dispatch cost"] --> M1["Large batch size<br/>let compute time dominate"]
    LAUNCH --> M2["Kernel fusion"]
    LAUNCH --> M3["CUDA graph"]

    M2 --> F1["merge N ops into 1 kernel"]
    F1 --> F2["saves: fewer launches<br/>+ no intermediate HBM round-trip"]
    F2 --> F3{"how to get it"}
    F3 --> F4["torch.compile / Inductor"]
    F4 --> F5["loop-fusion scheduling<br/>general rule: compatible iteration domains<br/>(pointwise chains, matmul epilogue)"]
    F4 --> F6["pattern matching<br/>narrow, pre-known shapes"]
    F3 --> F7["hand-written fused kernels<br/>FlashAttention, fused LayerNorm,<br/>F.scaled_dot_product_attention"]
    F7 -. needed because .-> F8["algorithmic rewrite<br/>e.g. tiled online-softmax<br/>Inductor can't derive this on its own"]

    M3 --> C1["record a fixed kernel-launch<br/>sequence once, replay with 1 call"]
    C1 --> C2["saves: CPU<->GPU dispatch<br/>round-trips, not kernel content"]
    C2 --> C3["constraint: shapes/addresses<br/>frozen at capture time"]
    C3 --> C4["decode batch must pad to one<br/>of a few captured batch sizes"]

    M2 -. orthogonal, stackable .- M3
    M3 -.-> TC2["torch.compile(mode='reduce-overhead')<br/>= fusion + CUDA graph together"]
    M2 -.-> TC2
```

- **Fusion** changes *what one kernel's code does* (fewer kernels, less HBM traffic) — a compile-time/kernel-authoring-level optimization.
- **CUDA graph** changes *how a fixed sequence of kernels gets dispatched* (CPU launches the whole graph once, GPU self-schedules the rest) — an orchestration/runtime-level optimization, touches zero kernel internals.
- They stack: fuse what you can first, then wrap the remaining multi-kernel sequence in a CUDA graph.

