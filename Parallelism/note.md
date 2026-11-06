| 并行方式 | 主要怎么分 |
|---|---|
| **TP：Tensor Parallelism** | 将一个大矩阵／算子切开，由多张 GPU 一起计算 |
| **PP：Pipeline Parallelism** | 将不同层放在不同 GPU 上 |
| **EP：Expert Parallelism** | 将不同专家放在不同 GPU 上 |


MOE: hidden state -> Router -> weighted experts -> weighted sum of experts results

* why not mixture of attention? mixture of attention is also possible: select partial heads. but the problem is that attention  has cross-attention dependency. 
e.g., token A: head 1 ~ 5, token B: 6 ~ 10
what if token B need to interact with token A via head 6~10, but token A doesn't have the result for head 6~10
it need to take are of the kv cache availability

* Routing: 
  * Router per layer, input: hidden state from previous layer, output: probability of each expert, and select top K
  * balance the workload of each expert, avoid hot spot issue

| 问题 | TP | EP | DP
|---|---|---|
| 怎么分权重？ | 同一个矩阵切到多张 GPU | 不同专家放到不同 GPU | attention复制在多张GPU上
| 一个 token 谁来算？ | 多张 GPU 共同完成被切分的算子 | 由选中的专家及其所在 GPU 处理 | 由选中的GPU来算 （routing）
| 主要通信是什么？ | 部分计算结果的聚合，如 all-reduce | token 激活的 dispatch／combine |
| 哪些模型能用？ | Dense 和 MoE 都能用 | 用于有专家结构的模型 |


Corss-GPU communication on the same node:
**NCCL** is the communication library for cross-GPU communication. It relies on:
* NVLink: high-speed 
* PCIe: regular connection (works for gpu <-> cpu, cpu <-> cpu, gpu <-> network inference controller)

Corss-GPU communication across nodes:
* Infiniband

### 通信后端

* 通信模式
  * all-reduce, all-gather: fixed communication pattern
    * 可能是需要经过host memory 中转，或者绕开NCLL直接gpu<->gpu链接
  * dispatch in EP: non-fixed, fully depends on router on each layer

* DeepEP: optimized for MOE dispatch, sparse, unpredictable communication
  * it only pass the required the required tensor to GPUs. no need to pass all.
* none: optimized for all-reduce and all-together

### dispatch/combine 的"异步两阶段"设计
TBO（Two-Batch Overlap）：把一个大 batch 切成两个小 batch A、B。流程变成："发起 A 的 dispatch（不等）→ 做 B 的 attention 计算 → 回来取 A 的 dispatch 结果 → 做 A 的专家计算 → 发起 A 的 combine（不等）→ 做 B 的某些计算……" 如此交替。本质就是用 A 的通信时间去掩盖 B 的计算时间，反过来也一样，这样 GPU 几乎不会因为等通信而空闲。
SBO（Single Batch Overlap）：不拆成两个 batch，而是在同一个 batch 内部，把"不依赖 dispatch 结果就能先算的东西"（比如 shared expert 的计算，它不需要等路由结果）塞进 dispatch 的等待间隙里去算，同样是用计算去掩盖通信。


why TP doesn't need these optimization?
* in TP, every token is computed in all GPUs. the communication pattern (size/shape fo data) is totally predictable. always all-reduce
* 