# AI Inference Systems — Learning Notes

This is a personal learning project, not a production codebase. It follows a
self-directed [24-week syllabus](ai-inference-systems-syllabus.md) aimed at
understanding how LLM inference actually works end-to-end: from transformer
internals, through GPU/CUDA execution, to quantization and distributed
production serving.

The goal is depth over breadth — for each topic, build something small by
hand, measure it, and compare the measurement against a hand-derived
prediction, rather than just reading about it.

## Structure

The repo is organized by syllabus phase/topic rather than by a single app:

- **[ai-inference-systems-syllabus.md](ai-inference-systems-syllabus.md)** — the
  overall 24-week plan (goals, deliverables, exit tests per week).
- **[Llama/](Llama/)**, **[nanoGPT/](nanoGPT/)** — Phase 0: transformer
  internals built from scratch (GPT → Llama-style architecture, KV cache,
  decode profiling).
- **[inference-arithmetic-cheatsheet.md](inference-arithmetic-cheatsheet.md)** —
  roofline-model arithmetic (FLOPs/bytes per token, compute- vs. memory-bound
  crossover) used throughout the later phases.
- **[mini-sglang/](mini-sglang/)** — a small SGLang-style inference engine
  built for learning, with notes on GPU fundamentals, paged KV cache, tensor
  parallelism, and benchmarking.
- **[Quantization/](Quantization/)** — quantization notes and benchmark
  experiments validating the roofline predictions against real serving
  numbers.
- **[Parallelism/](Parallelism/)** — tensor/pipeline/expert/data parallelism
  notes, NCCL communication-backend notes, and benchmark experiments (TP
  scaling, NCCL bandwidth, expert parallelism, attention-DP).
- **[sglang/](sglang/)** — deep-dive notes and a sample Helm chart for
  deploying SGLang, including system-design notes and an architecture
  comparison against the Gateway API Inference Extension (llm-d) ecosystem.
- **[viz/](viz/)** — small interactive visualizations of inference
  dimensions and kernel launch behavior.

## A note on the content

Deployment/benchmark notes originally referenced specific internal
infrastructure (cluster/namespace/node-group names). Those have been
replaced with generic placeholders before publishing — the numbers and
conclusions are unaffected, but the exact cluster identifiers are not real.

## Status

This is a living set of notes from an ongoing learning project — expect
unfinished sections, open TODOs, and predictions that later turn out to be
wrong (and get corrected once measured). See the syllabus checklist for
current progress.
