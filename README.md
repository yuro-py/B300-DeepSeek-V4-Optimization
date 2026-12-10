# B300-DeepSeek-V4-Optimization

Benchmarking and profiling **DeepSeek-V4-Flash-NVFP4** on a single NVIDIA B300 GPU, focusing on attention optimizations, inference performance, and GPU kernel/runtime behavior.

The project investigates how attention configuration choices affect prefill and decode performance, and uses NVIDIA profiling tools to identify execution bottlenecks.

## Experiments

**1. Attention Optimization**
- Guess-Verify-Refine (GVR) vs. default Top-K dispatcher.
- KV-cache block size comparison (128 vs. 256 tokens).
- Context-length scaling (2K–32K).
- Prefill and decode performance across concurrency levels.

**2. GPU Kernel & Runtime Profiling**
- CUDA execution timeline analysis using Nsight Systems.
- GPU kernel profiling using Nsight Compute.
- Analysis of synchronization overhead, kernel execution, and GPU workload distribution.

## Key Findings

- Up to **9.2× aggregate decode throughput** increase when scaling concurrency from 1 to 32.
- Long-context workloads significantly increase TTFT and reduce decode throughput.
- GVR improves certain decode workloads but does not consistently benefit prefill.
- KV-cache block geometry introduces workload-dependent trade-offs.
- CUDA API profiling highlights synchronization overhead, while GPU kernel profiling reveals contributions from GEMMs, sparse attention, and other execution stages.

## Repository Structure

```text
B300-DeepSeek-V4-Optimization/
├── results/                # Experiment outputs and profiling results
├── scripts/                # Benchmarking and profiling scripts
├── README.md
├── main.tex
├── images/
├── blog.pdf  # Full technical report
├── pyproject.toml
└── uv.lock
```

## Hardware & Tooling

| Component | Configuration |
|---|---|
| GPU | 1× NVIDIA B300 |
| Model | DeepSeek-V4-Flash-NVFP4 |
| Inference | TensorRT-LLM |
| Benchmarking | NVIDIA Dynamo AIPerf |
| Profiling | Nsight Systems, Nsight Compute |
| Development | PyTorch, Docker, Modal |

## Technical Report

For experimental methodology, configuration comparisons, performance measurements, profiling visualizations, and detailed interpretations:

**[Read the Full Technical Report](blog.pdf)**

---

*An experimental study of inference optimization and GPU execution profiling on NVIDIA Blackwell.*
