# LLM Inference Benchmark Report

## 1. Workload
- Model and revision:
- Precision / quantization:
- Context length:
- Prompt distribution:
- Output-token distribution:
- Dataset or prompt source:

## 2. System
- GPU model and count:
- VRAM:
- CPU and RAM:
- Interconnect:
- Cloud/region:
- Engine and runtime versions:
- CUDA/Triton versions:

## 3. Serving Configuration
- vLLM/SGLang/TensorRT-LLM flags:
- Max batch, max sequence length, and KV-cache setting:
- Prefix caching:
- Chunked prefill:
- Tensor/pipeline/data/expert parallelism:

## 4. Load Method
- Open-loop or closed-loop:
- Arrival-rate range:
- Warm-up duration:
- Measurement duration:
- Number of repeated runs:
- Cold or warm cache state:

## 5. Results
| Arrival/Concurrency | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | Throughput | Goodput | GPU Memory |
|---|---:|---:|---:|---:|---:|---:|---:|

## 6. Quality
- Task benchmark:
- Perplexity:
- Logit KL:
- JSON validity:
- Failure or safety criteria:

## 7. Economics
- GPU hourly cost:
- Achieved goodput:
- Cost per 1M tokens:
- Cost per successful request:

## 8. Teardown
State what failed, which one variable was changed, why the result changed, what should be rolled back, and whether quality/SLO gates passed.
