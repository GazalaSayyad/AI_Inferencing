# AI & LLM Inferencing From Scratch

A step-by-step, free-tier **Google Colab** curriculum, reusable Python inference engine primitives, and an interactive **GitHub Pages** visualization portal covering modern AI & LLM inference engineering from Step 1 to vLLM-style serving.

> **Interactive Docs & Visualizers (GitHub Pages):**  
> Deploy `docs/` via GitHub Pages → `https://gazalasayyad.github.io/AI_Inferencing/`

---

## Architecture Overview

```mermaid
flowchart LR
    P["User Prompt"] --> T["Tokenizer + Chat Template"]
    T --> GW["Prefix Cache Check\n(Hash-Chained 16-tok Blocks)"]
    GW --> SCH["Continuous Scheduler\n(Chunked Prefill + Active Decodes)"]
    SCH --> GPU["GPU Forward Pass\n(FlashAttention + GQA + Triton/Marlin + CUDA Graph)"]
    GPU --> KV["PagedKVPool (HBM)"]
    GPU --> SMP["Sampler (Temp / Top-p / Guided JSON)"] --> OUT["SSE Token Stream"]
```

---

## Step-by-Step Google Colab Notebooks (Free T4 GPU)

All notebooks use ungated open-source models (default: `Qwen/Qwen2.5-0.5B-Instruct`)—no Hugging Face access token required.

## AI Infrastructure Engineer Roadmap

This repository covers the following production learning path:

1. **Systems and GPU foundations** — CPU/GPU memory, HBM, SRAM, Tensor Cores, and roofline limits.
2. **Transformer inference physics** — tokenization, prefill, decode, KV creation, sampling, and attention.
3. **Modern serving engines and batching** — static/continuous batching, chunked prefill, vLLM and serving APIs.
4. **KV cache and memory** — GQA/MQA/MLA, paging, prefix caching, KV compression, and cache-aware routing.
5. **Quantization and compression** — FP16/FP8/INT8/INT4 formats, quality regression, Safetensors and ONNX.
6. **Kernel-level engineering** — fused kernels, Triton, HBM traffic, kernel launch overhead, and profiling.
7. **Distributed inference and parallelism** — TP, PP, DP, EP, collectives, NVLink, and prefill/decode disaggregation.
8. **Speculative decoding** — prompt lookup, draft/target, Medusa/EAGLE concepts, acceptance rate and verification cost.
9. **Multimodal and hardware interconnects** — VLM, speech, embedding and diffusion workloads plus PCIe, NVLink and RDMA.
10. **Cluster orchestration and GPU scheduling** — Kubernetes placement, health checks, autoscaling, queues and rollout safety.
11. **AI gateway, routing and observability** — cache-aware routing, Prometheus metrics, distributed traces and SLOs.
12. **Public benchmarks and teardowns** — reproducible open-loop workloads, tail latency, quality gates and cost reports.

## Hands-On Infrastructure Artifacts

- [`deploy/kubernetes/vllm-deployment.yaml`](deploy/kubernetes/vllm-deployment.yaml) — Kubernetes GPU Deployment and Service.
- [`deploy/monitoring/prometheus-vllm.yaml`](deploy/monitoring/prometheus-vllm.yaml) — vLLM Pod discovery and scraping.
- [`deploy/monitoring/grafana-vllm-dashboard.json`](deploy/monitoring/grafana-vllm-dashboard.json) — queue, KV, prefix, TTFT and TPOT dashboard.
- [`src/infrastructure_lab.py`](src/infrastructure_lab.py) — cache-aware routing and Poisson arrivals.
- [`src/open_loop_benchmark.py`](src/open_loop_benchmark.py) — async open-loop HTTP benchmark.
- [`src/distributed_inference_demo.py`](src/distributed_inference_demo.py) — Gloo/NCCL AllReduce collective exercise.
- [`src/hardware_interconnect_lab.py`](src/hardware_interconnect_lab.py) — GPU topology and peer-access inspection.
- [`src/modality_lab.py`](src/modality_lab.py) — VLM visual-token and voice-turn budget models.
- [`benchmarks/benchmark-report-template.md`](benchmarks/benchmark-report-template.md) — publishable benchmark teardown template.

**Run and save GPU results:** Each notebook requests a Colab T4 GPU and checks for CUDA before running its GPU benchmarks. In Colab, choose **Runtime → Change runtime type → T4 GPU**, reconnect or restart the session, and run all cells from the top. Confirm the setup output reports the actual GPU (for example, `Tesla T4`). CPU baselines, file-format inspection, Python simulations, and plotting are intentionally CPU-side and are labeled in the notebooks. After a successful run, download the executed `.ipynb` and commit it to `notebooks/` so GitHub displays the saved outputs.

| Step | Notebook | Topics & Visualizations | Colab |
|---|---|---|---|
| **01** | [`notebooks/01_foundations_of_inference.ipynb`](notebooks/01_foundations_of_inference.ipynb) | Training vs Inference, 5-stage pipeline from scratch, CPU vs GPU, Prefill vs Decode, NVIDIA T4 Roofline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/01_foundations_of_inference.ipynb) |
| **02** | [`notebooks/02_performance_metrics.ipynb`](notebooks/02_performance_metrics.ipynb) | TTFT, ITL/TPOT, E2E Latency, Padding Waste, Goodput SLOs, Batch Size Knee-Point Sweep, Open-Loop Queue Simulation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/02_performance_metrics.ipynb) |
| **03** | [`notebooks/03_model_formats_and_quantization.ipynb`](notebooks/03_model_formats_and_quantization.ipynb) | `.bin` vs Safetensors (`mmap` header inspection), ONNX export & ORT, GGUF vs TensorRT, FP16 / INT8 / NF4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/03_model_formats_and_quantization.ipynb) |
| **04** | [`notebooks/04_kv_cache_and_optimizations.ipynb`](notebooks/04_kv_cache_and_optimizations.ipynb) | KV Cache $O(N^2) \to O(N)$, MHA vs GQA/MQA, FlashAttention (SDPA), INT8 KV Compression, Speculative Decoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/04_kv_cache_and_optimizations.ipynb) |
| **05** | [`notebooks/05_from_scratch_inference_engine.ipynb`](notebooks/05_from_scratch_inference_engine.ipynb) | Static vs Continuous Batching, Chunked Prefill, Paged KV Block Pool, Hash Prefix Caching, `torch.compile` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/05_from_scratch_inference_engine.ipynb) |
| **06** | [`notebooks/06_vllm_end_to_end_serving.ipynb`](notebooks/06_vllm_end_to_end_serving.ipynb) | **vLLM End-to-End** on T4 GPU: Offline `LLM`, `vllm serve` OpenAI API, JSON-schema decoding, live Prefix Caching, Prometheus `/metrics`, & Unit Economics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/06_vllm_end_to_end_serving.ipynb) |
| **07** | [`notebooks/07_kernels_quality_evals_and_moe.ipynb`](notebooks/07_kernels_quality_evals_and_moe.ipynb) | **Triton Fused RMSNorm**, Perplexity & KL-Div quantization evals, MoE router lab, Multi-GPU sizing & unit economics, Multimodal estimates | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/07_kernels_quality_evals_and_moe.ipynb) |

---

## Repository Structure

```text
AI_Inferencing/
├── .github/workflows/deploy-pages.yml   # Deploys docs/ to GitHub Pages on push to main
├── docs/                                # Static site (no build step)
│   ├── index.html                       # Home page and learning path
│   ├── lab.html                         # All interactive simulators + glossary
│   ├── pages/                           # Chapters 01-07
│   ├── app.js, chapters.js              # Interactive widgets
│   ├── mkdocs-shell.js                  # Sidebar, search, table of contents
│   ├── glossary.js                      # Glossary data
│   └── styles.css, mkdocs.css
├── notebooks/                           # 7 Colab notebooks (the source of truth; edit them directly)
├── src/
│   ├── mini_engine.py                   # PagedKVPool, PrefixCacheManager, ContinuousScheduler
│   ├── moe_and_evals.py                 # MoE sizing, perplexity / KL divergence, queue simulator
│   ├── parallelism_calc.py              # TP / PP / DP memory and AllReduce calculator
│   ├── unit_economics.py                # Cost per 1M tokens
│   ├── vllm_e2e_client.py               # Streaming load client and /metrics reader for vLLM
│   ├── open_loop_benchmark.py           # Open-loop HTTP benchmark
│   ├── infrastructure_lab.py            # Cache-aware routing and arrival simulations
│   ├── distributed_inference_demo.py    # AllReduce collective demo (Gloo / NCCL)
│   ├── hardware_interconnect_lab.py     # GPU topology inspection
│   └── modality_lab.py                  # Vision-token and voice-latency budgets
├── deploy/                              # Kubernetes manifest, Prometheus config, Grafana dashboard
├── benchmarks/                          # Benchmark report template
├── scripts/validate_repo.py             # Checks notebooks, docs pages and src syntax
├── tests/                               # Unit tests (pytest)
└── requirements.txt
```

---

## Publishing and GitHub Pages

Push the local branch to the existing GitHub repository. Check `git remote -v` first; do not add `origin` if it is already configured.

```powershell
git add .
git commit -m "Update inference tutorial"
git push --set-upstream origin main
```

If Git reports there is nothing to commit, skip the commit command and push. If you use SSH, ensure `origin` points at the SSH host/account configured for this repository.

Enable GitHub Pages in **Repository → Settings → Pages**:
- Select **Source: GitHub Actions**. The workflow at `.github/workflows/deploy-pages.yml` deploys `docs/` on pushes to `main`.

If you rename the repository, update the Colab links in the README, notebooks, and `docs/index.html`.

---

For each numbered notebook, read the matching chapter first, run the notebook from top to bottom on a T4, save the output-bearing notebook, and then use the chapter checkpoint on the [documentation home page](docs/index.html) to verify what you learned before continuing.

## References

- Google Cloud & NVIDIA Community Learning Path: *Foundations of Inference* & *Performance Metrics*
- [Google Cloud: Five techniques to reach the efficient frontier of LLM inference](https://cloud.google.com/blog/topics/developers-practitioners/five-techniques-to-reach-the-efficient-frontier-of-llm-inference) — additional reading for routing, prefill/decode disaggregation, quantization, prefix-aware routing, and speculative decoding.
- Google Developers / NVIDIA: *Choosing the Right Format for Your AI Model*
- [Modular: Training vs. Inference](https://handbook.modular.com/llm-inference-basics/training-inference-differences/) — use in Step 01 to distinguish model preparation from repeated production inference.
- [Daily Dose of Data Science: LLM Inference and Optimization](https://www.dailydoseofds.com/llmops-crash-course-part-13/) — review the metric definitions and prefill/decode distinction alongside Steps 01–02.
- [RitOnchain: Part 0 Foundations](https://github.com/RitOnchain/llm-inference-engineering/tree/main/part-0-foundations) — optional math ramp covering linear algebra, sampling, number formats, transformer math, hardware, and queueing.
- [100 Days of Inference](https://github.com/elizabetht/100-days-of-inference/tree/main) — use its runtime-to-infrastructure-to-tooling progression as a companion to Steps 01–07.
- [Outcome School: LLM Inference Optimization](https://outcomeschool.com/blog/llm-inference-optimization) — follow its linked explainers while studying KV cache, PagedAttention, FlashAttention, GQA, and speculative decoding in Steps 04–05.
- [O'Reilly: LLM Alignment and Reinforcement Learning](https://github.com/sinanuozdemir/oreilly-llm-rl-alignment/tree/main) — optional upstream study of RLHF, RLAIF, reward modeling, DPO, and GRPO; alignment changes model behavior, while this tutorial focuses on inference and serving.
- [LLM Inference Engineering](https://github.com/RitOnchain/llm-inference-engineering) (`part-2-serving-engines`, Marlin kernels, RadixAttention, NCCL collectives & Unit Economics)
- Eason Huang: *Building an LLM Inference Engine from Scratch*
