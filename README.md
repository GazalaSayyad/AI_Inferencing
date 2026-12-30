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

**Run and save GPU results:** Each notebook requests a Colab T4 GPU and checks for CUDA before running its GPU benchmarks. In Colab, choose **Runtime → Change runtime type → T4 GPU**, reconnect or restart the session, and run all cells from the top. Confirm the setup output reports the actual GPU (for example, `Tesla T4`). CPU baselines, file-format inspection, Python simulations, and plotting are intentionally CPU-side and are labeled in the notebooks. After a successful run, download the executed `.ipynb` and commit it to `notebooks/` so GitHub displays the saved outputs.

| Step | Notebook | Topics & Visualizations | Colab |
|---|---|---|---|
| **01** | [`notebooks/01_foundations_of_inference.ipynb`](notebooks/01_foundations_of_inference.ipynb) | Training vs Inference, 5-stage pipeline from scratch, CPU vs GPU, Prefill vs Decode, NVIDIA T4 Roofline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/01_foundations_of_inference.ipynb) |
| **02** | [`notebooks/02_performance_metrics.ipynb`](notebooks/02_performance_metrics.ipynb) | TTFT, ITL/TPOT, E2E Latency, Padding Waste, Goodput SLOs, Batch Size Knee-Point Sweep | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/02_performance_metrics.ipynb) |
| **03** | [`notebooks/03_model_formats_and_quantization.ipynb`](notebooks/03_model_formats_and_quantization.ipynb) | `.bin` vs Safetensors (`mmap` header inspection), ONNX export & ORT, GGUF vs TensorRT, FP16 / INT8 / NF4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/03_model_formats_and_quantization.ipynb) |
| **04** | [`notebooks/04_kv_cache_and_optimizations.ipynb`](notebooks/04_kv_cache_and_optimizations.ipynb) | KV Cache $O(N^2) \to O(N)$, MHA vs GQA/MQA, FlashAttention (SDPA), INT8 KV Compression, Speculative Decoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/04_kv_cache_and_optimizations.ipynb) |
| **05** | [`notebooks/05_from_scratch_inference_engine.ipynb`](notebooks/05_from_scratch_inference_engine.ipynb) | Static vs Continuous Batching, Chunked Prefill, Paged KV Block Pool, Hash Prefix Caching, `torch.compile` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/05_from_scratch_inference_engine.ipynb) |
| **06** | [`notebooks/06_vllm_end_to_end_serving.ipynb`](notebooks/06_vllm_end_to_end_serving.ipynb) | **vLLM End-to-End** on T4 GPU: Offline `LLM`, `vllm serve` OpenAI API, JSON-schema decoding, live Prefix Caching, Prometheus `/metrics`, & Unit Economics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/06_vllm_end_to_end_serving.ipynb) |
| **07** | [`notebooks/07_kernels_quality_evals_and_moe.ipynb`](notebooks/07_kernels_quality_evals_and_moe.ipynb) | **Triton Fused RMSNorm**, Perplexity & KL-Div quantization evals, MoE router lab, Open-Loop Poisson queuing & Multimodal | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/07_kernels_quality_evals_and_moe.ipynb) |

---

## Repository Structure

```text
AI_Inferencing/
├── .github/workflows/deploy-pages.yml   # Auto-deploys docs/ to GitHub Pages on push to main
├── docs/                                # Zero-build interactive GitHub Pages site + simulators
│   ├── index.html
│   ├── styles.css
│   ├── glossary.js                      # 38-term deep technical encyclopedia
│   ├── HANDBOOK.md                      # Deep mathematical & systems reference guide
│   └── app.js
├── notebooks/                           # 7 standalone step-by-step Google Colab notebooks
├── src/
│   ├── mini_engine.py                   # PagedKVPool, PrefixCacheManager, ContinuousScheduler
│   ├── moe_and_evals.py                 # MoEConfig, Perplexity/KL-Div evals, Poisson queue simulator
│   ├── parallelism_calc.py              # TP / PP / DP VRAM & AllReduce sharding calculator
│   ├── unit_economics.py                # $/1M tokens & Goodput density economics calculator
│   └── vllm_e2e_client.py               # OpenAI-compatible vLLM streaming load & /metrics client
├── scripts/                             # Reproducible notebook generators & repo validator
├── tests/
│   └── test_engine.py                   # Unit tests for from-scratch engine primitives
└── requirements.txt
```

---

## Deploying to Your GitHub Pages (`GazalaSayyad`)

1. Create a public GitHub repository named `AI_Inferencing` under `https://github.com/GazalaSayyad`.
   *(If you choose a different repo name, replace `AI_Inferencing` in the Colab badge URLs inside `README.md` and `docs/index.html`.)*
2. Push this repository to GitHub:
   ```bash
   git add .
   git commit -m "Add AI inferencing from-scratch Colab notebooks and GitHub Pages site"
   git remote add origin https://github.com/GazalaSayyad/AI_Inferencing.git
   git push -u origin main
   ```
3. Enable GitHub Pages in **Repository → Settings → Pages**:
   - Either select **Source: GitHub Actions** (uses `.github/workflows/deploy-pages.yml` automatically), **or**
   - Select **Source: Deploy from a branch → `main` / `/docs`**.

---

## Synthesized References

- Google Cloud & NVIDIA Community Learning Path: *Foundations of Inference* & *Performance Metrics*
- Google Cloud AI Inference Blogs: *Efficient Frontier of LLM Inference*, *GKE Inference Gateway (`llm-d`)*, and *Prefill-Decode Disaggregation*
- Google Developers / NVIDIA: *Choosing the Right Format for Your AI Model*
- [100 Days of Inference](https://github.com/elizabetht/100-days-of-inference) & *Inference Engineering* (Philip Kiely)
- [LLM Inference Engineering](https://github.com/RitOnchain/llm-inference-engineering) (`part-2-serving-engines`, Marlin kernels, RadixAttention, NCCL collectives & Unit Economics)
- Modular: *LLM Inference Handbook*
- Outcome School (Amit Shekhar): *LLM Inference Optimization*
- Eason Huang: *Building an LLM Inference Engine from Scratch*
