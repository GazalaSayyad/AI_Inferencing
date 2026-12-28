"""Generate Notebook 07 (Triton Kernels, Quality Evals, MoE, Open-Loop Queuing & Multimodal)."""

from pathlib import Path
from nb_builder import code_cell, colab_badge, md_cell, save_notebook

REPO_SLUG = "GazalaSayyad/AI_Inferencing"
ROOT = Path(__file__).resolve().parent.parent


def build_nb07() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/07_kernels_quality_evals_and_moe.ipynb")
    cells = [
        md_cell(f"""# Step 7: Triton Kernels, Quality Regression Evals, MoE & Open-Loop Queuing

{badge}

Synthesizing Parts 3–5 of **RitOnchain's *LLM Inference Engineering*** and **100 Days of Inference**, this notebook covers the advanced systems engineering layers required for frontier production inference—all runnable on **Google Colab Free Tier (T4 GPU)**!

### What You Will Build & Measure
1. **Custom Fused OpenAI Triton Kernel (`@triton.jit` RMSNorm)**: Eliminating 3 separate HBM memory round-trips down to 1 fused SRAM pass on T4 GPU.
2. **Quantization Quality Regression Lab**: Measuring **Perplexity** & **Logit KL-Divergence** (`FP16` vs. `INT8` / `NF4` / `INT8 KV`) so speedups never silently break accuracy.
3. **Mixture-of-Experts (MoE) From Scratch**: Top-K gating, skewed expert stragglers, and the **MoE Memory-vs-Compute Trap** (Mixtral-8x7B & DeepSeek-V3).
4. **Open-Loop Poisson Arrival & KV Preemption Cliff**: Verifying **Little's Law ($L = \\lambda W$)** and why P99 latency explodes above ~85–90% utilization.
5. **Multimodal & Diffusion Inference**: VLM image-patch KV spikes, Voice <300ms budgets, and Diffusion CFG 2x batching.
"""),
        code_cell("""!pip -q install transformers accelerate matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2' triton || !pip -q install transformers accelerate matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2'"""),
        code_cell("""import math
import random
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# These examples use public models; avoid implicit Hugging Face authentication.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

sns.set_theme(style="whitegrid", context="notebook")
has_cuda = torch.cuda.is_available()
device = torch.device("cuda" if has_cuda else "cpu")
dtype = torch.float16 if has_cuda else torch.float32

try:
    import triton
    import triton.language as tl
    HAS_TRITON = has_cuda
except ImportError:
    HAS_TRITON = False

print(f"Device: {device} | CUDA: {has_cuda} | Triton GPU Kernel Mode: {HAS_TRITON}")"""),
        md_cell("""## Part A: Custom Fused OpenAI Triton Kernel (Fused RMSNorm)

Unfused PyTorch RMSNorm launches **multiple separate kernels** (`pow`, `mean`, `rsqrt`, `mul`, `mul` weight)—reading & writing `[M, N]` tensors to slow GPU HBM multiple times!  
A **Fused Triton Kernel** loads a whole row into fast on-chip **SRAM registers once**, computes $\\frac{x}{\\sqrt{\\text{mean}(x^2) + \\epsilon}} \\cdot w$, and writes the result to HBM in **one single pass**!"""),
        code_cell("""def naive_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * weight


if HAS_TRITON:
    @triton.jit
    def _fused_rmsnorm_kernel(
        X_ptr, W_ptr, Y_ptr, stride_row, N, eps, BLOCK_SIZE: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.math.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_row + cols, y, mask=mask)

    def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _fused_rmsnorm_kernel[(M,)](x, weight, y, x.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE)
        return y

    x = torch.randn(4096, 2048, device="cuda", dtype=torch.float16)
    w = torch.ones(2048, device="cuda", dtype=torch.float16)
    y_ref = naive_rmsnorm(x, w)
    y_tri = triton_rmsnorm(x, w)
    print(f"Max numerical diff (Triton vs PyTorch): {(y_ref - y_tri).abs().max().item():.2e}")

    # Benchmark
    for _ in range(10):
        _ = naive_rmsnorm(x, w)
        _ = triton_rmsnorm(x, w)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(200):
        _ = naive_rmsnorm(x, w)
    torch.cuda.synchronize()
    naive_ms = (time.perf_counter() - t0) * 1000 / 200

    t0 = time.perf_counter()
    for _ in range(200):
        _ = triton_rmsnorm(x, w)
    torch.cuda.synchronize()
    triton_ms = (time.perf_counter() - t0) * 1000 / 200

    bytes_moved = 2 * x.numel() * x.element_size()  # 1 read + 1 write ideal
    print(f"Unfused PyTorch RMSNorm: {naive_ms:.4f} ms")
    print(f"Fused Triton RMSNorm   : {triton_ms:.4f} ms ({naive_ms / triton_ms:.2f}x speedup!)")
    print(f"Achieved HBM Bandwidth : {bytes_moved / (triton_ms * 1e-3) / 1e9:.1f} GB/s")
else:
    print("Triton GPU benchmark skipped on CPU runtime; running PyTorch vs F.rms_norm CPU check.")
    x = torch.randn(512, 1024)
    w = torch.ones(1024)
    y_ref = naive_rmsnorm(x, w)
    y_fused = F.rms_norm(x, (1024,), w, 1e-6)
    print(f"Max diff (naive vs F.rms_norm): {(y_ref - y_fused).abs().max().item():.2e}")"""),
        md_cell("""## Part B: Quantization Quality Regression Lab (Perplexity & Logit KL-Divergence)

Never ship quantization or KV compression on tok/s alone! Two production guardrails verify model fidelity:
1. **Perplexity (`exp(mean cross-entropy)`)**: Lower is better; check `ΔPPL` stays near zero.
2. **KL-Divergence (`KL(P_fp16 || P_quant)`)**: Directly measures how much the next-token probability distribution shifted across every token position!"""),
        code_cell("""from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)

eval_corpus = [
    "PagedAttention partitions the key-value cache of each request into fixed-size physical memory blocks, eliminating internal and external GPU VRAM fragmentation.",
    "During autoregressive decoding, arithmetic intensity is low because all model weights must be streamed from high-bandwidth memory to compute a single token.",
    "Tensor parallelism splits weight matrices across GPUs within a layer using two AllReduce collectives per transformer block over fast NVLink interconnects.",
]

def eval_quality(m, ref_logits_list=None):
    dev = next(m.parameters()).device
    ppls = []
    kls = []
    captured_logits = []
    with torch.inference_mode():
        for idx, text in enumerate(eval_corpus):
            ids = tokenizer(text, return_tensors="pt").input_ids.to(dev)
            logits = m(input_ids=ids, use_cache=False).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            nll = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            ppls.append(math.exp(nll.item()))
            if ref_logits_list is None:
                captured_logits.append(logits.cpu())
            else:
                ref = ref_logits_list[idx]
                p_ref = F.softmax(ref, dim=-1)
                kl = torch.sum(p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(logits.cpu(), dim=-1)), dim=-1)
                kls.append(float(kl.mean().item()))
    return float(np.mean(ppls)), (0.0 if not kls else float(np.mean(kls))), captured_logits

base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, token=False).to(device).eval()
base_ppl, _, ref_logits = eval_quality(base_model)
eval_rows = [{"variant": f"Reference ({dtype})", "perplexity": base_ppl, "kl_div": 0.0}]

if has_cuda:
    from transformers import BitsAndBytesConfig
    for label, qcfg in [
        ("INT8 (bitsandbytes)", BitsAndBytesConfig(load_in_8bit=True)),
        ("NF4 (4-bit)", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)),
    ]:
        qm = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=qcfg, device_map="auto", token=False).eval()
        ppl, kl, _ = eval_quality(qm, ref_logits)
        eval_rows.append({"variant": label, "perplexity": ppl, "kl_div": kl})
        del qm
else:
    qm = torch.ao.quantization.quantize_dynamic(base_model, {nn.Linear}, dtype=torch.qint8)
    ppl, kl, _ = eval_quality(qm, ref_logits)
    eval_rows.append({"variant": "Dynamic INT8 (CPU)", "perplexity": ppl, "kl_div": kl})
    del qm

del base_model
df_eval = pd.DataFrame(eval_rows)
print(df_eval.round(4).to_string(index=False))"""),
        md_cell("""## Part C: Mixture-of-Experts (MoE) Routing & The Memory-vs-Compute Trap

Why do frontier models like **Mixtral-8x7B** or **DeepSeek-V3 (671B total / 37B active)** behave differently in inference?
- **Compute is sparse**: Only Top-K experts run per token (fast Prefill FLOPs!).
- **Memory is dense**: **All experts** must remain loaded in GPU HBM simultaneously! At low batch size, decode still streams weights slowly—and across GPUs (**Expert Parallelism**), skewed router traffic creates straggler GPUs on `All-to-All` collectives.

Let's implement a PyTorch `SparseMoELayer` from scratch and visualize router load imbalance + frontier MoE VRAM footprints!"""),
        code_cell("""class SparseMoELayer(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2, bias=False), nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim, bias=False))
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor):
        # x: [tokens, hidden_dim]
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(x)
        expert_counts = torch.zeros(self.num_experts, dtype=torch.int64)
        for k in range(self.top_k):
            for e_id in range(self.num_experts):
                mask = topk_idx[:, k] == e_id
                cnt = int(mask.sum().item())
                expert_counts[e_id] += cnt
                if cnt > 0:
                    out[mask] += topk_vals[mask, k : k + 1] * self.experts[e_id](x[mask])
        return out, expert_counts

moe = SparseMoELayer(hidden_dim=128, num_experts=8, top_k=2)
tokens = torch.randn(512, 128)
_, counts = moe(tokens)

# Compare Total vs Active Parameters across frontier MoE models
moe_models = pd.DataFrame([
    {"model": "Qwen2.5-7B (Dense)", "total_b": 7.6, "active_b": 7.6},
    {"model": "Mixtral-8x7B", "total_b": 46.7, "active_b": 12.9},
    {"model": "Qwen2.5-MoE-57B", "total_b": 57.4, "active_b": 14.3},
    {"model": "DeepSeek-V3", "total_b": 671.0, "active_b": 37.0},
])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
axes[0].bar(range(8), counts.numpy(), color="#2563eb")
axes[0].axhline(counts.float().mean().item(), ls="--", color="#ef4444", label="Ideal Balanced Load")
axes[0].set_title("MoE Top-2 Router Token Distribution (512 Tokens)")
axes[0].set_xlabel("Expert ID (GPU in Expert Parallelism)")
axes[0].set_ylabel("Tokens Routed")
axes[0].legend()

x = np.arange(len(moe_models))
w = 0.35
axes[1].bar(x - w/2, moe_models["total_b"], w, label="Total Params (HBM Footprint)", color="#ef4444")
axes[1].bar(x + w/2, moe_models["active_b"], w, label="Active Params / Token (Compute)", color="#10b981")
axes[1].set_xticks(x)
axes[1].set_xticklabels(moe_models["model"], rotation=12, fontsize=8.5)
axes[1].set_yscale("log")
axes[1].set_title("MoE Memory-vs-Compute Trap (Log Scale)")
axes[1].set_ylabel("Billions of Parameters")
axes[1].legend()

plt.tight_layout()
plt.show()"""),
        md_cell("""## Part D: Open-Loop Poisson Arrival Sweep & KV Preemption Cliff (Little's Law)

Closed-loop benchmarks (`N` fixed threads sending next request only after previous finishes) **hide queuing collapse**!  
Real user traffic arrives **open-loop** (Poisson process at rate $\\lambda$ req/sec). By **Little's Law ($L = \\lambda W$)**, once utilization $\\rho = \\lambda / \\mu$ approaches `0.90+`, queue wait time explodes exponentially and KV pools hit preemption storms!"""),
        code_cell("""def simulate_open_loop(arrival_rps: float, service_rps: float = 20.0, max_kv_slots: int = 12, n_reqs: int = 500):
    rng = random.Random(42)
    t_arr = 0.0
    t_srv = 0.0
    waits = []
    active_ends = []
    preemptions = 0
    for _ in range(n_reqs):
        t_arr += rng.expovariate(arrival_rps)
        srv = rng.expovariate(service_rps)
        active_ends = [et for et in active_ends if et > t_arr]
        if len(active_ends) >= max_kv_slots:
            preemptions += 1
        start = max(t_arr, t_srv)
        t_srv = start + srv
        active_ends.append(t_srv)
        waits.append((start - t_arr) * 1000.0)
    return {
        "rho": arrival_rps / service_rps,
        "p50_wait_ms": float(np.percentile(waits, 50)),
        "p99_wait_ms": float(np.percentile(waits, 99)),
        "preemptions": preemptions,
    }

q_rows = [simulate_open_loop(rps) for rps in [4, 8, 12, 15, 17, 18.5, 19.5]]
df_q = pd.DataFrame(q_rows)
print(df_q.round(2).to_string(index=False))

fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.plot(df_q["rho"] * 100, df_q["p99_wait_ms"], marker="o", lw=2.5, color="#ef4444", label="P99 Queue Wait (ms)")
ax1.plot(df_q["rho"] * 100, df_q["p50_wait_ms"], marker="s", lw=2, color="#2563eb", label="P50 Queue Wait (ms)")
ax1.axvline(85, ls="--", color="#f59e0b", label="Admission Control Target (85%)")
ax1.set_title("Open-Loop Queuing Collapse: Why P99 Explodes Near 90–98% Utilization")
ax1.set_xlabel("Server Utilization ρ (%)")
ax1.set_ylabel("Queue Wait Latency (ms)")
ax1.legend()
plt.tight_layout()
plt.show()"""),
        md_cell("""## Part E: Multimodal & Diffusion Inference Profiles

1. **Vision-Language Models (VLMs)**: A single 1024×1024 image tiled into 14×14 patches adds **~1,000–2,500 visual tokens** into the LLM prompt—triggering massive Prefill & KV cache spikes even for a 5-word user question!
2. **Real-Time Voice (`ASR → LLM → TTS`)**: Requires end-to-end turn latency `<300–500 ms`, meaning TTFT must stay `<150 ms` using streaming chunked audio + fast draft/small LLMs.
3. **Diffusion / Flow-Matching (Image/Video)**: Unlike memory-bound LLM decode, every denoising step processes the **entire latent spatial tensor** in parallel (**compute-bound**!), and **Classifier-Free Guidance (CFG)** doubles batch size (`cond + uncond`). Optimizations focus on step distillation, FP8 UNet/DiT, and **TeaCache** (skipping redundant denoising steps)."""),
        code_cell("""# Quick VLM Visual-Token KV Cache Impact Estimator (Llama-3-8B / Qwen2.5-7B scale)
layers, kv_heads, head_dim, bytes_per_el = 32, 8, 128, 2
for label, text_toks, image_patches in [
    ("Text-only question", 64, 0),
    ("1 HD Image + question", 64, 1536),
    ("4 Multi-page PDF images", 128, 4 * 1536),
]:
    total_seq = text_toks + image_patches
    kv_mb = (2 * layers * kv_heads * head_dim * total_seq * bytes_per_el) / (1024**2)
    print(f"{label:26s} | Total Tokens: {total_seq:5d} | Single-Req KV: {kv_mb:6.1f} MB")"""),
    ]
    save_notebook(ROOT / "notebooks" / "07_kernels_quality_evals_and_moe.ipynb", cells, "07 Triton Kernels, Quality Evals & MoE")


if __name__ == "__main__":
    build_nb07()
    print("Generated notebook 07 successfully.")
