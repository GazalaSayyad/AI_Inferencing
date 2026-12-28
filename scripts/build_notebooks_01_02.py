"""Generate Notebooks 01 (Foundations of Inference) and 02 (Performance Metrics)."""

from pathlib import Path
from nb_builder import code_cell, colab_badge, md_cell, save_notebook

REPO_SLUG = "GazalaSayyad/AI_Inferencing"
ROOT = Path(__file__).resolve().parent.parent


def build_nb01() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/01_foundations_of_inference.ipynb")
    cells = [
        md_cell(f"""# Step 1: Foundations of AI & LLM Inference (From Scratch)

{badge}

Welcome to **Notebook 01** of the *AI Inferencing From Scratch* learning path!  
This notebook synthesizes concepts from the **Google Cloud & NVIDIA Inference Learning Path** and **Modular's LLM Inference Handbook**, built specifically to run on **Google Colab Free Tier (T4 GPU 15 GB or CPU fallback)** using open-source models.

### What You Will Learn Step-by-Step
1. **Training vs. Inference**: Why inference disables gradients (`torch.inference_mode()`) and shifts from compute-bound to memory-bandwidth-bound.
2. **Loading an Open-Source LLM**: Inspecting `Qwen/Qwen2.5-0.5B-Instruct` (weights, layers, GQA heads, parameter memory).
3. **The 5-Stage Inference Pipeline From Scratch**: Tokenization → Forward Pass → Logits → Sampling (Greedy / Top-k / Top-p) → Detokenization.
4. **Hardware Acceleration (CPU vs. GPU)**: Measuring real speedup on NVIDIA T4 vs. CPU.
5. **Prefill vs. Decode & Roofline Analysis**: Visualizing why Prefill is *compute-bound* and Decode is *memory-bandwidth-bound*.
"""),
        md_cell("""## Step 0: Colab Environment Setup & Hardware Inspection

> **Colab Tip:** Go to **Runtime → Change runtime type → T4 GPU** (free tier). If you are on CPU, every cell still works automatically with smaller token counts."""),
        code_cell("""# Install/verify required packages (fast on Google Colab)
!pip -q install transformers accelerate safetensors matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2'"""),
        code_cell("""import time
import platform
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# These examples use public models; avoid implicit Hugging Face authentication.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

sns.set_theme(style="whitegrid", context="notebook")

has_cuda = torch.cuda.is_available()
device = torch.device("cuda" if has_cuda else "cpu")
dtype = torch.float16 if has_cuda else torch.float32

print(f"Python       : {platform.python_version()}")
print(f"PyTorch      : {torch.__version__}")
print(f"Device       : {device}")
print(f"Default dtype: {dtype}")

if has_cuda:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU Name     : {props.name}")
    print(f"GPU VRAM     : {props.total_memory / (1024**3):.2f} GB")
    print(f"SM Count     : {props.multi_processor_count}")
else:
    print("Running on CPU. Switch to T4 GPU in Colab for GPU vs CPU benchmarks.")"""),
        md_cell("""## Step 1: Training vs. Inference — Why `inference_mode()` Matters

| Dimension | Model Training | Model Inference |
|---|---|---|
| **Goal** | Maximize throughput of gradient updates | Minimize latency (TTFT / TPOT) & cost per token |
| **State Stored** | Weights + Gradients + Optimizer states (AdamW: ~16 bytes/param) + Activations | Weights + KV Cache (no gradients, no optimizer!) |
| **Execution Mode** | Forward + Backward pass | Forward pass only (`torch.inference_mode()`) |
| **Bottleneck** | Compute (FLOPs) | Prefill = Compute-bound; Decode = **Memory-Bandwidth-bound** |

Let's measure the memory difference between default autograd tracking vs. `torch.inference_mode()` on a simple linear workload."""),
        code_cell("""def benchmark_autograd_vs_inference_mode():
    x = torch.randn(512, 1024, device=device, dtype=dtype)
    w = torch.randn(1024, 1024, device=device, dtype=dtype, requires_grad=True)

    # Warmup
    for _ in range(3):
        _ = x @ w

    # 1. With autograd graph (training-style)
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        out = x @ w
        out = torch.relu(out)
    if has_cuda:
        torch.cuda.synchronize()
        train_mem = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        train_mem = (x.numel() + w.numel() + out.numel()) * x.element_size() / (1024**2)
    train_ms = (time.perf_counter() - t0) * 1000

    # 2. With torch.inference_mode()
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(20):
            out = x @ w
            out = torch.relu(out)
    if has_cuda:
        torch.cuda.synchronize()
        inf_mem = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        inf_mem = (x.numel() + w.numel() + out.numel()) * x.element_size() / (1024**2)
    inf_ms = (time.perf_counter() - t0) * 1000

    print(f"Autograd ON        : {train_ms:.2f} ms | Peak tracked mem: {train_mem:.2f} MB")
    print(f"torch.inference_mode: {inf_ms:.2f} ms | Peak tracked mem: {inf_mem:.2f} MB")

benchmark_autograd_vs_inference_mode()"""),
        md_cell("""## Step 2: Load an Open-Source Model & Inspect Its Anatomy

We use **`Qwen/Qwen2.5-0.5B-Instruct`** — a fully open, ungated Hugging Face model (~494M parameters, ~990 MB in FP16) featuring modern LLM building blocks:
- **RMSNorm** (instead of LayerNorm)
- **SwiGLU** MLP activations
- **RoPE** (Rotary Position Embeddings)
- **GQA** (Grouped-Query Attention: 14 query heads sharing 2 key/value heads — shrinking KV cache by 7x!)"""),
        code_cell("""from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
).to(device)
model.eval()
load_sec = time.perf_counter() - t0

cfg = model.config
total_params = sum(p.numel() for p in model.parameters())
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

print(f"Loaded {MODEL_ID} in {load_sec:.2f}s")
print(f"Total Parameters : {total_params:,} ({total_params / 1e6:.1f}M)")
print(f"Weights Memory   : {param_bytes / (1024**2):.1f} MB ({dtype})")
print(f"Hidden Size      : {cfg.hidden_size}")
print(f"Num Layers       : {cfg.num_hidden_layers}")
print(f"Query Heads (Q)  : {cfg.num_attention_heads}")
print(f"KV Heads (GQA)   : {cfg.num_key_value_heads} (GQA ratio = {cfg.num_attention_heads // cfg.num_key_value_heads}:1)")
print(f"Vocab Size       : {cfg.vocab_size:,}")"""),
        md_cell("""## Step 3: Building the 5-Stage Inference Pipeline From Scratch

Instead of calling `model.generate()`, let's build the exact autoregressive generation loop manually so we see every tensor flowing through the pipeline:

```
Prompt Text ─▶ [1. Tokenizer] ─▶ Input IDs [1, S]
                                      │
          ┌───────────────────────────▼───────────────────────────┐
          │ [2. Forward Pass] model(input_ids, past_key_values)   │
          │     Returns logits [1, S, Vocab] + updated KV cache   │
          └───────────────────────────┬───────────────────────────┘
                                      ▼
          [3. Decoding / Sampling] (Greedy / Temperature / Top-p)
                                      │
                        Next Token ID ─┴─▶ Append & Loop until EOS
                                      │
                                      ▼
                         [4. Detokenizer] ─▶ Output Text
```"""),
        code_cell("""def sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_k: int = 50, top_p: float = 0.9) -> int:
    \"\"\"Select the next token ID from raw vocabulary logits [vocab_size].\"\"\"
    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    scaled = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
        scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))

    # Top-p (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        indices_to_remove = sorted_indices[remove_mask]
        scaled = scaled.scatter(0, indices_to_remove, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_from_scratch(prompt: str, max_new_tokens: int = 40, temperature: float = 0.0):
    \"\"\"Run manual step-by-step inference and record per-step timings.\"\"\"
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

    generated_tokens = []
    step_times_ms = []
    past_key_values = None
    next_input = input_ids

    with torch.inference_mode():
        for step in range(max_new_tokens):
            if has_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            outputs = model(input_ids=next_input, past_key_values=past_key_values, use_cache=True)
            logits = outputs.logits[:, -1, :].squeeze(0)
            past_key_values = outputs.past_key_values

            next_id = sample_next_token(logits, temperature=temperature)

            if has_cuda:
                torch.cuda.synchronize()
            step_times_ms.append((time.perf_counter() - t_start) * 1000)

            if next_id == tokenizer.eos_token_id:
                break

            generated_tokens.append(next_id)
            next_input = torch.tensor([[next_id]], device=device)

    text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return text, generated_tokens, step_times_ms, input_ids.shape[1]


prompt = "Explain in 2 short sentences why GPUs speed up AI inference."
text, tokens, step_ms, prompt_len = generate_from_scratch(prompt, max_new_tokens=45, temperature=0.0)

print(f"Prompt tokens : {prompt_len}")
print(f"Output tokens : {len(tokens)}")
print(f"Prefill (Step 0): {step_ms[0]:.2f} ms")
print(f"Avg Decode (Step 1+): {np.mean(step_ms[1:]):.2f} ms/token")
print("\\nModel Output:\\n", text)"""),
        md_cell("""## Step 4: Visualizing Prefill vs. Decode Timing

Notice in the output above:
- **Step 0 (Prefill)** processes all prompt tokens *in parallel*.
- **Steps 1..N (Decode)** generate **1 token at a time** using the cached Keys & Values (`past_key_values`).

Let's run across short vs. long prompts and visualize how **Prefill latency grows with prompt length**, while **Decode per-token latency stays nearly flat** (bounded by reading model weights from HBM memory)."""),
        code_cell("""prompt_lengths_texts = {
    "Short (~25 tok)": "What is KV caching in LLMs?",
    "Medium (~120 tok)": "Summarize the concept of GPU memory bandwidth and arithmetic intensity. " * 8,
    "Long (~350 tok)": "Explain transformer self-attention, prefill compute, and decode memory traffic. " * 25,
}

records = []
for label, p_text in prompt_lengths_texts.items():
    _, toks, times, p_len = generate_from_scratch(p_text, max_new_tokens=30, temperature=0.0)
    records.append({
        "label": f"{label}\\n({p_len} tok)",
        "prompt_len": p_len,
        "prefill_ms": times[0],
        "decode_mean_ms": float(np.mean(times[1:])) if len(times) > 1 else 0.0,
        "step_times": times,
    })

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Left plot: Step-by-step latency timeline
for rec in records:
    axes[0].plot(range(len(rec["step_times"])), rec["step_times"], marker="o", markersize=3, label=rec["label"].replace("\\n", " "))
axes[0].set_title("Per-Step Latency: Step 0 (Prefill) vs Steps 1+ (Decode)")
axes[0].set_xlabel("Generation Step")
axes[0].set_ylabel("Step Latency (ms)")
axes[0].legend()

# Right plot: Prefill vs Mean Decode Bar Chart
x = np.arange(len(records))
width = 0.35
axes[1].bar(x - width/2, [r["prefill_ms"] for r in records], width, label="Prefill Latency (ms)", color="#2563eb")
axes[1].bar(x + width/2, [r["decode_mean_ms"] for r in records], width, label="Mean Decode Latency (ms/tok)", color="#10b981")
axes[1].set_xticks(x)
axes[1].set_xticklabels([r["label"] for r in records])
axes[1].set_title("Prefill Scales with Prompt Length; Decode Stays Memory-Bound")
axes[1].set_ylabel("Latency (ms)")
axes[1].legend()

plt.tight_layout()
plt.show()"""),
        md_cell("""## Step 5: CPU vs. GPU Inference Comparison & Roofline Model

Why is GPU inference dramatically faster than CPU inference, and why does **batch size** change whether we are memory-bound or compute-bound?

Let's test the exact same 25-token generation on **CPU** vs **current device (GPU if available)** and plot the **Roofline Model** for an NVIDIA T4 GPU (`65 TFLOPS FP16`, `320 GB/s HBM2` → Ridge Point ≈ `203 FLOPs/Byte`)."""),
        code_cell("""def benchmark_cpu_vs_gpu(prompt: str = "List 3 benefits of quantized AI models.", max_new_tokens: int = 20):
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    cpu_inputs = tokenizer(formatted, return_tensors="pt")

    results = {}

    # CPU benchmark (small token count so it completes quickly on Colab CPU)
    cpu_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to("cpu")
    cpu_model.eval()
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = cpu_model.generate(**cpu_inputs, max_new_tokens=max_new_tokens, do_sample=False)
    cpu_sec = time.perf_counter() - t0
    results["CPU (FP32)"] = max_new_tokens / cpu_sec
    del cpu_model

    if has_cuda:
        gpu_inputs = {k: v.to("cuda") for k, v in cpu_inputs.items()}
        # Warmup
        with torch.inference_mode():
            _ = model.generate(**gpu_inputs, max_new_tokens=5, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model.generate(**gpu_inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        gpu_sec = time.perf_counter() - t0
        results["T4 GPU (FP16)"] = max_new_tokens / gpu_sec

    return results

hw_results = benchmark_cpu_vs_gpu()
for k, v in hw_results.items():
    print(f"{k:15s}: {v:.2f} tokens/sec")

# Plot Hardware Comparison + Theoretical T4 Roofline
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

names = list(hw_results.keys())
vals = list(hw_results.values())
colors = ["#64748b", "#059669"][:len(names)]
axes[0].bar(names, vals, color=colors, width=0.5)
axes[0].set_title("Measured Generation Throughput (Qwen2.5-0.5B)")
axes[0].set_ylabel("Tokens / sec")
for i, v in enumerate(vals):
    axes[0].text(i, v + max(vals)*0.02, f"{v:.1f} tok/s", ha="center", fontweight="bold")

# Roofline Curve for NVIDIA T4 (FP16 Peak = 65 TFLOPS, Mem BW = 320 GB/s)
ai = np.logspace(-1, 3.5, 300)  # Arithmetic Intensity (FLOPs / Byte)
peak_tflops = 65.0
mem_bw_tbs = 0.320  # 320 GB/s = 0.320 TB/s
attainable_tflops = np.minimum(peak_tflops, ai * mem_bw_tbs)
ridge_point = peak_tflops / mem_bw_tbs

axes[1].loglog(ai, attainable_tflops, lw=2.5, color="#2563eb", label="T4 FP16 Roofline")
axes[1].axvline(ridge_point, ls="--", color="#ef4444", alpha=0.7, label=f"Ridge Point ({ridge_point:.0f} FLOP/B)")
axes[1].scatter([1.0], [1.0 * mem_bw_tbs], s=90, color="#f59e0b", zorder=5, label="Decode (Batch=1, ~1 FLOP/B)")
axes[1].scatter([512.0], [peak_tflops], s=90, color="#10b981", zorder=5, label="Prefill (512 tok, Compute-Bound)")
axes[1].set_title("NVIDIA T4 Roofline Model: Decode vs Prefill")
axes[1].set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
axes[1].set_ylabel("Attainable Performance (TFLOPS)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()"""),
        md_cell("""## Summary & Next Step

In this notebook, you:
- Built an autoregressive LLM inference loop **from scratch** without hiding behind `.generate()`.
- Observed how **Prefill** scales with prompt length while **Decode** is bottlenecked by GPU HBM memory bandwidth (`~1 FLOP/Byte` at batch size 1).
- Saw why `torch.inference_mode()` + GPU acceleration + GQA are essential foundations.

**Next Notebook:** [`02_performance_metrics.ipynb`](./02_performance_metrics.ipynb) — Deep dive into **TTFT, TPOT/ITL, Throughput, Goodput, Padding Waste, and Batch Size Knee-Point Benchmarking**.
"""),
    ]
    save_notebook(ROOT / "notebooks" / "01_foundations_of_inference.ipynb", cells, "01 Foundations of AI & LLM Inference")


def build_nb02() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/02_performance_metrics.ipynb")
    cells = [
        md_cell(f"""# Step 2: AI Inference Performance Metrics & Batching Tradeoffs

{badge}

This notebook builds on **Notebook 01** and implements the benchmarking methodology from the **Google Cloud & NVIDIA Inference Performance Metrics** lab and **Modular's LLM Inference Handbook**.

### Metrics Covered
1. **TTFT (Time to First Token)**: How quickly the user sees the first streamed token (dominated by queue wait + Prefill).
2. **TPOT / ITL (Time Per Output Token / Inter-Token Latency)**: Time between consecutive generated tokens during Decode (human reading speed is ~150-200 ms/tok or ~5-7 tok/s).
3. **E2E Latency**: `TTFT + TPOT × (N_out - 1)`.
4. **System Throughput**: Total output tokens generated per second across all concurrent requests (`N_batch × N_out / E2E`).
5. **Goodput**: Requests/sec that simultaneously satisfy latency SLOs (e.g., `TTFT < 500 ms` and `TPOT < 50 ms`).
6. **Batching & The Knee Point**: Sweeping batch sizes to visualize where throughput plateaus and latency explodes.
"""),
        code_cell("""!pip -q install transformers accelerate matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2'"""),
        code_cell("""import time
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# These examples use public models; avoid implicit Hugging Face authentication.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer

sns.set_theme(style="whitegrid", context="notebook")

has_cuda = torch.cuda.is_available()
device = torch.device("cuda" if has_cuda else "cpu")
dtype = torch.float16 if has_cuda else torch.float32

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Left-padding is essential for batched causal LM generation!
tokenizer.padding_side = "left"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
model.eval()
print(f"Loaded {MODEL_ID} on {device} ({dtype})")"""),
        md_cell("""## Step 1: Measuring Exact TTFT, ITL/TPOT, and E2E Latency

Let's instrument a single-request streaming benchmark function that timestamps:
- `t_prefill_end`: exact moment token #1 is sampled → **TTFT**
- `t_step[i] - t_step[i-1]`: per-token **ITL** (and average **TPOT**)"""),
        code_cell("""def measure_single_request(prompt: str, max_new_tokens: int = 32):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    itls_ms = []
    past_kv = None
    next_in = input_ids
    generated = []

    with torch.inference_mode():
        if has_cuda:
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        for step in range(max_new_tokens):
            t_step_start = time.perf_counter()
            out = model(input_ids=next_in, past_key_values=past_kv, use_cache=True)
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            past_kv = out.past_key_values

            if has_cuda:
                torch.cuda.synchronize()
            now = time.perf_counter()

            if step == 0:
                ttft_ms = (now - t_start) * 1000
            else:
                itls_ms.append((now - t_step_start) * 1000)

            if next_tok == tokenizer.eos_token_id:
                break
            generated.append(next_tok)
            next_in = torch.tensor([[next_tok]], device=device)

        e2e_ms = (time.perf_counter() - t_start) * 1000

    return {
        "prompt_tokens": int(input_ids.shape[1]),
        "output_tokens": len(generated),
        "ttft_ms": ttft_ms,
        "tpot_ms": float(np.mean(itls_ms)) if itls_ms else 0.0,
        "p95_itl_ms": float(np.percentile(itls_ms, 95)) if itls_ms else 0.0,
        "e2e_ms": e2e_ms,
        "tok_per_sec": len(generated) / (e2e_ms / 1000),
    }

# Sweep across increasing prompt sizes
prompt_multipliers = [1, 4, 10, 20, 40]
base = "Explain how KV caching accelerates transformer decoding. "
sweep_rows = [measure_single_request(base * m, max_new_tokens=24) for m in prompt_multipliers]
df_prompt = pd.DataFrame(sweep_rows)
print(df_prompt.to_string(index=False))"""),
        md_cell("""## Step 2: Visualizing Padding Waste in Static Batching

When batching variable-length prompts in a static rectangular tensor `[batch_size, max_prompt_len]`, shorter prompts must be padded with `PAD` tokens.  
Let's visualize the exact percentage of **wasted compute & KV memory** caused by static rectangular padding!"""),
        code_cell("""prompts_varied = [
    "Hi!",
    "What is GPU tensor parallelism?",
    "Compare Safetensors, GGUF, ONNX, and TensorRT for production inference deployment.",
    "Write a detailed technical overview of why LLM decode is memory-bandwidth bound while prefill is compute bound, including arithmetic intensity calculations. " * 3,
]

encoded = tokenizer(prompts_varied, padding=True, return_tensors="pt")
input_ids = encoded["input_ids"]
attn_mask = encoded["attention_mask"]

real_tokens = attn_mask.sum(dim=1).numpy()
total_slots = attn_mask.shape[1]
pad_tokens = total_slots - real_tokens
waste_pct = 100.0 * pad_tokens.sum() / attn_mask.numel()

print(f"Batch Shape: {tuple(input_ids.shape)} | Total Padding Waste: {waste_pct:.1f}%")

fig, ax = plt.subplots(figsize=(10, 3.5))
y = np.arange(len(prompts_varied))
ax.barh(y, pad_tokens, color="#fca5a5", label="Wasted PAD Tokens (left-padded)")
ax.barh(y, real_tokens, left=pad_tokens, color="#2563eb", label="Real Prompt Tokens")
ax.set_yticks(y)
ax.set_yticklabels([f"Req {i+1} ({r} tok)" for i, r in enumerate(real_tokens)])
ax.set_xlabel("Sequence Position in Static Batch Tensor")
ax.set_title(f"Static Batch Padding Waste = {waste_pct:.1f}% (Motivation for Ragged Tensors & Continuous Batching)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()"""),
        md_cell("""## Step 3: Batch Size Sweep — Finding the Throughput vs. Latency Knee Point

In production GPU serving, increasing batch size improves GPU Tensor Core utilization (higher Arithmetic Intensity → higher **Throughput**), *until* either:
1. Per-user latency (**TPOT**) crosses the SLO threshold, or
2. Compute saturates and latency climbs steeply (**the Knee Point**), or
3. VRAM runs out (OOM).

Let's benchmark batch sizes `1, 2, 4, 8, 16` (and `32` if on GPU) and define a Goodput SLO!"""),
        code_cell("""def benchmark_batch_size(batch_size: int, prompt_repeat: int = 4, max_new_tokens: int = 24):
    sample_prompt = "Explain why batching improves GPU inference throughput. " * prompt_repeat
    batch_prompts = [sample_prompt] * batch_size
    inputs = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(device)

    past_kv = None
    cur_ids = inputs["input_ids"]
    attn_mask = inputs["attention_mask"]
    step_ms = []

    with torch.inference_mode():
        # Warmup once for small batch
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        for step in range(max_new_tokens):
            t0 = time.perf_counter()
            out = model(input_ids=cur_ids, attention_mask=attn_mask, past_key_values=past_kv, use_cache=True)
            next_toks = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past_kv = out.past_key_values

            if has_cuda:
                torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000)

            cur_ids = next_toks
            attn_mask = torch.cat([attn_mask, torch.ones((batch_size, 1), device=device, dtype=attn_mask.dtype)], dim=1)

        total_sec = time.perf_counter() - t_start
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if has_cuda else 0.0

    total_out_tokens = batch_size * max_new_tokens
    ttft_ms = step_ms[0]
    tpot_ms = float(np.mean(step_ms[1:]))
    throughput_tok_s = total_out_tokens / total_sec
    req_per_sec = batch_size / total_sec

    # Define example production SLO: TTFT <= 250 ms and TPOT <= 45 ms (on GPU) or relaxed on CPU
    slo_ttft = 250.0 if has_cuda else 3000.0
    slo_tpot = 45.0 if has_cuda else 600.0
    slo_met = (ttft_ms <= slo_ttft) and (tpot_ms <= slo_tpot)

    return {
        "batch_size": batch_size,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": total_sec * 1000,
        "throughput_tok_s": throughput_tok_s,
        "req_per_s": req_per_sec,
        "goodput_req_s": req_per_sec if slo_met else 0.0,
        "slo_met": slo_met,
        "peak_vram_mb": peak_vram_mb,
    }


batch_sizes = [1, 2, 4, 8, 16, 32] if has_cuda else [1, 2, 4, 8]
# Quick warmup
_ = benchmark_batch_size(1, max_new_tokens=6)

batch_rows = [benchmark_batch_size(b) for b in batch_sizes]
df_batch = pd.DataFrame(batch_rows)
print(df_batch.round(2).to_string(index=False))"""),
        md_cell("""## Step 4: Visualizing the Knee-Point & Goodput Tradeoffs"""),
        code_cell("""fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 1. Throughput vs Batch Size
axes[0].plot(df_batch["batch_size"], df_batch["throughput_tok_s"], marker="o", lw=2.5, color="#2563eb")
axes[0].set_title("System Throughput vs Batch Size")
axes[0].set_xlabel("Batch Size")
axes[0].set_ylabel("Output Tokens / sec")

# 2. Knee-Point Curve: Throughput vs TPOT (Inter-Token Latency)
colors = ["#10b981" if ok else "#ef4444" for ok in df_batch["slo_met"]]
axes[1].plot(df_batch["tpot_ms"], df_batch["throughput_tok_s"], color="#94a3b8", ls="--", zorder=1)
axes[1].scatter(df_batch["tpot_ms"], df_batch["throughput_tok_s"], c=colors, s=100, zorder=2)
for _, row in df_batch.iterrows():
    axes[1].annotate(f"B={int(row['batch_size'])}", (row["tpot_ms"], row["throughput_tok_s"]),
                     textcoords="offset points", xytext=(6, 4), fontsize=9)
axes[1].set_title("Pareto / Knee-Point Curve (Green = Meets SLO)")
axes[1].set_xlabel("TPOT / Inter-Token Latency (ms/tok)")
axes[1].set_ylabel("Throughput (tok/s)")

# 3. TTFT vs Prompt Length
axes[2].plot(df_prompt["prompt_tokens"], df_prompt["ttft_ms"], marker="s", lw=2.5, color="#f59e0b")
axes[2].set_title("TTFT Scales with Prompt Length (Prefill Cost)")
axes[2].set_xlabel("Prompt Length (tokens)")
axes[2].set_ylabel("TTFT (ms)")

plt.tight_layout()
plt.show()"""),
        md_cell("""## Summary & Key Takeaways

- **TTFT** is driven by prompt length (Prefill); **TPOT** is driven by batch size & memory bandwidth (Decode).
- **Batching** unlocks huge throughput gains by reusing weights fetched from HBM across multiple requests simultaneously.
- **Static batching wastes compute on `PAD` tokens** and hits a latency **knee point** when batch size pushes TPOT past your SLO (causing **Goodput** to drop to zero!).

**Next Notebook:** [`03_model_formats_and_quantization.ipynb`](./03_model_formats_and_quantization.ipynb) — Choosing between **Safetensors, Pickle `.bin`, ONNX, GGUF, and TensorRT**, plus hands-on **INT8 / 4-bit NF4 Quantization**.
"""),
    ]
    save_notebook(ROOT / "notebooks" / "02_performance_metrics.ipynb", cells, "02 Performance Metrics & Batching")


if __name__ == "__main__":
    build_nb01()
    build_nb02()
    print("Generated notebooks 01 and 02 successfully.")
