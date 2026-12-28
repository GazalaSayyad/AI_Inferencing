"""Generate Notebooks 03 (Model Formats & Quantization) and 04 (KV Cache & Optimizations)."""

from pathlib import Path
from nb_builder import code_cell, colab_badge, md_cell, save_notebook

REPO_SLUG = "GazalaSayyad/AI_Inferencing"
ROOT = Path(__file__).resolve().parent.parent


def build_nb03() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/03_model_formats_and_quantization.ipynb")
    cells = [
        md_cell(f"""# Step 3: AI Model Formats & Quantization for Deployment

{badge}

Based on the **Google Cloud & NVIDIA Guide (*Choosing the Right Format for Your AI Model*)**, this notebook explores how serialized model formats and numerical precision directly control **security, cold-start load speed, VRAM footprint, and inference throughput**.

### Formats Covered
| Format | Primary Target | Security | Key Superpower |
|---|---|---|---|
| **PyTorch `.bin` (Pickle)** | Legacy research checkpoints | Low (arbitrary code exec risk) | Native Python `pickle` serialization |
| **Safetensors (`.safetensors`)** | Hugging Face / PyTorch / vLLM | **High** (data-only JSON + raw buffers) | Zero-copy `mmap` lazy loading |
| **ONNX (`.onnx`)** | Cross-platform / CPU / Edge / TensorRT | High (static computation graph) | Framework decoupling & graph fusion |
| **GGUF (`.gguf`)** | Local CPU / Apple Silicon / Hybrid GPU (`llama.cpp`) | High | Single-file architecture + K-quant compression (`Q4_K_M`, `Q8_0`) |
| **TensorRT / TensorRT-LLM (`.engine`)** | NVIDIA Data Center & Edge GPUs | High | Hardware-tuned kernel fusion & FP8/INT8 calibration |
"""),
        code_cell("""# Install dependencies (bitsandbytes & onnxruntime work smoothly on Colab)
!pip -q install transformers accelerate safetensors onnx onnxscript onnxruntime matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2'
!pip -q install bitsandbytes || echo "bitsandbytes optional on CPU-only runtime" """),
        code_cell("""import json
import struct
import time
import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from huggingface_hub import hf_hub_download

# These examples use public models; avoid implicit Hugging Face authentication.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

sns.set_theme(style="whitegrid", context="notebook")
has_cuda = torch.cuda.is_available()
device = torch.device("cuda" if has_cuda else "cpu")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Device: {device} | CUDA available: {has_cuda}")"""),
        md_cell("""## Step 1: Inspecting a Real `.safetensors` Binary Header

Why is **Safetensors** faster and safer than PyTorch `.bin`?
- A `.safetensors` file starts with an **8-byte little-endian `uint64` header length**, followed by a pure **UTF-8 JSON header** mapping each tensor name to its `dtype`, `shape`, and exact byte `data_offsets`, followed by raw contiguous tensor bytes.
- There is **no Python `pickle` bytecode** (zero arbitrary-code-execution risk!) and tensors can be memory-mapped (`mmap`) directly from disk without allocating double RAM."""),
        code_cell("""from safetensors import safe_open

st_path = hf_hub_download(repo_id=MODEL_ID, filename="model.safetensors", token=False)
file_size_mb = Path(st_path).stat().st_size / (1024**2)

with open(st_path, "rb") as f:
    header_len = struct.unpack("<Q", f.read(8))[0]
    header_json = json.loads(f.read(header_len).decode("utf-8"))

tensor_keys = [k for k in header_json.keys() if k != "__metadata__"]
print(f"File Path       : {st_path}")
print(f"File Size       : {file_size_mb:.1f} MB")
print(f"JSON Header Size: {header_len:,} bytes")
print(f"Total Tensors   : {len(tensor_keys)}")
print("\\nFirst 5 tensor entries in header:")
for k in tensor_keys[:5]:
    print(f"  {k:45s} -> {header_json[k]}")

# Benchmark zero-copy lazy inspection vs full tensor load
t0 = time.perf_counter()
with safe_open(st_path, framework="pt", device="cpu") as f:
    _ = f.get_tensor(tensor_keys[0])  # Reads ONLY the first tensor!
lazy_ms = (time.perf_counter() - t0) * 1000
print(f"\\nZero-copy single-tensor read via safe_open: {lazy_ms:.2f} ms")"""),
        md_cell("""## Step 2: Exporting & Running Cross-Platform ONNX

**ONNX (Open Neural Network Exchange)** decouples the trained model from PyTorch so it can run inside C++, Rust, browsers, mobile, or optimized **ONNX Runtime / TensorRT** execution providers.

Let's export a lightweight transformer MLP/Attention block (or sequence model) to ONNX, verify graph integrity, and benchmark PyTorch vs. ONNX Runtime."""),
        code_cell("""import torch.nn as nn
import onnx
import onnxruntime as ort

class MiniTransformerBlock(nn.Module):
    \"\"\"Self-contained RMSNorm + SwiGLU MLP block matching Qwen2.5 architecture.\"\"\"
    def __init__(self, hidden_size: int = 896, intermediate_size: int = 4864):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

block = MiniTransformerBlock().eval()
dummy_input = torch.randn(1, 64, 896)
onnx_path = Path("mini_swiglu.onnx")

torch.onnx.export(
    block,
    dummy_input,
    str(onnx_path),
    input_names=["hidden_states"],
    output_names=["output"],
    dynamic_axes={"hidden_states": {0: "batch", 1: "seq_len"}, "output": {0: "batch", 1: "seq_len"}},
    opset_version=17,
    dynamo=False,
)

onnx_model = onnx.load(str(onnx_path))
onnx.checker.check_model(onnx_model)
print(f"ONNX export verified! Size: {onnx_path.stat().st_size / (1024**2):.2f} MB | Nodes: {len(onnx_model.graph.node)}")

# Benchmark PyTorch CPU vs ONNX Runtime CPU
ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
np_in = dummy_input.numpy()

with torch.inference_mode():
    for _ in range(5):
        _ = block(dummy_input)
    t0 = time.perf_counter()
    for _ in range(30):
        pt_out = block(dummy_input)
    pt_ms = (time.perf_counter() - t0) * 1000 / 30

for _ in range(5):
    _ = ort_sess.run(None, {"hidden_states": np_in})
t0 = time.perf_counter()
for _ in range(30):
    ort_out = ort_sess.run(None, {"hidden_states": np_in})[0]
ort_ms = (time.perf_counter() - t0) * 1000 / 30

max_diff = np.max(np.abs(pt_out.numpy() - ort_out))
print(f"PyTorch CPU avg: {pt_ms:.2f} ms | ONNX Runtime CPU avg: {ort_ms:.2f} ms | Max Diff: {max_diff:.2e}")"""),
        md_cell("""## Step 3: Quantization Benchmark — FP32 vs. FP16 vs. INT8 vs. 4-bit NF4

Why does quantization speed up LLM Decode?  
Because Decode is **memory-bandwidth-bound**! Shrinking weights from **16-bit (2 bytes/param)** down to **4-bit (0.5 bytes/param)** cuts the bytes moved from GPU HBM to SRAM by **~4x**, reducing both VRAM usage and memory traffic!

Let's measure real memory footprint and generation latency across precisions available on your runtime."""),
        code_cell("""from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
prompt = "Explain why 4-bit quantization reduces LLM memory bandwidth bottlenecks in 2 sentences."
messages = [{"role": "user", "content": prompt}]
formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs_cpu = tokenizer(formatted, return_tensors="pt")

quant_results = []

def eval_variant(name: str, load_fn):
    if has_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    m = load_fn()
    load_s = time.perf_counter() - t0

    dev = next(m.parameters()).device
    inp = {k: v.to(dev) for k, v in inputs_cpu.items()}

    # Warmup + Timed run
    with torch.inference_mode():
        _ = m.generate(**inp, max_new_tokens=5, do_sample=False)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = m.generate(**inp, max_new_tokens=30, do_sample=False)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gen_s = time.perf_counter() - t1

    n_gen = out.shape[1] - inp["input_ids"].shape[1]
    mem_mb = sum(p.numel() * p.element_size() for p in m.parameters()) / (1024**2)
    text = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

    quant_results.append({
        "precision": name,
        "weights_mb": mem_mb,
        "load_sec": load_s,
        "tok_per_sec": n_gen / gen_s,
        "sample": text[:100].replace("\\n", " "),
    })
    del m

if has_cuda:
    from transformers import BitsAndBytesConfig
    eval_variant("FP16 (16-bit)", lambda: AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto", token=False))
    eval_variant("INT8 (bitsandbytes)", lambda: AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto", token=False
    ))
    eval_variant("NF4 (4-bit)", lambda: AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="auto", token=False
    ))
else:
    eval_variant("FP32 (CPU)", lambda: AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, token=False))
    eval_variant("Dynamic INT8 (CPU)", lambda: torch.ao.quantization.quantize_dynamic(
        AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, token=False),
        {torch.nn.Linear},
        dtype=torch.qint8,
    ))

df_q = pd.DataFrame(quant_results)
print(df_q[["precision", "weights_mb", "load_sec", "tok_per_sec"]].round(2).to_string(index=False))
for _, r in df_q.iterrows():
    print(f"\\n[{r['precision']}] -> {r['sample']}...")"""),
        md_cell("""## Step 4: Visualizing Memory Footprint Across Model Scales & Precisions

Let's visualize both your **measured weights size** and the **theoretical VRAM required** for larger open models (e.g., 7B, 14B, 70B) across FP32, BF16/FP16, INT8, and 4-bit (NF4 / GGUF Q4_K_M) against a **Free Colab T4 (15 GB)** limit!"""),
        code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

# Left: Measured weights size for Qwen2.5-0.5B
axes[0].bar(df_q["precision"], df_q["weights_mb"], color=["#64748b", "#2563eb", "#10b981"][:len(df_q)], width=0.5)
axes[0].set_title("Measured Model Weight Footprint (Qwen2.5-0.5B)")
axes[0].set_ylabel("Weight Memory (MB)")
for i, v in enumerate(df_q["weights_mb"]):
    axes[0].text(i, v + 15, f"{v:.0f} MB", ha="center", fontweight="bold")

# Right: Theoretical Weight VRAM across model sizes vs T4 15GB Limit
sizes_b = np.array([0.5, 3.0, 7.0, 14.0, 32.0])
labels = ["0.5B", "3B", "7B", "14B", "32B"]
x = np.arange(len(sizes_b))
w = 0.2

axes[1].bar(x - 1.5*w, sizes_b * 4.0, w, label="FP32 (4 B/param)", color="#94a3b8")
axes[1].bar(x - 0.5*w, sizes_b * 2.0, w, label="FP16/BF16 (2 B/param)", color="#2563eb")
axes[1].bar(x + 0.5*w, sizes_b * 1.0, w, label="INT8 (1 B/param)", color="#f59e0b")
axes[1].bar(x + 1.5*w, sizes_b * 0.55, w, label="4-bit NF4 / GGUF Q4 (~0.55 B/param)", color="#10b981")
axes[1].axhline(15.0, color="#ef4444", ls="--", lw=2, label="Colab Free T4 Limit (15 GB)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_title("Model Weights VRAM vs. Colab Free T4 GPU Limit")
axes[1].set_ylabel("Memory (GB)")
axes[1].set_yscale("log")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()"""),
        md_cell("""## Summary: Choosing the Right Format

1. **Sharing / PyTorch / vLLM**: Always use **Safetensors** (safe, fast zero-copy `mmap`). Never ship untrusted `.bin` pickle files.
2. **Local Laptop / CPU / Edge**: Use **GGUF** (`Q4_K_M`, `Q5_K_M`, `Q8_0`) via `llama.cpp` / Ollama.
3. **Cross-Platform / Non-Python Runtimes**: Export to **ONNX** and run via ONNX Runtime.
4. **Maximum NVIDIA Data Center Throughput**: Compile to **TensorRT-LLM** engines with FP8/INT8 quantization and fused kernels.

**Next Notebook:** [`04_kv_cache_and_optimizations.ipynb`](./04_kv_cache_and_optimizations.ipynb) — **KV Cache From Scratch, MHA vs GQA, FlashAttention (SDPA), KV Compression, and Speculative Decoding**.
"""),
    ]
    save_notebook(ROOT / "notebooks" / "03_model_formats_and_quantization.ipynb", cells, "03 Model Formats & Quantization")


def build_nb04() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/04_kv_cache_and_optimizations.ipynb")
    cells = [
        md_cell(f"""# Step 4: Core LLM Inference Optimizations (KV Cache, FlashAttention & Speculative Decoding)

{badge}

This notebook implements and benchmarks the core optimization pillars covered in **Outcome School's *LLM Inference Optimization*** series and **Modular's *LLM Inference Handbook***.

### Optimizations Explored
1. **KV Caching From Scratch**: Eliminating redundant $O(N^2)$ attention recomputation during decode.
2. **MHA vs. MQA vs. GQA**: How Grouped-Query Attention shrinks KV cache VRAM by up to 8x.
3. **FlashAttention (via PyTorch SDPA)**: Tiling attention inside GPU SRAM to cut HBM reads/writes from $O(N^2)$ to $O(N)$.
4. **KV Cache Quantization (INT8)**: Compressing cached Key/Value tensors to fit longer contexts & bigger batches.
5. **Speculative Decoding**: Using a fast draft mechanism + parallel target verification to break the sequential decode bottleneck.
"""),
        code_cell("""!pip -q install transformers accelerate matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2'"""),
        code_cell("""import time
import math
import os
import torch
import torch.nn.functional as F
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
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, token=False).to(device)
model.eval()
cfg = model.config
print(f"Loaded {MODEL_ID} on {device} ({dtype})")"""),
        md_cell("""## Step 1: KV Cache vs. No KV Cache Benchmark ($O(N^2)$ vs. $O(N)$)

Without a KV cache, generating token $t$ forces the model to recompute Keys and Values for **all $t-1$ previous tokens** on every single step — meaning total attention work scales as $O(N^2)$ in sequence length!  
With a KV cache, we compute K and V **only for the newest token** and append them to cached tensors.

Let's measure step-by-step latency for `use_cache=False` vs `use_cache=True` over 60 generated tokens."""),
        code_cell("""def benchmark_kv_cache(max_new_tokens: int = 60):
    prompt = "Explain the Transformer KV cache and why it speeds up decoding: "
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    timings = {"no_cache": [], "with_cache": []}

    # 1. Without KV Cache (recompute entire prefix every step)
    ids = input_ids.clone()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if has_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(input_ids=ids, use_cache=False)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            if has_cuda:
                torch.cuda.synchronize()
            timings["no_cache"].append((time.perf_counter() - t0) * 1000)
            ids = torch.cat([ids, next_tok], dim=1)

    # 2. With KV Cache (pass only 1 new token after prefill)
    next_in = input_ids.clone()
    past_kv = None
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if has_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(input_ids=next_in, past_key_values=past_kv, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past_kv = out.past_key_values
            if has_cuda:
                torch.cuda.synchronize()
            timings["with_cache"].append((time.perf_counter() - t0) * 1000)
            next_in = next_tok

    return timings

kv_timings = benchmark_kv_cache(max_new_tokens=60)
total_no = sum(kv_timings["no_cache"])
total_yes = sum(kv_timings["with_cache"])
print(f"Total 60 tokens WITHOUT KV cache: {total_no:.1f} ms")
print(f"Total 60 tokens WITH    KV cache: {total_yes:.1f} ms  ({total_no/total_yes:.2f}x speedup!)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(kv_timings["no_cache"], label="use_cache=False (Recomputes Prefix)", color="#ef4444", lw=2)
axes[0].plot(kv_timings["with_cache"], label="use_cache=True (KV Cache)", color="#10b981", lw=2)
axes[0].set_title("Per-Step Decode Latency as Sequence Grows")
axes[0].set_xlabel("Generated Token Index")
axes[0].set_ylabel("Step Latency (ms)")
axes[0].legend()

axes[1].plot(np.cumsum(kv_timings["no_cache"]), label="No KV Cache (Quadratic Growth)", color="#ef4444", lw=2)
axes[1].plot(np.cumsum(kv_timings["with_cache"]), label="With KV Cache (Linear Growth)", color="#10b981", lw=2)
axes[1].set_title("Cumulative Generation Time")
axes[1].set_xlabel("Generated Token Index")
axes[1].set_ylabel("Cumulative Time (ms)")
axes[1].legend()

plt.tight_layout()
plt.show()"""),
        md_cell("""## Step 2: KV Cache Memory Formula & MHA vs. GQA vs. MQA

For each layer and token, we store **2 tensors** (`Key` and `Value`):

$$\\text{KV Cache Bytes} = 2 \\times L \\times n_{\\text{kv\\_heads}} \\times d_{\\text{head}} \\times S \\times B \\times \\text{bytes\\_per\\_element}$$

Notice why **GQA (Grouped-Query Attention)** is used in Llama-3, Qwen2.5, and Mistral: instead of storing KV heads for all Query heads (**MHA**), groups of Query heads share a single KV head (**GQA**) — or all Query heads share 1 KV head (**MQA**)."""),
        code_cell("""def kv_cache_gb(layers: int, kv_heads: int, head_dim: int, seq_len: int, batch: int, dtype_bytes: int = 2) -> float:
    return (2 * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes) / (1024**3)

# Compare Llama-3-8B scale (32 layers, 32 Q heads, head_dim=128) across attention types
seq_lens = np.array([1024, 2048, 4096, 8192, 16384, 32768])
batch = 16

mha_gb = [kv_cache_gb(32, 32, 128, s, batch) for s in seq_lens]   # 32 KV heads
gqa8_gb = [kv_cache_gb(32, 8, 128, s, batch) for s in seq_lens]   # 8 KV heads (Llama-3-8B / Qwen style)
gqa2_gb = [kv_cache_gb(32, 2, 128, s, batch) for s in seq_lens]   # 2 KV heads
mqa_gb = [kv_cache_gb(32, 1, 128, s, batch) for s in seq_lens]    # 1 KV head

plt.figure(figsize=(9, 4.5))
plt.plot(seq_lens, mha_gb, marker="o", label="MHA (32 KV heads)", color="#ef4444", lw=2)
plt.plot(seq_lens, gqa8_gb, marker="s", label="GQA-4:1 (8 KV heads) — 4x smaller", color="#2563eb", lw=2)
plt.plot(seq_lens, gqa2_gb, marker="^", label="GQA-16:1 (2 KV heads) — 16x smaller", color="#10b981", lw=2)
plt.plot(seq_lens, mqa_gb, marker="d", label="MQA (1 KV head) — 32x smaller", color="#8b5cf6", lw=2)
plt.axhline(15.0, ls="--", color="#334155", label="Colab Free T4 Total VRAM (15 GB)")
plt.title("KV Cache VRAM for an 8B Model (Batch=16, FP16) Across Attention Designs")
plt.xlabel("Sequence Length (tokens)")
plt.ylabel("KV Cache Memory (GB)")
plt.legend()
plt.tight_layout()
plt.show()"""),
        md_cell("""## Step 3: FlashAttention (Tiling to Minimize GPU HBM Traffic)

Standard attention computes $S = QK^T \\in \\mathbb{R}^{N \\times N}$, writes that huge $N \\times N$ matrix to slow **HBM**, reads it back for `softmax`, writes $P$ to HBM, and reads it back to multiply by $V$.

**FlashAttention** uses **online softmax + tiling** to keep blocks of $Q, K, V$ inside ultra-fast on-chip **SRAM**, never materializing the $N \\times N$ matrix in HBM!

Let's benchmark naive PyTorch attention vs. PyTorch's fused `F.scaled_dot_product_attention` (which dispatches FlashAttention / Memory-Efficient Attention kernels on GPU) across sequence lengths."""),
        code_cell("""def bench_attention_kernels():
    seq_lengths = [256, 512, 1024, 2048]
    if has_cuda:
        seq_lengths.append(4096)

    rows = []
    B, H, D = 2, 8, 64

    for N in seq_lengths:
        q = torch.randn(B, H, N, D, device=device, dtype=dtype)
        k = torch.randn(B, H, N, D, device=device, dtype=dtype)
        v = torch.randn(B, H, N, D, device=device, dtype=dtype)

        # 1. Naive Attention (materializes [B, H, N, N])
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(10):
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
                attn = torch.softmax(scores, dim=-1)
                _ = torch.matmul(attn, v)
        if has_cuda:
            torch.cuda.synchronize()
            naive_mem = torch.cuda.max_memory_allocated() / (1024**2)
        else:
            naive_mem = (B * H * N * N * q.element_size()) / (1024**2)
        naive_ms = (time.perf_counter() - t0) * 1000 / 10

        # 2. Fused SDPA / FlashAttention
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(10):
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if has_cuda:
            torch.cuda.synchronize()
            sdpa_mem = torch.cuda.max_memory_allocated() / (1024**2)
        else:
            sdpa_mem = (B * H * N * D * q.element_size() * 4) / (1024**2)
        sdpa_ms = (time.perf_counter() - t0) * 1000 / 10

        rows.append({
            "seq_len": N,
            "naive_ms": naive_ms,
            "sdpa_ms": sdpa_ms,
            "naive_mem_mb": naive_mem,
            "sdpa_mem_mb": sdpa_mem,
        })
    return pd.DataFrame(rows)

df_attn = bench_attention_kernels()
print(df_attn.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(df_attn["seq_len"], df_attn["naive_ms"], marker="o", label="Naive Materialized Attention", color="#ef4444", lw=2)
axes[0].plot(df_attn["seq_len"], df_attn["sdpa_ms"], marker="s", label="Fused SDPA / FlashAttention", color="#10b981", lw=2)
axes[0].set_title("Attention Kernel Latency vs Sequence Length")
axes[0].set_xlabel("Sequence Length (N)")
axes[0].set_ylabel("Latency (ms)")
axes[0].legend()

axes[1].plot(df_attn["seq_len"], df_attn["naive_mem_mb"], marker="o", label="Naive Peak Memory O(N^2)", color="#ef4444", lw=2)
axes[1].plot(df_attn["seq_len"], df_attn["sdpa_mem_mb"], marker="s", label="Fused SDPA Peak Memory O(N)", color="#10b981", lw=2)
axes[1].set_title("Peak Memory Footprint vs Sequence Length")
axes[1].set_xlabel("Sequence Length (N)")
axes[1].set_ylabel("Memory (MB)")
axes[1].legend()

plt.tight_layout()
plt.show()"""),
        md_cell("""## Step 4: KV Cache Compression (Symmetric INT8 KV Quantization)

Even with GQA, long contexts make the KV cache dominate GPU VRAM. A simple, high-impact compression technique is **per-token symmetric INT8 quantization** of K and V tensors:
$$q = \\text{round}\\left(\\frac{x}{s}\\right), \\quad s = \\frac{\\max(|x|)}{127}$$
This immediately cuts KV cache memory by **2x** (FP16 → INT8) with minimal accuracy loss! Let's implement and verify the reconstruction error right here."""),
        code_cell("""def quantize_kv_int8(tensor: torch.Tensor):
    scale = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(tensor / scale), -127, 127).to(torch.int8)
    return q, scale

def dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor, target_dtype: torch.dtype):
    return (q.to(target_dtype) * scale.to(target_dtype))

# Test on actual KV tensors produced by Qwen2.5-0.5B!
sample_ids = tokenizer("Transformers use key-value caching for fast decoding.", return_tensors="pt").input_ids.to(device)
with torch.inference_mode():
    out = model(input_ids=sample_ids, use_cache=True)

# Extract layer-0 Key tensor across transformers 4.x / 5.x Cache APIs
pkv = out.past_key_values
if hasattr(pkv, "layers"):
    k_fp = pkv.layers[0].keys
elif hasattr(pkv, "key_cache"):
    k_fp = pkv.key_cache[0]
else:
    k_fp = pkv[0][0]
k_q, k_scale = quantize_kv_int8(k_fp)
k_rec = dequantize_kv_int8(k_q, k_scale, k_fp.dtype)

fp_bytes = k_fp.numel() * k_fp.element_size()
q_bytes = k_q.numel() * k_q.element_size() + k_scale.numel() * k_scale.element_size()
rel_err = (k_fp - k_rec).abs().mean() / k_fp.abs().mean()

print(f"Original Key tensor ({k_fp.dtype}): {fp_bytes:,} bytes")
print(f"INT8 Quantized Key + scales   : {q_bytes:,} bytes ({fp_bytes / q_bytes:.2f}x compression)")
print(f"Mean Relative Reconstruction Error: {rel_err.item() * 100:.3f}%")"""),
        md_cell("""## Step 5: Speculative Decoding From Scratch

Why can't normal autoregressive decoding generate multiple tokens per forward pass? Because token $t+1$ depends on token $t$.  
**Speculative Decoding** breaks this serial bottleneck cleanly **without changing the output distribution**:
1. A tiny fast **Draft** mechanism proposes $K$ candidate tokens ($t_1, t_2, \\dots, t_K$).
2. The **Target** model evaluates **all $K+1$ positions in a single parallel forward pass** (Prefill-like compute!).
3. We accept the longest matching prefix + 1 bonus token from the target distribution.

Let's implement a clean speculative verifier loop from scratch using **N-gram / Prompt Lookup Drafting** (a real zero-extra-VRAM drafting technique used in vLLM!) alongside standard greedy decoding."""),
        code_cell("""def speculative_prompt_lookup_generate(prompt: str, max_new_tokens: int = 60, gamma: int = 4):
    \"\"\"
    Prompt-Lookup Speculative Decoding (Saxena et al. / vLLM style):
    Uses the prompt+generated context as a zero-cost draft predictor,
    verified in parallel by the exact target model.
    \"\"\"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    tokens = input_ids[0].tolist()
    prompt_len = len(tokens)

    accepted_total = 0
    drafted_total = 0
    target_forward_passes = 0

    with torch.inference_mode():
        while len(tokens) - prompt_len < max_new_tokens:
            # 1. Draft up to `gamma` tokens via longest suffix match (n-gram lookup)
            draft = []
            for n in (3, 2, 1):
                if len(tokens) >= n:
                    ngram = tokens[-n:]
                    for idx in range(len(tokens) - n - 1, -1, -1):
                        if tokens[idx : idx + n] == ngram:
                            draft = tokens[idx + n : idx + n + gamma]
                            break
                if draft:
                    break

            # Fallback: single standard step if no n-gram match
            if not draft:
                inp = torch.tensor([tokens], device=device)
                logits = model(input_ids=inp, use_cache=False).logits[0, -1]
                target_forward_passes += 1
                next_tok = int(torch.argmax(logits).item())
                tokens.append(next_tok)
                if next_tok == tokenizer.eos_token_id:
                    break
                continue

            # 2. Verify ALL `len(draft)` draft tokens in ONE parallel target forward pass!
            candidate_seq = tokens + draft
            inp = torch.tensor([candidate_seq], device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]
            target_forward_passes += 1

            # Position len(tokens)-1 predicts draft[0], len(tokens) predicts draft[1], etc.
            base_pos = len(tokens) - 1
            drafted_total += len(draft)

            all_accepted = True
            for i, d_tok in enumerate(draft):
                target_tok = int(torch.argmax(logits[base_pos + i]).item())
                if target_tok == d_tok:
                    tokens.append(d_tok)
                    accepted_total += 1
                    if d_tok == tokenizer.eos_token_id or (len(tokens) - prompt_len >= max_new_tokens):
                        all_accepted = False
                        break
                else:
                    # Reject draft[i], take target correction token, stop this burst
                    tokens.append(target_tok)
                    all_accepted = False
                    break

            # Bonus token if all draft tokens matched!
            if all_accepted and (len(tokens) - prompt_len < max_new_tokens):
                bonus_tok = int(torch.argmax(logits[base_pos + len(draft)]).item())
                tokens.append(bonus_tok)

            if tokens[-1] == tokenizer.eos_token_id:
                break

    generated = tokens[prompt_len:]
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "generated_tokens": len(generated),
        "target_passes": target_forward_passes,
        "drafted": drafted_total,
        "accepted": accepted_total,
        "tokens_per_pass": len(generated) / max(1, target_forward_passes),
    }

repeat_heavy_prompt = (
    "Here is a JSON configuration template:\\n"
    '{"service": "inference-engine", "batching": "continuous", "kv_cache": "paged", "precision": "fp16"}\\n'
    "Repeat the exact JSON configuration template above and change precision to int8:\\n"
)

spec_res = speculative_prompt_lookup_generate(repeat_heavy_prompt, max_new_tokens=40, gamma=5)
print(f"Generated tokens      : {spec_res['generated_tokens']}")
print(f"Target forward passes : {spec_res['target_passes']}")
print(f"Tokens per pass       : {spec_res['tokens_per_pass']:.2f}x (Baseline = 1.00x)")
print(f"Draft acceptance      : {spec_res['accepted']} / {spec_res['drafted']}")
print("\\nOutput:\\n", spec_res["text"])"""),
        md_cell("""## Summary & Next Step

You just built and measured the 5 major LLM inference optimizations:
1. **KV Caching** turns quadratic decode work into linear work.
2. **GQA** cuts KV cache VRAM by 4x–16x compared to MHA.
3. **FlashAttention (SDPA)** eliminates $O(N^2)$ HBM attention matrix writes.
4. **INT8 KV Quantization** doubles KV capacity with `<1%` error.
5. **Speculative Decoding** produces **>1 token per target forward pass** with zero quality loss.

**Next Notebook:** [`05_from_scratch_inference_engine.ipynb`](./05_from_scratch_inference_engine.ipynb) — Putting it all together by building a **Mini vLLM-style Inference Engine From Scratch** (Static Batching → Continuous Batching → Chunked Prefill → Paged KV Cache → Prefix Caching → `torch.compile`).
"""),
    ]
    save_notebook(ROOT / "notebooks" / "04_kv_cache_and_optimizations.ipynb", cells, "04 KV Cache & LLM Optimizations")


if __name__ == "__main__":
    build_nb03()
    build_nb04()
    print("Generated notebooks 03 and 04 successfully.")
