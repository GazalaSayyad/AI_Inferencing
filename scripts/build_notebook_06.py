"""Generate Notebook 06 (End-to-End Production Serving with vLLM)."""

from pathlib import Path
from nb_builder import code_cell, colab_badge, md_cell, save_notebook

REPO_SLUG = "GazalaSayyad/AI_Inferencing"
ROOT = Path(__file__).resolve().parent.parent


def build_nb06() -> None:
    badge = colab_badge(REPO_SLUG, "notebooks/06_vllm_end_to_end_serving.ipynb")
    cells = [
        md_cell(f"""# Step 6: End-to-End Production Serving with vLLM (Colab T4 GPU)

{badge}

In Notebooks 01–05, we built every inference concept from scratch (KV Cache, Continuous Batching, Chunked Prefill, PagedAttention, Prefix Caching). Now let's deploy **vLLM** end-to-end on Google Colab's free **T4 GPU** using `Qwen/Qwen2.5-0.5B-Instruct`, benchmark live **Automatic Prefix Caching (APC)**, expose an **OpenAI-compatible streaming API**, scrape **Prometheus `/metrics`**, and connect it to **Google Cloud GKE Inference Gateway (`llm-d`) & Disaggregated Prefill-Decode** architectures!

### End-to-End Workflow
1. **Install & Configure vLLM for T4 (`--dtype half`)**: Why Turing T4 GPUs require FP16 instead of BF16 and how `--gpu-memory-utilization` reserves the PagedAttention KV block pool.
2. **Offline Batch Engine (`LLM` + `SamplingParams`)**: Enable `enable_prefix_caching=True` and `enable_chunked_prefill=True`.
3. **Live Prefix Caching Benchmark**: Measure Cold TTFT vs. Warm Cached Prefix TTFT on a long shared RAG/system context.
4. **Live OpenAI-Compatible Server (`vllm serve`)**: Launch FastAPI server, stream tokens via `openai.OpenAI`, and inspect `/metrics`.
5. **Concurrent Load Sweep & Visualizations**: Measure TTFT P50/P95, TPOT, Throughput, and KV Cache Usage across concurrencies `1, 4, 8, 16`.
6. **Production Scale-Out Architecture**: How Google Cloud **GKE Inference Gateway (`llm-d`)** does prefix-aware L7 routing and Prefill-Decode disaggregation across replicas.
"""),
        md_cell("""> **Important Hardware Requirement:** vLLM requires an NVIDIA GPU (CUDA). On Google Colab, select **Runtime → Change runtime type → T4 GPU (Free)** before running!"""),
        code_cell("""import os
import torch
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
assert torch.cuda.is_available(), "vLLM requires a CUDA GPU! In Colab: Runtime -> Change runtime type -> T4 GPU."
print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")"""),
        code_cell("""# Install vLLM and OpenAI SDK (takes ~2-3 minutes on fresh Colab runtime)
!pip -q install vllm openai matplotlib seaborn 'pandas==2.2.3' 'huggingface-hub<2' requests"""),
        md_cell("""## Step 1: vLLM Offline Engine (`LLM` + `SamplingParams`)

Notice the key production flags for T4:
- `dtype="half"` (`float16`, required on Turing T4 since native `bfloat16` requires Ampere A100/L4+)
- `enable_prefix_caching=True` (hash-chained PagedAttention Automatic Prefix Caching)
- `enable_chunked_prefill=True` (prevents long prompts from stalling active decode steps)
- `gpu_memory_utilization=0.80` (allocates 80% of T4 VRAM to weights + Paged KV blocks)
- `enforce_eager=True` (skips CUDA graph capture warmup overhead in quick Colab experiments; set `False` in production for peak small-batch decode speed!)"""),
        code_cell("""from vllm import LLM, SamplingParams
import time

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = LLM(
    model=MODEL_ID,
    dtype="half",
    gpu_memory_utilization=0.80,
    max_model_len=4096,
    enable_prefix_caching=True,
    enable_chunked_prefill=True,
    enforce_eager=True,
)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=64,
)

prompts = [
    "Explain PagedAttention in two concise sentences.",
    "Why does Quantization speed up memory-bandwidth-bound LLM decode?",
    "Compare TTFT and TPOT for streaming chat applications.",
]

t0 = time.perf_counter()
outputs = llm.generate(prompts, sampling_params)
elapsed = time.perf_counter() - t0

total_out_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
print(f"Generated {total_out_toks} tokens across {len(prompts)} prompts in {elapsed:.2f}s ({total_out_toks/elapsed:.1f} tok/s)\\n")
for out in outputs:
    print(f"Prompt : {out.prompt}")
    print(f"Answer : {out.outputs[0].text.strip()}\\n" + "-"*60)"""),
        md_cell("""## Step 2: Live Automatic Prefix Caching (APC) Benchmark

In RAG, coding assistants, and multi-turn agents, requests share a long **system prompt + retrieved documents** (~1,500+ tokens).  
Let's measure the exact **Cold Prefill** latency (first request computing the shared context) vs. **Warm Prefix Cache Hit** latency (subsequent requests reusing the hashed KV blocks)!"""),
        code_cell("""shared_context = (
    "System Architecture Reference: "
    + "vLLM uses PagedAttention with 16-token KV blocks, continuous iteration-level batching, "
      "chunked prefill, and hash-chained automatic prefix caching so shared contexts skip redundant prefill. " * 60
)

queries = [
    f"{shared_context}\\nQuestion 1: What block size is mentioned above?",
    f"{shared_context}\\nQuestion 2: Which scheduling policy prevents decode stalls?",
    f"{shared_context}\\nQuestion 3: How does prefix caching reduce TTFT?",
    f"{shared_context}\\nQuestion 4: Summarize the architecture in 1 sentence.",
]

apc_times_ms = []
for idx, q in enumerate(queries):
    t0 = time.perf_counter()
    _ = llm.generate([q], SamplingParams(temperature=0.0, max_tokens=16))
    dt_ms = (time.perf_counter() - t0) * 1000
    apc_times_ms.append(dt_ms)
    tag = "COLD (computes & caches prefix)" if idx == 0 else "WARM (prefix cache HIT)"
    print(f"Request {idx+1} [{tag}]: {dt_ms:.1f} ms")

speedup = apc_times_ms[0] / (sum(apc_times_ms[1:]) / len(apc_times_ms[1:]))
print(f"\\nAverage Warm Prefix Cache Speedup: {speedup:.2f}x faster!")"""),
        md_cell("""### Free Offline Engine Before Launching the HTTP Server
To avoid holding two copies of the model in our 15 GB T4 GPU, we cleanly release the offline `LLM` object before starting `vllm serve`."""),
        code_cell("""import gc
del llm
gc.collect()
torch.cuda.empty_cache()
print("Released offline engine VRAM.")"""),
        md_cell("""## Step 3: Launch vLLM OpenAI-Compatible Production Server (`vllm serve`)

Now let's run the full production HTTP server (`vllm serve`) with:
- `--enable-prefix-caching`
- `--enable-chunked-prefill`
- `--max-num-batched-tokens 512`
- Prometheus observability on `/metrics` and OpenAI REST endpoints on `/v1/chat/completions`."""),
        code_cell("""import subprocess
import requests

server_cmd = [
    "vllm", "serve", MODEL_ID,
    "--port", "8000",
    "--dtype", "half",
    "--gpu-memory-utilization", "0.80",
    "--max-model-len", "4096",
    "--enable-prefix-caching",
    "--enable-chunked-prefill",
    "--max-num-batched-tokens", "512",
    "--enforce-eager",
]

log_file = open("vllm_server.log", "w")
server_proc = subprocess.Popen(server_cmd, stdout=log_file, stderr=subprocess.STDOUT)

print("Waiting for vLLM OpenAI server to start on http://localhost:8000 ...")
ready = False
for _ in range(90):
    try:
        r = requests.get("http://localhost:8000/health", timeout=2)
        if r.status_code == 200:
            ready = True
            break
    except Exception:
        pass
    time.sleep(2)

assert ready, "vLLM server failed to start! Check vllm_server.log"
print("vLLM Server is LIVE! Models:", requests.get("http://localhost:8000/v1/models").json())"""),
        md_cell("""## Step 4: Streaming Inference via OpenAI SDK + Concurrent Load Sweep

Let's query our local `vllm serve` endpoint using the official `openai` Python client, then run a **concurrent streaming load sweep** (`concurrency = 1, 4, 8, 16`) measuring real **TTFT P50/P95**, **TPOT P50/P95**, and **Aggregate Throughput (tok/s)**, plus scrape live **Prometheus `/metrics`**!"""),
        code_cell("""from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local-dev")

# 1. Single streaming chat completion check
stream = client.chat.completions.create(
    model=MODEL_ID,
    messages=[
        {"role": "system", "content": "You are a helpful AI inference engineer."},
        {"role": "user", "content": "Give 3 bullet points on why disaggregated prefill/decode helps tail latency."},
    ],
    max_tokens=80,
    temperature=0.0,
    stream=True,
)
print("Streaming response: ", end="")
for chunk in stream:
    txt = chunk.choices[0].delta.content
    if txt:
        print(txt, end="", flush=True)
print("\\n")

# 1B. Constrained / Structured JSON Schema Output (XGrammar / Guided Decoding in vLLM)
json_schema = {
    "type": "object",
    "properties": {
        "engine": {"type": "string"},
        "bottleneck": {"type": "string", "enum": ["compute", "memory_bandwidth", "network"]},
        "recommended_batch_size": {"type": "integer"},
    },
    "required": ["engine", "bottleneck", "recommended_batch_size"],
    "additionalProperties": False,
}
structured_resp = client.chat.completions.create(
    model=MODEL_ID,
    messages=[{"role": "user", "content": "Analyze LLM decode at batch size 1 on a T4 GPU using vLLM."}],
    max_tokens=100,
    temperature=0.0,
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "inference_diagnosis", "schema": json_schema, "strict": True},
    },
)
print("Structured JSON Output:", structured_resp.choices[0].message.content)

# 2. Concurrent streaming benchmark helper
def single_stream_call(idx: int):
    t_start = time.perf_counter()
    t_first = None
    tokens = 0
    s = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": "Be concise and technical."},
            {"role": "user", "content": f"[{idx}] Explain continuous batching vs static batching in 3 sentences."},
        ],
        max_tokens=64,
        temperature=0.0,
        stream=True,
    )
    for ch in s:
        if ch.choices and ch.choices[0].delta.content:
            if t_first is None:
                t_first = time.perf_counter()
            tokens += 1
    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t_start) * 1000
    decode_ms = (t_end - (t_first or t_start)) * 1000
    tpot_ms = decode_ms / max(1, tokens - 1) if tokens > 1 else 0.0
    return {"tokens": tokens, "ttft_ms": ttft_ms, "tpot_ms": tpot_ms}

sweep_rows = []
for conc in [1, 4, 8, 16]:
    n_reqs = max(conc, 12)
    t0 = time.perf_counter()
    res = []
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(single_stream_call, i) for i in range(n_reqs)]
        for f in as_completed(futs):
            res.append(f.result())
    wall_s = time.perf_counter() - t0
    tot_tok = sum(r["tokens"] for r in res)
    ttfts = [r["ttft_ms"] for r in res]
    tpots = [r["tpot_ms"] for r in res]
    sweep_rows.append({
        "concurrency": conc,
        "throughput_tok_s": tot_tok / wall_s,
        "ttft_p50_ms": float(np.percentile(ttfts, 50)),
        "ttft_p95_ms": float(np.percentile(ttfts, 95)),
        "tpot_p50_ms": float(np.percentile(tpots, 50)),
        "tpot_p95_ms": float(np.percentile(tpots, 95)),
    })

df_vllm = pd.DataFrame(sweep_rows)
print(df_vllm.round(2).to_string(index=False))"""),
        md_cell("""## Step 5: Inspect Prometheus `/metrics` & Visualize End-to-End Load Results"""),
        code_cell("""# Scrape live Prometheus metrics exposed by vLLM
metrics_text = requests.get("http://localhost:8000/metrics", timeout=5).text
print("Sample vLLM Prometheus Metrics:")
for line in metrics_text.splitlines():
    if line.startswith(("vllm:gpu_cache_usage", "vllm:prefix_cache", "vllm:num_requests")):
        print(" ", line)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].plot(df_vllm["concurrency"], df_vllm["throughput_tok_s"], marker="o", lw=2.5, color="#2563eb")
axes[0].set_title("vLLM Throughput vs Client Concurrency")
axes[0].set_xlabel("Concurrent Clients")
axes[0].set_ylabel("Output Tokens / sec")

axes[1].plot(df_vllm["concurrency"], df_vllm["ttft_p50_ms"], marker="o", label="TTFT P50", color="#10b981", lw=2)
axes[1].plot(df_vllm["concurrency"], df_vllm["ttft_p95_ms"], marker="s", label="TTFT P95", color="#ef4444", lw=2)
axes[1].set_title("vLLM Streaming TTFT (P50 vs P95)")
axes[1].set_xlabel("Concurrent Clients")
axes[1].set_ylabel("TTFT (ms)")
axes[1].legend()

axes[2].bar(["Cold Prefill", "Warm Prefix Cache"], [apc_times_ms[0], float(np.mean(apc_times_ms[1:]))],
            color=["#f59e0b", "#10b981"], width=0.45)
axes[2].set_title("vLLM Automatic Prefix Caching Impact")
axes[2].set_ylabel("Request Latency (ms)")

plt.tight_layout()
plt.show()"""),
        code_cell("""# Cleanly shut down the background vLLM server
server_proc.terminate()
server_proc.wait(timeout=10)
log_file.close()
print("vLLM server shut down cleanly.")"""),
        md_cell("""## Step 6: Unit Economics ($/1M Tokens) & Serving Engine Comparison

Let's convert our **measured vLLM T4 throughput** from Step 4 into real production **Unit Economics** (`$/1M tokens`), and compare **vLLM**, **SGLang (RadixAttention)**, and **TensorRT-LLM** alongside **Marlin W4A16 fused kernels**!"""),
        code_cell("""# Compute live $/1M tokens using your measured peak vLLM throughput on Colab T4
peak_measured_tps = float(df_vllm["throughput_tok_s"].max())
t4_hourly_usd = 0.35   # Typical cloud spot/on-demand T4 price
duty_cycle = 0.65      # Real-world 65% diurnal utilization

effective_tps = peak_measured_tps * duty_cycle
cost_per_1m = (t4_hourly_usd / (effective_tps * 3600.0)) * 1_000_000.0

print(f"Peak Measured vLLM T4 Throughput : {peak_measured_tps:.1f} tok/s")
print(f"Effective Goodput (65% util)     : {effective_tps:.1f} tok/s")
print(f"Estimated Cost on Cloud T4 ($0.35/hr): ${cost_per_1m:.4f} per 1M output tokens ({1_000_000/cost_per_1m:,.0f} tok/$)")"""),
        md_cell("""### Production Serving Engines & Kernel Reference (Part 2 Deep Dive)

| Dimension | vLLM (V1) | SGLang | TensorRT-LLM |
|---|---|---|---|
| **KV Memory Layout** | PagedAttention (fixed 16-tok blocks) | Paged + **RadixAttention** (LRU Radix Tree) | Paged KV + In-Flight Batching |
| **Prefix Caching** | Hash-chained block matching (APC) | Native tree-structured prefix reuse | KV cache reuse |
| **Structured JSON** | XGrammar / Guided decoding | Compressed FSM + Jump-Forward decoding | Guided logit masking |
| **Low-Bit Kernels** | **Marlin** (fused register W4A16), FP8 | FlashInfer + Marlin / FP8 | Cutlass / cuBLASLt fused plugins |

## Step 7: Scaling Beyond 1 GPU — Google Cloud `llm-d` & Disaggregated Serving

When you move from a single Colab T4 to multi-node production (e.g., **Google Cloud GKE Inference Gateway** with **`llm-d`** or **NVIDIA Dynamo**):
1. **Cache-Aware L7 Routing**: Standard round-robin load balancers destroy Prefix Cache hit rates because requests with the same system prompt bounce to random pods. **GKE Inference Gateway's Endpoint Picker** inspects the prompt prefix + each pod's `/metrics` (`vllm:gpu_cache_usage_perc`, queue depth) and routes requests directly to the pod holding the hot KV cache!
2. **Prefill-Decode Disaggregation**: Even with Chunked Prefill, giant 32K-token prefills compete with decode batches. Disaggregated architectures run dedicated **Prefill Workers** (compute-optimized) that transfer computed KV blocks over RDMA/NVLink to dedicated **Decode Workers** (bandwidth-optimized), locking in flat P99 TPOT!
"""),
    ]
    save_notebook(ROOT / "notebooks" / "06_vllm_end_to_end_serving.ipynb", cells, "06 End-to-End vLLM Serving")


if __name__ == "__main__":
    build_nb06()
    print("Generated notebook 06 successfully.")
