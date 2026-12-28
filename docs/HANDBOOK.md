# LLM Inference Engineering Deep Technical Handbook

A concise, mathematically grounded reference synthesizing **GPU Physics**, **Part 2 Serving Engines (vLLM / SGLang / TensorRT-LLM)**, **Quantization & Marlin Kernels**, **Multi-GPU Parallelism & NCCL Collectives**, **Google Cloud `llm-d` & Disaggregated Serving**, and **Unit Economics**.

---

## 1. Inference Physics & The Roofline Model

Every GPU has two physical ceilings:
- **Peak Compute** $C_{\text{peak}}$ (`FLOP/s`, e.g., T4 FP16 = `65 TFLOPS`, H100 FP16 = `989 TFLOPS`)
- **HBM Memory Bandwidth** $B_{\text{HBM}}$ (`Bytes/s`, e.g., T4 = `320 GB/s`, H100 = `3.35 TB/s`)

The **Ridge Point** is the minimum **Arithmetic Intensity** ($I = \text{FLOPs} / \text{Bytes}$) required to saturate Tensor Cores:

$$I_{\text{ridge}} = \frac{C_{\text{peak}}}{B_{\text{HBM}}}$$

- **Prefill** processes $S$ prompt tokens in parallel: $I_{\text{prefill}} \approx S \gg I_{\text{ridge}}$ → **Compute-Bound** (optimize **MFU**).
- **Decode** generates 1 token per request per step across batch size $B$: $I_{\text{decode}} \approx \frac{2 B}{\text{bytes\_per\_weight}} \ll I_{\text{ridge}}$ → **Memory-Bandwidth-Bound** (optimize **MBU**).

---

## 2. Part 2: Serving Engines Internals (`vLLM` vs `SGLang` vs `TensorRT-LLM`)

| Component | vLLM (V1) | SGLang | TensorRT-LLM |
|---|---|---|---|
| **KV Allocation** | PagedAttention (16-token physical blocks + block table) | Paged KV + **RadixAttention** (LRU Radix Tree) | Paged KV + In-Flight Batching |
| **Prefix Reuse** | Hash-chained Automatic Prefix Caching (APC) | Native radix-tree prefix matching | KV cache reuse |
| **Scheduler** | ZeroMQ EngineCore + Chunked Prefill (`max_num_batched_tokens`) | Zero-overhead CPU/GPU overlap scheduler | C++ In-Flight Batching runtime |
| **Constrained Output** | XGrammar / Outlines | Compressed FSM + Jump-Forward decoding | Guided decoding |
| **Kernel Stack** | FlashAttention / FlashInfer + **Marlin** + CUDA Graphs | FlashInfer + Triton / Marlin + CUDA Graphs | Ahead-of-Time (AOT) Cutlass / cuBLASLt fused plugins |

### Why PagedAttention Eliminates Fragmentation
Contiguous pre-allocation reserves `max_seq_len` per request, wasting 60–80% of KV VRAM to internal fragmentation and leaving external memory holes. PagedAttention splits KV tensors into fixed-size blocks (`block_size = 16`) allocated on demand via virtual-to-physical block tables, enabling >96% VRAM utilization and zero-copy prefix sharing via reference counting.

---

## 3. Quantization & Fused Kernels (Marlin, AWQ, GPTQ, SmoothQuant, FP8)

- **Why Naive W4A16 Fails:** Dequantizing INT4 weights into a full FP16 tensor in HBM before calling cuBLAS reads INT4 + writes FP16 + reads FP16—moving *more* HBM bytes than native FP16.
- **Marlin (Fused Register Dequantization):** Reorders 4-bit weights offline, loads packed weights asynchronously (`cp.async`) into shared memory/registers, and unpacks + rescales into FP16 inside Tensor Core MMA instructions—yielding ~3.8× decode speedup at small/medium batches.
- **SmoothQuant (W8A8):** Migrates systematic activation outlier channels into weights ($Y = (X \cdot \text{diag}(s)^{-1})(\text{diag}(s) W)$) so both activations and weights quantize cleanly to INT8/FP8.

---

## 4. Distributed Parallelism & NCCL Collectives

| Strategy | What Is Sharded | Inter-GPU Collective | Interconnect Requirement |
|---|---|---|---|
| **Tensor Parallelism (TP)** | Intra-layer QKV/MLP weights + KV heads | `2 × L` **AllReduce** per generated token | **NVLink / NVSwitch** (intra-node) |
| **Pipeline Parallelism (PP)** | Contiguous groups of layers across stages | P2P `Send` / `Recv` per stage boundary | PCIe / Ethernet (watch pipeline bubbles) |
| **Expert Parallelism (EP)** | Distinct MoE experts across GPUs | **All-to-All** token dispatch & combine | High-bisection NVLink / InfiniBand |
| **Data Parallelism (DP)** | Full model replicas behind L7 router | None during forward pass | Standard network + Cache-Aware Router |

---

## 5. Queuing Theory, Google Cloud `llm-d`, & Unit Economics

- **Little's Law ($L = \lambda W$):** When arrival rate $\lambda$ pushes active KV blocks above ~90%, engines preempt requests—causing cascading tail-latency collapse. Admission control and `vllm:num_requests_waiting` autoscaling protect P99 SLOs.
- **GKE Inference Gateway (`llm-d`) & Disaggregation:** Prefix-aware L7 routing directs requests to pods with hot KV blocks (cutting TTFT by 35%–96%), while Prefill-Decode disaggregation separates compute-bound prefill pools from bandwidth-bound decode pools over RDMA/NVLink.
- **Unit Economics Formula:**
  $$\text{Cost per 1M Tokens} = \frac{\text{GPU Hourly Price} \times N_{\text{GPUs}}}{\text{Goodput (tok/s)} \times \text{Duty Cycle} \times 3600} \times 10^6$$

---

## 6. Custom Triton Kernels & Quality Regression Evals

- **Triton Kernel Fusion:** Unfused PyTorch RMSNorm/RoPE/SwiGLU ops perform multiple HBM read/write round-trips. A `@triton.jit` fused kernel loads the tensor slice into SRAM once, computes normalization/activation in registers, and writes back once (1.5×–3.0× speedup).
- **Quality Guardrails:** Never deploy quantization without checking:
  - **Perplexity Delta ($\Delta \text{PPL}$):** $\text{PPL} = \exp(\text{mean NLL})$
  - **Logit KL-Divergence:** $\text{KL}(P_{\text{ref}} \| P_{\text{quant}}) < 0.02$ across representative prompts + JSON tool-calling accuracy.

---

## 7. Mixture-of-Experts (MoE), Multimodal & SRE Incident Playbooks

- **MoE Memory-vs-Compute Trap:** Sparse MoE activates only Top-K experts per token (low Prefill/Decode FLOPs), but **all experts must remain resident in HBM**. Across GPUs, **Expert Parallelism (EP)** requires balanced routing to avoid `All-to-All` stragglers.
- **Multimodal & Diffusion:** VLMs add ~1,000–2,500 vision patch tokens per HD image (spiking TTFT & KV memory); real-time Voice targets `<300ms` end-to-end; Diffusion/DiT is compute-bound across 20–50 denoising steps with 2× CFG batching (optimized via step distillation, FP8, and TeaCache).
- **Incident Playbook Quick Reference:**
  - `vllm:num_preemptions_total > 0` → KV pool exhausted; lower `max_num_seqs` or enable FP8 KV cache + admission control.
  - `P99 TPOT spike` → enable Chunked Prefill or Prefill-Decode Disaggregation.
  - `prefix_cache_hits` drop → replace round-robin with prefix-aware L7 routing (`llm-d`).

---

## 8. Visual Architecture Diagrams & Worked Examples

### End-to-End Disaggregated Serving Architecture

```mermaid
flowchart LR
    C["Client (OpenAI SSE)"] --> GW["GKE Inference Gateway / llm-d\n(Prefix-Hash + /metrics Routing)"]
    GW --> PF["Prefill Pool (Compute GPUs)\nChunked Prefill + FlashAttention"]
    PF -->|"RDMA / NVLink KV Transfer"| DC["Decode Pool (Bandwidth GPUs)\nPagedKV + Marlin W4A16 + CUDA Graph"]
    DC -->|"Token Stream"| C
    PF -.-> PROM["Prometheus /metrics\n(KV% • Preemptions • TTFT/TPOT)"]
    DC -.-> PROM
```

### Continuous Batching + PagedAttention Iteration Loop

```mermaid
sequenceDiagram
    participant Q as Waiting Queue
    participant S as Continuous Scheduler
    participant KV as PagedKVPool (16-tok blocks)
    participant GPU as GPU Worker

    Q->>S: New Request arrives (256 tokens)
    S->>KV: Check PrefixCache hash -> 192 tokens HIT!
    KV-->>S: Retain shared blocks [#0..#11], allocate 1 new block [#12]
    S->>GPU: Pack 64 remaining prefill tokens + active decodes (1 ragged batch)
    GPU-->>S: Emit Token #1 (TTFT) + 1 token per active decode
    Note over S,KV: Finished requests free physical blocks immediately on EOS
```

### Worked Example: Sizing a 70B Model on Cloud GPUs
- **Target:** `Llama-3-70B` (80 layers, 64 Q heads, **8 KV heads** via 8:1 GQA, `head_dim=128`) serving **32 concurrent users** at **4,096 context** in **FP8 (1 byte/elem)**:
  1. **Model Weights:** $70 \times 10^9 \times 1\text{ B} = \mathbf{70\text{ GB}}$
  2. **KV Cache:** $2 \times 80 \times 8 \times 128 \times 4096 \times 32 \times 1\text{ B} \approx \mathbf{21.5\text{ GB}}$
  3. **Total VRAM Needed:** $70 + 21.5 + 3\text{ GB activations} \approx \mathbf{94.5\text{ GB}}$ → fits cleanly on **2× H100 (80GB)** with `TP=2` (~47 GB/GPU) or **1× H200 (141GB)**!


