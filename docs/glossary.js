"use strict";

/* ============================================================================
   Deep Technical Glossary & Inference Engineering Encyclopedia (40 Concepts)
   Synthesizing: 100-days-of-inference (Philip Kiely), Google Cloud AI Blogs,
   RitOnchain/llm-inference-engineering, Modular LLM Inference Handbook,
   Outcome School, and Eason Huang.
   ============================================================================ */
window.INFERENCE_GLOSSARY = [
  // --- Category: hardware ---
  {
    term: "HBM vs. SRAM (Memory Hierarchy)",
    category: "hardware",
    summary: "GPU High Bandwidth Memory (HBM, 15–80+ GB, ~0.3–3.3 TB/s) stores model weights & KV cache, while on-chip SRAM (~20–50 MB, ~20+ TB/s) feeds Tensor Cores.",
    mechanics: "Every matrix multiply must stream weights from slow off-chip HBM into fast on-chip SRAM registers. Because SRAM is tiny, naive kernels bounce intermediate matrices (like N×N attention scores) back and forth to HBM, creating an I/O wall.",
    bottleneck: "Decode Phase Memory-Bandwidth Wall (Byte:Op ratio).",
    numbers: "Colab T4: 15 GB HBM2 @ 320 GB/s vs. H100: 80 GB HBM3 @ 3.35 TB/s (~10.5x faster decode bandwidth)."
  },
  {
    term: "Arithmetic Intensity & Ridge Point",
    category: "hardware",
    summary: "Arithmetic Intensity = FLOPs executed per Byte transferred from HBM; the Ridge Point = Peak FLOP/s ÷ Memory Bandwidth (Bytes/s).",
    mechanics: "If kernel Arithmetic Intensity < Ridge Point, Tensor Cores sit idle waiting on HBM reads (Memory-Bandwidth Bound). If AI ≥ Ridge Point, execution saturates Tensor Core math units (Compute Bound). For linear layer GEMV at batch=1 in FP16, AI ≈ 1 FLOP/Byte.",
    bottleneck: "Diagnoses whether batching, quantization, or faster compute is needed.",
    numbers: "T4 FP16 Ridge Point: 65 TFLOPS / 320 GB/s ≈ 203 FLOP/B. H100 FP16: 989 TFLOPS / 3.35 TB/s ≈ 295 FLOP/B."
  },
  {
    term: "MFU & MBU (Utilization Metrics)",
    category: "hardware",
    summary: "Model FLOPs Utilization (MFU) measures achieved TFLOP/s vs. hardware peak; Model Bandwidth Utilization (MBU) measures achieved HBM GB/s vs. peak.",
    mechanics: "During Prefill, engineers optimize MFU (>50–70%). During Decode (small batch), MFU is often <5% because the workload is memory-bound—so MBU (= bytes_moved / step_time / peak_bw) is the true efficiency metric.",
    bottleneck: "Distinguishes healthy memory-bound decode from software/Python dispatch overhead.",
    numbers: "Well-tuned decode engines achieve 65–85% MBU; unoptimized Python loops drop below 25% MBU due to kernel launch latency."
  },
  {
    term: "CUDA Graphs & Kernel Launch Overhead",
    category: "hardware",
    summary: "Captures an entire sequence of GPU decode kernels into a single replayable DAG, eliminating per-op CPU Python dispatch latency.",
    mechanics: "At batch=1 on fast GPUs, each small PyTorch linear/RMSNorm op takes ~5–10 µs on GPU, while Python CPU dispatch takes ~15–30 µs—leaving the GPU starved. CUDA Graphs replay the whole forward pass in one driver call (requires static tensor shapes/padded batch buckets).",
    bottleneck: "CPU-bound dispatch overhead during low-batch decode.",
    numbers: "Captures buckets like B={1,2,4,8,16,32}; boosts small-batch throughput by 1.3x–2.0x."
  },
  {
    term: "NVLink / NVSwitch vs. PCIe",
    category: "hardware",
    summary: "High-speed GPU-to-GPU interconnects critical for Tensor Parallelism AllReduce collectives and disaggregated KV cache transfer.",
    mechanics: "PCIe Gen4/5 tops out at ~32–64 GB/s unidirectional per x16 link, making intra-layer AllReduce costly across nodes/GPUs. NVLink (H100: 900 GB/s bidirectional) and NVSwitch enable low-latency sharding across 8+ GPUs.",
    bottleneck: "Inter-GPU collective communication latency in Tensor/Expert Parallelism.",
    numbers: "NVLink 4th Gen = 900 GB/s vs. PCIe Gen4 x16 ≈ 32 GB/s (~28x gap)."
  },
  {
    term: "Triton Kernel Fusion (RMSNorm / SwiGLU / RoPE)",
    category: "hardware",
    summary: "Compiles Python-like GPU block programs into fused PTX kernels that load tensors into SRAM once instead of round-tripping to HBM.",
    mechanics: "Unfused PyTorch RMSNorm launches separate kernels for square, mean, rsqrt, and two multiplications—reading and writing [M, N] to HBM multiple times. Triton tiles whole rows into SRAM registers, executes everything in one pass, and writes the final output once.",
    bottleneck: "HBM bandwidth waste & kernel launch latency on elementwise/norm ops.",
    numbers: "Typically delivers 1.5x–3.0x speedup on RMSNorm / RoPE / residual-add ops."
  },

  // --- Category: execution ---
  {
    term: "Prefill vs. Decode Phases",
    category: "execution",
    summary: "LLM inference splits into parallel prompt ingestion (Prefill, compute-bound) and sequential token generation (Decode, memory-bandwidth-bound).",
    mechanics: "Prefill multiplies [S, D] prompt embeddings against weights in dense GEMMs, filling the initial KV cache and emitting token #1 (TTFT). Decode feeds only [B, 1, D] per step, reading all weights + full KV cache from HBM to generate 1 token per request.",
    bottleneck: "Opposite hardware profiles: Prefill needs FLOPs; Decode needs HBM GB/s & capacity.",
    numbers: "Prefill scales with prompt length; Decode scales with model weight size + active KV cache size."
  },
  {
    term: "TTFT, TPOT/ITL, E2E & Goodput",
    category: "execution",
    summary: "TTFT = time to first token; TPOT/ITL = inter-token delay; Goodput = requests/sec simultaneously meeting all latency SLOs.",
    mechanics: "E2E Latency = TTFT + TPOT × (N_out − 1). Raw throughput (tok/s) can be inflated by huge batch sizes that violate user interactivity. Goodput measures only traffic that stays below both TTFT and TPOT tail-latency thresholds (P95/P99).",
    bottleneck: "Balances user responsiveness against GPU cost-per-million-tokens.",
    numbers: "Interactive chat SLOs typically target TTFT < 500 ms and TPOT < 30–50 ms (~20–33 tok/s per user)."
  },
  {
    term: "MHA vs. MQA vs. GQA vs. MLA",
    category: "execution",
    summary: "Attention variants that trade Query-to-KV head sharing ratio to shrink KV cache footprint without losing model quality.",
    mechanics: "MHA keeps 1 KV head per Q head. MQA shares 1 KV head across all Q heads. GQA groups Q heads (e.g., 4 or 7 Q heads per KV head). DeepSeek MLA projects K/V into a shared low-rank latent vector, compressing KV cache even further.",
    bottleneck: "KV cache HBM capacity & decode attention memory traffic.",
    numbers: "Qwen2.5-0.5B uses 7:1 GQA (14 Q, 2 KV heads); Llama-3-8B uses 4:1 GQA (32 Q, 8 KV heads) -> 4x KV savings."
  },
  {
    term: "FlashAttention (IO-Aware Tiling)",
    category: "execution",
    summary: "Fused attention kernel that tiles Q, K, V blocks into on-chip SRAM with online softmax, eliminating O(N²) HBM reads/writes.",
    mechanics: "Standard attention materializes S = QK^T [B, H, N, N] in HBM before softmax. FlashAttention maintains running row-max m(x) and normalization factor l(x) inside SRAM tiles, writing only final O back to HBM in a single pass.",
    bottleneck: "HBM bandwidth & quadratic O(N²) activation memory at long context.",
    numbers: "Cuts attention HBM memory from O(N²) to O(N) and speeds up long-context prefill by 2x–4x."
  },
  {
    term: "PagedAttention & Fragmentation",
    category: "execution",
    summary: "OS virtual-memory paging applied to KV caches: splits KV tensors into fixed blocks (e.g. 16 tokens) mapped via a per-request Block Table.",
    mechanics: "Contiguous pre-allocation reserves max_seq_len per request, causing massive internal fragmentation (>60–80% wasted VRAM) and external holes. PagedAttention allocates physical blocks on-demand as tokens generate and uses reference counting for Copy-on-Write / Prefix Sharing.",
    bottleneck: "KV cache VRAM exhaustion limiting maximum concurrent batch size.",
    numbers: "Raises KV memory utilization from ~20–38% up to >96%, unlocking 2x–4x larger batch sizes."
  },
  {
    term: "Continuous Batching & Chunked Prefill",
    category: "execution",
    summary: "Iteration-level scheduling swaps finished requests immediately; Chunked Prefill caps prefill tokens per step to protect Decode ITL.",
    mechanics: "Static batching forces short replies to wait for the longest sequence (head-of-line blocking). Continuous batching packs active decode tokens + bounded prefill chunks into a single ragged forward pass up to max_num_batched_tokens.",
    bottleneck: "Head-of-line stalls and prefill-induced P99 ITL spikes.",
    numbers: "2x–6x higher throughput than static batching; chunk sizes of 512–2048 tokens keep decode TPOT smooth."
  },
  {
    term: "Prefix Caching (APC vs. RadixAttention)",
    category: "execution",
    summary: "Reuses already-computed KV cache blocks across requests sharing identical prefixes (system prompts, few-shot examples, RAG chunks).",
    mechanics: "vLLM Automatic Prefix Caching (APC) hashes (parent_hash, block_tokens) per fixed block; SGLang RadixAttention stores prefixes in a dynamic radix tree with LRU eviction. Cache hits skip prefill computation completely for matched blocks.",
    bottleneck: "Redundant prefill compute & high TTFT on long shared contexts.",
    numbers: "Cuts TTFT by 50%–96% on multi-turn agentic & RAG workloads with shared prompts."
  },
  {
    term: "Speculative Decoding (Draft, Medusa, EAGLE)",
    category: "execution",
    summary: "Breaks serial decode by proposing γ candidate tokens cheaply and verifying all γ+1 positions in one parallel Target forward pass.",
    mechanics: "A small draft model (or N-gram prompt lookup, Medusa parallel heads, or EAGLE feature-level head) drafts γ tokens. The target model scores all γ+1 tokens in one Prefill-like pass; with the standard accept/reject rule (draft model, EAGLE) the output distribution is identical to the target model's; Medusa's default typical-acceptance rule is an approximation.",
    bottleneck: "Memory-bandwidth bottleneck of 1-token-per-step decode.",
    numbers: "Achieves 1.8x–3.0x decode speedup on code/structured text when draft acceptance rate α > 0.7."
  },
  {
    term: "Multimodal & Diffusion Inference",
    category: "execution",
    summary: "VLMs inflate Prefill/KV via image patch tokens; Voice demands <300ms turn budgets; Diffusion is compute-bound per denoising step.",
    mechanics: "A 1024×1024 image produces ~1,500+ visual tokens in VLMs, spiking TTFT & KV memory. Diffusion/DiT image/video models process dense spatial latents in parallel across 20–50 steps with Classifier-Free Guidance (2x batch), accelerated via step distillation, FP8, and TeaCache.",
    bottleneck: "VLM KV spikes, Voice TTFT budgets, and Diffusion multi-step compute cost.",
    numbers: "1 HD PDF image ≈ 1,500 tokens -> ~200 MB extra KV cache per request on an 8B model."
  },

  // --- Category: quantization ---
  {
    term: "Weight-Only Quantization (GPTQ, AWQ, NF4)",
    category: "quantization",
    summary: "Compresses weights to 4-bit (W4A16) while keeping activations in FP16, cutting decode HBM weight reads by ~4x.",
    mechanics: "GPTQ uses second-order Hessian inverse error compensation sequentially per column; AWQ protects the ~1% salient weights tied to large activation magnitudes via per-channel scaling; NF4 (QLoRA/bitsandbytes) uses information-theoretically optimal normal-quantile bins.",
    bottleneck: "Decode HBM bandwidth & fitting larger models into single-GPU VRAM.",
    numbers: "Shrinks 7B model from 14 GB (FP16) -> ~4.2 GB (4-bit), fitting comfortably on a 15 GB Colab T4."
  },
  {
    term: "W8A8 & SmoothQuant / FP8",
    category: "quantization",
    summary: "Quantizes BOTH weights and activations (INT8 or FP8) so Tensor Cores execute 2x faster INT8/FP8 matrix multiplications.",
    mechanics: "Activations contain systematic outlier channels that ruin naive INT8 scaling. SmoothQuant mathematically migrates scaling variance from activations into weights (Y = (X/s)(sW)), enabling W8A8 GEMMs. H100/Ada GPUs support native FP8 (E4M3 weights, E5M2 gradients) with minimal accuracy loss.",
    bottleneck: "Compute-bound Prefill & high-batch Decode throughput.",
    numbers: "Doubles Tensor Core peak TFLOPS on Hopper/Ada (e.g., H100 FP8 = 1,979 TFLOPS vs. FP16 = 989 TFLOPS)."
  },
  {
    term: "Marlin Kernel (Fused W4A16 Dequantization)",
    category: "quantization",
    summary: "High-throughput CUDA kernel that unpacks 4-bit weights and dequantizes them on-the-fly inside GPU registers during Tensor Core MMA.",
    mechanics: "Naive W4A16 first dequantizes INT4 weights into a full FP16 tensor in HBM before calling cuBLAS—moving 4x more bytes and running slower than FP16. Marlin packs weights with layout reordering, loads INT4 into SRAM/registers asynchronously (cp.async), and dequantizes right before Tensor Core mma.sync.",
    bottleneck: "Dequantization memory-traffic overhead in weight-only 4-bit inference.",
    numbers: "Delivers ~3.8x decode speedup over FP16 up to batch sizes ~16–32 on NVIDIA Ampere/Hopper."
  },
  {
    term: "KV Cache Compression (FP8/INT8 & Eviction)",
    category: "quantization",
    summary: "Quantizes stored Key/Value tensors or evicts low-attention tokens (H2O / StreamingLLM) to prevent KV OOM at long context.",
    mechanics: "Per-tensor or per-head dynamic FP8/INT8 scaling cuts KV cache VRAM by 2x with <0.5% perplexity change. Eviction methods keep 'attention sink' initial tokens + recent sliding window (StreamingLLM) or Heavy-Hitter tokens (H2O).",
    bottleneck: "Long-context (32K–128K) & high-concurrency KV cache VRAM ceiling.",
    numbers: "2x concurrency capacity at identical VRAM budget with FP8/INT8 KV cache."
  },
  {
    term: "Model Formats (Safetensors, GGUF, ONNX, TensorRT)",
    category: "quantization",
    summary: "Serialization formats trading off security, zero-copy loading, cross-platform portability, and hardware-specific kernel fusion.",
    mechanics: "Safetensors replaces unsafe Python pickle .bin with a JSON header + raw tensors supporting zero-copy mmap. GGUF bundles metadata + K-quants for llama.cpp CPU/hybrid. ONNX provides framework-neutral graph IR. TensorRT-LLM compiles hardware-specific fused .engine binaries.",
    bottleneck: "Cold start load times, pickle security CVEs, and hardware kernel efficiency.",
    numbers: "Safetensors mmap load is often 2x–10x faster than legacy torch.load() pickle deserialization."
  },
  {
    term: "Quantization Quality Evals (Perplexity & KL-Div)",
    category: "quantization",
    summary: "Quantitative regression guardrails verifying that INT4/FP8/INT8-KV compression does not corrupt output logits or reasoning accuracy.",
    mechanics: "Perplexity = exp(mean NLL cross-entropy) measures sequence prediction fluency; Logit KL-Divergence KL(P_fp16 || P_quant) detects distribution drift at every token position even before greedy argmax flips. Always paired with task evals (GSM8K, HumanEval, JSON tool-call accuracy).",
    bottleneck: "Silent quality degradation (broken JSON schemas or math hallucinations) after aggressive quantization.",
    numbers: "Healthy W4A16 AWQ/GPTQ targets ΔPerplexity < 0.1–0.3 and mean KL-Div < 0.02."
  },

  // --- Category: parallelism ---
  {
    term: "Tensor Parallelism (TP)",
    category: "parallelism",
    summary: "Splits individual weight matrices (ColumnParallel -> RowParallel) across GPUs within a layer, cutting both VRAM and single-request latency.",
    mechanics: "Following Megatron-LM: Attention QKV and MLP Gate/Up projections split column-wise; O_proj and Down_proj split row-wise, followed by an AllReduce across GPUs twice per transformer layer. Requires fast NVLink.",
    bottleneck: "Single-GPU VRAM capacity AND single-request TPOT latency.",
    numbers: "TP=8 on 70B FP16 drops per-GPU weights from 140 GB -> 17.5 GB, but adds 2×L AllReduces per token."
  },
  {
    term: "Pipeline Parallelism (PP)",
    category: "parallelism",
    summary: "Assigns contiguous groups of layers to sequential GPUs (Stage 0 -> Stage 1 -> ...), trading lower interconnect needs for pipeline bubbles.",
    mechanics: "Only hidden-state activations [B, S, D] cross GPU boundaries via point-to-point Send/Recv once per stage (works over slower PCIe/Ethernet across nodes). However, single-request latency doesn't drop unless micro-batches fill the pipeline.",
    bottleneck: "Multi-node capacity scaling without NVLink.",
    numbers: "1F1B / micro-batch scheduling minimizes idle pipeline bubble fraction = (PP - 1) / (M + PP - 1)."
  },
  {
    term: "Expert Parallelism (EP) & MoE Routing",
    category: "parallelism",
    summary: "For Mixture-of-Experts (DeepSeek-V3, Mixtral), places distinct MLP experts on separate GPUs and routes tokens via All-to-All dispatch.",
    mechanics: "Only Top-K experts activate per token (sparse compute, dense memory). Gate router sends token hidden states to target expert GPUs via All-to-All communication, computes sparse GEMMs, and returns results via second All-to-All.",
    bottleneck: "Load imbalance across experts & All-to-All tail latency.",
    numbers: "DeepSeek-V3: 671B total params, only 37B active per token -> requires large EP/TP clusters for memory."
  },
  {
    term: "MoE Memory-vs-Compute Trap",
    category: "parallelism",
    summary: "Sparse Mixture-of-Experts models run few FLOPs per token (Top-K experts) yet require ALL experts resident in GPU HBM simultaneously.",
    mechanics: "DeepSeek-V3 activates 37B params per token (fast Prefill), but all 671B weights must fit in HBM. Across GPUs, Expert Parallelism (EP) shards experts and uses All-to-All dispatch; skewed router traffic creates straggler GPUs unless auxiliary-loss-free balancing & shared experts are used.",
    bottleneck: "HBM capacity ceiling + All-to-All tail latency from imbalanced expert routing.",
    numbers: "DeepSeek-V3 sparsity ratio = 671B / 37B ≈ 18.1x total-to-active parameters."
  },
  {
    term: "Data Parallelism (DP) & Sequence Parallelism",
    category: "parallelism",
    summary: "DP replicates independent model instances for linear throughput scaling; Sequence/Context Parallelism (Ring Attention) shards ultra-long prompts.",
    mechanics: "Once a model fits on TP=N, scale out horizontally using DP replicas behind a smart L7 router rather than pushing TP past NVLink domain boundaries. Ring Attention shards 100K+ token KV blocks across GPUs in a ring.",
    bottleneck: "Aggregate cluster throughput (DP) and 100K–1M context prefill memory (SP).",
    numbers: "Zero cross-replica communication overhead for DP -> ideal horizontal scaling."
  },
  {
    term: "NCCL Collectives (AllReduce, AllGather, All-to-All)",
    category: "parallelism",
    summary: "Multi-GPU communication primitives whose bandwidth & latency dictate Tensor, Sequence, and Expert Parallelism scaling limits.",
    mechanics: "Ring/Tree AllReduce (used twice per layer in TP) transfers 2×(N−1)/N × data_bytes across N GPUs. ReduceScatter + AllGather split AllReduce for Sequence Parallelism over LayerNorm/Dropout. All-to-All routes sparse tokens to MoE experts.",
    bottleneck: "Inter-GPU synchronization latency per generated token.",
    numbers: "At batch=1, AllReduce latency (~10–25 µs on NVLink) dominates small-tensor TP overhead."
  },

  // --- Category: engines ---
  {
    term: "vLLM (PagedAttention + V1 Engine)",
    category: "engines",
    summary: "Industry-standard open-source serving engine featuring PagedAttention, Continuous Batching, Chunked Prefill, and Automatic Prefix Caching.",
    mechanics: "Separates AsyncLLMEngine frontend (tokenization, HTTP/OpenAI server, Prometheus metrics) from GPU Worker processes executing FlashAttention / FlashInfer paged kernels and CUDA Graphs.",
    bottleneck: "Production multi-tenant throughput & KV VRAM efficiency.",
    numbers: "Exposes /v1/chat/completions and /metrics (vllm:gpu_cache_usage_perc, vllm:time_to_first_token_seconds)."
  },
  {
    term: "vLLM V0 vs. V1 Engine Architecture",
    category: "engines",
    summary: "vLLM V1 eliminates Python scheduler overhead with zero-copy IPC, persistent worker loops, and unified chunked-prefill-first scheduling.",
    mechanics: "Legacy vLLM V0 ran tokenization, HTTP, and scheduling in a shared Python loop that bottlenecked CPU dispatch on fast GPUs. V1 isolates the EngineCore in a dedicated process using ZeroMQ + shared-memory IPC, enables Chunked Prefill & Prefix Caching by default, and supports overlap scheduling.",
    bottleneck: "CPU-side Python scheduling overhead saturating before the GPU on small models or fast H100/B200s.",
    numbers: "Up to 1.7x higher throughput than vLLM V0 on high-QPS workloads."
  },
  {
    term: "SGLang (RadixAttention + Zero-Overhead)",
    category: "engines",
    summary: "High-performance runtime built around RadixAttention (tree-based KV cache reuse) and compressed FSM structured-output decoding.",
    mechanics: "Maintains a radix tree over token sequences so multi-turn chats, tree-of-thought branching, and agent tool schemas share prefixes automatically, paired with overlap CPU/GPU scheduling and jump-forward constrained JSON decoding.",
    bottleneck: "Structured JSON decoding overhead & complex branching agent prefix reuse.",
    numbers: "Constrained JSON decoding via compressed FSM avoids per-token mask overhead."
  },
  {
    term: "TensorRT-LLM (Compiled NVIDIA Runtime)",
    category: "engines",
    summary: "NVIDIA's C++/CUDA compiler and runtime that builds hardware-specific fused TensorRT engines with in-flight batching.",
    mechanics: "Fuses RMSNorm + QKV GEMM + RoPE + Quantization dequant steps into custom Cutlass/cuBLASLt/FlashAttention plugins compiled specifically for target SM architecture (T4 sm_75, A100 sm_80, H100 sm_90).",
    bottleneck: "Maximum single-GPU & NVLink cluster raw kernel efficiency.",
    numbers: "Requires offline engine compilation per GPU/TP/max-batch config, trading flexibility for peak hardware efficiency."
  },
  {
    term: "XGrammar / Jump-Forward Constrained Decoding",
    category: "engines",
    summary: "Enforces JSON schemas or regex grammars with near-zero per-token latency by precomputing context-free grammar masks and jumping deterministic tokens.",
    mechanics: "Naive regex masking scans all 128K vocab tokens on CPU every decode step (wrecking TPOT). XGrammar splits tokens into context-independent (precomputed bitmasks) vs. context-dependent, while SGLang jump-forward skips deterministic JSON syntax keys in a single forward pass.",
    bottleneck: "CPU logit-masking overhead in structured agent/tool JSON generation.",
    numbers: "Reduces per-token grammar overhead from ~5–15 ms down to <40 µs."
  },
  {
    term: "KV Preemption & Swapping",
    category: "engines",
    summary: "Emergency eviction of an in-flight request's KV cache blocks (recompute or swap to CPU DRAM) when GPU KV blocks hit 100%.",
    mechanics: "When continuous batching admits too many concurrent requests and long outputs exhaust the PagedKV pool, the scheduler must preempt lower-priority requests—either discarding KV blocks (forcing later recomputation) or swapping blocks over PCIe to host RAM.",
    bottleneck: "Sudden P99 TTFT/TPOT spikes and throughput collapse under VRAM exhaustion.",
    numbers: "Production alert rule: vllm:num_preemptions_total > 0 indicates over-admission or undersized KV pool."
  },

  // --- Category: cloud ---
  {
    term: "Efficient Frontier of LLM Inference",
    category: "cloud",
    summary: "Pareto boundary balancing interactivity (TTFT/TPOT), throughput, and hardware spend via 5 coordinated serving optimizations.",
    mechanics: "Google Cloud's Efficient Frontier framework combines: (1) Semantic routing across model tiers, (2) Prefill-Decode disaggregation, (3) FP8/INT4 quantization, (4) Context/prefix-aware routing, and (5) Speculative decoding to maximize Goodput per dollar.",
    bottleneck: "Sub-optimal Pareto operating points where latency or cost degrades without proportional gain.",
    numbers: "Coordinating cache-aware routing + disaggregation raises cluster throughput up to ~60% while protecting P99 SLOs."
  },
  {
    term: "Semantic Routing Across Model Tiers",
    category: "cloud",
    summary: "Routes simple prompts to fast, low-cost small models (0.5B–8B) and reserves large frontier models (70B+) for complex reasoning.",
    mechanics: "An L7 AI gateway or lightweight classifier scores incoming query complexity, tool-use intent, or latency SLA before selecting the target InferencePool—slashing average $/1M tokens while reducing P50 E2E latency.",
    bottleneck: "Over-provisioning frontier-scale GPUs for trivial classification, summarization, or FAQ queries.",
    numbers: "Offloading 50–70% of simple traffic to 8B models cuts fleet GPU cost by 3x–5x."
  },
  {
    term: "Prefill-Decode Disaggregation (llm-d / Dynamo)",
    category: "cloud",
    summary: "Splits Prefill and Decode onto separate GPU pools connected via fast KV transfer (RDMA/NVLink), eliminating cross-phase interference.",
    mechanics: "Even with Chunked Prefill, heavy 32K prefills slow down concurrent decode batches. Disaggregated engines (Splitwise, DistServe, Google llm-d, NVIDIA Dynamo) run compute-heavy Prefill nodes that stream computed KV blocks over NIXL/RDMA/GPUDirect to bandwidth-optimized Decode nodes.",
    bottleneck: "P99 TPOT tail latency jitter under mixed long-prompt + streaming workloads.",
    numbers: "Google Cloud & llm-d architectures decouple Prefill/Decode autoscaling independently."
  },
  {
    term: "Cache-Aware Routing (GKE Inference Gateway)",
    category: "cloud",
    summary: "Layer-7 AI gateway that inspects prompt prefixes and live pod KV/queue metrics instead of blind round-robin load balancing.",
    mechanics: "Google Cloud GKE Inference Gateway + llm-d Endpoint Picker hashes incoming prompt prefixes and scrapes real-time vLLM/SGLang Prometheus metrics (KV cache usage, waiting queue) to route requests to the replica already caching that prefix.",
    bottleneck: "Cross-replica prefix cache misses & uneven GPU queue buildup.",
    numbers: "Google Cloud benchmarks show 35%–96% TTFT reduction on shared-prefix workloads vs. round-robin."
  },
  {
    term: "Cold Start Optimization & Inference Autoscaling",
    category: "cloud",
    summary: "Minimizing pod startup (container + weight streaming + CUDA graph capture) and scaling on KV utilization & queue depth—not CPU%.",
    mechanics: "Traditional K8s HPA scales on CPU/RAM, which stays flat during GPU inference. Production autoscalers watch vllm:num_requests_waiting and vllm:kv_cache_usage_perc, while using parallel Safetensors streaming (Run:ai Streamer / GCS Fuse) to slash weight download time.",
    bottleneck: "Traffic spike latency cliffs & scale-from-zero delays.",
    numbers: "Target cold start <15–30s via pre-warmed container images + parallel weight streaming."
  },
  {
    term: "Queuing Theory & Admission Control (Little's Law)",
    category: "cloud",
    summary: "L = λ × W links concurrent in-flight requests (L), arrival rate (λ), and latency (W)—governing KV preemption and tail latency.",
    mechanics: "When arrival rate λ exceeds service capacity, queues grow unboundedly and KV blocks exhaust—forcing engines to preempt/swap requests (thrashing TTFT & TPOT). Production admission control caps queue depth and sheds/reroutes excess load.",
    bottleneck: "Cascading latency collapse & KV preemption thrashing under traffic bursts.",
    numbers: "Keeping KV cache occupancy <85–90% prevents preemption storms and preserves P99 SLOs."
  },
  {
    term: "Open-Loop vs. Closed-Loop Benchmarking",
    category: "cloud",
    summary: "Closed-loop keeps N concurrent workers waiting on responses (hiding queue collapse); open-loop fires Poisson arrivals at rate λ.",
    mechanics: "In closed-loop testing, if latency doubles, request arrival rate automatically slows down—masking real production failures. Open-loop load generators emit requests on independent timestamps (Poisson/bursty) to reveal true P99 queuing cliffs under Little's Law.",
    bottleneck: "Misleading benchmark numbers that pass in dev but collapse under real user bursts.",
    numbers: "Keep steady-state server utilization ρ <= 75–85% to absorb bursty open-loop variance."
  },
  {
    term: "Unit Economics ($/1M Tokens & Goodput Density)",
    category: "cloud",
    summary: "Translates GPU hourly spend ($/hr), achieved Goodput (tok/s), and diurnal utilization into exact $/1M input & output tokens.",
    mechanics: "$/1M_tok = (GPU_$/hr × Num_GPUs) ÷ (Goodput_tok/s × Duty_Cycle × 3600) × 1,000,000. Quantization, PagedAttention, and Prefix Caching directly multiply Goodput per dollar—lowering GPU count needed for a given traffic SLO.",
    bottleneck: "Unsustainable inference cloud spend when scaling from prototype to millions of users.",
    numbers: "Boosting Goodput 2x at identical hardware cost cuts $/1M tokens directly in half."
  }
];
