"use strict";

/* ============================================================================
   Chapter-Embedded Interactive Widgets (Home + Pages 01..07)
   ============================================================================ */
(function () {
  /* Reusable Knowledge-Check Quiz Hydrator */
  function initQuizzes() {
    document.querySelectorAll("[data-quiz]").forEach((box) => {
      const correctIdx = Number(box.getAttribute("data-answer"));
      const explain = box.getAttribute("data-explain") || "";
      const feedback = box.querySelector(".quiz-feedback");
      const opts = Array.from(box.querySelectorAll(".quiz-opt"));
      opts.forEach((btn, idx) => {
        btn.addEventListener("click", () => {
          opts.forEach((o, i) => {
            o.classList.remove("correct", "wrong");
            if (i === correctIdx) o.classList.add("correct");
          });
          if (idx !== correctIdx) btn.classList.add("wrong");
          if (feedback) {
            feedback.innerHTML =
              (idx === correctIdx
                ? `<strong style="color:var(--accent-2);">Correct!</strong> `
                : `<strong style="color:var(--danger);">Not quite.</strong> `) + explain;
          }
        });
      });
    });
  }

  /* Home Page: Interactive Architecture Node Inspector + Reference Filter */
  function initHomeInteractive() {
    const nodeBtns = document.getElementById("arch-node-buttons");
    const nodeDetail = document.getElementById("arch-node-detail");
    if (nodeBtns && nodeDetail) {
      const NODES = [
        {
          label: "1. Gateway & llm-d",
          step: "Chapter 06 • Google Cloud llm-d",
          summary: "Prefix-aware L7 Endpoint Picker hashes incoming system prompts and scrapes live Prometheus /metrics (KV% & waiting queue) to route requests to the pod that already holds their prefix in its KV cache, which lowers time to first token for prefix-heavy traffic.",
          files: "pages/06-serving-engines-and-cloud.html • src/vllm_e2e_client.py",
        },
        {
          label: "2. Continuous Scheduler",
          step: "Chapters 02 & 05 • ContinuousScheduler",
          summary: "Prioritizes 1 decode token per active user before slicing remaining max_num_batched_tokens into prefill chunks. Immediately evicts finished EOS slots with zero padding waste.",
          files: "src/mini_engine.py (ContinuousScheduler.step_plan) • NB 05",
        },
        {
          label: "3. PagedKVPool + APC",
          step: "Chapters 04 & 05 • PagedAttention",
          summary: "Replaces contiguous max_seq_len buffers with 16-token physical blocks mapped via per-request block_table and SHA-256 hash-chained PrefixCacheManager reference counts.",
          files: "src/mini_engine.py (PagedKVPool, PrefixCacheManager) • NB 05",
        },
        {
          label: "4. GPU Kernels (Flash + Marlin + Triton)",
          step: "Chapters 03, 04 & 07 • Hardware Execution",
          summary: "Fuses RMSNorm/RoPE in @triton.jit SRAM passes, streams W4A16 weights into Tensor Core registers via Marlin, tiles attention via FlashAttention O(N), and replays decode with CUDA Graphs.",
          files: "NB 03, NB 04, NB 07",
        },
        {
          label: "5. Observability & Economics",
          step: "Chapters 02 & 07 • SRE & $/1M Tokens",
          summary: "Streams SSE chunks to measure real TTFT/TPOT Goodput, monitors vllm:num_preemptions_total, and converts Goodput into $/1M tokens across TP/PP/EP/DP clusters.",
          files: "src/unit_economics.py • src/parallelism_calc.py • src/moe_and_evals.py",
        },
      ];
      const render = (i) => {
        nodeBtns.querySelectorAll("button").forEach((b, idx) => b.classList.toggle("active", idx === i));
        const n = NODES[i];
        nodeDetail.innerHTML = `
          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem;">
            <strong style="color:var(--heading);">${n.label}</strong>
            <span class="pill green">${n.step}</span>
          </div>
          <p style="margin-bottom:0.5rem;">${n.summary}</p>
          <div class="formula-box" style="margin:0;">Mapped Code &amp; Docs: ${n.files}</div>
        `;
      };
      NODES.forEach((n, i) => {
        const b = document.createElement("button");
        b.className = "btn small" + (i === 0 ? " active" : "");
        b.textContent = n.label;
        b.addEventListener("click", () => render(i));
        nodeBtns.appendChild(b);
      });
      render(0);
    }

    const refFilter = document.getElementById("ref-filter-row");
    const refCards = document.querySelectorAll("#ref-library .ref-card");
    if (refFilter && refCards.length) {
      refFilter.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          const topic = btn.getAttribute("data-topic");
          refFilter.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          refCards.forEach((c) => {
            const ok = topic === "all" || (c.getAttribute("data-topics") || "").includes(topic);
            c.style.display = ok ? "flex" : "none";
          });
        });
      });
    }
  }

  /* Page 02: Open-Loop Poisson Queuing & Little's Law Calculator */
  function initPage02Queue() {
    const rhoEl = document.getElementById("p2-rho");
    const muEl = document.getElementById("p2-mu");
    if (!rhoEl || !muEl) return;
    const update = () => {
      const rho = Number(rhoEl.value) / 100;
      const mu = Number(muEl.value);
      const lambda = rho * mu;
      const serviceMs = 1000 / mu;
      const waitMs = rho >= 0.99 ? 9999 : serviceMs * (rho / (1 - rho));
      const p99Ms = waitMs * 3.2 + (rho > 0.88 ? 420 : 40);
      const inflight = lambda * ((serviceMs + waitMs) / 1000);

      document.getElementById("p2-rho-val").textContent = `${rho.toFixed(2)}`;
      document.getElementById("p2-mu-val").textContent = `${mu} req/s`;
      document.getElementById("p2-lambda").textContent = `${lambda.toFixed(1)} req/s`;
      document.getElementById("p2-wait").textContent = `${waitMs.toFixed(1)} ms`;
      document.getElementById("p2-wait").className = "val " + (rho < 0.75 ? "good" : rho < 0.9 ? "warn" : "bad");
      document.getElementById("p2-p99").textContent = `${p99Ms.toFixed(0)} ms`;
      document.getElementById("p2-p99").className = "val " + (rho < 0.75 ? "good" : rho < 0.9 ? "warn" : "bad");
      document.getElementById("p2-inflight").textContent = `${inflight.toFixed(1)} reqs`;
    };
    [rhoEl, muEl].forEach((el) => el.addEventListener("input", update));
    update();
  }

  /* Page 03: Safetensors Binary Layout Inspector & Format Decision Matrix */
  function initPage03Formats() {
    const segBtns = document.querySelectorAll("#st-byte-map .byte-seg");
    const segOut = document.getElementById("st-byte-detail");
    if (segBtns.length && segOut) {
      const INFO = {
        len: {
          title: "Bytes [0 .. 8): 64-bit Little-Endian Header Length (N)",
          body: "struct.unpack('<Q', f.read(8))[0] reads an unsigned 64-bit integer N. It is just a number: nothing in the file is executed when it is loaded, unlike a pickle.",
        },
        json: {
          title: "Bytes [8 .. 8+N): UTF-8 JSON Tensor Directory",
          body: 'Maps every tensor name (e.g., "model.layers.0.mlp.gate_proj.weight") to {"dtype": "BF16", "shape": [4864, 896], "data_offsets": [start, end]}. Lets safe_open() slice a single layer without reading the whole file!',
        },
        buf: {
          title: "Bytes [8+N .. EOF): Raw Aligned Tensor Payloads (mmap)",
          body: "Contiguous little-endian weight buffers aligned for zero-copy POSIX mmap(). The OS maps pages of the file directly into memory, so tensors are available without first copying the whole file, which shortens cold starts compared with unpickling a .bin file.",
        },
      };
      const show = (k) => {
        segBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-seg") === k));
        segOut.innerHTML = `<strong style="color:var(--heading);">${INFO[k].title}</strong><p style="margin-top:0.35rem;margin-bottom:0;">${INFO[k].body}</p>`;
      };
      segBtns.forEach((b) => b.addEventListener("click", () => show(b.getAttribute("data-seg"))));
      show("len");
    }
  }

  /* Page 04: FlashAttention IO Complexity & Speculative Decoding Speedup */
  function initPage04SpecDec() {
    const gammaEl = document.getElementById("sd-gamma");
    const alphaEl = document.getElementById("sd-alpha");
    const costEl = document.getElementById("sd-cost");
    if (gammaEl && alphaEl && costEl) {
      const update = () => {
        const g = Number(gammaEl.value);
        const a = Number(alphaEl.value) / 100;
        const c = Number(costEl.value) / 100;
        // Expected accepted tokens per verification step: (1 - a^(g+1)) / (1 - a)
        const tau = Math.abs(1 - a) < 1e-6 ? g + 1 : (1 - Math.pow(a, g + 1)) / (1 - a);
        const stepCost = 1 + g * c; // relative to 1 target step
        const speedup = tau / stepCost;

        document.getElementById("sd-gamma-val").textContent = `${g} tok`;
        document.getElementById("sd-alpha-val").textContent = `${Math.round(a * 100)}%`;
        document.getElementById("sd-cost-val").textContent = `${c.toFixed(2)}×`;
        document.getElementById("sd-tau").textContent = `${tau.toFixed(2)} tok/step`;
        document.getElementById("sd-speedup").textContent = `${speedup.toFixed(2)}×`;
        document.getElementById("sd-speedup").className = "val " + (speedup >= 1.5 ? "good" : speedup >= 1.1 ? "warn" : "bad");
      };
      [gammaEl, alphaEl, costEl].forEach((el) => el.addEventListener("input", update));
      update();
    }

    const faSeq = document.getElementById("fa-seq");
    if (faSeq) {
      const updateFa = () => {
        const N = Number(faSeq.value);
        document.getElementById("fa-seq-val").textContent = `${N} tok`;
        // 32 heads, FP16 (2 B): Naive writes/reads S (N^2) + P (N^2) per layer
        const naiveMB = (4 * 32 * N * N * 2) / (1024 * 1024);
        const flashMB = (4 * 32 * N * 128 * 2) / (1024 * 1024);
        document.getElementById("fa-naive-mb").textContent = `${naiveMB.toFixed(1)} MB`;
        document.getElementById("fa-flash-mb").textContent = `${flashMB.toFixed(2)} MB`;
        document.getElementById("fa-ratio").textContent = `${(naiveMB / flashMB).toFixed(1)}× less HBM IO`;
      };
      faSeq.addEventListener("input", updateFa);
      updateFa();
    }
  }

  /* Page 06: Interactive vLLM Serve CLI Flag Builder */
  function initPage06CliBuilder() {
    const gpuEl = document.getElementById("cli-gpu");
    const modelEl = document.getElementById("cli-model");
    const workloadEl = document.getElementById("cli-workload");
    const quantEl = document.getElementById("cli-quant");
    const outPre = document.getElementById("cli-output-pre");
    const copyBtn = document.getElementById("cli-copy-btn");
    if (!gpuEl || !outPre) return;

    const build = () => {
      const gpu = gpuEl.value;
      const model = modelEl.value;
      const workload = workloadEl.value;
      const quant = quantEl.value;

      const flags = [`vllm serve ${model}`, `  --port 8000`];
      if (gpu === "t4") {
        flags.push(`  --dtype half`, `  --gpu-memory-utilization 0.80`, `  --max-model-len 4096`);
      } else if (gpu === "l4") {
        flags.push(`  --dtype auto`, `  --gpu-memory-utilization 0.90`, `  --max-model-len 8192`);
      } else {
        flags.push(`  --dtype bfloat16`, `  --gpu-memory-utilization 0.92`, `  --max-model-len 16384`);
      }
      if (quant === "awq") flags.push(`  --quantization awq_marlin`);
      if (quant === "fp8") flags.push(`  --quantization fp8`, `  --kv-cache-dtype fp8`);
      if (workload === "rag") {
        flags.push(`  --enable-prefix-caching`, `  --enable-chunked-prefill`, `  --max-num-batched-tokens 512`);
      } else if (workload === "high-tp") {
        flags.push(`  --enable-prefix-caching`, `  --enable-chunked-prefill`, `  --max-num-batched-tokens 2048`, `  --max-num-seqs 128`);
      } else {
        flags.push(`  --enable-chunked-prefill`, `  --max-num-batched-tokens 256`);
      }
      outPre.textContent = flags.join(" \\\n");
    };

    [gpuEl, modelEl, workloadEl, quantEl].forEach((el) => el.addEventListener("change", build));
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(outPre.textContent);
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy Command"; }, 1400);
        } catch {}
      });
    }
    build();
  }

  /* Page 07: Interactive SRE Incident Diagnostic Playbook */
  function initPage07Runbooks() {
    const btns = document.getElementById("sre-symptom-btns");
    const box = document.getElementById("sre-symptom-detail");
    if (!btns || !box) return;
    const CASES = [
      {
        label: "KV Preemption Storm",
        alert: "rate(vllm:num_preemptions_total[1m]) > 0",
        cause: "Continuous batching admitted too many concurrent long-context requests, hitting 100% physical blocks in PagedKVPool.",
        fix: "Lower --max-num-seqs, raise --gpu-memory-utilization if the GPU has headroom, consider --kv-cache-dtype fp8 where supported, and have the gateway stop sending new requests to a replica whose KV cache is nearly full.",
      },
      {
        label: "P99 TPOT / ITL Spike",
        alert: "histogram_quantile(0.99, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[5m]))) > 0.05",
        cause: "Large 8K–32K incoming prefill requests are monopolizing GPU Tensor Cores and stalling active streaming decode batches.",
        fix: "Enable --enable-chunked-prefill with --max-num-batched-tokens 512, or move to Prefill-Decode Disaggregation (llm-d).",
      },
      {
        label: "Prefix Cache Misses",
        alert: "rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m]) < 0.3",
        cause: "Blind round-robin L7 load balancer is spraying identical system-prompt sessions across different replicas.",
        fix: "Deploy GKE Inference Gateway (llm-d Endpoint Picker) for prefix-hash-aware routing to pods holding warm KV blocks.",
      },
      {
        label: "Low MBU at Small Batch",
        alert: "Decode throughput far below what memory bandwidth allows (tok/s x model bytes much less than GB/s of the GPU)",
        cause: "Unfused Python/PyTorch ops + CPU kernel dispatch latency dominate short GPU kernels (or naive W4A16 dequantization writes FP16 to HBM).",
        fix: "Enable CUDA Graphs (remove --enforce-eager in prod), fuse RMSNorm/RoPE via Triton, and use Marlin W4A16 register-fused kernels.",
      },
    ];
    const render = (i) => {
      btns.querySelectorAll("button").forEach((b, idx) => b.classList.toggle("active", idx === i));
      const c = CASES[i];
      box.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem;">
          <strong style="color:var(--heading);">${c.label}</strong>
          <span class="pill amber">Prometheus Alert</span>
        </div>
        <div class="formula-box" style="margin:0.35rem 0 0.6rem;">PromQL: ${c.alert}</div>
        <p style="margin-bottom:0.4rem;"><strong>Root Cause:</strong> ${c.cause}</p>
        <p style="margin-bottom:0;"><strong>Remediation:</strong> ${c.fix}</p>
      `;
    };
    CASES.forEach((c, i) => {
      const b = document.createElement("button");
      b.className = "btn small" + (i === 0 ? " active" : "");
      b.textContent = c.label;
      b.addEventListener("click", () => render(i));
      btns.appendChild(b);
    });
    render(0);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initQuizzes();
    initHomeInteractive();
    initPage02Queue();
    initPage03Formats();
    initPage04SpecDec();
    initPage06CliBuilder();
    initPage07Runbooks();
  });
})();
