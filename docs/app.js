"use strict";

/* ============================================================================
   Theme-Aware Canvas Helper
   ============================================================================ */
function getThemeColors() {
  const s = getComputedStyle(document.documentElement);
  return {
    grid: s.getPropertyValue("--canvas-grid").trim() || "#1e293b",
    axis: s.getPropertyValue("--canvas-axis").trim() || "#94a3b8",
    label: s.getPropertyValue("--canvas-label").trim() || "#e2e8f0",
    accent: s.getPropertyValue("--accent").trim() || "#38bdf8",
    good: s.getPropertyValue("--accent-2").trim() || "#10b981",
    warn: s.getPropertyValue("--accent-3").trim() || "#f59e0b",
    bad: s.getPropertyValue("--danger").trim() || "#ef4444",
    cardBg: s.getPropertyValue("--bg-card").trim() || "#131e33",
  };
}

/* ============================================================================
   1. Interactive 5-Stage Inference Pipeline Stepper
   ============================================================================ */
const PIPELINE_STAGES = [
  {
    title: "1. Tokenization & Chat Template",
    phase: "CPU Preprocessing",
    desc: "Raw user prompt text is wrapped in the model's chat template (special markers such as <|im_start|>user that show who is speaking) and split into subword pieces, each mapped to an integer ID.",
    detail: "Input tensor shape: [batch_size, prompt_len] (int64). Variable-length batches require left-padding in naive engines or ragged packing in vLLM.",
  },
  {
    title: "2. Prefill Phase (Compute-Bound)",
    phase: "Parallel GPU Tensor Core Execution",
    desc: "All N prompt tokens flow through every Transformer block in parallel via dense matrix multiplications (GEMMs). Arithmetic intensity is high (~N FLOPs/Byte).",
    detail: "Determines Time to First Token (TTFT). Simultaneously populates the initial Key & Value tensors in GPU HBM.",
  },
  {
    title: "3. KV Cache Storage (GPU HBM)",
    phase: "Memory Management",
    desc: "Keys and Values for every prompt token across all layers are cached so they are never recomputed. Modern engines use PagedAttention 16-token blocks and GQA.",
    detail: "Formula: 2 × Layers × KV_Heads × Head_Dim × Seq_Len × Batch × Bytes_per_elem.",
  },
  {
    title: "4. Autoregressive Decode (Memory-Bandwidth-Bound)",
    phase: "Sequential Token-by-Token Loop",
    desc: "Generates 1 token per request per forward pass. Every step must stream ALL model weights from HBM into SRAM just to multiply by 1 token vector (~1 FLOP/Byte at B=1).",
    detail: "Determines TPOT / Inter-Token Latency. Batching, quantization (INT4/FP8), and speculative decoding directly accelerate this bottleneck.",
  },
  {
    title: "5. Logits Sampling & Detokenization",
    phase: "Decoding Strategy",
    desc: "Final hidden state projects to vocabulary logits [B, Vocab_Size]. Apply Temperature, Top-K, Top-P (nucleus), sample next token ID, and stream text back until EOS.",
    detail: "Greedy (temp=0) picks argmax deterministically; Top-P (nucleus) sampling keeps variety while removing very unlikely tokens.",
  },
];

function initPipelineStepper() {
  const btnRow = document.getElementById("pipeline-buttons");
  const detailBox = document.getElementById("pipeline-detail");
  if (!btnRow || !detailBox) return;

  function render(idx) {
    btnRow.querySelectorAll("button").forEach((b, i) => b.classList.toggle("active", i === idx));
    const s = PIPELINE_STAGES[idx];
    detailBox.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.4rem;">
        <strong style="color:var(--heading);font-size:1.03rem;">${s.title}</strong>
        <span class="pill green">${s.phase}</span>
      </div>
      <p style="margin-bottom:0.5rem;">${s.desc}</p>
      <div class="formula-box" style="margin:0;">${s.detail}</div>
    `;
  }

  PIPELINE_STAGES.forEach((s, i) => {
    const btn = document.createElement("button");
    btn.className = "btn small" + (i === 0 ? " active" : "");
    btn.textContent = s.title;
    btn.addEventListener("click", () => render(i));
    btnRow.appendChild(btn);
  });
  render(0);
}

/* ============================================================================
   2. Roofline Visualizer (T4 vs RTX 3060 vs A100 vs H100)
   ============================================================================ */
function initRoofline() {
  const canvas = document.getElementById("roofline-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const gpuSel = document.getElementById("roofline-gpu");
  const batchSlider = document.getElementById("roofline-batch");
  const precSel = document.getElementById("roofline-prec");
  const batchLabel = document.getElementById("roofline-batch-val");
  const aiVal = document.getElementById("roofline-ai");
  const perfVal = document.getElementById("roofline-perf");
  const regimeVal = document.getElementById("roofline-regime");

  const GPUS = {
    t4: { name: "NVIDIA T4 (Colab Free)", peakTflops: 65, bwTBps: 0.32 },
    rtx3060: { name: "NVIDIA RTX 3060 (12GB)", peakTflops: 51, bwTBps: 0.36 },
    l4: { name: "NVIDIA L4 (24GB)", peakTflops: 121, bwTBps: 0.30 },
    a100: { name: "NVIDIA A100 (80GB)", peakTflops: 312, bwTBps: 2.039 },
    h100: { name: "NVIDIA H100 SXM (80GB)", peakTflops: 989, bwTBps: 3.35 },
  };

  function draw() {
    const tc = getThemeColors();
    const gpu = GPUS[gpuSel.value] || GPUS.t4;
    const batch = Number(batchSlider.value);
    const bytesPerWeight = Number(precSel.value);
    batchLabel.textContent = String(batch);

    const decodeAI = (2 * batch) / bytesPerWeight;
    const ridgeAI = gpu.peakTflops / gpu.bwTBps;
    const decodePerf = Math.min(gpu.peakTflops, decodeAI * gpu.bwTBps);
    const isMemBound = decodeAI < ridgeAI;

    aiVal.textContent = `${decodeAI.toFixed(1)} FLOP/B`;
    perfVal.textContent = `${decodePerf.toFixed(1)} TFLOPS`;
    regimeVal.textContent = isMemBound ? "Memory-BW Bound" : "Compute Bound";
    regimeVal.className = "val " + (isMemBound ? "warn" : "good");

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 62, r: 24, t: 28, b: 44 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const minLogX = -0.3;
    const maxLogX = 3.2;
    const minLogY = -0.5;
    const maxLogY = 3.1;

    const toX = (ai) => pad.l + ((Math.log10(ai) - minLogX) / (maxLogX - minLogX)) * pw;
    const toY = (tf) => pad.t + ph - ((Math.log10(Math.max(0.32, tf)) - minLogY) / (maxLogY - minLogY)) * ph;

    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    [1, 10, 100, 1000].forEach((xTick) => {
      const x = toX(xTick);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
      ctx.fillStyle = tc.axis; ctx.font = "11px monospace";
      ctx.fillText(String(xTick), x - 8, pad.t + ph + 16);
    });
    [1, 10, 100, 1000].forEach((yTick) => {
      const y = toY(yTick);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillStyle = tc.axis; ctx.font = "11px monospace";
      ctx.fillText(String(yTick), 14, y + 4);
    });

    ctx.fillStyle = tc.label;
    ctx.font = "12px sans-serif";
    ctx.fillText("Arithmetic Intensity (FLOPs / Byte, log)", pad.l + pw * 0.28, H - 8);
    ctx.save();
    ctx.translate(14, pad.t + ph * 0.68);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Attainable TFLOPS (log)", 0, 0);
    ctx.restore();

    ctx.strokeStyle = tc.accent;
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const logAi = minLogX + (i / 160) * (maxLogX - minLogX);
      const ai = Math.pow(10, logAi);
      const perf = Math.min(gpu.peakTflops, ai * gpu.bwTBps);
      const x = toX(ai);
      const y = toY(perf);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const rx = toX(ridgeAI);
    ctx.strokeStyle = tc.bad;
    ctx.setLineDash([5, 5]);
    ctx.beginPath(); ctx.moveTo(rx, pad.t); ctx.lineTo(rx, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = tc.bad;
    ctx.font = "bold 11px monospace";
    ctx.fillText(`Ridge: ${ridgeAI.toFixed(0)} FLOP/B`, Math.min(rx + 6, W - 132), pad.t + 16);

    const dx = toX(Math.min(1200, decodeAI));
    const dy = toY(decodePerf);
    ctx.fillStyle = isMemBound ? tc.warn : tc.good;
    ctx.beginPath(); ctx.arc(dx, dy, 7, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = tc.label; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = tc.label; ctx.font = "bold 11px sans-serif";
    ctx.fillText(`Decode (B=${batch})`, Math.min(dx + 10, W - 125), Math.max(dy - 8, pad.t + 14));

    const px = toX(512);
    const py = toY(gpu.peakTflops);
    ctx.fillStyle = tc.good;
    ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = tc.label;
    ctx.fillText("Prefill (512 tok)", Math.min(px - 45, W - 115), py + 18);
  }

  [gpuSel, batchSlider, precSel].forEach((el) => el.addEventListener("input", draw));
  window.addEventListener("themechange", draw);
  draw();
}

/* ============================================================================
   3. Performance Metrics & Knee-Point / Goodput Simulator
   ============================================================================ */
function initMetricsSimulator() {
  const canvas = document.getElementById("knee-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const promptSlider = document.getElementById("sim-prompt");
  const sloTtftSlider = document.getElementById("sim-slo-ttft");
  const sloTpotSlider = document.getElementById("sim-slo-tpot");
  const batchSlider = document.getElementById("sim-batch");

  function update() {
    const tc = getThemeColors();
    const promptTok = Number(promptSlider.value);
    const sloTtft = Number(sloTtftSlider.value);
    const sloTpot = Number(sloTpotSlider.value);
    const selectedB = Number(batchSlider.value);

    document.getElementById("sim-prompt-val").textContent = `${promptTok} tok`;
    document.getElementById("sim-slo-ttft-val").textContent = `${sloTtft} ms`;
    document.getElementById("sim-slo-tpot-val").textContent = `${sloTpot} ms`;
    document.getElementById("sim-batch-val").textContent = `B = ${selectedB}`;

    function evalPoint(B) {
      const ttft = 18 + (promptTok * B) * 0.085 + 0.002 * Math.pow(B, 1.5);
      const tpot = 9.5 + 0.35 * B + 0.018 * Math.pow(B, 1.75);
      const tokPerSec = (B * 1000) / tpot;
      const sloMet = ttft <= sloTtft && tpot <= sloTpot;
      return { B, ttft, tpot, tokPerSec, sloMet };
    }

    const cur = evalPoint(selectedB);
    const outTok = 64;
    const e2e = cur.ttft + cur.tpot * (outTok - 1);

    document.getElementById("kpi-ttft").textContent = `${cur.ttft.toFixed(0)} ms`;
    document.getElementById("kpi-ttft").className = "val " + (cur.ttft <= sloTtft ? "good" : "bad");
    document.getElementById("kpi-tpot").textContent = `${cur.tpot.toFixed(1)} ms`;
    document.getElementById("kpi-tpot").className = "val " + (cur.tpot <= sloTpot ? "good" : "bad");
    document.getElementById("kpi-tput").textContent = `${cur.tokPerSec.toFixed(0)} tok/s`;
    document.getElementById("kpi-goodput").textContent = cur.sloMet ? `${(cur.tokPerSec / outTok).toFixed(1)} req/s` : "0.0 req/s (SLO Violated)";
    document.getElementById("kpi-goodput").className = "val " + (cur.sloMet ? "good" : "bad");
    document.getElementById("kpi-e2e").textContent = `${(e2e / 1000).toFixed(2)} s`;

    const batches = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
    const pts = batches.map(evalPoint);
    const maxTpot = Math.max(...pts.map((p) => p.tpot), sloTpot * 1.15);
    const maxTput = Math.max(...pts.map((p) => p.tokPerSec)) * 1.15;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 58, r: 22, t: 24, b: 40 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const toX = (t) => pad.l + (t / maxTpot) * pw;
    const toY = (tp) => pad.t + ph - (tp / maxTput) * ph;

    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      const val = ((4 - i) / 4) * maxTput;
      ctx.fillStyle = tc.axis; ctx.font = "11px monospace";
      ctx.fillText(val.toFixed(0), 10, y + 4);
    }

    const sx = toX(sloTpot);
    ctx.strokeStyle = tc.bad;
    ctx.setLineDash([5, 5]);
    ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = tc.bad;
    ctx.font = "bold 11px monospace";
    ctx.fillText(`TPOT SLO (${sloTpot} ms)`, Math.min(sx + 6, W - 140), pad.t + 16);

    ctx.strokeStyle = tc.axis;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = toX(p.tpot);
      const y = toY(p.tokPerSec);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    pts.forEach((p) => {
      const x = toX(p.tpot);
      const y = toY(p.tokPerSec);
      const isSelected = p.B === selectedB;
      ctx.fillStyle = p.sloMet ? tc.good : tc.bad;
      ctx.beginPath(); ctx.arc(x, y, isSelected ? 8 : 5, 0, Math.PI * 2); ctx.fill();
      if (isSelected) {
        ctx.strokeStyle = tc.label; ctx.lineWidth = 2.5; ctx.stroke();
      }
      ctx.fillStyle = tc.label;
      ctx.font = "10px monospace";
      ctx.fillText(`B=${p.B}`, x + 7, y - 4);
    });

    ctx.fillStyle = tc.label;
    ctx.font = "12px sans-serif";
    ctx.fillText("TPOT / Inter-Token Latency (ms/tok)", pad.l + pw * 0.28, H - 8);
  }

  [promptSlider, sloTtftSlider, sloTpotSlider, batchSlider].forEach((el) => el.addEventListener("input", update));
  window.addEventListener("themechange", update);
  update();
}

/* ============================================================================
   4. Model Formats & VRAM Precision Calculator
   ============================================================================ */
function initVramCalculator() {
  const paramsSel = document.getElementById("vram-params");
  const precSel = document.getElementById("vram-prec");
  const canvas = document.getElementById("vram-canvas");
  if (!paramsSel || !precSel || !canvas) return;
  const ctx = canvas.getContext("2d");

  function draw() {
    const tc = getThemeColors();
    const paramsB = Number(paramsSel.value);
    const bpp = Number(precSel.value);
    const weightsGB = paramsB * bpp;
    const overheadGB = weightsGB * 0.15 + 0.5;
    const totalGB = weightsGB + overheadGB;

    document.getElementById("vram-weights").textContent = `${weightsGB.toFixed(1)} GB`;
    document.getElementById("vram-total").textContent = `${totalGB.toFixed(1)} GB`;
    const fitsT4 = totalGB <= 15.0;
    const t4El = document.getElementById("vram-t4");
    t4El.textContent = fitsT4 ? "Fits Colab T4 (15 GB)" : "Needs Multi-GPU / Quantization";
    t4El.className = "val " + (fitsT4 ? "good" : "bad");

    const bars = [
      { label: "FP32 (4 B)", gb: paramsB * 4.0, color: "#64748b" },
      { label: "FP16 / BF16 (2 B)", gb: paramsB * 2.0, color: tc.accent },
      { label: "INT8 / FP8 (1 B)", gb: paramsB * 1.0, color: tc.warn },
      { label: "4-bit NF4 / GGUF Q4", gb: paramsB * 0.55, color: tc.good },
    ];

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 145, r: 58, t: 24, b: 30 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const maxGB = Math.max(20, paramsB * 4.2);

    bars.forEach((b, i) => {
      const y = pad.t + i * (ph / bars.length) + 8;
      const bh = (ph / bars.length) - 16;
      const bw = Math.max(4, (b.gb / maxGB) * pw);
      ctx.fillStyle = b.color;
      ctx.fillRect(pad.l, y, bw, bh);
      ctx.fillStyle = tc.label;
      ctx.font = "12px sans-serif";
      ctx.fillText(b.label, 8, y + bh * 0.65);
      ctx.font = "bold 11px monospace";
      ctx.fillText(`${b.gb.toFixed(1)} GB`, pad.l + bw + 8, y + bh * 0.65);
    });

    if (15 <= maxGB) {
      const lx = pad.l + (15 / maxGB) * pw;
      ctx.strokeStyle = tc.bad;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(lx, pad.t); ctx.lineTo(lx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = tc.bad;
      ctx.font = "bold 11px monospace";
      ctx.fillText("T4 15GB", lx - 24, pad.t - 6);
    }
  }

  [paramsSel, precSel].forEach((el) => el.addEventListener("change", draw));
  window.addEventListener("themechange", draw);
  draw();
}

/* ============================================================================
   5. KV Cache & GQA Memory Calculator
   ============================================================================ */
function initKvCalculator() {
  const layersEl = document.getElementById("kv-layers");
  const qHeadsEl = document.getElementById("kv-qheads");
  const kvHeadsEl = document.getElementById("kv-kvheads");
  const seqEl = document.getElementById("kv-seq");
  const batchEl = document.getElementById("kv-batch");
  const dtypeEl = document.getElementById("kv-dtype");
  const canvas = document.getElementById("kv-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  function calcGB(layers, kvHeads, headDim, seq, batch, bytes) {
    return (2 * layers * kvHeads * headDim * seq * batch * bytes) / (1024 ** 3);
  }

  function update() {
    const tc = getThemeColors();
    const L = Number(layersEl.value);
    const Q = Number(qHeadsEl.value);
    const KV = Math.min(Q, Number(kvHeadsEl.value));
    const S = Number(seqEl.value);
    const B = Number(batchEl.value);
    const bytes = Number(dtypeEl.value);
    const headDim = 128;

    document.getElementById("kv-layers-val").textContent = String(L);
    document.getElementById("kv-seq-val").textContent = `${S} tok`;
    document.getElementById("kv-batch-val").textContent = String(B);

    const gqaGB = calcGB(L, KV, headDim, S, B, bytes);
    const mhaGB = calcGB(L, Q, headDim, S, B, bytes);
    const savings = mhaGB / Math.max(0.0001, gqaGB);

    document.getElementById("kv-out-gb").textContent = `${gqaGB.toFixed(2)} GB`;
    document.getElementById("kv-mha-gb").textContent = `${mhaGB.toFixed(2)} GB`;
    document.getElementById("kv-ratio").textContent = `${savings.toFixed(1)}x smaller`;

    const seqs = [512, 1024, 2048, 4096, 8192, 16384];
    const mhaPts = seqs.map((s) => calcGB(L, Q, headDim, s, B, 2));
    const gqaPts = seqs.map((s) => calcGB(L, KV, headDim, s, B, bytes));
    const maxGB = Math.max(16, ...mhaPts) * 1.1;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 55, r: 24, t: 22, b: 36 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const toX = (i) => pad.l + (i / (seqs.length - 1)) * pw;
    const toY = (g) => pad.t + ph - (g / maxGB) * ph;

    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillStyle = tc.axis; ctx.font = "11px monospace";
      ctx.fillText(`${(((4 - i) / 4) * maxGB).toFixed(1)}G`, 6, y + 4);
    }

    seqs.forEach((s, i) => {
      ctx.fillStyle = tc.axis; ctx.font = "10px monospace";
      ctx.fillText(s >= 1024 ? `${s / 1024}K` : String(s), toX(i) - 10, pad.t + ph + 16);
    });

    function plotLine(arr, color, label, ly) {
      ctx.strokeStyle = color; ctx.lineWidth = 2.5;
      ctx.beginPath();
      arr.forEach((v, i) => {
        const x = toX(i), y = toY(v);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = color; ctx.font = "bold 11px sans-serif";
      ctx.fillText(label, pad.l + 10, ly);
    }

    plotLine(mhaPts, tc.bad, `MHA (${Q} KV heads, FP16)`, pad.t + 16);
    plotLine(gqaPts, tc.good, `Selected (${KV} KV heads, ${bytes === 1 ? "INT8" : "FP16"})`, pad.t + 34);
  }

  [layersEl, qHeadsEl, kvHeadsEl, seqEl, batchEl, dtypeEl].forEach((el) => el.addEventListener("input", update));
  window.addEventListener("themechange", update);
  update();
}

/* ============================================================================
   6. Engine Simulator: Continuous Batching, Paged KV Blocks & Scaling Chart
   ============================================================================ */
function initEngineSimulators() {
  const staticBox = document.getElementById("sched-static");
  const contBox = document.getElementById("sched-cont");
  if (staticBox && contBox) {
    const staticSlots = [["cell-r1", 3], ["cell-r2", 8], ["cell-r3", 2]];
    const staticSlots2 = [["cell-r4", 6], ["cell-r5", 2], ["cell-r6", 5]];
    let staticHtml = "";
    for (let s = 0; s < 3; s++) {
      let cells = "";
      const [c1, l1] = staticSlots[s];
      for (let t = 0; t < 8; t++) cells += t < l1 ? `<div class="slot-cell ${c1}">R${s + 1}</div>` : `<div class="slot-cell cell-pad">×</div>`;
      const [c2, l2] = staticSlots2[s];
      for (let t = 0; t < 6; t++) cells += t < l2 ? `<div class="slot-cell ${c2}">R${s + 4}</div>` : `<div class="slot-cell cell-pad">×</div>`;
      staticHtml += `<div class="slot-lane"><span class="slot-name">Slot ${s + 1}</span><div class="slot-cells">${cells}</div></div>`;
    }
    staticBox.innerHTML = staticHtml;

    const contTimeline = [
      [["cell-r1", "R1", 3], ["cell-r4", "R4", 6]],
      [["cell-r2", "R2", 8], ["cell-r6", "R6", 1]],
      [["cell-r3", "R3", 2], ["cell-r5", "R5", 2], ["cell-r6", "R6", 4]],
    ];
    let contHtml = "";
    contTimeline.forEach((lane, s) => {
      let cells = "";
      lane.forEach(([cls, lbl, len]) => {
        for (let t = 0; t < len; t++) cells += `<div class="slot-cell ${cls}">${lbl}</div>`;
      });
      contHtml += `<div class="slot-lane"><span class="slot-name">Slot ${s + 1}</span><div class="slot-cells">${cells}</div></div>`;
    });
    contBox.innerHTML = contHtml;
  }

  const grid = document.getElementById("paged-block-grid");
  const statusEl = document.getElementById("paged-status");
  if (grid && statusEl) {
    const TOTAL_BLOCKS = 24;
    let blocks = Array.from({ length: TOTAL_BLOCKS }, () => null);
    const seed = () => {
      blocks = Array.from({ length: TOTAL_BLOCKS }, () => null);
      blocks[0] = { cls: "shared", label: "SYS0" };
      blocks[1] = { cls: "shared", label: "SYS1" };
      blocks[2] = { cls: "req-a", label: "A-0" };
      blocks[5] = { cls: "req-b", label: "B-0" };
      blocks[6] = { cls: "req-b", label: "B-1" };
      blocks[9] = { cls: "req-a", label: "A-1" };
    };
    seed();

    function renderBlocks() {
      grid.innerHTML = "";
      let used = 0;
      blocks.forEach((b, idx) => {
        const div = document.createElement("div");
        div.className = "kv-block" + (b ? ` ${b.cls}` : "");
        div.innerHTML = `<div>#${idx}</div><div style="font-size:0.68rem;">${b ? b.label : "FREE"}</div>`;
        grid.appendChild(div);
        if (b) used++;
      });
      statusEl.textContent = `Allocated: ${used}/${TOTAL_BLOCKS} blocks (${used * 16} tokens) • 0 external fragmentation • Blocks #0–#1 shared via Prefix Cache`;
    }

    document.getElementById("btn-add-a")?.addEventListener("click", () => {
      const freeIdx = blocks.findIndex((b) => b === null);
      if (freeIdx !== -1) {
        const count = blocks.filter((b) => b?.cls === "req-a").length;
        blocks[freeIdx] = { cls: "req-a", label: `A-${count}` };
        renderBlocks();
      }
    });
    document.getElementById("btn-add-c")?.addEventListener("click", () => {
      const freeIdx = blocks.findIndex((b) => b === null);
      if (freeIdx !== -1) {
        const count = blocks.filter((b) => b?.cls === "req-c").length;
        blocks[freeIdx] = { cls: "req-c", label: `C-${count}` };
        renderBlocks();
      }
    });
    document.getElementById("btn-free-b")?.addEventListener("click", () => {
      blocks = blocks.map((b) => (b?.cls === "req-b" ? null : b));
      renderBlocks();
    });
    document.getElementById("btn-reset-kv")?.addEventListener("click", () => {
      seed();
      renderBlocks();
    });
    renderBlocks();
  }

  const ladderCanvas = document.getElementById("ladder-canvas");
  if (ladderCanvas) {
    const drawLadder = () => {
      const tc = getThemeColors();
      const ctx = ladderCanvas.getContext("2d");
      // Peak throughput published by Eason Huang (Qwen3-0.6B BF16, RTX 3060 12 GB); not measured in this repo.
      const stages = [
        { name: "1. KV Caching", val: 150, color: "#64748b" },
        { name: "2. +Continuous Batching", val: 224, color: "#3b82f6" },
        { name: "3. +Chunked Prefill", val: 222, color: "#0ea5e9" },
        { name: "4. +FlashAttn & Ragged", val: 577, color: "#06b6d4" },
        { name: "5. +Paged KV Cache", val: 1315, color: "#14b8a6" },
        { name: "6. +Prefix Caching", val: 1296, color: "#10b981" },
        { name: "7. +CUDA Graphs", val: 1380, color: "#22c55e" },
        { name: "8. +Overlap Scheduling", val: 1451, color: "#84cc16" },
        { name: "9. +torch.compile & Tuning", val: 2143, color: "#eab308" },
      ];
      const W = ladderCanvas.width;
      const H = ladderCanvas.height;
      ctx.clearRect(0, 0, W, H);
      const pad = { l: 195, r: 82, t: 16, b: 24 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      stages.forEach((st, i) => {
        const y = pad.t + i * (ph / stages.length) + 5;
        const bh = (ph / stages.length) - 10;
        const bw = (st.val / 2300) * pw;
        ctx.fillStyle = st.color;
        ctx.fillRect(pad.l, y, bw, bh);
        ctx.fillStyle = tc.label;
        ctx.font = "12px sans-serif";
        ctx.fillText(st.name, 8, y + bh * 0.68);
        ctx.font = "bold 11px monospace";
        ctx.fillText(`${st.val} tok/s`, pad.l + bw + 8, y + bh * 0.68);
      });
    };
    window.addEventListener("themechange", drawLadder);
    drawLadder();
  }
}

/* ============================================================================
   7. Deep Technical Glossary Explorer
   ============================================================================ */
function initGlossary() {
  const container = document.getElementById("glossary-grid");
  const searchInput = document.getElementById("glossary-search");
  const filterRow = document.getElementById("glossary-filters");
  const countEl = document.getElementById("glossary-count");
  if (!container || !searchInput || !filterRow || !Array.isArray(window.INFERENCE_GLOSSARY)) return;

  const CATEGORIES = [
    ["all", "All Terms"],
    ["hardware", "Hardware & Roofline"],
    ["execution", "Execution & KV Cache"],
    ["quantization", "Quantization & Formats"],
    ["parallelism", "Parallelism"],
    ["engines", "vLLM / SGLang / TRT-LLM"],
    ["cloud", "Google Cloud & K8s"],
  ];

  let activeCat = "all";

  // Pre-fill query from ?q=... when jumped from global Ctrl+K search
  const urlQ = new URLSearchParams(window.location.search).get("q");
  if (urlQ) searchInput.value = urlQ;

  CATEGORIES.forEach(([id, label]) => {
    const btn = document.createElement("button");
    btn.className = "btn small" + (id === "all" ? " active" : "");
    btn.textContent = label;
    btn.addEventListener("click", () => {
      activeCat = id;
      filterRow.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      render();
    });
    filterRow.appendChild(btn);
  });

  function render() {
    const q = searchInput.value.trim().toLowerCase();
    const filtered = window.INFERENCE_GLOSSARY.filter((item) => {
      const catOk = activeCat === "all" || item.category === activeCat;
      if (!catOk) return false;
      if (!q) return true;
      return (
        item.term.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.mechanics.toLowerCase().includes(q) ||
        item.bottleneck.toLowerCase().includes(q)
      );
    });

    if (countEl) countEl.textContent = `Showing ${filtered.length} of ${window.INFERENCE_GLOSSARY.length} deep-dive concepts`;

    container.innerHTML = filtered
      .map(
        (item) => `
      <article class="glossary-card">
        <div class="glossary-head">
          <h3>${item.term}</h3>
          <span class="cat-tag">${item.category}</span>
        </div>
        <p style="font-size:0.9rem;">${item.summary}</p>
        <div class="gloss-block mech"><strong>Internal Mechanics:</strong> ${item.mechanics}</div>
        <div class="gloss-block bneck"><strong>Bottleneck Addressed:</strong> ${item.bottleneck}</div>
        <div class="gloss-block nums"><strong>Engineering Numbers:</strong> ${item.numbers}</div>
      </article>`
      )
      .join("");
  }

  searchInput.addEventListener("input", render);
  render();
}

/* ============================================================================
   8. Multi-GPU Parallelism & Sharding Calculator
   ============================================================================ */
function initParallelism() {
  const modelEl = document.getElementById("par-model");
  const precEl = document.getElementById("par-prec");
  const tpEl = document.getElementById("par-tp");
  const ppEl = document.getElementById("par-pp");
  const dpEl = document.getElementById("par-dp");
  if (!modelEl || !tpEl) return;

  function update() {
    const [paramsB, layers] = modelEl.value.split("|").map(Number);
    const bpp = Number(precEl.value);
    const tp = Number(tpEl.value);
    const pp = Number(ppEl.value);
    const dp = Number(dpEl.value);

    const totalGpus = tp * pp * dp;
    const perGpuWeights = (paramsB * bpp) / (tp * pp);
    const estKvClusterGB = paramsB * 0.45;
    const perGpuTotal = perGpuWeights + estKvClusterGB / (tp * pp) + 0.8;
    const allReducePerTok = tp > 1 ? 2 * layers : 0;

    document.getElementById("par-gpus").textContent = `${totalGpus} GPUs`;
    document.getElementById("par-vram").textContent = `${perGpuTotal.toFixed(1)} GB / GPU`;
    document.getElementById("par-vram").className = "val " + (perGpuTotal <= 80 ? (perGpuTotal <= 15 ? "good" : "warn") : "bad");
    document.getElementById("par-comm").textContent = `${allReducePerTok} AllReduce / tok`;

    const adviceEl = document.getElementById("par-advice");
    if (tp > 8) {
      adviceEl.textContent = "Warning: TP > 8 crosses node NVLink boundaries onto slow Ethernet/IB—prefer TP<=8 × PP or DP instead.";
    } else if (tp > 1) {
      adviceEl.textContent = `Intra-node NVLink recommended for TP=${tp} (2 AllReduces × ${layers} layers = ${allReducePerTok} collectives per generated token).`;
    } else if (pp > 1) {
      adviceEl.textContent = `Pipeline Parallelism (PP=${pp}) uses low-bandwidth P2P Send/Recv across stages, ideal when NVLink is unavailable, but adds pipeline bubble latency.`;
    } else {
      adviceEl.textContent = `Single-GPU per replica (DP=${dp}): zero inter-GPU communication overhead; scale throughput linearly with a prefix-aware L7 router.`;
    }
  }

  [modelEl, precEl, tpEl, ppEl, dpEl].forEach((el) => el.addEventListener("change", update));
  update();
}

/* ============================================================================
   9. Google Cloud Architecture Switcher & vLLM End-to-End Code Tabs
   ============================================================================ */
function initVllmAndCloud() {
  const archButtons = document.getElementById("cloud-arch-buttons");
  const archDetail = document.getElementById("cloud-arch-detail");
  if (archButtons && archDetail) {
    const ARCHS = [
      {
        title: "1. Standard Round-Robin (Baseline)",
        badge: "Low Prefix Hit Rate",
        flow: "Client ──▶ L4/L7 Round-Robin ──▶ [vLLM Pod 1 | vLLM Pod 2 | vLLM Pod 3]",
        desc: "Blindly sprays requests sharing the same system prompt across random pods. Each pod misses the prefix cache and recomputes redundant prefill FLOPs; heavy 32K prefill stalls concurrent decode streams.",
      },
      {
        title: "2. GKE Inference Gateway + llm-d (Cache-Aware)",
        badge: "Higher Prefix-Cache Hit Rate",
        flow: "Client ──▶ Endpoint Picker (Prefix Hash + /metrics KV%) ──▶ Warm vLLM Pod",
        desc: "Google Cloud's GKE Inference Gateway inspects prompt prefixes and reads each pod's live metrics (KV-cache usage, waiting queue) to pin shared-prefix requests onto the exact pod holding warm KV blocks.",
      },
      {
        title: "3. Prefill-Decode Disaggregation (llm-d / Dynamo)",
        badge: "Flat P99 TPOT",
        flow: "Prompt ──▶ [Prefill Pool (Compute)] ──(RDMA/NVLink KV)──▶ [Decode Pool (Bandwidth)]",
        desc: "Splits compute-bound Prefill GPUs from memory-bandwidth-bound Decode GPUs. Prefill workers compute initial KV blocks and transfer them over RDMA/NIXL/NVLink, so long prompts no longer disturb the inter-token latency of requests that are already streaming. The transfer adds its own cost, so this pays off only at scale.",
      },
    ];
    const renderArch = (i) => {
      archButtons.querySelectorAll("button").forEach((b, idx) => b.classList.toggle("active", idx === i));
      const a = ARCHS[i];
      archDetail.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;">
          <strong style="color:var(--heading);">${a.title}</strong>
          <span class="pill green">${a.badge}</span>
        </div>
        <div class="formula-box" style="margin:0.4rem 0 0.6rem;">${a.flow}</div>
        <p>${a.desc}</p>
      `;
    };
    ARCHS.forEach((a, i) => {
      const b = document.createElement("button");
      b.className = "btn small" + (i === 0 ? " active" : "");
      b.textContent = a.title;
      b.addEventListener("click", () => renderArch(i));
      archButtons.appendChild(b);
    });
    renderArch(1);
  }

  const vllmTabs = document.getElementById("vllm-code-tabs");
  const vllmPre = document.getElementById("vllm-code-pre");
  if (vllmTabs && vllmPre) {
    const SNIPPETS = [
      {
        label: "1. Offline Engine (T4)",
        code: `from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    dtype="half",                  # FP16: the right 16-bit format for a T4
    gpu_memory_utilization=0.80,   # Reserves 80% VRAM for weights + Paged KV Pool
    enable_prefix_caching=True,    # reuse KV blocks for identical prompt prefixes (default in current vLLM)
    enforce_eager=True,            # skip CUDA-graph capture: faster start-up for a demo
)

params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(["Explain PagedAttention in 2 sentences."], params)
print(outputs[0].outputs[0].text)`,
      },
      {
        label: "2. OpenAI Server (vllm serve)",
        code: `vllm serve Qwen/Qwen2.5-0.5B-Instruct \\
  --port 8000 \\
  --dtype half \\
  --gpu-memory-utilization 0.80 \\
  --max-model-len 4096 \\
  --enable-prefix-caching \\
  --enable-chunked-prefill \\
  --max-num-batched-tokens 512`,
      },
      {
        label: "3. Streaming Client",
        code: `from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "Compare TTFT and TPOT."}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)`,
      },
      {
        label: "4. Prometheus /metrics",
        code: `# Key production gauges & histograms exposed at http://localhost:8000/metrics
# (names from current vLLM; older versions used gpu_cache_usage_perc and time_per_output_token_seconds)
vllm:kv_cache_usage_perc           # share of KV-cache blocks in use (0.0 - 1.0)
vllm:num_requests_running          # Active requests in continuous batch
vllm:num_requests_waiting          # Queue depth (autoscaling trigger!)
vllm:prefix_cache_queries_total    # prompt tokens looked up in the prefix cache
vllm:prefix_cache_hits_total       # ...of which were found (hits / queries = hit rate)
vllm:time_to_first_token_seconds   # TTFT latency histogram
vllm:inter_token_latency_seconds   # gap between output tokens, histogram`,
      },
    ];
    const renderTab = (i) => {
      vllmTabs.querySelectorAll("button").forEach((b, idx) => b.classList.toggle("active", idx === i));
      vllmPre.textContent = SNIPPETS[i].code;
    };
    SNIPPETS.forEach((s, i) => {
      const b = document.createElement("button");
      b.className = "btn small" + (i === 0 ? " active" : "");
      b.textContent = s.label;
      b.addEventListener("click", () => renderTab(i));
      vllmTabs.appendChild(b);
    });
    renderTab(0);
  }
}

/* ============================================================================
   10. Unit Economics Calculator ($/1M Tokens)
   ============================================================================ */
function initEconomics() {
  const gpuEl = document.getElementById("eco-gpu");
  const gpusEl = document.getElementById("eco-gpus");
  const tpsEl = document.getElementById("eco-tps");
  const utilEl = document.getElementById("eco-util");
  const canvas = document.getElementById("eco-canvas");
  if (!gpuEl || !canvas) return;
  const ctx = canvas.getContext("2d");

  function update() {
    const tc = getThemeColors();
    const price = Number(gpuEl.value);
    const nGpus = Number(gpusEl.value);
    const tps = Number(tpsEl.value);
    const util = Number(utilEl.value) / 100;

    document.getElementById("eco-gpus-val").textContent = String(nGpus);
    document.getElementById("eco-tps-val").textContent = `${tps} tok/s`;
    document.getElementById("eco-util-val").textContent = `${Math.round(util * 100)}%`;

    const hourly = price * nGpus;
    const effTps = tps * util;
    const cpm = (hourly / (effTps * 3600)) * 1e6;
    const naiveCpm = cpm / 0.35;
    const tokPerDollar = 1e6 / cpm;

    document.getElementById("eco-cpm").textContent = `$${cpm.toFixed(3)}`;
    document.getElementById("eco-naive-cpm").textContent = `$${naiveCpm.toFixed(3)}`;
    document.getElementById("eco-tpd").textContent = `${(tokPerDollar / 1e6).toFixed(2)}M tok/$`;

    const naiveMonthly = naiveCpm * 10000;
    const optMonthly = cpm * 10000;
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 165, r: 95, t: 24, b: 28 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const maxVal = Math.max(1, naiveMonthly * 1.15);

    const rows = [
      { label: "Naive Static (FP16)", val: naiveMonthly, color: tc.bad },
      { label: "Optimized Engine (vLLM)", val: optMonthly, color: tc.good },
    ];
    rows.forEach((r, i) => {
      const y = pad.t + i * (ph / 2) + 14;
      const bh = (ph / 2) - 28;
      const bw = Math.max(6, (r.val / maxVal) * pw);
      ctx.fillStyle = r.color;
      ctx.fillRect(pad.l, y, bw, bh);
      ctx.fillStyle = tc.label;
      ctx.font = "12px sans-serif";
      ctx.fillText(r.label, 8, y + bh * 0.65);
      ctx.font = "bold 12px monospace";
      ctx.fillText(`$${Math.round(r.val).toLocaleString()}/mo`, pad.l + bw + 8, y + bh * 0.65);
    });
  }

  [gpuEl, gpusEl, tpsEl, utilEl].forEach((el) => el.addEventListener("input", update));
  window.addEventListener("themechange", update);
  update();
}

/* ============================================================================
   11. MoE Calculator & End-to-End SSE Lifecycle Stepper
   ============================================================================ */
function initMoeAndSse() {
  const modelEl = document.getElementById("moe-model");
  const precEl = document.getElementById("moe-prec");
  const gpusEl = document.getElementById("moe-gpus");
  if (modelEl && precEl && gpusEl) {
    const updateMoe = () => {
      const [totalB, activeB] = modelEl.value.split("|").map(Number);
      const bpp = Number(precEl.value);
      const gpus = Number(gpusEl.value);
      document.getElementById("moe-gpus-val").textContent = `${gpus} GPUs`;

      const totalGB = totalB * bpp;
      const perGpu = totalGB / gpus;
      const sparsity = totalB / activeB;

      document.getElementById("moe-total-gb").textContent = `${totalGB.toFixed(0)} GB`;
      document.getElementById("moe-per-gpu").textContent = `${perGpu.toFixed(1)} GB`;
      document.getElementById("moe-per-gpu").className = "val " + (perGpu <= 80 ? "good" : "bad");
      document.getElementById("moe-sparsity").textContent = `${sparsity.toFixed(1)}x (${activeB}B active)`;
    };
    [modelEl, precEl, gpusEl].forEach((el) => el.addEventListener("input", updateMoe));
    updateMoe();
  }

  const sseBtns = document.getElementById("sse-buttons");
  const sseDetail = document.getElementById("sse-detail");
  if (sseBtns && sseDetail) {
    const STEPS = [
      ["1. L7 Gateway", "Client POST /v1/chat/completions hits GKE Inference Gateway / llm-d Endpoint Picker, which hashes the prompt prefix and inspects pod KV/queue metrics."],
      ["2. Admission & Tokenize", "Engine checks Little's Law queue limits; tokenizer applies chat template and converts text to integer token IDs in EngineCore."],
      ["3. Prefix & Block Alloc", "PrefixCacheManager matches hashed 16-token blocks (skipping prefill on hits) and PagedKVPool allocates physical blocks for remaining prompt chunks."],
      ["4. Prefill & Decode", "ContinuousScheduler packs prefill chunks + active decodes into a single ragged GPU pass (FlashAttention + Marlin/FP8 + CUDA Graph)."],
      ["5. SSE Token Stream", "Each sampled token ID is detokenized incrementally and pushed over HTTP Server-Sent Events (data: {...}) until EOS, freeing KV blocks immediately."],
    ];
    const renderSse = (i) => {
      sseBtns.querySelectorAll("button").forEach((b, idx) => b.classList.toggle("active", idx === i));
      sseDetail.innerHTML = `<strong style="color:var(--heading);">${STEPS[i][0]}</strong><p style="margin-top:0.35rem;margin-bottom:0;">${STEPS[i][1]}</p>`;
    };
    STEPS.forEach(([lbl], i) => {
      const b = document.createElement("button");
      b.className = "btn small" + (i === 0 ? " active" : "");
      b.textContent = lbl;
      b.addEventListener("click", () => renderSse(i));
      sseBtns.appendChild(b);
    });
    renderSse(0);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initPipelineStepper();
  initRoofline();
  initMetricsSimulator();
  initVramCalculator();
  initKvCalculator();
  initEngineSimulators();
  initGlossary();
  initParallelism();
  initVllmAndCloud();
  initEconomics();
  initMoeAndSse();
});
