"use strict";

/* ============================================================================
   Shared MkDocs-Style Navigation Shell, Theme Toggle, Search Modal,
   Copy-Code Buttons, Reading Progress Bar & Scroll-Spy TOC
   ============================================================================ */
(function () {
  const NAV_GROUPS = [
    {
      title: "Getting Started",
      items: [
        { id: "home", label: "Home & Reference Map", path: "index.html", desc: "Curriculum roadmap, architecture blueprint & curated inference links" },
        { id: "lab", label: "Simulators & 40-Term Glossary", path: "lab.html", desc: "All interactive Roofline, KV, PagedAttention, Parallelism & Cost labs" },
      ],
    },
    {
      title: "Step-by-Step Technical Docs",
      items: [
        { id: "step-01", label: "01. Foundations & Roofline Physics", path: "pages/01-foundations.html", desc: "Training vs inference, 5-stage loop, Qwen2.5 anatomy, T4/H100 roofline math" },
        { id: "step-02", label: "02. Metrics, Batching & Queuing", path: "pages/02-metrics-and-batching.html", desc: "TTFT, TPOT, Goodput SLOs, left-padding waste, knee point & Little's Law" },
        { id: "step-03", label: "03. Formats, PTQ & Marlin Kernels", path: "pages/03-formats-and-quantization.html", desc: "Safetensors mmap, ONNX, GGUF, GPTQ/AWQ/NF4, SmoothQuant, FP8 & Marlin" },
        { id: "step-04", label: "04. KV Cache, FlashAttn & SpecDec", path: "pages/04-kv-cache-and-optimizations.html", desc: "O(N²) to O(N) KV cache, MHA/MQA/GQA/MLA, FlashAttention SRAM tiling & Speculative Decoding" },
        { id: "step-05", label: "05. From-Scratch Inference Engine", path: "pages/05-from-scratch-engine.html", desc: "Engine optimization ladder, ContinuousScheduler, PagedKVPool, PrefixCacheManager" },
        { id: "step-06", label: "06. Serving Engines & Cloud llm-d", path: "pages/06-serving-engines-and-cloud.html", desc: "vLLM V1 vs SGLang RadixAttention vs TRT-LLM, XGrammar, GKE Gateway & P/D Disaggregation" },
        { id: "step-07", label: "07. Triton, Evals, MoE & SRE Ops", path: "pages/07-kernels-moe-and-ops.html", desc: "@triton.jit RMSNorm, Perplexity/KL-Div, Sparse MoE, TP/PP/EP/DP, Unit Economics & Runbooks" },
      ],
    },
    {
      title: "Colab Notebooks (T4 GPU)",
      items: [
        { id: "nb1", label: "Colab 01: Foundations", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/01_foundations_of_inference.ipynb" },
        { id: "nb2", label: "Colab 02: Metrics & Knee Point", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/02_performance_metrics.ipynb" },
        { id: "nb3", label: "Colab 03: Formats & Quant", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/03_model_formats_and_quantization.ipynb" },
        { id: "nb4", label: "Colab 04: KV & Speculative", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/04_kv_cache_and_optimizations.ipynb" },
        { id: "nb5", label: "Colab 05: From-Scratch Engine", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/05_from_scratch_inference_engine.ipynb" },
        { id: "nb6", label: "Colab 06: vLLM End-to-End", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/06_vllm_end_to_end_serving.ipynb" },
        { id: "nb7", label: "Colab 07: Triton, Evals & MoE", ext: "https://colab.research.google.com/github/GazalaSayyad/AI_Inferencing/blob/main/notebooks/07_kernels_quality_evals_and_moe.ipynb" },
      ],
    },
  ];

  /* Apply persisted theme immediately to prevent flash */
  const savedTheme = localStorage.getItem("ai-inf-theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);

  function buildSidebar(rootPrefix, activeId) {
    const sidebar = document.getElementById("mk-sidebar");
    if (!sidebar) return;

    sidebar.innerHTML = NAV_GROUPS.map((group) => {
      const links = group.items
        .map((item) => {
          const href = item.ext ? item.ext : rootPrefix + item.path;
          const target = item.ext ? ' target="_blank" rel="noopener"' : "";
          const cls = "mk-nav-link" + (item.id === activeId ? " active" : "");
          return `<a class="${cls}" href="${href}"${target}>${item.label}</a>`;
        })
        .join("");
      return `<div class="mk-nav-group"><div class="mk-nav-title">${group.title}</div>${links}</div>`;
    }).join("");
  }

  function buildToc() {
    const toc = document.getElementById("mk-toc");
    const article = document.getElementById("mk-article");
    if (!toc || !article) return;

    const headings = Array.from(article.querySelectorAll("h2, h3"));
    if (!headings.length) return;

    let html = '<div class="mk-toc-title">On This Page</div>';
    headings.forEach((h, idx) => {
      if (!h.id) {
        h.id = "sec-" + idx + "-" + h.textContent.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      }
      const cls = h.tagName === "H3" ? "toc-h3" : "";
      html += `<a class="${cls}" href="#${h.id}">${h.textContent}</a>`;
    });
    toc.innerHTML = html;

    // Scroll-spy active heading highlight
    const links = Array.from(toc.querySelectorAll("a"));
    const onScroll = () => {
      const scrollY = window.scrollY + 110;
      let activeIdx = 0;
      headings.forEach((h, i) => {
        if (h.offsetTop <= scrollY) activeIdx = i;
      });
      links.forEach((l, i) => l.classList.toggle("active", i === activeIdx));
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function buildPager(rootPrefix, activeId) {
    const pager = document.getElementById("mk-pager");
    if (!pager) return;
    const sequence = [...NAV_GROUPS[0].items, ...NAV_GROUPS[1].items];
    const idx = sequence.findIndex((x) => x.id === activeId);
    if (idx === -1) return;

    const prev = idx > 0 ? sequence[idx - 1] : null;
    const next = idx < sequence.length - 1 ? sequence[idx + 1] : null;

    let html = "";
    if (prev) {
      html += `<a href="${rootPrefix + prev.path}"><div class="dir">← Previous</div><div class="pg-title">${prev.label}</div></a>`;
    }
    if (next) {
      html += `<a href="${rootPrefix + next.path}" style="text-align:right;"><div class="dir">Next →</div><div class="pg-title">${next.label}</div></a>`;
    }
    pager.innerHTML = html;
  }

  function enhanceCodeBlocks() {
    const pres = document.querySelectorAll(".mk-article pre.code-pre");
    pres.forEach((pre) => {
      if (pre.closest(".code-wrap") || pre.id === "vllm-code-pre" || pre.id === "cli-output-pre") return;
      const lang = pre.getAttribute("data-lang") || "python";
      const wrap = document.createElement("div");
      wrap.className = "code-wrap";
      const bar = document.createElement("div");
      bar.className = "code-toolbar";
      bar.innerHTML = `<span>${lang}</span><button class="copy-btn" type="button">Copy</button>`;
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(bar);
      wrap.appendChild(pre);

      const btn = bar.querySelector(".copy-btn");
      btn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(pre.textContent);
          btn.textContent = "Copied!";
          setTimeout(() => { btn.textContent = "Copy"; }, 1400);
        } catch {
          btn.textContent = "Select text";
        }
      });
    });
  }

  function setupProgressBar() {
    const bar = document.createElement("div");
    bar.className = "mk-progress";
    document.body.prepend(bar);
    const update = () => {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
      bar.style.width = pct.toFixed(1) + "%";
    };
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  function setupHeaderControls(rootPrefix) {
    const right = document.querySelector(".mk-header-right");
    if (!right) return;

    // Search trigger button
    const searchBtn = document.createElement("button");
    searchBtn.type = "button";
    searchBtn.className = "mk-search-trigger";
    searchBtn.innerHTML = `<span>Search Docs &amp; Glossary</span><span class="mk-kbd">Ctrl K</span>`;
    right.prepend(searchBtn);

    // Theme toggle button
    const themeBtn = document.createElement("button");
    themeBtn.type = "button";
    themeBtn.className = "mk-theme-btn";
    const syncLabel = () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      themeBtn.textContent = cur === "dark" ? "Light Mode" : "Dark Mode";
    };
    syncLabel();
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("ai-inf-theme", next);
      syncLabel();
      window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: next } }));
    });
    right.insertBefore(themeBtn, right.children[1]);

    // Global Search Modal
    const backdrop = document.createElement("div");
    backdrop.className = "mk-modal-backdrop";
    backdrop.innerHTML = `
      <div class="mk-modal" role="dialog" aria-label="Search Documentation">
        <div class="mk-modal-head">
          <input id="mk-global-search" class="mk-modal-input" type="search" placeholder="Search chapters, concepts, metrics, kernels (e.g., Marlin, PagedAttention, llm-d, TTFT)..." />
          <button id="mk-modal-close" class="btn small" type="button">Esc</button>
        </div>
        <div id="mk-modal-results" class="mk-modal-results"></div>
      </div>
    `;
    document.body.appendChild(backdrop);

    const input = backdrop.querySelector("#mk-global-search");
    const resultsEl = backdrop.querySelector("#mk-modal-results");
    const closeBtn = backdrop.querySelector("#mk-modal-close");

    const SEARCH_ITEMS = [
      ...NAV_GROUPS[0].items.map((x) => ({ title: x.label, sub: x.desc || "Portal section", url: rootPrefix + x.path, tag: "Portal" })),
      ...NAV_GROUPS[1].items.map((x) => ({ title: x.label, sub: x.desc || "Chapter guide", url: rootPrefix + x.path, tag: "Chapter" })),
      { title: "Interactive Roofline Simulator", sub: "NVIDIA T4 / L4 / A100 / H100 Arithmetic Intensity & Ridge Point", url: rootPrefix + "pages/01-foundations.html#interactive-roofline", tag: "Lab" },
      { title: "Knee-Point & Open-Loop Queue Simulator", sub: "TTFT, TPOT, Goodput SLOs & Little's Law", url: rootPrefix + "pages/02-metrics-and-batching.html#interactive-metrics", tag: "Lab" },
      { title: "Safetensors Header & Quantization Explorer", sub: "8-byte mmap header + FP16/INT8/FP8/AWQ/Marlin VRAM", url: rootPrefix + "pages/03-formats-and-quantization.html#interactive-formats", tag: "Lab" },
      { title: "KV Cache & Speculative Decoding Lab", sub: "GQA/MQA/MLA calculator, FlashAttention & τ speedup", url: rootPrefix + "pages/04-kv-cache-and-optimizations.html#interactive-kv", tag: "Lab" },
      { title: "PagedAttention Block Pool Simulator", sub: "Allocate & free 16-tok KV blocks + Prefix Cache sharing", url: rootPrefix + "pages/05-from-scratch-engine.html#interactive-paged", tag: "Lab" },
      { title: "vLLM CLI Builder & llm-d Disaggregation", sub: "Generate GPU-tuned vllm serve commands & compare engines", url: rootPrefix + "pages/06-serving-engines-and-cloud.html#interactive-vllm", tag: "Lab" },
      { title: "TP/PP/DP, MoE & $/1M Token Calculator", sub: "Cluster sharding, Unit Economics & SRE incident playbooks", url: rootPrefix + "pages/07-kernels-moe-and-ops.html#interactive-ops", tag: "Lab" },
    ];

    // Also include glossary concepts if glossary.js is loaded or via fallback keywords
    const GLOSSARY_PREVIEW = [
      { term: "HBM vs. SRAM & Roofline Ridge Point", sub: "T4 65 TFLOPS / 320 GB/s = 203 FLOP/B", url: rootPrefix + "lab.html#sec-5-searchable-40-term-deep-technical-glossary" },
      { term: "Marlin Kernel (W4A16 Register Dequant)", sub: "4-bit weights unpacked in registers: near-4x faster matmul than FP16", url: rootPrefix + "pages/03-formats-and-quantization.html" },
      { term: "SGLang RadixAttention vs vLLM APC", sub: "LRU Radix Tree prefix sharing vs SHA-256 block hashing", url: rootPrefix + "pages/06-serving-engines-and-cloud.html" },
      { term: "GKE Inference Gateway (llm-d)", sub: "Prefix-aware L7 routing & Prefill-Decode disaggregation", url: rootPrefix + "pages/06-serving-engines-and-cloud.html" },
      { term: "Triton @triton.jit Fused RMSNorm", sub: "Single-pass SRAM row normalization", url: rootPrefix + "pages/07-kernels-moe-and-ops.html" },
    ];

    const renderResults = (query) => {
      const q = query.trim().toLowerCase();
      const glossaryItems = Array.isArray(window.INFERENCE_GLOSSARY)
        ? window.INFERENCE_GLOSSARY.map((g) => ({
            title: g.term,
            sub: g.summary,
            url: rootPrefix + "lab.html?q=" + encodeURIComponent(g.term) + "#glossary-search",
            tag: g.category,
          }))
        : GLOSSARY_PREVIEW.map((g) => ({ ...g, tag: "Glossary" }));

      const pool = [...SEARCH_ITEMS, ...glossaryItems];
      const hits = q
        ? pool.filter((item) => item.title.toLowerCase().includes(q) || item.sub.toLowerCase().includes(q) || item.tag.toLowerCase().includes(q))
        : pool.slice(0, 10);

      if (!hits.length) {
        resultsEl.innerHTML = `<div style="padding:1rem;color:var(--text-muted);font-size:0.9rem;">No matches found. Try searching <code>PagedAttention</code>, <code>Marlin</code>, <code>llm-d</code>, or open the <a href="${rootPrefix}lab.html">40-Term Glossary</a>.</div>`;
        return;
      }

      resultsEl.innerHTML = hits
        .slice(0, 14)
        .map(
          (h) => `
        <a class="mk-search-item" href="${h.url}">
          <div style="display:flex;justify-content:space-between;gap:0.5rem;align-items:center;">
            <span class="mk-search-item-title">${h.title}</span>
            <span class="cat-tag">${h.tag}</span>
          </div>
          <div class="mk-search-item-sub">${h.sub}</div>
        </a>`
        )
        .join("");
    };

    const openModal = () => {
      backdrop.classList.add("open");
      input.value = "";
      renderResults("");
      setTimeout(() => input.focus(), 20);
    };
    const closeModal = () => backdrop.classList.remove("open");

    searchBtn.addEventListener("click", openModal);
    closeBtn.addEventListener("click", closeModal);
    backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });
    input.addEventListener("input", () => renderResults(input.value));
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openModal();
      } else if (e.key === "Escape" && backdrop.classList.contains("open")) {
        closeModal();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const body = document.body;
    const rootPrefix = body.getAttribute("data-root") || "";
    const activeId = body.getAttribute("data-page") || "home";

    setupProgressBar();
    setupHeaderControls(rootPrefix);
    buildSidebar(rootPrefix, activeId);
    buildToc();
    buildPager(rootPrefix, activeId);
    enhanceCodeBlocks();

    const menuBtn = document.getElementById("mk-menu-btn");
    const sidebar = document.getElementById("mk-sidebar");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    }
  });
})();
