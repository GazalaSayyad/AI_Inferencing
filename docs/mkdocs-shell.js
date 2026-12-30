"use strict";

/* ============================================================================
   Shared MkDocs-Style Navigation Shell, Active Highlight & Right-Side TOC
   ============================================================================ */
(function () {
  const NAV_GROUPS = [
    {
      title: "Getting Started",
      items: [
        { id: "home", label: "Home & Architecture Map", path: "index.html" },
        { id: "lab", label: "Interactive Simulators & Glossary", path: "lab.html" },
      ],
    },
    {
      title: "Step-by-Step Technical Docs",
      items: [
        { id: "step-01", label: "01. Foundations & Roofline Physics", path: "pages/01-foundations.html" },
        { id: "step-02", label: "02. Metrics, Batching & Queuing", path: "pages/02-metrics-and-batching.html" },
        { id: "step-03", label: "03. Formats, PTQ & Marlin Kernels", path: "pages/03-formats-and-quantization.html" },
        { id: "step-04", label: "04. KV Cache, FlashAttn & SpecDec", path: "pages/04-kv-cache-and-optimizations.html" },
        { id: "step-05", label: "05. From-Scratch Inference Engine", path: "pages/05-from-scratch-engine.html" },
        { id: "step-06", label: "06. Serving Engines & Cloud llm-d", path: "pages/06-serving-engines-and-cloud.html" },
        { id: "step-07", label: "07. Triton, Evals, MoE & SRE Ops", path: "pages/07-kernels-moe-and-ops.html" },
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

  document.addEventListener("DOMContentLoaded", () => {
    const body = document.body;
    const rootPrefix = body.getAttribute("data-root") || "";
    const activeId = body.getAttribute("data-page") || "home";

    buildSidebar(rootPrefix, activeId);
    buildToc();
    buildPager(rootPrefix, activeId);

    const menuBtn = document.getElementById("mk-menu-btn");
    const sidebar = document.getElementById("mk-sidebar");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    }
  });
})();
