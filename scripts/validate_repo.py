"""Repository validation script: checks notebooks, Python syntax, and GitHub Pages assets."""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def validate_notebooks() -> None:
    nb_dir = ROOT / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 7, f"Expected 7 notebooks, found {len(nbs)}"

    for nb_path in nbs:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"{nb_path.name}: nbformat must be 4"
        assert len(data.get("cells", [])) >= 6, f"{nb_path.name}: too few cells"
        metadata = data.get("metadata", {})
        assert metadata.get("accelerator") == "GPU", f"{nb_path.name}: Colab accelerator must be GPU"
        assert metadata.get("colab", {}).get("gpuType") == "T4", f"{nb_path.name}: Colab GPU type must be T4"

        code_sources = [
            "".join(cell["source"])
            for cell in data["cells"]
            if cell["cell_type"] == "code"
        ]
        all_code = "\n".join(code_sources)
        assert (
            "CUDA is required for this GPU notebook" in all_code
            or "vLLM requires a CUDA GPU" in all_code
        ), f"{nb_path.name}: missing a CUDA runtime guard"

        for idx, cell in enumerate(data["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                # Strip Colab shell magic lines (!pip ...) before Python AST syntax check
                py_lines = [
                    line for line in src.splitlines()
                    if not line.lstrip().startswith("!")
                ]
                ast.parse("\n".join(py_lines), filename=f"{nb_path.name}[cell {idx}]")
    print(f"OK: Validated {len(nbs)} Colab notebooks (JSON + Python AST).")


def validate_docs() -> None:
    docs_dir = ROOT / "docs"
    html_files = [docs_dir / "index.html", docs_dir / "lab.html", *sorted((docs_dir / "pages").glob("*.html"))]
    assert len(html_files) == 9, f"Expected 9 HTML docs pages, found {len(html_files)}"

    css_main = (docs_dir / "styles.css").read_text(encoding="utf-8")
    css_mk = (docs_dir / "mkdocs.css").read_text(encoding="utf-8")
    js_app = (docs_dir / "app.js").read_text(encoding="utf-8")
    js_shell = (docs_dir / "mkdocs-shell.js").read_text(encoding="utf-8")
    js_chap = (docs_dir / "chapters.js").read_text(encoding="utf-8")
    glossary = (docs_dir / "glossary.js").read_text(encoding="utf-8")

    assert len(css_main) > 1000 and len(css_mk) > 1000, "CSS stylesheets look unexpectedly small"
    assert "INFERENCE_GLOSSARY" in glossary, "glossary.js missing INFERENCE_GLOSSARY"
    assert len(js_shell) > 500 and len(js_chap) > 500, "JS modules look unexpectedly small"

    # Verify every local href/src across all HTML pages resolves to a real file
    for html_path in html_files:
        text = html_path.read_text(encoding="utf-8")
        for attr_val in re.findall(r'(?:href|src)="([^"]+)"', text):
            if attr_val.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean_rel = attr_val.split("#")[0].split("?")[0]
            if not clean_rel:
                continue
            target = (html_path.parent / clean_rel).resolve()
            assert target.exists(), f"{html_path.name} references missing asset: {attr_val}"

    # Verify every ID referenced in app.js exists in lab.html
    lab_html = (docs_dir / "lab.html").read_text(encoding="utf-8")
    ids_in_lab = set(re.findall(r'id="([^"]+)"', lab_html))
    ids_in_js = set(re.findall(r'getElementById\("([^"]+)"\)', js_app))
    missing = ids_in_js - ids_in_lab
    assert not missing, f"IDs referenced in app.js missing from lab.html: {missing}"
    print(
        f"OK: Validated {len(html_files)} HTML docs pages, CSS/JS assets, and {len(ids_in_js)} interactive bindings."
    )


def validate_src() -> None:
    for py_file in (ROOT / "src").glob("*.py"):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    print("OK: Validated src/*.py syntax.")


if __name__ == "__main__":
    validate_notebooks()
    validate_docs()
    validate_src()
