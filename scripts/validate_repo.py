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
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "docs" / "app.js").read_text(encoding="utf-8")
    glossary = (ROOT / "docs" / "glossary.js").read_text(encoding="utf-8")
    css = (ROOT / "docs" / "styles.css").read_text(encoding="utf-8")

    assert len(css) > 500, "styles.css looks unexpectedly small"
    assert "INFERENCE_GLOSSARY" in glossary, "glossary.js missing INFERENCE_GLOSSARY"
    ids_in_html = set(re.findall(r'id="([^"]+)"', html))
    ids_in_js = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    missing = ids_in_js - ids_in_html
    assert not missing, f"IDs referenced in app.js missing from index.html: {missing}"
    print(f"OK: Validated docs/index.html, styles.css, glossary.js, app.js ({len(ids_in_js)} interactive bindings).")


def validate_src() -> None:
    for py_file in (ROOT / "src").glob("*.py"):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    print("OK: Validated src/*.py syntax.")


if __name__ == "__main__":
    validate_notebooks()
    validate_docs()
    validate_src()
