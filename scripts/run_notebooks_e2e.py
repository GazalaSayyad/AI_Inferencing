"""Execute Notebooks 01-05 end-to-end using nbclient (skipping !pip cells)."""

from __future__ import annotations

import copy
from pathlib import Path
import time
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "executed_notebooks"


def run_notebook(nb_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    exec_nb = copy.deepcopy(nb)

    # Filter out !pip install shell cells for local .venv execution
    filtered_cells = []
    for cell in exec_nb.cells:
        if cell.cell_type == "code":
            lines = [
                ln for ln in cell.source.splitlines()
                if not ln.lstrip().startswith("!")
            ]
            cell.source = "\n".join(lines).strip()
            if not cell.source:
                continue
        filtered_cells.append(cell)
    exec_nb.cells = filtered_cells

    # Use Agg backend for matplotlib inside headless nbclient
    agg_cell = nbformat.v4.new_code_cell("import matplotlib; matplotlib.use('Agg')")
    exec_nb.cells.insert(0, agg_cell)

    t0 = time.perf_counter()
    client = NotebookClient(
        exec_nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    dt = time.perf_counter() - t0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / nb_path.name
    nbformat.write(exec_nb, out_path)
    print(f"PASS: {nb_path.name} executed end-to-end in {dt:.1f}s -> {out_path}")


if __name__ == "__main__":
    import sys

    targets = sys.argv[1:] or [
        "01_foundations_of_inference.ipynb",
        "02_performance_metrics.ipynb",
        "03_model_formats_and_quantization.ipynb",
        "04_kv_cache_and_optimizations.ipynb",
        "05_from_scratch_inference_engine.ipynb",
    ]
    for name in targets:
        run_notebook(ROOT / "notebooks" / name)
