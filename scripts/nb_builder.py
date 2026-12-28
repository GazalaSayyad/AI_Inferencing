"""Helper utilities for generating clean, Google Colab-ready Jupyter notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def md_cell(source: str) -> dict[str, Any]:
    """Create a markdown notebook cell."""
    lines = source.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(source: str) -> dict[str, Any]:
    """Create a code notebook cell."""
    lines = source.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def colab_badge(repo_slug: str, nb_rel_path: str) -> str:
    """Return an Open-in-Colab HTML badge block for the top of a notebook."""
    url = f"https://colab.research.google.com/github/{repo_slug}/blob/main/{nb_rel_path}"
    return (
        f'<a href="{url}" target="_parent">'
        '<img src="https://colab.research.google.com/assets/colab-badge.svg" '
        'alt="Open In Colab"/></a>'
    )


def save_notebook(
    path: Path,
    cells: list[dict[str, Any]],
    title: str,
    use_gpu: bool = True,
) -> None:
    """Serialize a list of cells into a valid nbformat 4.5 Colab notebook."""
    colab_meta: dict[str, Any] = {
        "name": title,
        "provenance": [],
    }
    if use_gpu:
        colab_meta["accelerator"] = "GPU"

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": colab_meta,
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
