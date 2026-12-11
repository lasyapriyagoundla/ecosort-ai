"""Turn onnx_feasibility.py (cells split by '# %%') into a Kaggle .ipynb with the locked-test list embedded."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "onnx_feasibility.py").read_text()
manifest = pd.read_csv(HERE.parent / "results" / "inputs" / "split_manifest.csv")
locked = manifest[manifest["split"] == "locked_test"].sort_values("idx")
rows = [[r.image_path, r.mask_path, r.img_type, int(r.has_non_organic)] for r in locked.itertuples()]
src = src.replace("__LOCKED_JSON__", json.dumps(rows))

cells = []
for block in src.split("# %%")[1:]:
    if block.startswith(" [markdown]"):
        lines = block.split("\n")[1:]
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines).strip()
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    else:
        code = block.strip("\n")
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": code.splitlines(keepends=True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "ecosort_onnx_feasibility.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
