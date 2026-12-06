"""Convert a percent-cell .py notebook source to .ipynb and execute it.

    python notebooks/build_notebook.py          # builds notebooks/theophylline_pk.ipynb
"""
import re
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else "theophylline_pk.py"
src = (HERE / name).read_text()

cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    body = body.strip("\n")
    if "[markdown]" in header:
        md = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#")
                       for line in body.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(body))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
out = HERE / Path(name).with_suffix(".ipynb").name
nbformat.write(nb, out)
print("wrote", out)
