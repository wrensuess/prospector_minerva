"""Write plot_galaxy.ipynb from plot_galaxy.py's cells ("# %%" lines; "# %% [markdown]" cells are
comments): the notebook and the script are the same code. Run after editing plot_galaxy.py:

    python examples/make_notebook.py
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = open(os.path.join(HERE, "plot_galaxy.py")).read()
    cells = []
    for block in re.split(r"^# %%", src, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        body = body.strip("\n")
        if "[markdown]" in head:
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": body.splitlines(True)})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    with open(os.path.join(HERE, "plot_galaxy.ipynb"), "w") as fh:
        json.dump(nb, fh, indent=1)
        fh.write("\n")
    print(f"plot_galaxy.ipynb: {len(cells)} cells")


if __name__ == "__main__":
    main()
