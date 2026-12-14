"""The Kaggle notebook passes the previous session's results on, even when a later cell fails."""
import glob
import json
import os
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "kaggle_notebook.ipynb"


def code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_the_first_cell_carries_the_previous_results_over(tmp_path):
    root = tmp_path.as_posix() + "/kaggle"
    code = Path(root, "input", "code", "highway_gpu")
    (code / "hgpu").mkdir(parents=True)
    (code / "VERSION").write_text("abc", encoding="utf-8")
    run = Path(root, "input", "previous", "results", "full", "runs", "r")
    run.mkdir(parents=True)
    (run / "DONE").write_text("", encoding="utf-8")
    Path(root, "working").mkdir()
    # the cell as written, on a fake /kaggle tree; glob's paths in Kaggle's (POSIX) form
    source = code_cells()[0].replace("/kaggle", root).replace("glob.glob(", "posix_glob(")
    exec(source, {"posix_glob": lambda p, **k: [x.replace(os.sep, "/") for x in glob.glob(p, **k)]})
    assert Path(root, "working", "results", "full", "runs", "r", "DONE").exists()
