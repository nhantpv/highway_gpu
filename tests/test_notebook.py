"""The Kaggle notebook's first cell carries the previous session's results over before anything can fail, and never
lets a session start the training again from scratch unless it is marked as the first."""
import glob
import json
import os
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "kaggle_notebook.ipynb"
PREVIOUS = b"the previous session's results.tar"


def code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def fake_kaggle(tmp_path, code=True, previous=True):
    root = tmp_path.as_posix() + "/kaggle"
    if code:
        (Path(root, "input", "code", "highway_gpu", "hgpu")).mkdir(parents=True)
        Path(root, "input", "code", "highway_gpu", "VERSION").write_text("abc", encoding="utf-8")
    if previous:
        Path(root, "input", "previous").mkdir(parents=True)
        Path(root, "input", "previous", "results.tar").write_bytes(PREVIOUS)
    Path(root, "working").mkdir(parents=True)
    return root


def run_first_cell(root, first_session=False):
    """The cell as written, on a fake /kaggle tree; glob's paths in Kaggle's (POSIX) form."""
    source, n = re.subn(r"^FIRST_SESSION = False", f"FIRST_SESSION = {first_session}", code_cells()[0], flags=re.M)
    assert n == 1
    source = source.replace("/kaggle", root).replace("glob.glob(", "posix_glob(")
    exec(source, {"posix_glob": lambda p, **k: [x.replace(os.sep, "/") for x in glob.glob(p, **k)]})


def archive(root):
    path = Path(root, "working", "results.tar")
    return path.read_bytes() if path.exists() else None


def test_the_first_cell_carries_the_previous_results_over(tmp_path):
    root = fake_kaggle(tmp_path)
    run_first_cell(root)
    assert archive(root) == PREVIOUS


def test_the_previous_results_are_carried_over_before_anything_can_fail(tmp_path):
    root = fake_kaggle(tmp_path, code=False)
    with pytest.raises(IndexError):
        run_first_cell(root)
    assert archive(root) == PREVIOUS


def test_a_copy_cut_short_is_done_again(tmp_path):
    root = fake_kaggle(tmp_path)
    Path(root, "working", "results.tar.tmp").write_bytes(b"half")
    run_first_cell(root)
    assert archive(root) == PREVIOUS


def test_a_session_without_previous_results_stops_unless_it_is_the_first(tmp_path):
    root = fake_kaggle(tmp_path, previous=False)
    with pytest.raises(RuntimeError, match="FIRST_SESSION"):
        run_first_cell(root)
    run_first_cell(root, first_session=True)


def test_a_later_session_marked_as_the_first_stops_but_keeps_the_results(tmp_path):
    root = fake_kaggle(tmp_path)
    with pytest.raises(RuntimeError, match="FIRST_SESSION"):
        run_first_cell(root, first_session=True)
    assert archive(root) == PREVIOUS
