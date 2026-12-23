"""The Kaggle notebook's first cell carries the previous session's results over before anything can fail, and never
lets a session start the training again from scratch unless it is marked as the first."""
import glob
import json
import os
import re
import shutil
import time
import types
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "kaggle_notebook.ipynb"
PREVIOUS = b"the previous session's results.tar"
PACKED = b"packed by this session"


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
    Path(root, "tmp").mkdir()
    return root


def on_fake_kaggle(source, root):
    """The cell's /kaggle and /tmp/ paths moved under root, in one pass: root may itself contain /tmp/."""
    return re.sub(r"/kaggle|/tmp/", lambda m: root if m.group() == "/kaggle" else f"{root}/tmp/", source)


def run_first_cell(root, first_session=False):
    """The cell as written, on a fake /kaggle tree; glob's paths in Kaggle's (POSIX) form."""
    source, n = re.subn(r"^FIRST_SESSION = False", f"FIRST_SESSION = {first_session}", code_cells()[0], flags=re.M)
    assert n == 1
    source = on_fake_kaggle(source, root).replace("glob.glob(", "posix_glob(")
    namespace = {"posix_glob": lambda p, **k: [x.replace(os.sep, "/") for x in glob.glob(p, **k)]}
    exec(source, namespace)
    return namespace


class FakeSubprocess:
    """Records the training commands instead of starting them."""
    STDOUT = None

    def __init__(self):
        self.commands = []

    def Popen(self, cmd, stdout=None, **kwargs):
        self.commands.append(cmd)
        stdout.close()
        return types.SimpleNamespace(wait=lambda: 0)


def run_train_cell(namespace, rmtree=shutil.rmtree):
    """The train cell after the first one, with the training and `python -m hgpu.kaggle` faked: unpack makes the
    results folder, pack writes PACKED."""
    def run(*args):
        if args[:2] == ("hgpu.kaggle", "unpack"):
            os.makedirs(args[3])
            Path(args[3], "DONE").write_bytes(b"")
        if args[:2] == ("hgpu.kaggle", "pack"):
            Path(args[3]).write_bytes(PACKED)
        return 0
    fake = FakeSubprocess()
    namespace.update(subprocess=fake, run=run, shutil=types.SimpleNamespace(rmtree=rmtree))
    exec(code_cells()[4], namespace)
    return fake.commands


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


def switch_input(root, data, same_path=False):
    """Attach another notebook output instead of the previous one: another notebook's, or another version of the
    same notebook's output, which Kaggle may mount at the same path."""
    old = Path(root, "input", "previous", "results.tar")
    if same_path:
        old.write_bytes(data)
        return
    old.unlink()
    old.parent.rmdir()
    Path(root, "input", "newer").mkdir()
    Path(root, "input", "newer", "results.tar").write_bytes(data)


@pytest.mark.parametrize("same_path", [False, True])
def test_an_input_switched_before_training_replaces_the_copied_archive(tmp_path, same_path):
    root = fake_kaggle(tmp_path)
    run_first_cell(root)
    switch_input(root, b"the newest results.tar", same_path)
    run_first_cell(root)
    assert archive(root) == b"the newest results.tar"


@pytest.mark.parametrize("same_path", [False, True])
def test_an_input_switched_once_the_results_are_unpacked_stops(tmp_path, same_path):
    root = fake_kaggle(tmp_path)
    run_first_cell(root)
    Path(root, "working", "results").mkdir()   # the train cell unpacked the archive
    switch_input(root, b"the newest results.tar", same_path)
    with pytest.raises(RuntimeError, match="results"):
        run_first_cell(root)
    assert archive(root) == PREVIOUS


def test_the_sessions_own_archive_is_kept(tmp_path):
    root = fake_kaggle(tmp_path)
    run_train_cell(run_first_cell(root))
    switch_input(root, b"another results.tar")
    run_first_cell(root)
    assert archive(root) == PACKED


def test_the_training_stops_in_time_for_the_session_limit(tmp_path):
    """Kaggle stops a session 12 hours after it starts: the earlier cells (pip, self-check, bench) count too."""
    root = fake_kaggle(tmp_path)
    namespace = run_first_cell(root)
    namespace["SESSION_START"] -= 2 * 3600
    commands = run_train_cell(namespace)
    hours = [float(c[c.index("--hours") + 1]) for c in commands]
    assert len(hours) == 3 and all(8.9 < h <= 9.0 for h in hours)   # DDQN, PPO and the E6 group


def test_a_kernel_restart_keeps_the_session_start(tmp_path):
    root = fake_kaggle(tmp_path)
    first = run_first_cell(root)["SESSION_START"]
    time.sleep(0.05)
    assert run_first_cell(root)["SESSION_START"] == first   # a new kernel: nothing kept in memory


def test_a_removal_cut_short_leaves_no_partial_results(tmp_path):
    """The train cell removes the results once packed; a partial folder left behind would be trained on next."""
    def cut_short(path, **kwargs):
        raise OSError("cut short")
    root = fake_kaggle(tmp_path)
    namespace = run_first_cell(root)
    with pytest.raises(OSError):
        run_train_cell(namespace, rmtree=cut_short)
    assert not Path(root, "working", "results").exists()
    run_train_cell(namespace)
    assert [p.name for p in Path(root, "working").iterdir() if p.name.startswith("results")] == ["results.tar"]


@pytest.mark.parametrize("hours_ago", [5, 30])
def test_a_start_time_left_by_an_earlier_session_is_ignored(tmp_path, hours_ago):
    """Kaggle's "Persistence: Files" carries /kaggle/working over to the next interactive session, which may have
    ended early; /tmp starts empty."""
    root = fake_kaggle(tmp_path)
    started = Path(run_first_cell(root)["STARTED"])
    started.write_text(repr(time.time() - hours_ago * 3600))   # the earlier session's start, wherever it is kept
    shutil.rmtree(Path(root, "tmp"))
    Path(root, "tmp").mkdir()                                    # the next session
    assert time.time() - run_first_cell(root)["SESSION_START"] < 60


def test_every_cell_has_the_id_nbformat_4_5_requires():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert (nb["nbformat"], nb["nbformat_minor"]) >= (4, 5)
    ids = [c.get("id") for c in nb["cells"]]
    assert all(isinstance(i, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    assert len(set(ids)) == len(ids)


def test_paths_move_under_a_root_that_contains_them():
    """On Linux pytest's temporary folders are under /tmp/."""
    root = "/tmp/pytest-of-u/pytest-1/kaggle"
    assert on_fake_kaggle('"/kaggle/working" "/tmp/x"', root) == f'"{root}/working" "{root}/tmp/x"'
