"""The results travel between Kaggle sessions as one tar file, packed and unpacked without leaving a half-done copy."""
import tarfile

import pytest

from hgpu.kaggle import done, pack, unpack


def make_results(root):
    run = root / "full" / "runs" / "r1"
    (run / "snapshots").mkdir(parents=True)
    (run / "DONE").write_text("", encoding="utf-8")
    (run / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (run / "snapshots" / "step_50.pt").write_bytes(bytes(range(256)))
    (root / "full" / "runs" / "r2").mkdir()
    (root / "full" / "runs" / "r2" / "curve.csv").write_text("step\n10\n", encoding="utf-8")
    groups = root / "full" / "hgpu_groups"
    groups.mkdir()
    (groups / "g.pt").write_bytes(b"checkpoint")
    return root


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_unpacking_gives_back_every_file(tmp_path):
    results = make_results(tmp_path / "results")
    pack(results, tmp_path / "results.tar")
    unpack(tmp_path / "results.tar", tmp_path / "back")
    assert tree(tmp_path / "back") == tree(results)
    assert done(tmp_path / "results.tar") == 1


def test_an_unpacking_cut_short_is_done_again(tmp_path):
    pack(make_results(tmp_path / "results"), tmp_path / "results.tar")
    leftover = tmp_path / "back.unpacking" / "results" / "full"
    leftover.mkdir(parents=True)
    (leftover / "half.pt").write_bytes(b"half")
    unpack(tmp_path / "results.tar", tmp_path / "back")
    assert tree(tmp_path / "back") == tree(tmp_path / "results")
    assert not (tmp_path / "back.unpacking").exists()


def test_unpacking_never_mixes_into_existing_results(tmp_path):
    pack(make_results(tmp_path / "results"), tmp_path / "results.tar")
    with pytest.raises(FileExistsError):
        unpack(tmp_path / "results.tar", tmp_path / "results")


def test_a_packing_cut_short_keeps_the_previous_archive(tmp_path, monkeypatch):
    results = make_results(tmp_path / "results")
    archive = tmp_path / "results.tar"
    archive.write_bytes(b"previous archive")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tarfile.TarFile, "add", fail)
    with pytest.raises(OSError):
        pack(results, archive)
    assert archive.read_bytes() == b"previous archive"
