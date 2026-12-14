"""The results as one file between Kaggle sessions.

A Kaggle notebook keeps /kaggle/working as its output, and the number of files an output may hold is limited (about
500 by some accounts); the full matrix writes about 900 (6 per run, 149 runs). The notebook therefore trains in a
results folder that it packs into one tar file at the end of the session and removes; the next session unpacks it.

    python -m hgpu.kaggle pack RESULTS ARCHIVE     # the results folder into one archive (replaced only when whole)
    python -m hgpu.kaggle unpack ARCHIVE RESULTS   # the archive into a new results folder
    python -m hgpu.kaggle done ARCHIVE             # how many runs of the archive are finished
"""
from __future__ import annotations

import argparse
import os
import shutil
import tarfile
from pathlib import Path

TOP = "results"   # the archive's top folder


def pack(results: Path, archive: Path) -> None:
    """Write the archive to a temporary file first, so an archive cut short never replaces a whole one."""
    tmp = archive.with_name(archive.name + ".tmp")
    with tarfile.open(tmp, "w") as tar:
        tar.add(results, arcname=TOP)
    os.replace(tmp, archive)


def unpack(archive: Path, results: Path) -> None:
    """Extract to a temporary folder first, so an extraction cut short is done again rather than used."""
    if results.exists():
        raise FileExistsError(f"{results} exists: unpack only into a new folder")
    tmp = results.with_name(results.name + ".unpacking")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    os.replace(tmp / TOP, results)
    tmp.rmdir()


def done(archive: Path) -> int:
    with tarfile.open(archive) as tar:
        return sum(name.endswith("/DONE") for name in tar.getnames())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("pack", "unpack", "done"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.action == "pack":
        pack(*args.paths)
    elif args.action == "unpack":
        unpack(*args.paths)
    else:
        print(done(*args.paths), "run xong")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
