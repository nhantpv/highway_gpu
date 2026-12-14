"""Build dist/highway_gpu_kaggle.zip: the code, configuration, reference and tests, to upload as a Kaggle Dataset.

    python scripts/package_kaggle.py
"""
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["README.md", "KAGGLE.md", "pytest.ini", "requirements-kaggle.txt", "kaggle_notebook.ipynb", "hgpu/reference.npz"]
CODE_DIRS = ("hgpu", "src", "configs")
TREES = [("hgpu", "*.py"), ("src", "*.py"), ("configs", "*.yaml"), ("tests", "*.py")]


def version() -> str:
    commit = subprocess.run(["git", "log", "-1", "--format=%H"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *CODE_DIRS], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()   # as hgpu.train.code_version judges a checkout
    return commit + ("+dirty" if dirty else "")


def main() -> int:
    v = version()
    if v.endswith("+dirty"):
        print("warning: uncommitted changes; the package is marked +dirty", file=sys.stderr)
    paths = [ROOT / f for f in FILES]
    for top, pattern in TREES:
        paths += [p for p in sorted((ROOT / top).rglob(pattern)) if "__pycache__" not in p.parts]
    out = ROOT / "dist" / "highway_gpu_kaggle.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, "highway_gpu/" + p.relative_to(ROOT).as_posix())
        z.writestr("highway_gpu/VERSION", v + "\n")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, {len(paths) + 1} files, version {v})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
