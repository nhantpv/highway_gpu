"""Code version (git) and library versions recorded with every result."""
import platform
import subprocess
from pathlib import Path

import gymnasium
import highway_env
import numpy as np
import torch

CODE_PATHS = ("src", "scripts", "configs", "requirements.txt")


def library_versions() -> dict[str, str]:
    return {"python": platform.python_version(), "highway_env": highway_env.__version__,
            "gymnasium": gymnasium.__version__, "torch": torch.__version__, "numpy": np.__version__}


def _git(args: list[str], repo: Path | None) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


def git_state(repo: Path | None = None) -> dict:
    """`commit`: last commit touching code or config; `dirty`: uncommitted changes under those paths."""
    log = _git(["log", "-1", "--format=%H", "--", *CODE_PATHS], repo)
    commit = log.strip() if log and log.strip() else "unknown"
    status = _git(["status", "--porcelain", "--", *CODE_PATHS], repo)
    return {"commit": commit, "dirty": bool(status and status.strip())}
