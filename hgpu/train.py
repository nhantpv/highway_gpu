"""Train the runs of one group in lockstep: each run is one slot of a BatchEnv and one run of a batched agent.

A run follows the protocol of `src.train.training_loop`: its env is seeded once, at the first reset, with the run's
seed; the agent observes the action it proposed; every total_steps / curve_points steps the greedy policy is
evaluated on the curve seeds. Each run's folder is written as src/train.py writes it (config.json,
train_episodes.csv, curve.csv, snapshots/, model.pt, timing.json, DONE), so the analysis code of m2_rl_project
reads it unchanged; config.json also says which trainer made it.

A group is checkpointed as a whole in results/<scale>/hgpu_groups/<group id>.pt at every curve point, every
`checkpoint_minutes` and when it stops early, and continues exactly from there with the same code and libraries.

    python -m hgpu.train --scale full --exp E1 E2 E3b E4b E5 E6 --algo ddqn --device cuda:0 --hours 11.5
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from hgpu.agents import DDQN_SHARED, PPO_SHARED, BatchDDQN, BatchPPO
from hgpu.env import PARTNERS, REASONS, BatchEnv
from src.config import ProjectConfig, RunSpec, expand_many, load_config
from src.envs.make_env import env_spec_for_run
from src.envs.record import ACTION_NAMES, StepRecord
from src.eval.evaluate import episode_columns, episode_row
from src.provenance import library_versions
from src.train import (CHECKPOINT, TIMING_VARIANT, _compared_keys, _numeric_mean, _write_atomically, config_matches,
                       is_done, run_dir, snapshot_path)

ROOT = Path(__file__).resolve().parent.parent
CODE_DIRS = ("hgpu", "src", "configs")
GROUPS = "hgpu_groups"
EPISODE_COLUMNS = ["episode", "step", "ret", "length", "crashed", "mean_speed", "interventions", "density"]
AGENTS = {"ddqn": (BatchDDQN, DDQN_SHARED), "ppo": (BatchPPO, PPO_SHARED)}


def code_hash() -> str:
    """A hash of the code and configuration a checkpoint may only continue with."""
    h = hashlib.sha256()
    for top in CODE_DIRS:
        for path in sorted((ROOT / top).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".yaml") and "__pycache__" not in path.parts:
                h.update(path.relative_to(ROOT).as_posix().encode())
                h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


CODE_HASH = code_hash()   # the code this process loaded: edits made while it trains do not count


def code_version() -> dict:
    """The highway_gpu commit: from git, or from the VERSION file of a package made without git."""
    try:
        log = subprocess.run(["git", "log", "-1", "--format=%H"], cwd=ROOT, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain", "--", *CODE_DIRS], cwd=ROOT, capture_output=True,
                                text=True)
        if log.returncode == 0 and log.stdout.strip() and status.returncode == 0:
            return {"commit": log.stdout.strip(), "dirty": bool(status.stdout.strip())}
    except OSError:
        pass
    version = ROOT / "VERSION"
    if version.exists():
        text = version.read_text(encoding="utf-8").strip()
        return {"commit": text.removesuffix("+dirty"), "dirty": text.endswith("+dirty")}
    return {"commit": "unknown", "dirty": True}


CODE_VERSION = code_version()   # likewise taken when the code was loaded


def _group_key(run: RunSpec, cfg: ProjectConfig) -> tuple:
    if run.variant == TIMING_VARIANT:
        raise ValueError(f"{run.run_id}: TIMING runs measure the speed of one run on one CPU; train them with "
                         f"src.train, not in a group")
    if run.algo not in AGENTS:
        raise ValueError(f"unknown algorithm {run.algo!r}; expected 'ddqn' or 'ppo'")
    params = cfg.algo_params(run.algo, run.variant)
    shared = AGENTS[run.algo][1]
    return run.algo, run.obs, tuple(repr(params.get(k, 1 if k == "updates_per_step" else None)) for k in shared)


def make_groups(runs: Sequence[RunSpec], cfg: ProjectConfig, max_runs: int) -> list[list[RunSpec]]:
    """Runs that can share a batch (algorithm, observation, network shape and update schedule), in their order,
    cut into groups of at most `max_runs`."""
    by_key: dict[tuple, list[RunSpec]] = {}
    for run in runs:
        by_key.setdefault(_group_key(run, cfg), []).append(run)
    return [g[i:i + max_runs] for g in by_key.values() for i in range(0, len(g), max_runs)]


def group_id(runs: Sequence[RunSpec]) -> str:
    return hashlib.sha1("\n".join(sorted(r.run_id for r in runs)).encode()).hexdigest()[:12]


def read_members(path: Path) -> dict:
    """A group's members file: {"runs": [...]}, plus "finished": true once every run's files are written."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"group file {path} cannot be read ({e}): rewrite it as {{\"runs\": [...]}} with the "
                         f"run_ids stored in {path.with_suffix('.pt')}, or delete both to train those runs from "
                         f"the start") from e


def complete_finish(members: Path, dirs: Sequence[Path]) -> None:
    """Mark a group's runs done (their files are all written) and remove the group's files. A run folder deleted
    since is left out: as with src.train, that run is trained again."""
    for d in dirs:
        if d.is_dir() and not is_done(d):
            (d / "DONE").write_text("", encoding="utf-8")
    ckpt = members.with_suffix(".pt")
    for path in (ckpt, ckpt.with_name(ckpt.name + ".tmp"), members):
        try:
            path.unlink(missing_ok=True)
        except OSError as e:  # the runs are finished: a leftover file costs only disk space
            print(f"warning: {path} not removed ({e})", flush=True)


def _to_record(cols: dict, i: int) -> StepRecord:
    return StepRecord(
        t=int(cols["t"][i]), x=float(cols["x"][i]), dx=float(cols["dx"][i]), speed=float(cols["speed"][i]),
        v_long=float(cols["v_long"][i]), lane=int(cols["lane"][i]), target_lane=int(cols["target_lane"][i]),
        target_speed=float(cols["target_speed"][i]), crashed=bool(cols["crashed"][i]),
        front_gap=float(cols["front_gap"][i]), front_ttc=float(cols["front_ttc"][i]),
        proposed_action=int(cols["proposed_action"][i]), executed_action=int(cols["executed_action"][i]),
        shield_reason=REASONS[int(cols["shield_reason"][i])], lane_changed=bool(cols["lane_changed"][i]),
        speed_changed=bool(cols["speed_changed"][i]), env_reward=float(cols["env_reward"][i]),
        crash_partner=PARTNERS[int(cols["crash_partner"][i])])


def evaluate_runs(agent, env: BatchEnv, runs: Sequence[RunSpec], cfg: ProjectConfig,
                  seeds: Sequence[int]) -> list[pd.DataFrame]:
    """`src.eval.evaluate.evaluate` of each run's greedy policy; `env` has one slot per (run, seed), run-major."""
    n_runs, n_seeds = len(runs), len(seeds)
    slot_seeds = [int(s) for _ in runs for s in seeds]
    obs = env.reset(slot_seeds)
    alive = [True] * len(slot_seeds)
    records = [[] for _ in slot_seeds]
    returns = [0.0] * len(slot_seeds)
    times = [[] for _ in slot_seeds]
    while any(alive):
        start = time.perf_counter()
        action = agent.greedy(obs.view(n_runs, n_seeds, -1)).reshape(-1)
        per_slot = (time.perf_counter() - start) / sum(alive)
        obs, reward, terminated, truncated, rec = env.step(action.to(env.device))
        cols = {k: v.cpu().tolist() for k, v in rec.items()}
        rewards = reward.cpu().tolist()
        done = (terminated | truncated).cpu().tolist()
        for i in range(len(slot_seeds)):
            if alive[i]:
                records[i].append(_to_record(cols, i))
                returns[i] += rewards[i]
                times[i].append(per_slot)
                alive[i] = not done[i]
    frames = []
    for r in range(n_runs):
        rows = [episode_row(records[i], returns[i], 1000.0 * float(np.mean(times[i])), slot_seeds[i], cfg)
                for i in range(r * n_seeds, (r + 1) * n_seeds)]
        frames.append(pd.DataFrame(rows, columns=episode_columns(cfg)))
    return frames


class GroupTrainer:
    def __init__(self, runs: Sequence[RunSpec], scale: str, cfg: ProjectConfig, results_root: Path = Path("results"),
                 device: str | torch.device = "cpu", exact: bool = True):
        if len(make_groups(runs, cfg, max_runs=len(runs))) != 1:
            raise ValueError("these runs cannot share a batch: form the groups with make_groups")
        self.runs, self.scale, self.cfg = sorted(runs, key=lambda r: r.run_id), scale, cfg   # one row order
        self.root, self.device, self.exact = Path(results_root), torch.device(device), exact
        self.sc = cfg.scales[scale]
        if self.sc.total_steps is None:
            raise ValueError(f"scale {scale!r} has no step budget yet (total_steps is null)")
        self.total = self.sc.total_steps
        self.dirs = [run_dir(self.root, scale, r.run_id) for r in self.runs]
        self.id = group_id(self.runs)
        self.groups_dir = self.root / scale / GROUPS
        self.ckpt = self.groups_dir / f"{self.id}.pt"
        self.members = self.groups_dir / f"{self.id}.json"
        self.algo = self.runs[0].algo
        self.params = [cfg.algo_params(r.algo, r.variant) for r in self.runs]
        self.specs = [env_spec_for_run(r, cfg) for r in self.runs]

    # ------------------------------------------------------------------------------------------ bookkeeping
    def _compared(self) -> list[dict]:
        return [_compared_keys(r, self.scale, self.cfg) for r in self.runs]

    def _check_other_groups(self) -> None:
        mine = {r.run_id for r in self.runs}
        for path in sorted(self.groups_dir.glob("*.json")) if self.groups_dir.is_dir() else []:
            if path == self.members:
                continue
            theirs = set(read_members(path)["runs"])
            if theirs & mine:
                raise ValueError(f"{sorted(theirs & mine)} also belong to another group, unfinished, whose progress "
                                 f"is in {path.with_suffix('.pt')}: run that group again (the same command as "
                                 f"before), or delete {path} and {path.with_suffix('.pt')} to give its progress up")

    def _resume_problem(self, payload: dict) -> str | None:
        if payload["code_hash"] != CODE_HASH:
            return "the code changed since the group started"
        versions = library_versions()
        if payload["versions"] != versions:
            return f"the library versions changed ({payload['versions']} then, {versions} now)"
        if payload["run_ids"] != [r.run_id for r in self.runs] or \
                payload["compared"] != json.loads(json.dumps(self._compared())):
            return "the configuration changed"
        if payload["device"] != str(self.device) or payload["exact"] != self.exact:
            return f"it ran on {payload['device']} (exact={payload['exact']}); resume it there"
        return None

    def _load(self) -> dict | None:
        if not self.ckpt.exists():
            return None
        try:
            payload = torch.load(self.ckpt, weights_only=False)   # each tensor back on the device it was saved on
            reason = self._resume_problem(payload)
        except Exception as e:  # a garbled file can fail in many ways
            reason = f"the checkpoint cannot be read ({type(e).__name__}: {e})"
        if reason is not None:
            raise ValueError(f"cannot resume group {self.id} from {self.ckpt}: {reason}. Run it with the code, "
                             f"libraries and configuration it started with, or delete {self.ckpt} and {self.members} "
                             f"to train its runs from the start")
        return payload

    def _start_fresh(self) -> None:
        for d in self.dirs:
            if (d / CHECKPOINT).exists():
                raise ValueError(f"{d} holds a checkpoint of src.train: resume that run with src.train, or move the "
                                 f"folder to results/{self.scale}/superseded/ to give its progress up")
            if d.exists():
                shutil.rmtree(d)
        state = CODE_VERSION
        trainer = {"name": "hgpu", "group": self.id, "group_runs": [r.run_id for r in self.runs],
                   "device": str(self.device), "exact": self.exact, "code_hash": CODE_HASH}
        for run, d in zip(self.runs, self.dirs):
            d.mkdir(parents=True)
            config = {"run_id": run.run_id, "run": dataclasses.asdict(run), "scale": self.scale,
                      **_compared_keys(run, self.scale, self.cfg),
                      "shield": dataclasses.asdict(self.cfg.shield), "ttc_threshold": self.cfg.ttc_threshold,
                      "intervention_penalty": self.cfg.intervention_penalty, "versions": library_versions(),
                      "git_commit": state["commit"], "git_dirty": state["dirty"], "trainer": trainer}
            (d / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.groups_dir.mkdir(parents=True, exist_ok=True)
        members = {"runs": [r.run_id for r in self.runs]}
        _write_atomically(self.members, lambda f: f.write(json.dumps(members, indent=2).encode()))

    def _new_state(self, env: BatchEnv) -> dict:
        obs = env.reset([r.seed for r in self.runs])
        cls = AGENTS[self.algo][0]
        agent = cls(obs.shape[1], len(ACTION_NAMES), self.params, [r.seed for r in self.runs], self.total,
                    self.device)
        n, dev = len(self.runs), env.device
        return {"env": env, "agent": agent, "step": 0, "obs": obs,
                "episode": [0] * n, "ret": torch.zeros(n, dtype=torch.float64, device=dev),
                "length": torch.zeros(n, dtype=torch.int64, device=dev),
                "speeds": torch.zeros(n, max(1, math.ceil(env.duration)), dtype=torch.float64, device=dev),  # per step
                "interventions": torch.zeros(n, dtype=torch.int64, device=dev),
                "episodes": [[] for _ in self.runs], "curve": [[] for _ in self.runs],
                "diag_sums": {}, "diag_counts": {}, "eval_seconds": 0.0, "train_seconds": 0.0, "resumes": 0}

    # ---------------------------------------------------------------------------------------------- outputs
    def _frames(self, st: dict, r: int) -> dict[str, pd.DataFrame]:
        return {"train_episodes.csv": pd.DataFrame(st["episodes"][r], columns=EPISODE_COLUMNS),
                "curve.csv": pd.DataFrame(st["curve"][r])}

    def _save_checkpoint(self, st: dict, trained: float) -> None:
        payload = {"code_hash": CODE_HASH, "versions": library_versions(),
                   "compared": json.loads(json.dumps(self._compared())), "run_ids": [r.run_id for r in self.runs],
                   "device": str(self.device), "exact": self.exact, **st, "train_seconds": trained,
                   "rng": {"random": random.getstate(), "numpy": np.random.get_state(),
                           "torch": torch.get_rng_state()}}
        _write_atomically(self.ckpt, lambda f: torch.save(payload, f))

    def _finish(self, st: dict, trained: float) -> None:
        for r, d in enumerate(self.dirs):
            for name, frame in self._frames(st, r).items():
                _write_atomically(d / name, lambda f, frame=frame: frame.to_csv(f, index=False))
            _write_atomically(d / "model.pt", lambda f, r=r: st["agent"].save_run(r, f))
            timing = {"train_seconds": trained, "eval_seconds": st["eval_seconds"],
                      "steps_per_second": self.total / trained if trained > 0 else float("nan"),
                      "resumes": st["resumes"], "group_runs": len(self.runs)}
            _write_atomically(d / "timing.json",
                              lambda f, t=timing: f.write(json.dumps(t, indent=2).replace("\n", os.linesep).encode()))
        members = {"runs": [r.run_id for r in self.runs], "finished": True}   # every run's files are written
        _write_atomically(self.members, lambda f: f.write(json.dumps(members, indent=2).encode()))
        self._mark_done()

    def _finishing(self) -> bool:
        return self.members.exists() and read_members(self.members).get("finished", False)

    def _mark_done(self) -> None:
        complete_finish(self.members, self.dirs)

    # -------------------------------------------------------------------------------------------- training
    def run(self, hours: float | None = None, checkpoint_minutes: float | None = 30.0,
            until_step: int | None = None) -> bool:
        """Train until the end (True), or until `hours` have passed or `until_step` is done (False, after a
        checkpoint: the same call continues the group)."""
        done = [is_done(d) for d in self.dirs]
        finishing = self._finishing()   # a finish stopped after every run's files were written: only DONE is missing
        if all(done) or finishing:
            for run, d, finished in zip(self.runs, self.dirs, done):
                if finished and not config_matches(d, run, self.scale, self.cfg):
                    raise ValueError(f"{run.run_id} finished with a different configuration: move it to "
                                     f"results/{self.scale}/superseded/ or restore the configuration")
            if finishing:
                self._mark_done()
            deleted = [r.run_id for r, d in zip(self.runs, self.dirs) if not is_done(d)]
            if deleted:
                raise ValueError(f"the folders of {deleted} were deleted after group {self.id} finished: train them "
                                 f"again (python -m hgpu.train does)")
            return True
        if any(done):
            raise ValueError(f"group {self.id} has finished and unfinished runs: form groups from unfinished runs "
                             f"only (python -m hgpu.train does)")
        self._check_other_groups()
        st = self._load()
        if st is None:
            env = BatchEnv(self.cfg, self.specs, self.device, self.exact)   # a group it refuses writes nothing
            self._start_fresh()
            st = self._new_state(env)
        else:
            missing = [r.run_id for r, d in zip(self.runs, self.dirs) if not config_matches(d, r, self.scale, self.cfg)]
            if missing:   # src.train does not resume a run without its config.json either
                raise ValueError(f"group {self.id} is unfinished but the folders of {missing} are missing or lost "
                                 f"their config.json: put them back, or delete {self.ckpt} and {self.members} to "
                                 f"train the whole group again")
            st["resumes"] += 1
            random.setstate(st["rng"]["random"])
            np.random.set_state(st["rng"]["numpy"])
            torch.set_rng_state(st["rng"]["torch"])
            for key in ("code_hash", "versions", "compared", "run_ids", "device", "exact", "rng"):
                st.pop(key)
            print(f"resuming group {self.id} ({len(self.runs)} runs) from step {st['step']}", flush=True)
        return self._train(st, hours, checkpoint_minutes, until_step)

    def _train(self, st: dict, hours, checkpoint_minutes, until_step) -> bool:
        env, agent = st["env"], st["agent"]
        n = len(self.runs)
        rows = torch.arange(n, device=env.device)
        curve_steps = {round(k * self.total / self.sc.curve_points) for k in range(1, self.sc.curve_points + 1)}
        curve_seeds = self.cfg.eval_seeds("curve", self.sc.curve_episodes)
        eval_env = None
        start = last_save = time.perf_counter()
        train_before, eval_before = st["train_seconds"], st["eval_seconds"]

        def trained() -> float:
            return train_before + (time.perf_counter() - start) - (st["eval_seconds"] - eval_before)

        obs = st["obs"]
        while st["step"] < self.total:
            st["step"] = step = st["step"] + 1
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, rec = env.step(action.to(env.device))
            diag = agent.observe(obs, action, reward, next_obs, terminated, truncated)
            st["ret"] += reward
            st["speeds"][rows, st["length"]] = rec["speed"]
            st["length"] += 1
            st["interventions"] += (rec["shield_reason"] != 0).to(torch.int64)
            for k, v in diag.items():
                st["diag_sums"][k] = st["diag_sums"].get(k, 0.0) + v.detach().cpu().to(torch.float64)
                st["diag_counts"][k] = st["diag_counts"].get(k, 0) + 1
            if step in curve_steps:
                t0 = time.perf_counter()
                if eval_env is None:
                    eval_env = BatchEnv(self.cfg, [sp for sp in self.specs for _ in curve_seeds], self.device,
                                        self.exact)
                frames = evaluate_runs(agent, eval_env, self.runs, self.cfg, curve_seeds)
                st["eval_seconds"] += time.perf_counter() - t0
                for r, frame in enumerate(frames):
                    row = {"step": step, **_numeric_mean(frame)}
                    row.update({f"diag_{k}": float(v[r]) / st["diag_counts"][k] for k, v in st["diag_sums"].items()})
                    st["curve"][r].append(row)
                st["diag_sums"].clear()
                st["diag_counts"].clear()
                for r, d in enumerate(self.dirs):
                    for name, frame in self._frames(st, r).items():
                        frame.to_csv(d / name, index=False)
            ended = (terminated | truncated).cpu()
            if bool(ended.any()):
                ended_rows = ended.nonzero().flatten().tolist()
                densities = env.current_density
                crashed = rec["crashed"].cpu().tolist()
                for r in ended_rows:
                    length = int(st["length"][r])
                    st["episodes"][r].append({
                        "episode": st["episode"][r], "step": step, "ret": float(st["ret"][r]), "length": length,
                        "crashed": bool(crashed[r]),
                        "mean_speed": float(np.mean(st["speeds"][r, :length].cpu().numpy())),
                        "interventions": int(st["interventions"][r]), "density": densities[r]})
                    st["episode"][r] += 1
                idx = torch.as_tensor(ended_rows, device=env.device)
                next_obs = next_obs.clone()
                next_obs[idx] = env.reset_slots(ended_rows, [None] * len(ended_rows))
                st["ret"][idx] = 0.0
                st["length"][idx] = 0
                st["interventions"][idx] = 0
            obs = st["obs"] = next_obs
            if step in self.sc.snapshot_steps:
                for r, d in enumerate(self.dirs):
                    snapshot_path(d, step).parent.mkdir(exist_ok=True)
                    _write_atomically(snapshot_path(d, step), lambda f, r=r: agent.save_run(r, f))
            if step == self.total:
                break
            stop = (until_step is not None and step >= until_step) or \
                   (hours is not None and time.perf_counter() - start >= hours * 3600)
            due = step in curve_steps or (checkpoint_minutes is not None and
                                          time.perf_counter() - last_save >= checkpoint_minutes * 60)
            if stop or due:
                self._save_checkpoint(st, trained())
                last_save = time.perf_counter()
            if stop:
                print(f"group {self.id}: stopped at step {step} of {self.total}; the same command continues it",
                      flush=True)
                return False
        self._finish(st, trained())
        return True


def pending_runs(runs: Sequence[RunSpec], scale: str, cfg: ProjectConfig, results_root: Path) -> list[RunSpec]:
    out = []
    for run in runs:
        d = run_dir(results_root, scale, run.run_id)
        if not is_done(d):
            out.append(run)
        elif not config_matches(d, run, scale, cfg):
            raise ValueError(f"{run.run_id} finished with a different configuration: move it to "
                             f"results/{scale}/superseded/ or restore the configuration")
    return out


def plan_groups(runs: Sequence[RunSpec], scale: str, cfg: ProjectConfig, results_root: Path,
                max_runs: int) -> list[list[RunSpec]]:
    """First the unfinished groups on disk whose runs are all asked for, as they were formed (so a group
    continues whatever else is asked), then groups of the other unfinished runs. A group whose finish stopped
    after every run's files were written is completed whatever is asked."""
    by_id = {r.run_id: r for r in runs}
    groups_dir = Path(results_root) / scale / GROUPS
    groups, taken = [], set()
    for path in sorted(groups_dir.glob("*.json")) if groups_dir.is_dir() else []:
        info = read_members(path)
        members = info["runs"]
        if info.get("finished"):
            complete_finish(path, [run_dir(results_root, scale, m) for m in members])
            continue
        if all(m in by_id for m in members):
            groups.append([by_id[m] for m in members])
            taken.update(members)
    rest = pending_runs([r for r in runs if r.run_id not in taken], scale, cfg, results_root)
    return groups + make_groups(rest, cfg, max_runs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train runs of the experiment matrix in lockstep groups.")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--exp", nargs="+", required=True, help="experiments of configs/experiments.yaml")
    parser.add_argument("--algo", choices=sorted(AGENTS), help="only the runs of this algorithm")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fast", action="store_true",
                        help="torch math on the device instead of numpy's: faster on a GPU, not bit-identical")
    parser.add_argument("--hours", type=float, help="stop (after a checkpoint) once this much time has passed")
    parser.add_argument("--checkpoint-minutes", type=float, default=30.0)
    parser.add_argument("--max-runs", type=int, default=80, help="the most runs in one group")
    parser.add_argument("--threads", type=int, help="torch CPU threads")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config()
    runs = [r for r in expand_many(cfg, args.exp, args.scale) if args.algo is None or r.algo == args.algo]
    timing = [r for r in runs if r.variant == TIMING_VARIANT]
    if timing:
        print(f"skipping {len(timing)} TIMING runs: they measure one run on one CPU, train them with src.train")
    runs = [r for r in runs if r.variant != TIMING_VARIANT]
    groups = plan_groups(runs, args.scale, cfg, Path(args.results), args.max_runs)
    print(f"{sum(map(len, groups))} runs to train in {len(groups)} groups on {args.device}", flush=True)
    start = time.perf_counter()
    for i, group in enumerate(groups, 1):
        left = None if args.hours is None else args.hours - (time.perf_counter() - start) / 3600
        if left is not None and left <= 0:
            print(f"time is up: {len(groups) - i + 1} groups wait; the same command continues them", flush=True)
            return 0
        print(f"group {i}/{len(groups)}: {len(group)} {group[0].algo} runs ({group[0].obs})", flush=True)
        trainer = GroupTrainer(group, args.scale, cfg, Path(args.results), args.device, exact=not args.fast)
        if not trainer.run(hours=left, checkpoint_minutes=args.checkpoint_minutes):
            return 0
    print("all groups finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
