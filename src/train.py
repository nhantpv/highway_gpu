"""Training loop shared by both agents, and training of one run into a self-describing directory."""
import argparse
import dataclasses
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent
from src.config import ProjectConfig, RunSpec, load_config
from src.envs.make_env import MIXED_LEVELS, env_spec_for_run, make_env
from src.eval.evaluate import evaluate
from src.provenance import git_state, library_versions


def make_agent(algo: str, obs_dim: int, n_actions: int, params: Mapping, total_steps: int, seed: int):
    if algo == "ddqn":
        return DDQNAgent(obs_dim, n_actions, params, total_steps, seed)
    if algo == "ppo":
        return PPOAgent(obs_dim, n_actions, params, total_steps, seed)
    raise ValueError(f"unknown algorithm {algo!r}; expected 'ddqn' or 'ppo'")


@dataclasses.dataclass
class LoopState:
    """Where the training loop stands: enough, with the agent and the env, to continue it exactly."""
    step: int = 0                   # environment steps done
    obs: np.ndarray | None = None   # None: the env has not been reset yet
    episode: int = 0
    ret: float = 0.0
    length: int = 0
    records: list = dataclasses.field(default_factory=list)


def training_loop(agent, env, total_steps: int, seed: int, on_step: Callable[[int, dict], None] | None = None,
                  on_episode: Callable[[dict], None] | None = None,
                  on_step_end: Callable[[LoopState], None] | None = None, state: LoopState | None = None) -> None:
    """Run environment steps until `state.step == total_steps`. The env is seeded only at the first reset.

    The agent always observes the action it proposed; reward and next state come from the executed action
    (the shield, if any, is part of the environment). `on_step_end` sees the state once the step is complete,
    the next observation included: a copy of the agent, the env and that state continues the run exactly.
    """
    s = state if state is not None else LoopState()
    if s.obs is None:
        s.obs, _ = env.reset(seed=seed)
    while s.step < total_steps:
        s.step += 1
        action = agent.act(s.obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        diag = agent.observe(s.obs, action, reward, next_obs, terminated, truncated)
        s.ret, s.length = s.ret + float(reward), s.length + 1
        if "record" in info:
            s.records.append(info["record"])
        if on_step is not None:
            on_step(s.step, diag)
        if terminated or truncated:
            if on_episode is not None:
                on_episode({"episode": s.episode, "step": s.step, "ret": s.ret, "length": s.length,
                            "records": s.records})
            s.episode, s.ret, s.length, s.records = s.episode + 1, 0.0, 0, []
            s.obs, _ = env.reset()
        else:
            s.obs = next_obs
        if on_step_end is not None:
            on_step_end(s)


def run_dir(results_root: Path, scale: str, run_id: str) -> Path:
    return Path(results_root) / scale / "runs" / run_id


def is_done(path: Path) -> bool:
    return (Path(path) / "DONE").exists()


def _compared_keys(run: RunSpec, scale: str, cfg: ProjectConfig) -> dict:
    """The parts of the configuration this run really uses while training (raises KeyError if a name is gone)."""
    reward = cfg.rewards[run.reward]
    levels = MIXED_LEVELS if run.density == "mixed" else (run.density,)
    keys = {
        "total_steps": cfg.scales[scale].total_steps,
        "algo_params": cfg.algo_params(run.algo, run.variant),
        "env_config": cfg.env_config(run.density, run.obs),
        "train_densities": {level: dict(cfg.densities[level]) for level in levels},
        "reward": {"kind": reward.kind, "weights": dict(reward.weights), "normalize": reward.normalize},
    }
    if reward.weights.get("ttc", 0.0) != 0.0 or run.shield_train != "none":
        keys["ttc_threshold"] = cfg.ttc_threshold
    if run.shield_train != "none":
        keys["shield"] = dataclasses.asdict(cfg.shield)
    if run.shield_train == "shield_pen":
        keys["intervention_penalty"] = cfg.intervention_penalty
    return json.loads(json.dumps(keys))


def config_matches(path: Path, run: RunSpec, scale: str, cfg: ProjectConfig) -> bool:
    try:
        expected = _compared_keys(run, scale, cfg)
        stored = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    except (KeyError, FileNotFoundError, json.JSONDecodeError):
        return False
    return all(k in stored and stored[k] == v for k, v in expected.items())


def _numeric_mean(df: pd.DataFrame) -> dict:
    cols = [c for c in df.columns if c != "eval_seed" and (pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool)]
    return {c: float(df[c].astype(float).mean()) for c in cols}


CHECKPOINT = "checkpoint.pt"
SNAPSHOTS = "snapshots"
TIMING_VARIANT = "timing"   # runs that measure speed: never checkpointed, an interrupted one trains again
REPLACE_WAITS = (0.1, 0.5, 1.0, 2.0, 5.0)   # seconds between tries of the final rename, while another process holds it


def snapshot_path(d: Path, step: int) -> Path:
    return Path(d) / SNAPSHOTS / f"step_{step}.pt"


def _write_atomically(path: Path, write: Callable) -> None:
    """Write through a temporary file, so a crash while writing leaves the previous version whole.

    fsync before the rename: after a blue screen, a renamed file whose data never reached the disk can be empty.
    On Windows the antivirus or the indexer can hold a fresh file for a moment, so the rename is tried a few times.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    for wait in (*REPLACE_WAITS, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def _not_resumable(d: Path, run: RunSpec, scale: str, cfg: ProjectConfig, versions: dict | None = None) -> str | None:
    """Why the checkpoint in `d` may not continue this run with this code, or None when it may."""
    if not config_matches(d, run, scale, cfg):
        return "the configuration changed"
    stored = json.loads((d / "config.json").read_text(encoding="utf-8"))
    now = git_state()
    if "unknown" in (stored["git_commit"], now["commit"]):
        return "the code version is unknown (git could not be read)"
    if stored["git_dirty"]:
        return "the run started on uncommitted code"
    if now["dirty"]:
        return "the code has uncommitted changes now"
    if stored["git_commit"] != now["commit"]:
        return f"the code changed since the run started (started at {stored['git_commit']}, now {now['commit']})"
    versions = library_versions() if versions is None else versions
    changed = sorted(k for k in {*stored["versions"], *versions} if stored["versions"].get(k) != versions.get(k))
    if changed:
        return "the library versions changed (" + "; ".join(
            f"{k} {stored['versions'].get(k)} then, {versions.get(k)} now" for k in changed) + ")"
    return None


def checkpoint_problem(d: Path, run: RunSpec, scale: str, cfg: ProjectConfig,
                       versions: dict | None = None) -> str | None:
    """Why the unfinished run in `d` cannot be resumed from its checkpoint; None when it has none or it can."""
    if run.variant == TIMING_VARIANT or not (Path(d) / CHECKPOINT).exists():
        return None
    return _not_resumable(Path(d), run, scale, cfg, versions)


def _load_checkpoint(d: Path, run: RunSpec, scale: str, cfg: ProjectConfig) -> dict | None:
    """The checkpoint of an unfinished run, or None when it has none.

    A checkpoint that cannot continue this run with this code and configuration stops the run with the reason:
    nothing is deleted, so the run can still be resumed with the code and configuration it started with.
    """
    if not (d / CHECKPOINT).exists():
        return None
    reason = _not_resumable(d, run, scale, cfg)
    if reason is None:
        try:
            return torch.load(d / CHECKPOINT, weights_only=False)
        except Exception as e:  # a garbled file can fail in many ways
            reason = f"the checkpoint cannot be read ({type(e).__name__}: {e})"
    raise ValueError(f"cannot resume {run.run_id} from {d / CHECKPOINT}: {reason}. Run it with the code and "
                     f"configuration it started with (git_commit and versions are in its config.json), or move {d} "
                     f"to results/{scale}/superseded/ to give up its progress and train it from the start")


def train_run(run: RunSpec, scale: str, cfg: ProjectConfig, results_root: Path = Path("results")) -> Path:
    d = run_dir(results_root, scale, run.run_id)
    if is_done(d):
        if config_matches(d, run, scale, cfg):
            return d
        raise ValueError(f"{run.run_id} finished with a different configuration: "
                         f"move it to results/{scale}/superseded/ or restore the configuration")
    resumable = run.variant != TIMING_VARIANT
    resumed = _load_checkpoint(d, run, scale, cfg) if d.exists() and resumable else None
    if resumed is None and d.exists():
        shutil.rmtree(d)
    sc = cfg.scales[scale]
    total_steps = sc.total_steps
    if total_steps is None:
        raise ValueError(f"scale {scale!r} has no step budget yet (total_steps is null): decide it at K3")

    torch.set_num_threads(1)
    spec = env_spec_for_run(run, cfg)
    if resumed is None:
        env = make_env(spec, cfg)
        params = cfg.algo_params(run.algo, run.variant)
        agent = make_agent(run.algo, env.observation_space.shape[0], env.action_space.n, params, total_steps,
                           run.seed)

        d.mkdir(parents=True)
        state = git_state()
        config = {"run_id": run.run_id, "run": dataclasses.asdict(run), "scale": scale,
                  **_compared_keys(run, scale, cfg),
                  "shield": dataclasses.asdict(cfg.shield), "ttc_threshold": cfg.ttc_threshold,
                  "intervention_penalty": cfg.intervention_penalty, "versions": library_versions(),
                  "git_commit": state["commit"], "git_dirty": state["dirty"]}
        (d / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if resumable and (state["dirty"] or state["commit"] == "unknown"):
            resumable = False
            print(f"warning: {run.run_id} starts on uncommitted or unknown code: no checkpoint is saved, so an "
                  f"interrupted run trains again from the start", flush=True)
        loop, episodes, curve, diag_sums, diag_counts = LoopState(), [], [], {}, {}
        eval_seconds, train_before, resumes = 0.0, 0.0, 0
    else:
        env, agent, loop = resumed["env"], resumed["agent"], LoopState(**resumed["loop"])
        episodes, curve = resumed["episodes"], resumed["curve"]
        diag_sums, diag_counts = resumed["diag_sums"], resumed["diag_counts"]
        eval_seconds, train_before, resumes = resumed["eval_seconds"], resumed["train_seconds"], resumed["resumes"] + 1
        random.setstate(resumed["rng"]["random"])
        np.random.set_state(resumed["rng"]["numpy"])
        torch.set_rng_state(resumed["rng"]["torch"])
        print(f"resuming {run.run_id} from step {loop.step}", flush=True)

    checkpoints = {round(k * total_steps / sc.curve_points) for k in range(1, sc.curve_points + 1)}
    curve_seeds = cfg.eval_seeds("curve", sc.curve_episodes)

    def csv_frames() -> dict[str, pd.DataFrame]:
        return {"train_episodes.csv": pd.DataFrame(episodes, columns=["episode", "step", "ret", "length", "crashed",
                                                                      "mean_speed", "interventions", "density"]),
                "curve.csv": pd.DataFrame(curve)}

    def write_csvs() -> None:
        for name, frame in csv_frames().items():
            frame.to_csv(d / name, index=False)

    def on_episode(e: dict) -> None:
        records = e["records"]
        episodes.append({"episode": e["episode"], "step": e["step"], "ret": e["ret"], "length": e["length"],
                         "crashed": bool(records[-1].crashed) if records else False,
                         "mean_speed": float(np.mean([r.speed for r in records])) if records else float("nan"),
                         "interventions": sum(r.shield_reason != "" for r in records),
                         "density": env.current_density})

    def on_step(step: int, diag: dict) -> None:
        nonlocal eval_seconds
        for k, v in diag.items():
            diag_sums[k] = diag_sums.get(k, 0.0) + float(v)
            diag_counts[k] = diag_counts.get(k, 0) + 1
        if step not in checkpoints:
            return
        start = time.perf_counter()
        evals = evaluate(lambda obs, _env: agent.greedy(obs), spec, cfg, curve_seeds)
        eval_seconds += time.perf_counter() - start
        row = {"step": step, **_numeric_mean(evals)}
        row.update({f"diag_{k}": diag_sums[k] / diag_counts[k] for k in diag_sums})
        curve.append(row)
        diag_sums.clear()
        diag_counts.clear()
        write_csvs()

    start, eval_before = time.perf_counter(), eval_seconds

    def trained_seconds() -> float:
        """Training time of the steps kept so far: earlier sessions plus this one, evaluation excluded."""
        return train_before + (time.perf_counter() - start) - (eval_seconds - eval_before)

    def on_step_end(s: LoopState) -> None:
        if s.step in sc.snapshot_steps:   # if this fails the run stops, and a rerun resumes and writes it
            snapshot_path(d, s.step).parent.mkdir(exist_ok=True)
            _write_atomically(snapshot_path(d, s.step), agent.save)
        if not resumable or s.step not in checkpoints or s.step == total_steps:
            return
        # the loop state goes in as a dict: under `python -m src.train` its class would pickle as __main__.LoopState
        payload = {"agent": agent, "env": env, "loop": vars(s), "episodes": episodes, "curve": curve,
                   "diag_sums": diag_sums, "diag_counts": diag_counts, "eval_seconds": eval_seconds,
                   "train_seconds": trained_seconds(), "resumes": resumes,
                   "rng": {"random": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}}
        try:
            _write_atomically(d / CHECKPOINT, lambda f: torch.save(payload, f))
        except OSError as e:  # a file held by antivirus or the indexer, a full disk: train on, the last one stays
            print(f"warning: {run.run_id}: checkpoint at step {s.step} not saved ({e})", flush=True)

    training_loop(agent, env, total_steps, seed=run.seed, on_step=on_step, on_episode=on_episode,
                  on_step_end=on_step_end, state=loop)
    train_seconds = trained_seconds()
    env.close()
    # every final file is on the disk before DONE, and the checkpoint goes only after DONE: a crash in between leaves
    # either an unfinished run that resumes or a finished one whose files are whole
    for name, frame in csv_frames().items():
        _write_atomically(d / name, lambda f, frame=frame: frame.to_csv(f, index=False))
    _write_atomically(d / "model.pt", agent.save)
    timing = {"train_seconds": train_seconds, "eval_seconds": eval_seconds,
              "steps_per_second": total_steps / train_seconds if train_seconds > 0 else float("nan"),
              "resumes": resumes}
    _write_atomically(d / "timing.json",
                      lambda f: f.write(json.dumps(timing, indent=2).replace("\n", os.linesep).encode("utf-8")))
    (d / "DONE").write_text("", encoding="utf-8")
    for name in (CHECKPOINT, CHECKPOINT + ".tmp"):
        try:
            (d / name).unlink(missing_ok=True)
        except OSError as e:  # the run is finished: a leftover file costs only disk space
            print(f"warning: {run.run_id}: {name} not removed ({e})", flush=True)
    return d


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one run.")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    cfg = load_config(args.config_dir)
    train_run(RunSpec.from_run_id(args.run_id), args.scale, cfg, Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
