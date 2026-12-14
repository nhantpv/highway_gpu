"""Training speed of one group: environment steps per second of each run, and of the whole group.

    python -m hgpu.bench --algo ddqn --runs 1 8 32 72 --device cuda
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

from hgpu.train import AGENTS
from hgpu.env import BatchEnv
from src.config import load_config
from src.envs.make_env import EnvSpec
from src.envs.record import ACTION_NAMES

SPECS = [EnvSpec("medium", "C", False), EnvSpec("medium", "default", True), EnvSpec("mixed", "C", False),
         EnvSpec("medium", "B", True, penalty=0.1)]


def measure(algo: str, runs: int, device: str, exact: bool, steps: int, warmup: int) -> dict:
    """Milliseconds per lockstep step, split into the environment and the agent, and steps per second, once
    the agent learns."""
    cfg = load_config()
    params = dict(cfg.algo_params(algo, "default"))
    if algo == "ddqn":
        params["learning_starts"] = min(params["learning_starts"], warmup)
    specs = [SPECS[i % len(SPECS)] for i in range(runs)]
    env = BatchEnv(cfg, specs, device, exact)
    obs = env.reset(list(range(runs)))
    agent = AGENTS[algo][0](obs.shape[1], len(ACTION_NAMES), [params] * runs, list(range(runs)), 200_000, device)
    sync = (lambda: torch.cuda.synchronize(device)) if torch.device(device).type == "cuda" else (lambda: None)
    env_time = agent_time = 0.0
    for i in range(warmup + steps):
        sync()
        t0 = time.perf_counter()
        action = agent.act(obs)
        sync()
        t1 = time.perf_counter()
        next_obs, reward, terminated, truncated, _ = env.step(action.to(env.device))
        ended = (terminated | truncated).cpu()
        if bool(ended.any()):
            rows = ended.nonzero().flatten().tolist()
            next_obs = next_obs.clone()
            next_obs[torch.as_tensor(rows, device=env.device)] = env.reset_slots(rows, [None] * len(rows))
        sync()
        t2 = time.perf_counter()
        agent.observe(obs, action, reward, next_obs, terminated, truncated)
        sync()
        t3 = time.perf_counter()
        obs = next_obs
        if i >= warmup:
            env_time += t2 - t1
            agent_time += (t1 - t0) + (t3 - t2)
    per_step = (env_time + agent_time) / steps
    return {"runs": runs, "env_ms": 1000 * env_time / steps, "agent_ms": 1000 * agent_time / steps,
            "group_steps_per_s": runs / per_step, "run_steps_per_s": 1 / per_step}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=sorted(AGENTS), default="ddqn")
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 8, 32, 72])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--steps", type=int, help="timed steps (default: DDQN 100; PPO 512, one rollout and its update)")
    parser.add_argument("--warmup", type=int, help="untimed steps first (default: DDQN 600, then it learns; PPO 10)")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    steps = args.steps or (100 if args.algo == "ddqn" else 512)
    warmup = args.warmup if args.warmup is not None else (600 if args.algo == "ddqn" else 10)
    for runs in args.runs:
        r = measure(args.algo, runs, args.device, not args.fast, steps, warmup)
        print(f"{args.algo} {runs:3d} runs on {args.device} ({'fast' if args.fast else 'exact'}): env {r['env_ms']:7.1f} ms"
              f" + agent {r['agent_ms']:6.1f} ms per step -> {r['group_steps_per_s']:7.1f} run-steps/s "
              f"({r['run_steps_per_s']:.2f} steps/s per run)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
