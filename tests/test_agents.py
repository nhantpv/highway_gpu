"""Batched DDQN and PPO: the same algorithms as src/agents, many runs at once. Each run starts from the weights of
the original agent with the same seed, draws from the same random streams, and learns as the original would: fed
the same transitions, a batch of runs ends with the parameters of the single runs (up to float rounding)."""
import numpy as np
import pytest
import torch

from hgpu.agents import BatchDDQN, BatchPPO
from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent

OBS, ACTIONS, STEPS = 6, 5, 300
DDQN = {"lr": 5e-4, "gamma": 0.9, "eps_start": 1.0, "eps_end": 0.05, "eps_fraction": 0.3, "eps_decay_steps": 150,
        "buffer_size": 120, "batch_size": 8, "learning_starts": 20, "target_update": 25, "hidden": [16, 16],
        "max_grad_norm": 10.0, "updates_per_step": 2}
PPO = {"lr": 3e-4, "gamma": 0.9, "lam": 0.95, "clip": 0.2, "n_steps": 64, "n_epochs": 3, "minibatch_size": 16,
       "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5, "hidden": [16, 16]}


def transitions(seed: int, n: int):
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n + 1, OBS)).astype(np.float32)
    reward = rng.standard_normal(n)
    terminated = rng.random(n) < 0.05
    truncated = ~terminated & (rng.random(n) < 0.05)
    return obs, reward, terminated, truncated


def params_close(batch_state: dict, single_state: dict, run: int) -> None:
    for name, value in single_state.items():
        got = batch_state[name][run]
        assert torch.allclose(got, value, atol=2e-5, rtol=1e-4), (run, name, (got - value).abs().max())


def run_both(make_single, make_batch, runs, steps):
    singles = [make_single(p, s) for p, s in runs]
    batch = make_batch([p for p, _ in runs], [s for _, s in runs])
    data = [transitions(100 + k, steps) for k in range(len(runs))]
    for t in range(steps):
        obs = np.stack([d[0][t] for d in data])
        acts = batch.act(torch.as_tensor(obs)).numpy()
        for k, agent in enumerate(singles):
            assert agent.act(obs[k]) == acts[k], (t, k)
        batch.observe(torch.as_tensor(obs), torch.as_tensor(acts),
                      torch.as_tensor(np.array([d[1][t] for d in data])),
                      torch.as_tensor(np.stack([d[0][t + 1] for d in data])),
                      torch.as_tensor(np.array([d[2][t] for d in data])), torch.as_tensor(np.array([d[3][t] for d in data])))
        for k, agent in enumerate(singles):
            agent.observe(obs[k], int(acts[k]), float(data[k][1][t]), data[k][0][t + 1], bool(data[k][2][t]),
                          bool(data[k][3][t]))
    return singles, batch


def test_ddqn_runs_start_from_the_original_weights():
    batch = BatchDDQN(OBS, ACTIONS, [DDQN, DDQN], [3, 4], total_steps=STEPS)
    for k, seed in enumerate([3, 4]):
        single = DDQNAgent(OBS, ACTIONS, DDQN, STEPS, seed)
        params_close(batch.state_dict("q_net"), single.q_net.state_dict(), k)
        params_close(batch.state_dict("target_net"), single.target_net.state_dict(), k)


def test_ddqn_batch_learns_like_single_runs():
    variant = {**DDQN, "lr": 1e-3, "gamma": 0.8, "eps_decay_steps": 60, "max_grad_norm": 0.05}
    runs = [(DDQN, 0), (variant, 1), ({**DDQN, "max_grad_norm": 0.01}, 2)]   # gradients clipped, each run its own way
    singles, batch = run_both(lambda p, s: DDQNAgent(OBS, ACTIONS, p, STEPS, s),
                              lambda ps, ss: BatchDDQN(OBS, ACTIONS, ps, ss, STEPS), runs, STEPS)
    for k, agent in enumerate(singles):
        params_close(batch.state_dict("q_net"), agent.q_net.state_dict(), k)
        params_close(batch.state_dict("target_net"), agent.target_net.state_dict(), k)


def test_ppo_runs_start_from_the_original_weights():
    batch = BatchPPO(OBS, ACTIONS, [PPO], [7], total_steps=STEPS)
    single = PPOAgent(OBS, ACTIONS, PPO, STEPS, 7)
    params_close(batch.state_dict("actor"), single.actor.state_dict(), 0)
    params_close(batch.state_dict("critic"), single.critic.state_dict(), 0)


def test_ppo_batch_learns_like_single_runs():
    variant = {**PPO, "lr": 1e-3, "clip": 0.1, "ent_coef": 0.001, "gamma": 0.99}
    runs = [(PPO, 0), (variant, 1)]
    singles, batch = run_both(lambda p, s: PPOAgent(OBS, ACTIONS, p, STEPS, s),
                              lambda ps, ss: BatchPPO(OBS, ACTIONS, ps, ss, STEPS), runs, 3 * PPO["n_steps"])
    for k, agent in enumerate(singles):
        params_close(batch.state_dict("actor"), agent.actor.state_dict(), k)
        params_close(batch.state_dict("critic"), agent.critic.state_dict(), k)


def test_saved_models_load_into_the_original_agents(tmp_path):
    batch = BatchDDQN(OBS, ACTIONS, [DDQN, DDQN], [3, 4], total_steps=STEPS)
    batch.save_run(1, tmp_path / "model.pt")
    single = DDQNAgent(OBS, ACTIONS, DDQN, STEPS, 99)
    single.load(tmp_path / "model.pt")
    params_close(batch.state_dict("q_net"), single.q_net.state_dict(), 1)
    ppo = BatchPPO(OBS, ACTIONS, [PPO], [7], total_steps=STEPS)
    ppo.save_run(0, tmp_path / "ppo.pt")
    single_ppo = PPOAgent(OBS, ACTIONS, PPO, STEPS, 99)
    single_ppo.load(tmp_path / "ppo.pt")
    params_close(ppo.state_dict("actor"), single_ppo.actor.state_dict(), 0)


def test_a_batch_refuses_runs_with_different_network_shapes():
    with pytest.raises(ValueError, match="hidden"):
        BatchDDQN(OBS, ACTIONS, [DDQN, {**DDQN, "hidden": [32, 32]}], [0, 1], STEPS)
    with pytest.raises(ValueError, match="n_steps"):
        BatchPPO(OBS, ACTIONS, [PPO, {**PPO, "n_steps": 32}], [0, 1], STEPS)


def test_the_epsilon_diagnostic_is_the_originals_float():
    """epsilon does not depend on learning: curve.csv's diag_epsilon must be exactly the original's."""
    from src.agents.ddqn import epsilon_at
    params = [dict(DDQN, eps_decay_steps=d) for d in (150, 97)]
    batch = BatchDDQN(OBS, ACTIONS, params, [0, 1], 1000, "cpu")
    obs, reward, terminated, truncated = transitions(5, 40)
    for t in range(40):
        o = torch.as_tensor(np.stack([obs[t]] * 2))
        diag = batch.observe(o, batch.act(o), torch.as_tensor([reward[t]] * 2), torch.as_tensor(np.stack([obs[t + 1]] * 2)),
                             torch.as_tensor([bool(terminated[t])] * 2), torch.as_tensor([bool(truncated[t])] * 2))
        if diag:
            want = [epsilon_at(t + 1, 1000, p) for p in params]
            assert diag["epsilon"].dtype == torch.float64 and diag["epsilon"].tolist() == want
