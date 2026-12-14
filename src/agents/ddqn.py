"""Double DQN (van Hasselt et al. 2016) with a uniform replay buffer and a hard-synced target network."""
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def mlp(sizes: list[int], activation=nn.ReLU) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


def ddqn_target(q_online_next: Tensor, q_target_next: Tensor, reward: Tensor, terminated: Tensor,
                gamma: float) -> Tensor:
    """Select the next action with the online net, evaluate it with the target net."""
    best = q_online_next.argmax(dim=1, keepdim=True)
    return reward + gamma * (1.0 - terminated) * q_target_next.gather(1, best).squeeze(1)


def epsilon_at(step: int, total_steps: int, params: Mapping) -> float:
    """Linear decay from eps_start to eps_end over `eps_decay_steps` steps when set, else over a fraction of the run."""
    decay_steps = params.get("eps_decay_steps")
    horizon = decay_steps if decay_steps is not None else params["eps_fraction"] * total_steps
    if horizon <= 0 or step >= horizon:
        return float(params["eps_end"])
    return float(params["eps_start"] + (params["eps_end"] - params["eps_start"]) * step / horizon)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, seed: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.ptr, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool) -> None:
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, Tensor]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {"obs": torch.as_tensor(self.obs[idx]), "action": torch.as_tensor(self.action[idx]),
                "reward": torch.as_tensor(self.reward[idx]), "next_obs": torch.as_tensor(self.next_obs[idx]),
                "terminated": torch.as_tensor(self.terminated[idx])}

    def __len__(self) -> int:
        return self.size


class DDQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, params: Mapping, total_steps: int, seed: int):
        self.params, self.total_steps, self.n_actions = dict(params), total_steps, n_actions
        torch.manual_seed(seed)
        sizes = [obs_dim, *params["hidden"], n_actions]
        self.q_net, self.target_net = mlp(sizes), mlp(sizes)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=params["lr"])
        self.rng = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(params["buffer_size"], obs_dim, seed + 10_000)
        self.steps = 0

    def greedy(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            return int(self.q_net(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax(dim=1).item())

    def act(self, obs: np.ndarray) -> int:
        if self.rng.random() < epsilon_at(self.steps, self.total_steps, self.params):
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    def observe(self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool) -> dict:
        # `truncated` is ignored on purpose: a time limit is not a terminal state, so the target still bootstraps.
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.steps += 1
        diag = {}
        p = self.params
        if self.steps >= p["learning_starts"]:
            losses, q_means = [], []
            for _ in range(p.get("updates_per_step", 1)):
                b = self.buffer.sample(p["batch_size"])
                q = self.q_net(b["obs"]).gather(1, b["action"][:, None]).squeeze(1)
                with torch.no_grad():
                    target = ddqn_target(self.q_net(b["next_obs"]), self.target_net(b["next_obs"]), b["reward"],
                                         b["terminated"], p["gamma"])
                loss = F.smooth_l1_loss(q, target)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.q_net.parameters(), p["max_grad_norm"])
                self.optimizer.step()
                losses.append(float(loss.item()))
                q_means.append(float(q.mean().item()))
            diag = {"loss": sum(losses) / len(losses), "q_mean": sum(q_means) / len(q_means),
                    "epsilon": epsilon_at(self.steps, self.total_steps, p)}
        if self.steps % p["target_update"] == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return diag

    def save(self, path) -> None:
        torch.save({"q_net": self.q_net.state_dict(), "target_net": self.target_net.state_dict()}, path)

    def load(self, path) -> None:
        state = torch.load(path, weights_only=True)
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
