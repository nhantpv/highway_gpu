"""PPO with clipped objective and GAE (Schulman et al. 2017), separate actor and critic networks."""
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical



def mlp(sizes: list[int], activation=nn.Tanh) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


def compute_gae(rewards: Tensor, values: Tensor, next_values: Tensor, terminated: Tensor, done: Tensor,
                gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Advantages and returns. At a time limit `terminated` is 0, so the next value is still used."""
    adv = torch.zeros_like(rewards)
    running = torch.zeros(())
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        running = delta + gamma * lam * (1.0 - done[t]) * running
        adv[t] = running
    return adv, adv + values


def ppo_loss(new_logp: Tensor, old_logp: Tensor, adv: Tensor, values: Tensor, returns: Tensor, entropy: Tensor,
             clip: float, vf_coef: float, ent_coef: float) -> tuple[Tensor, dict[str, float]]:
    ratio = torch.exp(new_logp - old_logp)
    policy_loss = -torch.mean(torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv))
    value_loss = torch.mean((values - returns) ** 2)
    ent = torch.mean(entropy)
    loss = policy_loss + vf_coef * value_loss - ent_coef * ent
    with torch.no_grad():
        info = {"policy_loss": float(policy_loss), "value_loss": float(value_loss), "entropy": float(ent),
                "approx_kl": float(torch.mean(old_logp - new_logp)),
                "clip_fraction": float(torch.mean((torch.abs(ratio - 1) > clip).float()))}
    return loss, info


class PPOAgent:
    def __init__(self, obs_dim: int, n_actions: int, params: Mapping, total_steps: int, seed: int):
        self.params, self.total_steps = dict(params), total_steps
        torch.manual_seed(seed)
        self.actor = mlp([obs_dim, *params["hidden"], n_actions], nn.Tanh)
        self.critic = mlp([obs_dim, *params["hidden"], 1], nn.Tanh)
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()],
                                          lr=params["lr"], eps=1e-5)
        self.gen = torch.Generator().manual_seed(seed)
        self.rollout: list[tuple] = []
        self._last: tuple[int, float] | None = None

    @staticmethod
    def _tensor(obs) -> Tensor:
        return torch.as_tensor(np.asarray(obs), dtype=torch.float32)

    def act(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            dist = Categorical(logits=self.actor(self._tensor(obs)[None]))
            action = torch.multinomial(dist.probs, 1, generator=self.gen).squeeze()
            logp = float(dist.log_prob(action[None]).item())
        self._last = (int(action.item()), logp)
        return self._last[0]

    def greedy(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            return int(self.actor(self._tensor(obs)[None]).argmax(dim=1).item())

    def observe(self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool) -> dict:
        # PPO may only learn from actions it sampled itself (spec 6.2): the shield's replacement is never stored.
        assert self._last is not None and action == self._last[0], "observe() got an action act() did not return"
        self.rollout.append((np.asarray(obs, np.float32), action, self._last[1], float(reward),
                             np.asarray(next_obs, np.float32), float(terminated), float(terminated or truncated)))
        self._last = None
        if len(self.rollout) < self.params["n_steps"]:
            return {}
        diag = self._update()
        self.rollout = []
        return diag

    def _update(self) -> dict:
        p = self.params
        obs, actions, old_logp, rewards, next_obs, terminated, done = (
            torch.as_tensor(np.array(col)) for col in zip(*self.rollout))
        obs, next_obs = obs.float(), next_obs.float()
        old_logp, rewards = old_logp.float(), rewards.float()
        terminated, done = terminated.float(), done.float()
        with torch.no_grad():
            values = self.critic(obs).squeeze(1)
            next_values = self.critic(next_obs).squeeze(1)
            adv, returns = compute_gae(rewards, values, next_values, terminated, done, p["gamma"], p["lam"])
        var_ret = float(torch.var(returns))
        explained = 0.0 if var_ret == 0 else 1.0 - float(torch.var(returns - values)) / var_ret

        n, mb = len(obs), p["minibatch_size"]
        sums = {k: 0.0 for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
        count, first_ratio_dev = 0, None
        for _ in range(p["n_epochs"]):
            perm = torch.randperm(n, generator=self.gen)
            for start in range(0, n, mb):
                idx = perm[start:start + mb]
                dist = Categorical(logits=self.actor(obs[idx]))
                new_logp = dist.log_prob(actions[idx])
                a = adv[idx]
                if len(idx) > 1:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                if first_ratio_dev is None:
                    with torch.no_grad():
                        first_ratio_dev = float(torch.max(torch.abs(torch.exp(new_logp - old_logp[idx]) - 1)))
                loss, info = ppo_loss(new_logp, old_logp[idx], a, self.critic(obs[idx]).squeeze(1), returns[idx],
                                      dist.entropy(), p["clip"], p["vf_coef"], p["ent_coef"])
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], p["max_grad_norm"])
                self.optimizer.step()
                for k in sums:
                    sums[k] += info[k]
                count += 1
        diag = {k: v / count for k, v in sums.items()}
        diag["explained_variance"] = explained
        diag["first_ratio_dev"] = first_ratio_dev
        return diag

    def save(self, path) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path) -> None:
        state = torch.load(path, weights_only=True)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
