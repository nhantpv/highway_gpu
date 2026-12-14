"""DDQN and PPO of src/agents for many runs at once.

The R runs of a batch keep their own weights, optimiser state, replay buffer or rollout, hyperparameters and
random streams; only the arithmetic is batched (one batched matrix product per layer). Each run:

* starts from the weights the original agent gets with the same seed (`torch.manual_seed(seed)`, same layers);
* draws from the same random streams: DDQN `default_rng(seed)` for exploration and `default_rng(seed + 10000)` for
  replay sampling; PPO `torch.Generator().manual_seed(seed)` for action sampling and minibatch permutations;
* updates as the original: Double-DQN targets, smooth L1 loss, PPO clipped loss with GAE, per-run gradient-norm
  clipping and Adam (torch's update formula, with each run's learning rate).

Fed the same transitions, a batch ends with the parameters of the single runs up to float rounding (the batched
matrix products add in another order). Runs of one batch must share the network shape and the update schedule.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical

from src.agents.ddqn import epsilon_at, mlp as ddqn_mlp
from src.agents.ppo import mlp as ppo_mlp

DDQN_SHARED = ("hidden", "buffer_size", "batch_size", "learning_starts", "target_update", "updates_per_step")
PPO_SHARED = ("hidden", "n_steps", "n_epochs", "minibatch_size")


def _check_shared(params: Sequence[Mapping], keys: Sequence[str]) -> None:
    for key in keys:
        values = {repr(p.get(key, 1 if key == "updates_per_step" else None)) for p in params}
        if len(values) > 1:
            raise ValueError(f"runs of one batch need the same {key}, got {sorted(values)}")


class Stacked:
    """The Linear layers of R networks of one shape: weights [R, in, out], biases [R, 1, out]."""

    def __init__(self, nets: Sequence[nn.Sequential], activation, device, trainable: bool = True):
        self.activation = activation
        self.keys, self.weights, self.biases = [], [], []
        for k, layer in enumerate(nets[0]):
            if not isinstance(layer, nn.Linear):
                continue
            w = torch.stack([net[k].weight.detach().t() for net in nets]).to(device).contiguous()
            b = torch.stack([net[k].bias.detach()[None] for net in nets]).to(device).contiguous()
            self.keys.append(k)
            self.weights.append(w.requires_grad_(trainable))
            self.biases.append(b.requires_grad_(trainable))

    def params(self) -> list[Tensor]:
        return [t for pair in zip(self.weights, self.biases) for t in pair]

    def __call__(self, x: Tensor) -> Tensor:
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if i < last:
                x = self.activation(x)
        return x

    def copy_from(self, other: "Stacked") -> None:
        with torch.no_grad():
            for mine, theirs in zip(self.params(), other.params()):
                mine.copy_(theirs)

    def state_dict(self) -> dict[str, Tensor]:
        """The `nn.Sequential` state dict of every run, as [R, ...] tensors."""
        out = {}
        for k, w, b in zip(self.keys, self.weights, self.biases):
            out[f"{k}.weight"] = w.detach().transpose(1, 2)
            out[f"{k}.bias"] = b.detach()[:, 0]
        return out

    def run_state_dict(self, r: int) -> dict[str, Tensor]:
        return {k: v[r].cpu().contiguous().clone() for k, v in self.state_dict().items()}


class BatchAdam:
    """torch.optim.Adam (no weight decay, no amsgrad) with one learning rate per run."""

    def __init__(self, params: list[Tensor], lr: Tensor, eps: float, betas=(0.9, 0.999)):
        self.params, self.lr, self.eps, self.betas = params, lr, eps, betas
        self.exp_avg = [torch.zeros_like(p) for p in params]
        self.exp_avg_sq = [torch.zeros_like(p) for p in params]
        self.step_count = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        beta1, beta2 = self.betas
        step_size = self.lr / (1 - beta1 ** self.step_count)
        bias_correction2_sqrt = (1 - beta2 ** self.step_count) ** 0.5
        for p, m, v in zip(self.params, self.exp_avg, self.exp_avg_sq):
            g = p.grad
            m.lerp_(g, 1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            denom = (v.sqrt() / bias_correction2_sqrt).add_(self.eps)
            p.sub_(step_size.view(-1, *[1] * (p.dim() - 1)) * (m / denom))


def clip_grad_norms(params: list[Tensor], max_norm: Tensor) -> None:
    """`nn.utils.clip_grad_norm_` for each run separately (the norm over all of a run's parameters)."""
    with torch.no_grad():
        total = torch.sqrt(sum(p.grad.pow(2).flatten(1).sum(1) for p in params))
        coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        for p in params:
            p.grad.mul_(coef.view(-1, *[1] * (p.dim() - 1)))


def _vector(params: Sequence[Mapping], key: str, device, dtype=torch.float32) -> Tensor:
    return torch.tensor([float(p[key]) for p in params], dtype=dtype, device=device)


class BatchDDQN:
    def __init__(self, obs_dim: int, n_actions: int, params: Sequence[Mapping], seeds: Sequence[int],
                 total_steps: int, device: str | torch.device = "cpu"):
        _check_shared(params, DDQN_SHARED)
        self.params, self.seeds = [dict(p) for p in params], list(seeds)
        self.n_actions, self.total_steps, self.device = n_actions, total_steps, torch.device(device)
        p0 = self.params[0]
        q_nets, target_nets = [], []
        for seed in self.seeds:
            torch.manual_seed(seed)
            sizes = [obs_dim, *p0["hidden"], n_actions]
            q, target = ddqn_mlp(sizes), ddqn_mlp(sizes)
            target.load_state_dict(q.state_dict())
            q_nets.append(q)
            target_nets.append(target)
        self.q_net = Stacked(q_nets, torch.relu, self.device)
        self.target_net = Stacked(target_nets, torch.relu, self.device, trainable=False)
        self.gamma = _vector(self.params, "gamma", self.device)[:, None]
        self.max_grad_norm = _vector(self.params, "max_grad_norm", self.device)
        self.optimizer = BatchAdam(self.q_net.params(), _vector(self.params, "lr", self.device), eps=1e-8)
        self.rngs = [np.random.default_rng(s) for s in self.seeds]
        self.buffer_rngs = [np.random.default_rng(s + 10_000) for s in self.seeds]
        R, cap = len(self.seeds), int(p0["buffer_size"])
        z = lambda *shape, dtype=torch.float32: torch.zeros(R, cap, *shape, dtype=dtype, device=self.device)  # noqa: E731
        self.buf_obs, self.buf_next = z(obs_dim), z(obs_dim)
        self.buf_action, self.buf_reward, self.buf_term = z(dtype=torch.int64), z(), z()
        self.ptr, self.size, self.steps = 0, 0, 0

    @property
    def runs(self) -> int:
        return len(self.seeds)

    def greedy(self, obs: Tensor) -> Tensor:
        """[R, n, obs] or [R, obs] observations -> greedy actions of each run's network."""
        with torch.no_grad():
            single = obs.dim() == 2
            x = obs.to(self.device, torch.float32)
            q = self.q_net(x[:, None] if single else x)
            a = q.argmax(-1)
            return a[:, 0] if single else a

    def act(self, obs: Tensor) -> Tensor:
        greedy = self.greedy(obs).cpu().numpy()
        out = greedy.copy()
        for r, rng in enumerate(self.rngs):
            if rng.random() < epsilon_at(self.steps, self.total_steps, self.params[r]):
                out[r] = int(rng.integers(self.n_actions))
        return torch.as_tensor(out, dtype=torch.int64)

    def observe(self, obs, action, reward, next_obs, terminated, truncated) -> dict[str, Tensor]:
        # `truncated` is ignored on purpose, as in DDQNAgent: a time limit is not a terminal state.
        d = self.device
        i = self.ptr
        self.buf_obs[:, i] = obs.to(d, torch.float32)
        self.buf_action[:, i] = action.to(d, torch.int64)
        self.buf_reward[:, i] = reward.to(d).to(torch.float32)
        self.buf_next[:, i] = next_obs.to(d, torch.float32)
        self.buf_term[:, i] = terminated.to(d).to(torch.float32)
        cap = self.buf_obs.shape[1]
        self.ptr, self.size = (i + 1) % cap, min(self.size + 1, cap)
        self.steps += 1
        p0, diag = self.params[0], {}
        if self.steps >= p0["learning_starts"]:
            losses, q_means = [], []
            for _ in range(p0.get("updates_per_step", 1)):
                idx = torch.as_tensor(np.stack([rng.integers(0, self.size, size=p0["batch_size"])
                                                for rng in self.buffer_rngs]), device=d)
                take = lambda t: torch.gather(t, 1, idx.view(*idx.shape, *[1] * (t.dim() - 2)).expand(*idx.shape, *t.shape[2:]))  # noqa: E731
                b_obs, b_next = take(self.buf_obs), take(self.buf_next)
                b_action, b_reward, b_term = take(self.buf_action), take(self.buf_reward), take(self.buf_term)
                q = self.q_net(b_obs).gather(2, b_action[..., None]).squeeze(2)
                with torch.no_grad():
                    best = self.q_net(b_next).argmax(2, keepdim=True)
                    target = b_reward + self.gamma * (1.0 - b_term) * self.target_net(b_next).gather(2, best).squeeze(2)
                loss = F.smooth_l1_loss(q, target, reduction="none").mean(1)
                self.optimizer.zero_grad()
                loss.sum().backward()
                clip_grad_norms(self.q_net.params(), self.max_grad_norm)
                self.optimizer.step()
                losses.append(loss.detach())
                q_means.append(q.detach().mean(1))
            diag = {"loss": torch.stack(losses).mean(0), "q_mean": torch.stack(q_means).mean(0),
                    "epsilon": torch.tensor([epsilon_at(self.steps, self.total_steps, p) for p in self.params],
                                            dtype=torch.float64)}
        if self.steps % p0["target_update"] == 0:
            self.target_net.copy_from(self.q_net)
        return diag

    def state_dict(self, name: str) -> dict[str, Tensor]:
        return getattr(self, name).state_dict()

    def save_run(self, r: int, path) -> None:
        """Run r's model in DDQNAgent.save's format."""
        torch.save({"q_net": self.q_net.run_state_dict(r), "target_net": self.target_net.run_state_dict(r)}, path)


class BatchPPO:
    def __init__(self, obs_dim: int, n_actions: int, params: Sequence[Mapping], seeds: Sequence[int],
                 total_steps: int, device: str | torch.device = "cpu"):
        _check_shared(params, PPO_SHARED)
        self.params, self.seeds = [dict(p) for p in params], list(seeds)
        self.total_steps, self.device = total_steps, torch.device(device)
        p0 = self.params[0]
        actors, critics = [], []
        for seed in self.seeds:
            torch.manual_seed(seed)
            actors.append(ppo_mlp([obs_dim, *p0["hidden"], n_actions], nn.Tanh))
            critics.append(ppo_mlp([obs_dim, *p0["hidden"], 1], nn.Tanh))
        self.actor = Stacked(actors, torch.tanh, self.device)
        self.critic = Stacked(critics, torch.tanh, self.device)
        vec = lambda key: _vector(self.params, key, self.device)  # noqa: E731
        self.gamma, self.lam, self.clip = vec("gamma"), vec("lam"), vec("clip")
        self.ent_coef, self.vf_coef, self.max_grad_norm = vec("ent_coef"), vec("vf_coef"), vec("max_grad_norm")
        self.optimizer = BatchAdam(self.actor.params() + self.critic.params(), vec("lr"), eps=1e-5)
        self.gens = [torch.Generator().manual_seed(s) for s in self.seeds]
        self.rollout: list[tuple] = []
        self._last: tuple[Tensor, Tensor] | None = None

    @property
    def runs(self) -> int:
        return len(self.seeds)

    def greedy(self, obs: Tensor) -> Tensor:
        with torch.no_grad():
            single = obs.dim() == 2
            x = obs.to(self.device, torch.float32)
            a = self.actor(x[:, None] if single else x).argmax(-1)
            return a[:, 0] if single else a

    def act(self, obs: Tensor) -> Tensor:
        with torch.no_grad():
            logits = self.actor(obs.to(self.device, torch.float32)[:, None])[:, 0]
            dist = Categorical(logits=logits)
            probs = dist.probs.cpu()
            action = torch.stack([torch.multinomial(probs[r:r + 1], 1, generator=g).squeeze()
                                  for r, g in enumerate(self.gens)])
            logp = dist.log_prob(action.to(self.device))
        self._last = (action, logp)
        return action

    def observe(self, obs, action, reward, next_obs, terminated, truncated) -> dict[str, Tensor]:
        # PPO learns only from the actions it sampled itself, as PPOAgent.observe asserts.
        assert self._last is not None and torch.equal(action.cpu(), self._last[0]), "observe() got other actions"
        d = self.device
        term = terminated.to(d).to(torch.float32)
        done = (terminated.to(d) | truncated.to(d)).to(torch.float32)
        self.rollout.append((obs.to(d, torch.float32), action.to(d), self._last[1], reward.to(d).to(torch.float32),
                             next_obs.to(d, torch.float32), term, done))
        self._last = None
        if len(self.rollout) < self.params[0]["n_steps"]:
            return {}
        diag = self._update()
        self.rollout = []
        return diag

    def _update(self) -> dict[str, Tensor]:
        p0 = self.params[0]
        obs, actions, old_logp, rewards, next_obs, terminated, done = (torch.stack(c, 1) for c in zip(*self.rollout))
        R, n = actions.shape
        with torch.no_grad():
            values = self.critic(obs).squeeze(-1)
            next_values = self.critic(next_obs).squeeze(-1)
            adv = torch.zeros_like(rewards)
            running = torch.zeros(R, device=self.device)
            for t in reversed(range(n)):
                delta = rewards[:, t] + self.gamma * next_values[:, t] * (1.0 - terminated[:, t]) - values[:, t]
                running = delta + self.gamma * self.lam * (1.0 - done[:, t]) * running
                adv[:, t] = running
            returns = adv + values
            var_ret = torch.var(returns, dim=1)
            explained = torch.where(var_ret == 0, 0.0, 1.0 - torch.var(returns - values, dim=1) / var_ret)
        mb = p0["minibatch_size"]
        sums = {k: torch.zeros(R, device=self.device) for k in
                ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
        count, first_ratio_dev = 0, None
        params = self.actor.params() + self.critic.params()
        clip = self.clip[:, None]
        for _ in range(p0["n_epochs"]):
            perm = torch.stack([torch.randperm(n, generator=g) for g in self.gens]).to(self.device)
            for start in range(0, n, mb):
                idx = perm[:, start:start + mb]
                take = lambda t: torch.gather(t, 1, idx.view(*idx.shape, *[1] * (t.dim() - 2)).expand(*idx.shape, *t.shape[2:]))  # noqa: E731
                o, a_old_logp, ret = take(obs), take(old_logp), take(returns)
                dist = Categorical(logits=self.actor(o))
                new_logp = dist.log_prob(take(actions))
                a = take(adv)
                if idx.shape[1] > 1:
                    a = (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-8)
                if first_ratio_dev is None:
                    with torch.no_grad():
                        first_ratio_dev = torch.amax(torch.abs(torch.exp(new_logp - a_old_logp) - 1), 1)
                ratio = torch.exp(new_logp - a_old_logp)
                policy_loss = -torch.mean(torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a), 1)
                value_loss = torch.mean((self.critic(o).squeeze(-1) - ret) ** 2, 1)
                ent = torch.mean(dist.entropy(), 1)
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * ent
                with torch.no_grad():
                    info = {"policy_loss": policy_loss, "value_loss": value_loss, "entropy": ent,
                            "approx_kl": torch.mean(a_old_logp - new_logp, 1),
                            "clip_fraction": torch.mean((torch.abs(ratio - 1) > clip).float(), 1)}
                self.optimizer.zero_grad()
                loss.sum().backward()
                clip_grad_norms(params, self.max_grad_norm)
                self.optimizer.step()
                for k in sums:
                    sums[k] += info[k].detach()
                count += 1
        diag = {k: v / count for k, v in sums.items()}
        diag["explained_variance"] = explained
        diag["first_ratio_dev"] = first_ratio_dev
        return diag

    def state_dict(self, name: str) -> dict[str, Tensor]:
        return getattr(self, name).state_dict()

    def save_run(self, r: int, path) -> None:
        """Run r's model in PPOAgent.save's format."""
        torch.save({"actor": self.actor.run_state_dict(r), "critic": self.critic.run_state_dict(r)}, path)
