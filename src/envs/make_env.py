"""DrivingEnv: shield -> env.step -> measure StepRecord -> reward (spec 6.2)."""
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

import highway_env  # noqa: F401  (registers highway-v0)
from src.config import ProjectConfig, RunSpec
from src.envs.record import StepRecord
from src.envs.rewards import reward_value
from src.envs.shield import apply_shield
from src.envs.ttc import front_neighbor

MIXED_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class EnvSpec:
    density: str
    reward: str
    shield: bool
    obs: str = "kinematics"
    penalty: float = 0.0


def env_spec_for_run(run: RunSpec, cfg: ProjectConfig) -> EnvSpec:
    penalty = cfg.intervention_penalty if run.shield_train == "shield_pen" else 0.0
    return EnvSpec(run.density, run.reward, run.shield_train != "none", run.obs, penalty)


def crash_partner_position(road, ego) -> str:
    if not ego.crashed:
        return ""
    others = [v for v in road.vehicles if v is not ego and getattr(v, "crashed", False)]
    if not others:
        return ""
    partner = min(others, key=lambda v: float(np.linalg.norm(np.asarray(v.position) - np.asarray(ego.position))))
    # Side by lateral offset in the ego lane frame: after a crash highway-env pushes the cars exactly LENGTH apart,
    # so comparing the longitudinal distance with LENGTH would label a same-lane crash by rounding error.
    lateral = ego.lane.local_coordinates(partner.position)[1] - ego.lane.local_coordinates(ego.position)[1]
    if abs(lateral) >= ego.WIDTH:
        return "side"
    return "front" if ego.lane_distance_to(partner) > 0 else "rear"


def _v_long(ego) -> float:
    lane = ego.road.network.get_lane(ego.lane_index)
    s = lane.local_coordinates(ego.position)[0]
    return float(ego.speed * np.cos(ego.heading - lane.heading_at(s)))


class DrivingEnv(gym.Wrapper):
    def __init__(self, env: gym.Env, spec: EnvSpec, cfg: ProjectConfig):
        super().__init__(env)
        self.spec_, self.cfg = spec, cfg
        n = int(np.prod(env.observation_space.shape))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self.current_density = "medium" if spec.density == "mixed" else spec.density
        self._level_rng = np.random.default_rng(0)
        self._t = 0

    @staticmethod
    def _flat(obs) -> np.ndarray:
        return np.asarray(obs).reshape(-1).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if self.spec_.density == "mixed":
            if seed is not None:
                self._level_rng = np.random.default_rng(seed)
            self.current_density = MIXED_LEVELS[int(self._level_rng.integers(len(MIXED_LEVELS)))]
            options["config"] = {**options.get("config", {}), **self.cfg.densities[self.current_density]}
        self._t = 0
        obs, info = self.env.reset(seed=seed, options=options or None)
        return self._flat(obs), info

    def step(self, action):
        base = self.env.unwrapped
        road, ego = base.road, base.vehicle
        action = int(action)
        executed, reason = action, ""
        if self.spec_.shield:
            executed, reason = apply_shield(road, ego, action, self.cfg.shield)
        x_before = float(ego.position[0])
        lane_before, speed_before = ego.target_lane_index, float(ego.target_speed)

        obs, env_reward, terminated, truncated, info = self.env.step(executed)

        ego = self.env.unwrapped.vehicle
        self._t += 1
        front = front_neighbor(self.env.unwrapped.road, ego)
        record = StepRecord(
            t=self._t,
            x=float(ego.position[0]),
            dx=float(ego.position[0]) - x_before,
            speed=float(ego.speed),
            v_long=_v_long(ego),
            lane=int(ego.lane_index[2]),
            target_lane=int(ego.target_lane_index[2]),
            target_speed=float(ego.target_speed),
            crashed=bool(ego.crashed),
            front_gap=front.gap,
            front_ttc=front.ttc,
            proposed_action=action,
            executed_action=int(executed),
            shield_reason=reason,
            lane_changed=ego.target_lane_index != lane_before,
            speed_changed=float(ego.target_speed) != speed_before,
            env_reward=float(env_reward),
            crash_partner=crash_partner_position(self.env.unwrapped.road, ego) if ego.crashed else "",
        )
        reward = reward_value(self.cfg.rewards[self.spec_.reward], record, self.cfg.ttc_threshold)
        if reason:
            reward -= self.spec_.penalty
        info = dict(info)
        info["record"] = record
        return self._flat(obs), float(reward), bool(terminated), bool(truncated), info


def make_env(spec: EnvSpec, cfg: ProjectConfig, render_mode: str | None = None, video_folder: Path | None = None,
             overrides: dict | None = None) -> DrivingEnv:
    config = {**cfg.env_config(spec.density, spec.obs), **(overrides or {})}
    env = gym.make("highway-v0", config=config, render_mode=render_mode, disable_env_checker=True)
    if video_folder is not None:
        env = gym.wrappers.RecordVideo(env, str(video_folder), episode_trigger=lambda e: True)
        env.unwrapped.set_record_video_wrapper(env)
    return DrivingEnv(env, spec, cfg)
