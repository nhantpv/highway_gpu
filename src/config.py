"""Load and validate the YAML configuration; run identity; experiment expansion."""
import inspect
import itertools
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

import yaml

from src.envs.rewards import NORMALIZE_MODES, TERMS, RewardSpec
from src.envs.shield import ShieldConfig

SEED_BASES = {"final": 1_000_000, "curve": 2_000_000, "select": 3_000_000, "calib": 4_000_000}
DENSITY_NAMES = ("low", "medium", "high", "mixed")
SHIELD_TRAIN_MODES = ("none", "shield", "shield_pen")
ALGOS = ("ddqn", "ppo")
DECISION_RULES = ("paired_diff", "ci_overlap")
SHIELD_VARIANTS = ("S0", "S1")
REWARD_KINDS = ("env", "weighted")
ENV_KEYS = ("base", "densities", "observations", "ttc_threshold", "ttc_extra_thresholds", "shield",
            "intervention_penalty")
SHIELD_KEYS = ("variant", "ttc_emergency", "min_gap", "thw_faster", "thw_emergency")
REWARD_KEYS = ("kind", "weights", "normalize")
ALGO_KEYS = ("default", "variants")
# Parameters every algorithm's `default` must set; besides these it may set only the optional ones below
REQUIRED_ALGO_PARAMS = {
    "ddqn": ("lr", "gamma", "eps_start", "eps_end", "eps_fraction", "buffer_size", "batch_size", "learning_starts",
             "target_update", "hidden", "max_grad_norm"),
    "ppo": ("lr", "gamma", "lam", "clip", "n_steps", "n_epochs", "minibatch_size", "ent_coef", "vf_coef",
            "max_grad_norm", "hidden"),
}
# Parameters an algorithm may set without its `default` naming them, with their smallest value; absent = old behaviour
OPTIONAL_ALGO_PARAMS = {"ddqn": {"eps_decay_steps": 0, "updates_per_step": 1}, "ppo": {}}
EXPERIMENTS_FILE_KEYS = ("decision_rule", "scales", "experiments")
BLOCK_KEYS = ("algos", "rewards", "densities", "shield_train", "variants", "obs", "seeds")


@dataclass(frozen=True)
class Scale:
    name: str
    total_steps: int | None
    seeds_main: tuple[int, ...]
    seeds_sweep: tuple[int, ...]
    eval_episodes: int
    curve_points: int
    curve_episodes: int
    snapshot_steps: tuple[int, ...] = ()     # steps at which the model weights are also saved


@dataclass(frozen=True)
class RunSpec:
    algo: str
    reward: str
    density: str
    shield_train: str
    variant: str
    obs: str
    seed: int

    @property
    def run_id(self) -> str:
        return "__".join([self.algo, self.reward, self.density, self.shield_train, self.variant, self.obs,
                          f"s{self.seed}"])

    @classmethod
    def from_run_id(cls, run_id: str) -> "RunSpec":
        algo, reward, density, shield_train, variant, obs, seed = run_id.split("__")
        if not seed.startswith("s"):
            raise ValueError(f"bad run id: {run_id}")
        return cls(algo, reward, density, shield_train, variant, obs, int(seed[1:]))


@dataclass(frozen=True)
class ProjectConfig:
    env_base: dict
    densities: dict[str, dict]
    observations: dict[str, dict]
    ttc_threshold: float
    ttc_extra_thresholds: tuple[float, ...]
    shield: ShieldConfig
    intervention_penalty: float
    rewards: dict[str, RewardSpec]
    algos: dict
    scales: dict[str, Scale]
    experiments: dict
    decision_rule: str

    @property
    def thresholds(self) -> tuple[float, ...]:
        return tuple(sorted({self.ttc_threshold, *self.ttc_extra_thresholds}))

    def env_config(self, density: str, obs: str = "kinematics") -> dict:
        level = "medium" if density == "mixed" else density
        return {**self.env_base, **self.densities[level], "observation": dict(self.observations[obs])}

    def algo_params(self, algo: str, variant: str) -> dict:
        params = dict(self.algos[algo]["default"])
        if variant != "default":
            params.update(self.algos[algo]["variants"][variant])
        return params

    def eval_seeds(self, seed_set: str, n: int) -> list[int]:
        return [SEED_BASES[seed_set] + i for i in range(n)]


def _fail(msg: str):
    raise ValueError(msg)


def _check_name(name: str, what: str) -> None:
    if "__" in str(name):
        _fail(f"{what} name {name!r} must not contain '__'")


def _check_keys(d: dict, allowed, where: str) -> None:
    unknown = sorted(set(d) - set(allowed))
    if unknown:
        _fail(f"{where}: unknown key(s) {', '.join(map(repr, unknown))}")


def _check_type_settings(settings: dict, classes: dict, where: str) -> None:
    """A highway-env observation or action config: highway-env ignores keys its class does not take, so refuse them."""
    cls = classes.get(settings.get("type"))
    if cls is None:
        _fail(f"{where}: unsupported type {settings.get('type')!r} (supported: {', '.join(classes)})")
    named = [p.name for p in inspect.signature(cls.__init__).parameters.values()
             if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name not in ("self", "env")]
    _check_keys(settings, ["type", *named], where)


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _rewards(raw: dict) -> dict[str, RewardSpec]:
    out = {}
    for name, r in raw.items():
        _check_name(name, "reward")
        _check_keys(r, REWARD_KEYS, f"reward {name!r}")
        kind = r.get("kind")
        if kind not in REWARD_KINDS:
            _fail(f"reward {name!r}: unknown kind {kind!r}")
        if kind == "env":
            out[name] = RewardSpec(name, "env", {}, "none")
            continue
        weights = dict(r.get("weights") or {})
        for term in weights:
            if term not in TERMS:
                _fail(f"reward {name!r}: unknown term {term!r}")
        normalize = r.get("normalize")
        if normalize not in NORMALIZE_MODES:
            _fail(f"reward {name!r}: unknown normalize mode {normalize!r}")
        out[name] = RewardSpec(name, "weighted", {k: float(v) for k, v in weights.items()}, normalize)
    return out


def _algos(raw: dict) -> dict:
    for algo, a in raw.items():
        if algo not in ALGOS:
            _fail(f"unknown algorithm {algo!r}")
        _check_keys(a, ALGO_KEYS, algo)
        optional = OPTIONAL_ALGO_PARAMS[algo]
        default = a.get("default") or {}
        _check_keys(default, {*REQUIRED_ALGO_PARAMS[algo], *optional}, f"{algo} default")
        missing = sorted(set(REQUIRED_ALGO_PARAMS[algo]) - set(default))
        if missing:
            _fail(f"{algo} default: missing key(s) {', '.join(map(repr, missing))}")
        variants = a.get("variants") or {}
        for variant, params in variants.items():
            _check_name(variant, "variant")
            if variant == "default":
                _fail(f"{algo}: 'default' is reserved and cannot be a variant name")
            _check_keys(params, {*(a.get("default") or {}), *optional}, f"{algo} variant {variant!r}")
        for variant, params in [("default", a.get("default") or {}), *variants.items()]:
            for key, smallest in optional.items():
                value = params.get(key, smallest)
                if not isinstance(value, int) or isinstance(value, bool) or value < smallest:
                    _fail(f"{algo} {variant!r}: {key} must be a whole number >= {smallest}, got {value!r}")
        a.setdefault("variants", {})
    return raw


def _scales(raw: dict) -> dict[str, Scale]:
    out = {}
    for name, s in raw.items():
        _check_name(name, "scale")
        _check_keys(s, [f.name for f in fields(Scale) if f.name != "name"], f"scale {name!r}")
        snapshots = tuple(s.get("snapshot_steps") or ())
        total = s["total_steps"]
        if list(snapshots) != sorted(set(snapshots)) or any(
                not isinstance(k, int) or k <= 0 or (total is not None and k >= total) for k in snapshots):
            _fail(f"scale {name!r}: snapshot_steps must be increasing whole numbers between 0 and total_steps "
                  f"(both excluded), got {list(snapshots)}")
        out[name] = Scale(name, total, tuple(s["seeds_main"]), tuple(s["seeds_sweep"]),
                          int(s["eval_episodes"]), int(s["curve_points"]), int(s["curve_episodes"]), snapshots)
    return out


def _check_experiments(experiments: dict, rewards, algos, observations) -> None:
    for exp, blocks in experiments.items():
        _check_name(exp, "experiment")
        for block in blocks:
            _check_keys(block, BLOCK_KEYS, f"experiment {exp!r}")
            for algo in block["algos"]:
                if algo not in algos:
                    _fail(f"experiment {exp!r}: unknown algorithm {algo!r}")
                for variant in block.get("variants", ["default"]):
                    if variant != "default" and variant not in algos[algo]["variants"]:
                        _fail(f"experiment {exp!r}: unknown variant {variant!r} for {algo}")
            for reward in block["rewards"]:
                if reward not in rewards:
                    _fail(f"experiment {exp!r}: unknown reward {reward!r}")
            for density in block.get("densities", ["medium"]):
                if density not in DENSITY_NAMES:
                    _fail(f"experiment {exp!r}: unknown density {density!r}")
            for obs in block.get("obs", ["kinematics"]):
                if obs not in observations:
                    _fail(f"experiment {exp!r}: unknown observation {obs!r}")
            for mode in block.get("shield_train", ["none"]):
                if mode not in SHIELD_TRAIN_MODES:
                    _fail(f"experiment {exp!r}: unknown shield_train mode {mode!r}")
            seeds = block.get("seeds")
            if not (seeds in ("main", "sweep") or (isinstance(seeds, list) and all(isinstance(s, int) for s in seeds))):
                _fail(f"experiment {exp!r}: unknown seed set {seeds!r}")


def load_config(config_dir: str | Path = "configs") -> ProjectConfig:
    d = Path(config_dir)
    env, rewards_raw = _load_yaml(d / "env.yaml"), _load_yaml(d / "rewards.yaml")
    algos_raw, exps_raw = _load_yaml(d / "algos.yaml"), _load_yaml(d / "experiments.yaml")

    from highway_env.envs.highway_env import HighwayEnv

    _check_keys(env, ENV_KEYS, "env.yaml")
    _check_keys(exps_raw, EXPERIMENTS_FILE_KEYS, "experiments.yaml")
    highway_keys = HighwayEnv.default_config()
    _check_keys(env["base"], highway_keys, "env.yaml base (highway-v0 config)")
    for name, level in env["densities"].items():
        _check_keys(level, highway_keys, f"env.yaml density {name!r} (highway-v0 config)")
    rewards = _rewards(rewards_raw)
    algos = _algos(algos_raw)
    shield_raw = env["shield"]
    _check_keys(shield_raw, SHIELD_KEYS, "env.yaml shield")
    if shield_raw.get("variant") not in SHIELD_VARIANTS:
        _fail(f"shield: unknown variant {shield_raw.get('variant')!r}")
    shield = ShieldConfig(shield_raw["variant"], float(env["ttc_threshold"]), float(shield_raw["ttc_emergency"]),
                          float(shield_raw["min_gap"]), float(shield_raw.get("thw_faster", 0.0)),
                          float(shield_raw.get("thw_emergency", 0.0)))
    for name in env["densities"]:
        if name not in DENSITY_NAMES or name == "mixed":
            _fail(f"unknown density level {name!r}")
    from highway_env.envs.common.action import DiscreteMetaAction
    from highway_env.envs.common.observation import KinematicObservation, OccupancyGridObservation

    if "action" in env["base"]:
        _check_type_settings(env["base"]["action"], {"DiscreteMetaAction": DiscreteMetaAction}, "env.yaml base action")
    observations = env["observations"]
    for name in observations:
        _check_name(name, "observation")
        _check_type_settings(observations[name], {"Kinematics": KinematicObservation,
                                                  "OccupancyGrid": OccupancyGridObservation},
                             f"env.yaml observation {name!r}")
    decision_rule = exps_raw.get("decision_rule")
    if decision_rule not in DECISION_RULES:
        _fail(f"unknown decision_rule {decision_rule!r}")
    experiments = exps_raw.get("experiments") or {}
    _check_experiments(experiments, rewards, algos, observations)

    return ProjectConfig(
        env_base=dict(env["base"]),
        densities={k: dict(v) for k, v in env["densities"].items()},
        observations={k: dict(v) for k, v in observations.items()},
        ttc_threshold=float(env["ttc_threshold"]),
        ttc_extra_thresholds=tuple(float(t) for t in env.get("ttc_extra_thresholds", [])),
        shield=shield,
        intervention_penalty=float(env.get("intervention_penalty", 0.0)),
        rewards=rewards,
        algos=algos,
        scales=_scales(exps_raw["scales"]),
        experiments=experiments,
        decision_rule=decision_rule,
    )


def expand(cfg: ProjectConfig, exp: str, scale: str) -> list[RunSpec]:
    s = cfg.scales[scale]
    runs = []
    for block in cfg.experiments[exp]:
        seeds = block["seeds"]
        seeds = s.seeds_main if seeds == "main" else s.seeds_sweep if seeds == "sweep" else seeds
        for combo in itertools.product(block["algos"], block["rewards"], block.get("densities", ["medium"]),
                                       block.get("shield_train", ["none"]), block.get("variants", ["default"]),
                                       block.get("obs", ["kinematics"]), seeds):
            runs.append(RunSpec(*combo))
    return runs


def expand_many(cfg: ProjectConfig, exps: Sequence[str], scale: str) -> list[RunSpec]:
    seen, out = set(), []
    for exp in exps:
        for run in expand(cfg, exp, scale):
            if run not in seen:
                seen.add(run)
                out.append(run)
    return out
