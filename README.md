# highway_gpu — train the m2_rl_project matrix many runs at a time (GPU or CPU)

m2_rl_project is published as [SIA_RL_Project](https://github.com/nhantpv/SIA_RL_Project): it holds the experiment, the
evaluation, the results and an earlier version of the report (the submitted report is a PDF). Its 149 `full` runs were
trained with this repository at commit `231b76f` (recorded in the results as `aca6942`; the commit messages were edited
later, the files were not). The episodes in its `report/shield_control/` were run with this repository's simulator in
exact mode; `report/shield_control/scripts/simulate.py` there runs them again.

The m2_rl_project training (DDQN/PPO on `highway-v0` wrapped by `DrivingEnv`) rewritten so that **many runs train
in lockstep in one batch**: one batched highway-v0 environment (PyTorch), one batched agent. Each run's folder is
written exactly like `src/train.py` (config.json, train_episodes.csv, curve.csv, snapshots/, model.pt,
timing.json, DONE), so m2_rl_project's evaluation and plotting code read it unchanged.

`src/` and `configs/` here are read-only copies of m2_rl_project at tag `v1.0-frozen`. m2_rl_project itself is
never touched.

## How identical it is

| Part | Identical to the original? | Verified by |
|---|---|---|
| Environment (`highway-v0` + `DrivingEnv`): resets, vehicle dynamics (IDM, MOBIL, bicycle model, collisions), observations (Kinematics, OccupancyGrid), rewards (default, A, B, C, C_wc*, *_scale), shield S0, penalty, step records, mixed density | **Bit for bit**, in `exact` mode, against highway-v0 on the same machine | `tests/test_scene.py`, `test_sim.py` (72 full episodes, every vehicle, every step), `test_env.py`, `test_mathops.py`; `python -m hgpu.selfcheck --live` |
| Agents (DDQN, PPO) | Same algorithms, hyperparameters, initial weights and random streams. Updates equal **up to float rounding** (batched matrix products add in another order; a GPU rounds differently again) | `tests/test_agents.py` (batch = single runs within 1e-4) |
| Training run (folders, curves, episodes) | Without learning: **bit for bit** equal to `src/train.py`. With learning: not bit-identical, because the agents round differently, so the trajectories part ways after the first updates; statistically the same procedure | `tests/test_train.py` |
| Stop and resume | Continues **exactly** as an uninterrupted run (same machine, code and libraries) | `tests/test_train.py` |

`exact` mode (default) evaluates sin, cos, tan, arctan, arcsin, power, sqrt and highway-env's BLAS products
(2-vector dot, norm, the polygon rotation) with numpy, as highway-env does, so it follows the machine it runs on.
`--fast` does all math in torch on the device: faster on a GPU, not bit-identical.

The original adds reward terms with Python's `sum()`, which is compensated (Neumaier) since Python 3.12;
the batched rewards follow the interpreter they run on.

Not supported: TIMING runs (they measure one run on one CPU: train them with m2_rl_project's `src.train`), and any
highway-v0 setting the batch does not reproduce (for example `policy_frequency` other than 1, other vehicle types,
action or observation options other than their defaults, or `duration` and reward settings that differ between
the density levels of one batch): `BatchEnv` refuses them with a ValueError naming the setting, instead of
silently simulating something else. An option counts as default when highway-env ends up using its default value,
however it is written (for example `lateral: true`, or `features_range` with the ranges highway-env computes). Any
other value is refused, even one that would not change highway-v0 (such as `include_obstacles: false` on a road
without obstacles): each such case would need its own argument that the result stays bit for bit the same.

## Commands

```bash
python -m pytest -q                       # fast tests (about 30 min on the laptop); -m slow for the long ones
python -m hgpu.selfcheck --device cuda    # replay the laptop's highway-v0 recording; PASS = bit-identical
python -m hgpu.selfcheck --device cuda --live   # record highway-v0 on this machine, then replay it
python -m hgpu.bench --algo ddqn --runs 8 32 73 --device cuda
python -m hgpu.train --scale full --exp E1 E2 E3b E4b E5 E6 --algo ddqn --device cuda:0 --hours 11
python scripts/package_kaggle.py          # dist/highway_gpu_kaggle.zip
```

`hgpu.train` groups the runs that can share a batch (same algorithm, observation, network shape and update
schedule): part B is 149 runs in 3 groups (73 DDQN, 73 PPO, 3 DDQN with OccupancyGrid). A group is checkpointed
(results/<scale>/hgpu_groups/) at every curve point, every 30 minutes and when `--hours` runs out; the same command
continues it. A checkpoint is only resumed with the same code, libraries, configuration and device.

## Running on Kaggle (2×T4)

1. Build the package with `python scripts/package_kaggle.py` and upload `dist/highway_gpu_kaggle.zip` as a private dataset.
   Keep that dataset unchanged until every run is done: a checkpoint only continues with the same code.
2. Import `kaggle_notebook.ipynb`. Set **Accelerator: GPU T4 x2**, **Internet: On** and **Environment: Pin to original
   environment**, and add the dataset as an input.
3. First session: set `FIRST_SESSION = True` in the first cell. Later sessions: set it back to `False` and add the output of
   the latest version of the notebook as an input, and only that one.
4. Use **Save Version → Save & Run All**. Training stops 11 hours after the session started and packs the results into
   `results.tar`. Repeat until the last cell reports all 149 runs done.

After each session, check the three `exit code` lines of the training cell. If one is not 0, read the end of the logs printed
by the last cell; the progress is still in `results.tar`, and the `hgpu_groups` files in it must not be deleted.

`selfcheck --live` must PASS, otherwise the notebook stops. The check against the laptop's recording is expected to FAIL on
Kaggle: highway-v0 itself gives different last digits on Linux and Windows. When every run is done, copy
`results/full/runs/` into m2_rl_project for evaluation.

Between sessions the notebook keeps the results as one tar file (`python -m hgpu.kaggle pack|unpack|done`), because a Kaggle
output holds a limited number of files.

## Third-party code

The simulation follows highway-env (MIT License); see `THIRD_PARTY_NOTICES.md`.
