# highway_gpu — plan

Goal: train the m2_rl_project matrix faster by running many highway-v0 episodes at once on a GPU.
The original project (`m2_rl_project`, tag `v1.0-frozen`) is never modified; `src/` and `configs/` here are
read-only copies of that tag, used as the reference and for the experiment definitions.

## Definition of "100% highway-v0"

* Reference: highway-env 1.12.2 `highway-v0` wrapped by the project's `DrivingEnv` (`src/envs/make_env.py`),
  running on the same machine.
* `exact` math mode: every transcendental function (sin, cos, tan, arctan, arcsin, power) is evaluated by numpy,
  as highway-env does; every other operation is an IEEE-correctly-rounded torch op written in highway-env's order.
  Required: bit-identical observations, rewards, terminated/truncated, step records and full vehicle states
  (position, heading, speed, lanes, targets, timers, crashes, impacts, stored actions) at every step.
* `fast` math mode: transcendental functions on the device (torch). Same code otherwise; differences are reported
  (last-bit differences in sin/cos/... can change trajectories later in an episode).
* Bit identity is only defined against highway-v0 on the same machine: highway-v0 itself differs between Windows and
  Linux because numpy's math library differs.

## Stages (each: tests first, then code, then an OCR review round)

1. Scene reset: exact re-implementation of `HighwayEnv._create_vehicles` (same numpy Generator draws, same order).
   Test: every field equals a real `highway-v0` reset, many seeds, all densities, mixed density.
2. Batched dynamics: road.act (ego controller, IDM, MOBIL incl. the sequential abort rule), road.step
   (bicycle model, impacts, closest lane), collisions (SAT, impact overwrite order). Test: full state equality
   against highway-env every step.
3. Observations (Kinematics, OccupancyGrid), env reward, termination, the project wrapper (shield S0, TTC,
   StepRecord fields, rewards A/B/C/default, intervention penalty, mixed density). Test: equality with DrivingEnv.
4. Batched agents (DDQN, PPO) across runs: same algorithms and hyperparameters as `src/agents`, stacked
   parameters, per-run losses, per-run gradient clipping; per-run seeds as in the original.
   Test: a batch of R runs equals R single-run updates within float tolerance; initial weights identical.
5. Lockstep trainer: runs of the matrix (from `configs/experiments.yaml`) grouped by algo/variant/obs, one
   simulator batch, curve evaluation every `total_steps / curve_points`, checkpoint + resume, time budget stop,
   outputs in the original run-folder format (`model.pt` loadable by the original agents).
6. Benchmarks (CPU here; CUDA on the laptop GPU and on Kaggle), packaging and the Kaggle guide (README).

## OCR loop

After each stage: `ocr delegate preview/rule` gives the review rules; a separate reviewer agent reviews the diff
against them; confirmed findings are fixed test-first; repeat until a round has no confirmed finding.
