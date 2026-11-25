# View a run's policy

Use the same entry point for a run directory, checkpoint or W&B identity:

```bash
PYTHONPATH=src .venv/bin/python scripts/view.py --run /path/to/run --all-terrains
PYTHONPATH=src .venv/bin/python scripts/view.py --checkpoint /path/to/model_123.pt --describe
PYTHONPATH=src .venv/bin/python scripts/view.py --wandb-run RUN_ID --run-root /path/to/copied/runs --all-terrains
```

Open the Viser address printed by the viewer. The default device is `cuda:0`;
`--device cpu` also works. This viewer neither trains nor publishes W&B metrics.

`--describe` prints the recorded task, actual policy class/profile, checkpoint hash,
input contract, normalization, history and available controls without constructing a simulator.
It resolves metadata; loading the actor and starting the world perform further
weight and environment-contract checks.

A run directory selects the completion record's final checkpoint basename inside
the selected directory. Recorded cluster/container roots may differ after copying;
they never redirect playback into another directory.
Native PPO completion records instead select `model_(end_iterations-1).pt`,
using that producer's zero-based saved iteration. Without a completion record,
it selects the highest numeric `model_N.pt`, or `model_final.pt` when a historical
export retains only that alias. The alias alone does not prove training completion.
A completion record pointing
to a missing checkpoint refuses instead of silently selecting another model.
An explicit checkpoint selects exactly those bytes. Recorded task or run-id
conflicts refuse. Historical incomplete exports may need `--task TASK_ID`; current
expert manifests supply task identity and verify their pinned hashes automatically.
The viewer never guesses the robot from the filename.

A local W&B id must match exactly one copied run. Full `entity/project/id` lookup
also needs recorded entity/project facts. To fetch published run files, add
`--download --cache logs/playback-cache` to a full identity. This uses the read API,
without creating a W&B run. Runs that did not publish checkpoint files need their
run directory copied locally. The download path has not been tested against a live
W&B account in this implementation session.

## Terrain and controls

By default playback uses the registered training task and recorded terrain recipe.
`--all-terrains` explicitly replaces terrain geometry with the robot's existing
mixed-family grid while preserving source observations, sensors, actions and
control rate. The intervention appears in the viewer. It permits single-family
experts and depth students to visit stairs, slopes, rough ground and waves.

```bash
PYTHONPATH=src .venv/bin/python scripts/view.py --run /path/to/run \
  --all-terrains --terrain-family waves --terrain-row 4
```

- **Family and row:** choose `Reset family` and `Reset row`, then click
  `Apply terrain selection and reset`. Switching uses the current viewer. Rows
  are zero-based in the displayed grid; the difficulty interval comes from its
  range and row count. Natural episode resets keep the current tile.
- **Velocity:** use the sliders or I/K for forward/back and J/L for turns.
  X sets command velocity to zero; M toggles manual control. These keys do not
  overlap Viser's camera keys. `--lateral-max` explicitly widens the lateral range.
- **Pause and step:** use Viser's Pause/Play and Step buttons.
- **Reset:** use Reset Environment to reset onto the selected tile. Environment
  resets also clear policy history, including natural episode termination.
- **Zero action:** the checkbox bypasses policy prediction and emits zero in
  manager action coordinates, before the existing scale/offset. This differs from
  zero commanded velocity and may still specify nonzero joint targets.
- **Scan points:** terrain and forward scans draw cyan hit points by default.
  `--no-scan-vis` hides them. This changes viewer rendering only.
- **Waves spawns:** any world containing waves uses `waves_surface_lift_v1` on
  every waves reset, including automatic resets and family/row selection. The
  source panel names the rule. Other families keep native resets. Use
  `--no-waves-spawn-lift` to reproduce historical native waves spawns.
- **Depth:** the panel shows the noisy/delayed camera frame consumed by the actor.

Ant stays its registered flat task. It supports pause, step, reset and policy/zero;
velocity and terrain controls are unavailable because its task declares neither.

## Policy coverage

The run-driven path covers scan PPO (including safe_rl exports), depth PPO,
critic-1222 privileged PPO, Base/forward/Candidate TruDi, Gaussian scan/depth,
single-frame and window depth students, reward action-matching students and
schema-2 historical DAgger students. Scan PPO honors recorded normalization (including Identity); older exports without
an epsilon record show the `0.01` producer-default fallback in their description.
The historical teacher-loader default stays unchanged. Camera students receive actor/camera inputs;
only the privileged PPO adapter consumes critic inputs. Sampling defaults to ODE;
Gaussian playback requires its deterministic ODE mean. `--sampler sde` selects the
supported diffusion sampling path.

Retained multi-head/DPPO and legacy DP/navigation checkpoint formats are refused
by run-driven resolution. The old `--family` commands remain available separately;
there is no fallback from an unsupported run to another actor class.

Historical DAgger source validation checks frozen provenance, schema, learned
normalization and model state independently of current training admission.
The current DAgger producer remains blocked; playback does not enable training.
Schema-1 DAgger needs a historical input world and is refused here.

## Bounded headless check

The same entry can construct, reset and step the real policy, switch family and
row once, and toggle zero action without starting Viser:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES= TMPDIR=/tmp OMP_NUM_THREADS=1 \
  WARP_CACHE_PATH=/tmp/playback-warp MPLCONFIGDIR=/tmp/playback-mpl \
  .venv/bin/python scripts/view.py --checkpoint /path/to/model.pt \
  --all-terrains --headless-steps 2 --device cpu </dev/null
```

The final JSON names both tiles and the source hash. A grid with only one family
cannot demonstrate a family switch; use `--all-terrains`. Ant reports null tiles.
CPU simulation compiles Warp kernels on its first start.

Real headless checks passed for G1/Go2 scan PPO, depth PPO, privileged PPO and
archived Base TruDi. The follow-up adds ten `--run` checks: four depth profiles
(single/window TruDi and Gaussian), two zero-KD routed controls, an active routed-KD
student, G1 action matching, and Ant action-matching/Base policies. Sources stay
read-only in the main checkout. Full paths, hashes, commands and remaining gaps
are in the [acceptance record](../reports/2026-10-16-playback-acceptance/README.md).
Gaussian scan, historical DAgger and forward-profile real weights remain acceptance
gaps. Browser interaction/screenshots and live W&B access remain unverified.
