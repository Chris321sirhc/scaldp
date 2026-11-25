# Forward trajectory-cost Base TruDi source lock

Phase B adds the archive launcher's forward alternate as the exact registered
identity `format_version: 4`, `profile: forward_trajectory_kl_base`. The alternate is
implemented and locally smoke-verified, but it has not been trained or evaluated as a
campaign. It reproduces the archive executable's separately old-policy-sampled,
mean-only forward-cost chain. The trust-region cost is the archive executable mean-only surrogate
`sum_steps,dims((mu_current - mu_old)^2 / (2 * old_variance + 1e-8))`, with K=1,
old-policy sampling, detached old parameters, and equality included in the
violating branch. It intentionally omits Gaussian variance and log terms; the
trainer-emitted metric is `forward_kl_surrogate`, not a full mathematical forward KL.

## Locked archive identity and paths

- Archive: `artifacts/trudi/trudi.zip`
- Archive SHA-256: `b148b2c6a9ce368e3a31c1cf7168a3935f1173f4e725677125bf2482b46f0246`
- Embedded archive commit: `b564c531575be7149a88a31f520f798bd32b3118`
- Launcher: `trudi/slurm/torch/run_reppo_dime_isaaclab.sh`
- Launched config: `trudi/config/reppo_dime_for_kl_isaaclab.yaml`
- Experiment sweep: `trudi/experiments/isaaclab_reppo_dime_for_kl.yaml`
- Executable trainer script: `trudi/src/torchrl/reppo_dime.py`
- DIME integrator: `trudi/src/networks/reppo_dime/torch_dime_integrators.py`
- DIME model: `trudi/src/networks/reppo_dime/torch_dime_models.py`

These paths lock source identity only. They do not establish a locally reproduced
upstream run or reported upstream-run provenance.

The profile retains the local matched 50M transition budget, 50 Hz contract,
soft TD(lambda), dual defaults, reference lifecycle, and evaluation protocol.
This is archive executable parity only, not full mathematical forward-KL parity
or reported-run provenance. v1/v2 remain legacy reverse evaluation-only and v3
canonical reverse dispatch is unchanged.
