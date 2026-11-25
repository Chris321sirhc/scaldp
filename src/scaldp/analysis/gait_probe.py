"""Gait recorder: per-step robot state during the stratified_v2 evaluation.

``record`` (now in ``scaldp.eval.diagnostics.gait``; this module delegates with the
same flags) runs ``CTrudiMjlabRunner.evaluate`` with exactly one condition,
``stratified_v2`` at the requested rows, and taps two points without changing
either: the actor's output (the env-space action, the thing the box bounds) and
the evaluation environment's ``step`` (the robot state the action produced). The
protocol therefore stays the one ``run-details.md`` records for the stratified
re-evaluation: 100 episodes, one per env, deterministic sampler, curriculum off,
terrain seed and command seed from the checkpoint config.

Policies are wrapped the way the two maintained evaluators wrap them: a PPO
teacher through ``scripts/eval_ppo_reference.py``'s ``_TeacherTrainer`` (unclipped,
identity normalizer), a C-TruDi checkpoint through its own trainer.

``summarize`` turns one or more recordings into the gait metrics and figures of
the teacherbox-vs-PPO report (spine ``S-T-TEACHERBOX-VS-PPO``). Not registered with
``analysis.runner`` yet: a simulator rollout has no adapter there, and wiring one
in belongs to ``S-T-RUNNER-IMPL``.

Usage (inside the ``unitree-rl-mjlab`` container, repo mounted at /workspace):

    python -m analysis.gait_probe record --policy teacher:stairs --tag ppo --out DIR
    python -m analysis.gait_probe record --policy ctrudi:PATH.pt --tag tbx500 --out DIR
    python -m analysis.gait_probe summarize --out DIR ppo tbx250 tbx500 ...
"""

import sys as _sys

from scaldp.cli import gait_probe as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    # File-location loaders also retain the historical attribute surface.
    globals().update(
        {
            name: value
            for name, value in vars(_implementation).items()
            if not name.startswith("__")
        }
    )
    _sys.modules[__name__] = _implementation
