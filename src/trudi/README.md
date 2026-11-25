# Base TruDi for mjlab

This package owns the minimal PyTorch Base TruDi/REPPO-DiME path. The four terrain
runs are independent base policies, not four heads. The canonical/current objective is
the repaired paper-aligned reverse-trajectory-KL profile; the seven ranked parity repairs landed 2026-08-24,
so full paper parity is not claimed. Stable commands are exposed through `scripts/` and the
`containers/Makefile` targets.

**Terminology (Phase 1, 2026-08-23).** **Base TruDi — paper-aligned
reverse-trajectory-KL profile** is canonical; `C-TruDi`, `CTrudi*`, and `ctrudi` are
legacy local compatibility names. The forward-trajectory-KL profile is implemented and
locally smoke-verified from the hash-pinned upstream archive launcher path, but has not
been trained/evaluated as a campaign. It reproduces the separately old-sampled, mean-only
`forward_kl_surrogate` archive-forward-cost calculation, not full mathematical forward KL,
and carries no reported upstream-run provenance. The future,
unimplemented **action-matching TruDi student** is one canonical-reverse policy with an
oracle-routed PPO teacher action-distance reward; routing is training-only and the student
needs no terrain labels at deployment. The currently trainable `MultiTeacherStudent` stack
is retained as a **multi-head KD candidate**, not that future student; teacher routing is
oracle-routed PPO ensemble routing, not learned MoE.

The large campaign is intentionally not launched by setup. Start with:

```bash
make -C containers trudi-preflight \
  TASK=Unitree-G1-Stairs CONFIG=configs/trudi/stairs.yaml
make -C containers trudi-smoke
```

The retained multi-head KD candidate and temporal-perception modules are tested
interfaces. They are not training claims. Stereo reconstruction fails closed until the immutable
reconstructor handoff described by `MissingStereoReconstructor` is available.

See `THIRD_PARTY.md` before publishing this work.
The complete operator commands, call stacks, provenance, and tuning map are in
[`docs/current/trudi-runbook.md`](../docs/current/trudi-runbook.md).
