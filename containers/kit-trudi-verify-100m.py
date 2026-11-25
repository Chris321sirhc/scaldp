#!/usr/bin/env python
"""Fail-closed completion verifier for the fixed 100M Base TruDi identity campaign.

Single source of truth for artifact verification: kit-trudi-base100m-identity.sbatch
calls this at the end of every training cell, and kit-trudi-verify-100m.sbatch re-runs
it against preserved run dirs. Keep it fail-closed: any unreadable, off-grid, or
inconsistent artifact fails the run.

Strictness is two-tier. Terminal artifacts (the terminal-step evaluation JSON(s), the
terminal monitor_current JSON, and the terminal clip with its sidecar) must exist and
carry the exact terminal transition count, whatever the gap knobs say. Interior and
aggregate counts are a floor: each artifact type may miss up to its VERIFY_*_MAX_GAP
slots (default 0, which keeps the historical exact-count behavior for fresh campaigns),
and every accepted gap is printed with its transition slot and the knob that allowed
it, so a tolerated run is visible in the log, never silent. A resumed run may set
VERIFY_LEG_END_TRANSITIONS to split missing-slot accounting at prior leg endpoints;
the cadence grid itself is unchanged.

Schema note (the 6756957 lesson, round two): evaluation records carry transitions as
FLAT slash-joined keys (`play_headline/transitions`, `training_bridge/transitions`) —
wandb-style key names, not nested dicts — while `monitor_current` records carry a
top-level `transitions` field. The terminal record of each kind is checked against the
campaign's ACTUAL transition count.
"""

import json
import os
import sys
from pathlib import Path
from typing import NoReturn

try:
    import imageio.v2 as imageio
except Exception as error:
    raise SystemExit(f"completion verifier cannot import imageio: {error}")


# Closed-campaign shape: 4096 envs x 128 rollout = 524,288 transitions per iteration.
TRANSITIONS_PER_ITERATION = 4096 * 128
# Shared artifact cadence, contract across the 100M/200M/500M legs: all three
# launchers pin these in their configs and the launch tests assert them. The slot
# grids below reproduce the runner's rule — an interval artifact lands on the first
# rollout-grid multiple at or after each interval boundary, and --require-complete
# writes the terminal artifact at ACTUAL — so a resumed leg stays in phase and a
# missing slot is named by its exact transition count.
VIDEO_EVERY = 2


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise SystemExit(f"completion verifier: {name} must be an integer: {raw!r}") from error


# Intervals are env-selectable so the smoke gate's compressed cadence (one
# evaluation per iteration) can sit on the verifier's grid; the defaults pin the
# campaign contract (evaluations every 5M, monitors every 10M).
EVAL_INTERVAL = _int_env("VERIFY_EVAL_INTERVAL", 5_000_000)
MONITOR_INTERVAL = _int_env("VERIFY_MONITOR_INTERVAL", 10_000_000)
START = _int_env("VERIFY_START_TRANSITIONS", 0)


RUN_DIR = Path(sys.argv[1])
# Defaults pin the original 100M campaign (191 iterations -> 100,139,008). The 200M
# and 500M extension launchers export VERIFY_ITERATIONS/VERIFY_TARGET/VERIFY_*_COUNT
# instead of carrying a second verifier, so writer and verifier still cannot drift
# apart. The *_MAX_GAP knobs exist for resumed campaigns that already lost interior
# artifacts to transient GPU faults (the 500M launcher sets 1/1/1); the default of 0
# keeps a fresh campaign exact-count strict.
EXPECTED_ITERATIONS = _int_env("VERIFY_ITERATIONS", 191)
TARGET = _int_env("VERIFY_TARGET", 100_000_000)
ACTUAL = EXPECTED_ITERATIONS * TRANSITIONS_PER_ITERATION
EVAL_COUNT = _int_env("VERIFY_EVAL_COUNT", 20)
MONITOR_COUNT = _int_env("VERIFY_MONITOR_COUNT", 10)
CLIP_COUNT = _int_env("VERIFY_CLIP_COUNT", 10)
EVAL_MAX_GAP = _int_env("VERIFY_EVAL_MAX_GAP", 0)
MONITOR_MAX_GAP = _int_env("VERIFY_MONITOR_MAX_GAP", 0)
CLIP_MAX_GAP = _int_env("VERIFY_CLIP_MAX_GAP", 0)
LEG_ENDS_RAW = os.environ.get("VERIFY_LEG_END_TRANSITIONS")

# Static old->new metric-prefix map (logging policy draft 2026-09-06, §2). Old runs
# are never re-recorded, so every reader accepts both sides of each pair: the four
# recorded 200M runs carry the historical flat keys, dual-emitting future runs carry
# both. Nothing in the map rejects an old name.
METRIC_PREFIX_MAP = {
    "play_headline": "eval/play",
    "training_bridge": "eval/bridge",
    "sde_headline": "eval/sde",
    "monitor_current": "diag/monitor_current",
}

# Sidecar schemas the terminal clip may carry. v1 is every clip recorded before the
# logging policy landed; v2 adds declarations without changing any v1 field.
SIDECAR_SCHEMAS = ("trudi-training-current-clip/v1", "trudi-training-current-clip/v2")
# Follows `evaluation.conditions`, so adding a condition does not silently leave the
# verifier checking a subset. Overridable like every other count, and defaulting to
# the pair the 100M/200M campaigns were launched with.
TERMINAL_EVAL_SECTIONS = tuple(
    section.strip()
    for section in os.environ.get(
        "VERIFY_EVAL_SECTIONS", "play_headline,training_bridge"
    ).split(",")
    if section.strip()
)


def fail(message: str) -> NoReturn:
    raise SystemExit(f"completion verifier: {message}")


def _parse_leg_end_transitions() -> list[int]:
    if LEG_ENDS_RAW is None:
        return []
    ends: list[int] = []
    for raw in LEG_ENDS_RAW.split(","):
        value = raw.strip()
        if not value:
            fail("VERIFY_LEG_END_TRANSITIONS contains an empty item")
        try:
            ends.append(int(value))
        except ValueError as error:
            fail(
                "VERIFY_LEG_END_TRANSITIONS must be a comma-separated list of integers: "
                f"{value!r}"
            )
    if len(ends) != len(set(ends)):
        fail("VERIFY_LEG_END_TRANSITIONS must not contain duplicates")
    if ends != sorted(ends):
        fail("VERIFY_LEG_END_TRANSITIONS must be strictly increasing")
    for end in ends:
        if not START < end < ACTUAL:
            fail(
                "VERIFY_LEG_END_TRANSITIONS values must satisfy "
                f"START ({START}) < boundary < ACTUAL ({ACTUAL})"
            )
        if end % TRANSITIONS_PER_ITERATION:
            fail(
                "VERIFY_LEG_END_TRANSITIONS values must align to "
                f"TRANSITIONS_PER_ITERATION ({TRANSITIONS_PER_ITERATION})"
            )
    return ends


LEG_ENDS = _parse_leg_end_transitions()


def require_file(path: Path) -> None:
    if not path.is_file():
        fail(f"missing artifact: {path}")
    if path.stat().st_size <= 0:
        fail(f"empty artifact: {path}")


def read_json(path: Path) -> dict:
    require_file(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        fail(f"unreadable JSON artifact {path}: {error}")
    if not isinstance(payload, dict):
        fail(f"JSON artifact is not an object: {path}")
    return payload


def _grid_slot(index: int, interval: int) -> int:
    """Transition count of the index-th interior artifact slot.

    trudi/runner.py fires an interval artifact at the first rollout-grid multiple at
    or after each interval boundary, so a resumed leg stays in phase on this grid.
    """
    return (
        (index * interval + TRANSITIONS_PER_ITERATION - 1)
        // TRANSITIONS_PER_ITERATION
    ) * TRANSITIONS_PER_ITERATION


def _expected_slots(label: str, expected_count: int, interval: int) -> list[int]:
    """The run's cadence slots for one artifact type, terminal included.

    Boundaries sit at k x interval (k = 1, 2, ...) and each lands on the first
    rollout-grid multiple at or after itself; the terminal artifact sits at
    ACTUAL. Two windows, selected by VERIFY_START_TRANSITIONS:

    - start 0 (default): the first expected_count - 1 boundaries plus terminal —
      a from-scratch or fully accumulated run dir, where every crossing the
      history ever passed has its artifact on disk.
    - start > 0: the last expected_count - 1 crossings strictly after the start —
      a scratch-root smoke that resumed mid-grid and owns only its own window.

    A count of 0 declares a window with no artifacts of this type: the model is
    empty and any observed artifact fails as off-grid.
    """
    if expected_count <= 0:
        return []
    if START <= 0:
        regular: list[int] = []
        index = 1
        while len(regular) < expected_count - 1:
            slot = _grid_slot(index, interval)
            if slot >= ACTUAL:
                break
            regular.append(slot)
            index += 1
        if len(regular) < expected_count - 1:
            if not LEG_ENDS:
                fail(
                    f"{label} cadence model disagrees with the VERIFY_*_COUNT settings: "
                    f"only {len(regular)} of the expected {expected_count - 1} interior "
                    f"slots fit below the terminal {ACTUAL} at a {interval}-transition "
                    f"interval"
                )
            # A forced, off-cadence boundary can make the declared count larger
            # than the regular cadence. Rebuild the full regular grid so the
            # endpoint is unioned with it rather than starting a new phase.
            regular = []
            index = 1
            while True:
                slot = _grid_slot(index, interval)
                if slot >= ACTUAL:
                    break
                if not regular or regular[-1] != slot:
                    regular.append(slot)
                index += 1
        regular.append(ACTUAL)
        if LEG_ENDS and any(end not in regular for end in LEG_ENDS):
            regular = []
            index = 1
            while True:
                slot = _grid_slot(index, interval)
                if slot >= ACTUAL:
                    break
                if not regular or regular[-1] != slot:
                    regular.append(slot)
                index += 1
            regular.append(ACTUAL)
    else:
        # An isolated smoke window owns only its final expected_count slots. Keep
        # this selection independent of any declared leg boundaries.
        slots = [ACTUAL]
        k = (ACTUAL - 1) // interval
        while len(slots) < expected_count and k >= 1:
            slot = _grid_slot(k, interval)
            if START < slot < slots[-1] and slot not in slots:
                slots.append(slot)
            k -= 1
        if len(slots) < expected_count:
            fail(
                f"{label} cadence model disagrees with the VERIFY_*_COUNT settings: "
                f"only {len(slots) - 1} of the expected {expected_count - 1} interior "
                f"slots fit between the start {START} and the terminal {ACTUAL} at a "
                f"{interval}-transition interval"
            )
        regular = sorted(slots[1:]) + [ACTUAL]

    slots = sorted(set(regular).union(LEG_ENDS))
    if len(slots) != expected_count:
        fail(
            f"{label} cadence model disagrees with the VERIFY_*_COUNT settings: "
            f"the cadence plus forced leg endpoints yields {len(slots)} slots, "
            f"expected {expected_count}"
        )
    return slots


EVAL_SLOTS = _expected_slots("evaluation", EVAL_COUNT, EVAL_INTERVAL)
MONITOR_SLOTS = _expected_slots("monitor", MONITOR_COUNT, MONITOR_INTERVAL)
# Clips ride evaluations: interior clips sit where the runner's
# (transitions // evaluation_interval) % video_every == 0 rule puts them on the
# cadence grid. The terminal clip is modelled unconditionally, like the terminal
# evaluation and monitor: the runner records the trained policy's own clip as the
# last one rather than a casualty of the thinning, and ACTUAL need not carry an
# even index of THIS verifier's interval — the 6817228 smoke resumed at 392
# iterations, so ACTUAL // 5M was 41, parity thinning dropped the terminal slot,
# and the model yielded 4 against CLIP_COUNT=5 while all five clips were on disk.
# A run that truly lacks its terminal clip still fails the exact terminal checks
# below; the model disagreement only guards knob-vs-model drift.
CLIP_SLOTS = [
    slot
    for slot in EVAL_SLOTS
    if slot not in LEG_ENDS and slot != ACTUAL
    and (slot // EVAL_INTERVAL) % VIDEO_EVERY == 0
]
CLIP_SLOTS = sorted(set(CLIP_SLOTS).union(LEG_ENDS, (ACTUAL,)))
if len(CLIP_SLOTS) != CLIP_COUNT:
    fail(
        f"clip cadence model disagrees with VERIFY_CLIP_COUNT: the evaluation grid "
        f"yields {len(CLIP_SLOTS)} clips at video_every={VIDEO_EVERY}, expected "
        f"{CLIP_COUNT}"
    )


def check_artifacts(
    kind: str,
    expected_slots: list[int],
    observed: set[int],
    max_gap: int,
    gap_knob: str,
) -> None:
    """Fail-closed count check with itemized, logged tolerance.

    An artifact off the expected transition grid fails outright — the old exact-count
    check caught this only as a length mismatch. Missing slots fail once they exceed
    the type's gap tolerance; within tolerance every gap is printed with its slot and
    the knob that allowed it, so the acceptance is visible in the log, never silent.
    With declared leg endpoints, the same tolerance applies independently to each
    half-open leg. Boundary artifacts are checked before this function prints gaps.
    """
    missing = [slot for slot in expected_slots if slot not in observed]
    off_grid = sorted(observed - set(expected_slots))
    if off_grid:
        fail(
            f"unexpected {kind} artifact off the transition grid: "
            f"{', '.join(str(slot) for slot in off_grid)}"
        )
    if not LEG_ENDS:
        if not missing:
            return
        listed = ", ".join(str(slot) for slot in missing)
        if len(missing) > max_gap:
            fail(
                f"missing {len(missing)} of {len(expected_slots)} {kind} slots, "
                f"tolerance is {max_gap} ({gap_knob}={max_gap}): {listed}"
            )
        print(
            f"completion verifier: accepted gap in {kind}: missing transition slot(s) "
            f"{listed} within tolerance ({gap_knob}={max_gap})"
        )
        return
    if not expected_slots:
        return
    starts = [START, *LEG_ENDS]
    ends = [*LEG_ENDS, ACTUAL]
    for leg_index, (leg_start, leg_end) in enumerate(zip(starts, ends), start=1):
        slots = [slot for slot in expected_slots if leg_start < slot <= leg_end]
        leg_missing = [slot for slot in slots if slot not in observed]
        if not leg_missing:
            continue
        listed = ", ".join(str(slot) for slot in leg_missing)
        if len(leg_missing) > max_gap:
            fail(
                f"missing {len(leg_missing)} of {len(slots)} {kind} leg {leg_index} slots, "
                f"tolerance is {max_gap} ({gap_knob}={max_gap}): {listed}"
            )
        print(
            f"completion verifier: accepted gap in {kind} (leg {leg_index}): "
            f"missing transition slot(s) {listed} within tolerance "
            f"({gap_knob}={max_gap})"
        )


def _check_evaluation_transition(payload: dict, record: Path, transition: int) -> None:
    descriptor = "terminal" if transition == ACTUAL else "leg boundary"
    for section in TERMINAL_EVAL_SECTIONS:
        names = (section, METRIC_PREFIX_MAP.get(section, section))
        if not any(payload.get(f"{name}/transitions") == transition for name in names):
            fail(f"{descriptor} transition mismatch in {record} ({section})")


def _check_monitor_transition(payload: dict, record: Path, transition: int) -> None:
    if payload.get("transitions") != transition:
        descriptor = "terminal" if transition == ACTUAL else "leg boundary"
        fail(f"{descriptor} transition mismatch in {record}")


def _check_clip_artifact(clip: Path, transition: int) -> None:
    terminal = transition == ACTUAL
    descriptor = "final clip" if terminal else "leg boundary clip"
    sidecar = clip.with_suffix(".metadata.json")
    require_file(clip)
    metadata = read_json(sidecar)
    if metadata.get("schema_version") not in SIDECAR_SCHEMAS:
        fail(f"{descriptor} is missing the trudi-training-current sidecar schema")
    if metadata.get("role") != "training-current" or metadata.get("transition") != transition:
        fail(f"{descriptor} sidecar identity is invalid")
    try:
        reader = imageio.get_reader(str(clip))
        try:
            probe = reader.get_meta_data()
            frame = reader.get_data(0)
            frame_size = getattr(frame, "size", 0)
            if not probe or frame is None or frame_size <= 0:
                fail(f"{descriptor} did not decode a non-empty frame: {clip}")
            frame_count = reader.count_frames()
            if frame_count < 1:
                fail(f"{descriptor} has no decodable frames: {clip}")
        finally:
            reader.close()
    except Exception as error:
        fail(f"{descriptor} is not a playable MP4: {error}")


checkpoint = RUN_DIR / "model_final.pt"

# Completion evidence. The default is the in-process marker `--require-complete` writes.
# `slurm-out` (T42, 2026-09-14) is for a run launched without that flag: the W-0i array
# 6923947 omitted it. It derives the same three facts the marker records from the job's
# own Slurm log -- full budget, no signal stop, model_final.pt -- and fails closed on any
# gap. It never writes a marker into the run dir.
COMPLETION_SOURCE = os.environ.get("VERIFY_COMPLETION_SOURCE", "marker")
if COMPLETION_SOURCE == "marker":
    marker = read_json(RUN_DIR / "run_complete.json")
    # v1 markers stay valid (frozen records); AZ WP2 added v2 with identity and
    # evidence-count fields. Both carry the three facts verified below.
    if marker.get("schema_version") not in ("trudi-run-complete/v1", "trudi-run-complete/v2"):
        fail("run_complete.json schema_version is not trudi-run-complete/v1 or v2")
    if type(marker.get("target_transitions")) is not int or marker["target_transitions"] != TARGET:
        fail(f"run_complete.json target_transitions is not {TARGET}")
    if type(marker.get("actual_transitions")) is not int or marker["actual_transitions"] != ACTUAL:
        fail(f"run_complete.json actual_transitions is not {ACTUAL}")
    final_checkpoint = marker.get("final_checkpoint")
    if not isinstance(final_checkpoint, str) or Path(final_checkpoint).name != "model_final.pt":
        fail("run_complete.json final_checkpoint is not model_final.pt")
    if Path(final_checkpoint) != checkpoint:
        fail("run_complete.json final_checkpoint does not identify this run's model_final.pt")
elif COMPLETION_SOURCE == "slurm-out":
    slurm_out_raw = os.environ.get("VERIFY_SLURM_OUT")
    if not slurm_out_raw:
        fail("VERIFY_COMPLETION_SOURCE=slurm-out needs VERIFY_SLURM_OUT")
    slurm_out = Path(slurm_out_raw)
    require_file(slurm_out)
    try:
        log_lines = slurm_out.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        fail(f"cannot read {slurm_out}: {error}")
    for line in log_lines:
        if line.startswith("Traceback (most recent call last)"):
            fail(f"{slurm_out} contains a Python traceback")
        if "required completion failed" in line or "training stopped by signal" in line:
            fail(f"{slurm_out} records an incomplete run: {line.strip()}")
    iteration_records = []
    for line in log_lines:
        if line.startswith('{"actor_loss"'):
            try:
                iteration_records.append(json.loads(line))
            except json.JSONDecodeError:
                fail(f"{slurm_out} has an unreadable iteration record")
    if not iteration_records:
        fail(f"{slurm_out} has no iteration records")
    last = iteration_records[-1]
    if last.get("iteration") != EXPECTED_ITERATIONS or last.get("transitions") != ACTUAL:
        fail(
            f"{slurm_out} last iteration record is iteration {last.get('iteration')} at "
            f"{last.get('transitions')} transitions, expected {EXPECTED_ITERATIONS} at {ACTUAL}"
        )
    if ACTUAL < TARGET:
        fail(f"expected transitions {ACTUAL} are below the target {TARGET}")
    finals = [line.split("[trudi] final checkpoint:", 1)[1].strip()
              for line in log_lines if line.startswith("[trudi] final checkpoint:")]
    if len(finals) != 1:
        fail(f"{slurm_out} has {len(finals)} final-checkpoint lines, expected exactly 1")
    # The log carries the container path; the run dir may be the host path. The run
    # directory name is what identifies the run in both.
    if Path(finals[0]).name != "model_final.pt" or Path(finals[0]).parent.name != RUN_DIR.name:
        fail(f"{slurm_out} final checkpoint {finals[0]} is not this run's model_final.pt")
    exits = [line for line in log_lines if line.startswith("===== ") and " exit=" in line]
    if not exits:
        fail(f"{slurm_out} has no launcher exit line")
    exit_fields = dict(
        field.split("=", 1) for field in exits[-1].strip("= ").split() if "=" in field
    )
    if exit_fields.get("exit") != "0":
        fail(f"{slurm_out} launcher exit is {exit_fields.get('exit')!r}, not 0")
    if Path(exit_fields.get("run_dir", "")).name != RUN_DIR.name:
        fail(f"{slurm_out} launcher exit line names another run dir: {exit_fields.get('run_dir')}")
    print(f"completion verifier: completion evidence from {slurm_out} (VERIFY_COMPLETION_SOURCE=slurm-out)")
else:
    fail(f"VERIFY_COMPLETION_SOURCE must be 'marker' or 'slurm-out', got {COMPLETION_SOURCE!r}")

require_file(checkpoint)

# Endpoint identity and decodability are checked before any tolerated-gap message is
# printed. A boundary is a terminal artifact for every enabled artifact type.
endpoint_transitions = [*LEG_ENDS, ACTUAL]
if EVAL_COUNT > 0:
    for transition in endpoint_transitions:
        record = RUN_DIR / f"evaluation_{transition}.json"
        _check_evaluation_transition(read_json(record), record, transition)
else:
    record = RUN_DIR / f"evaluation_{ACTUAL}.json"
    _check_evaluation_transition(read_json(record), record, ACTUAL)
if MONITOR_COUNT > 0:
    for transition in endpoint_transitions:
        record = RUN_DIR / f"monitor_current_{transition}.json"
        _check_monitor_transition(read_json(record), record, transition)
videos = RUN_DIR / "videos"
if CLIP_COUNT > 0:
    for transition in endpoint_transitions:
        _check_clip_artifact(videos / f"clip_{transition}.mp4", transition)
else:
    _check_clip_artifact(videos / f"clip_{ACTUAL}.mp4", ACTUAL)

for prefix, expected_slots, max_gap, gap_knob in (
    ("evaluation_", EVAL_SLOTS, EVAL_MAX_GAP, "VERIFY_EVAL_MAX_GAP"),
    ("monitor_current_", MONITOR_SLOTS, MONITOR_MAX_GAP, "VERIFY_MONITOR_MAX_GAP"),
):
    observed: set[int] = set()
    for record in sorted(RUN_DIR.glob(f"{prefix}*.json")):
        try:
            observed.add(int(record.name[len(prefix) : -len(".json")]))
        except ValueError:
            fail(f"unreadable {prefix} artifact name: {record}")
        read_json(record)
    check_artifacts(prefix, expected_slots, observed, max_gap, gap_knob)

observed_clips: set[int] = set()
for record in sorted(videos.glob("clip_*.mp4")):
    try:
        observed_clips.add(int(record.name[len("clip_") : -len(".mp4")]))
    except ValueError:
        fail(f"unreadable clip artifact name: {record}")
check_artifacts("clip", CLIP_SLOTS, observed_clips, CLIP_MAX_GAP, "VERIFY_CLIP_MAX_GAP")

print("completion verifier: PASS")
