#!/usr/bin/env python3
"""Archive eight Go2 teacher-demand reports and derive one immutable campaign box.

This command writes a new artifact; it never selects experts or changes recipes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scaldp.actions.bounds import robot_bounds  # noqa: E402
from scaldp.supervision.manifests import load_teacher_records, student_family_records  # noqa: E402
from scaldp.tooling.teacher_box import derive  # noqa: E402
from scripts.check_go2_action_boxes import FAMILIES, check_record  # noqa: E402


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_record(root: Path, manifest_path: Path, reports: list[Path], record_id: str):
    root, manifest_path = root.resolve(), manifest_path.resolve()
    if not manifest_path.is_relative_to(root / "configs"):
        raise ValueError(
            "manifest must be preserved under the repository configs directory"
        )
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", record_id):
        raise ValueError("record id must be a lowercase hyphenated name")
    teachers = student_family_records(
        load_teacher_records(manifest_path, require_all_families=False)
    )
    selected = {f: teachers[f] for f in FAMILIES}
    measurements, archive, outputs, parsed = {}, {}, {}, []
    seen = set()
    for path in reports:
        raw = path.read_bytes()
        report = json.loads(raw)
        matches = [
            f
            for f, teacher in selected.items()
            if teacher.task_id == report["task_id_as_trained"]
        ]
        if len(matches) != 1:
            raise ValueError(f"report does not identify one selected expert: {path}")
        family = matches[0]
        teacher = selected[family]
        condition = report["condition"]
        if (
            condition not in ("play_headline", "training_bridge")
            or (family, condition) in seen
        ):
            raise ValueError(
                "expected each expert once under each of the two conditions"
            )
        seen.add((family, condition))
        if (
            report["checkpoint_sha256"] != teacher.sha256
            or report["mode"] != "raw"
            or report["clip"] is not None
            or report["episodes"] != 100
            or report["task_id"] != teacher.task_id
        ):
            raise ValueError(
                f"report differs from selected expert or raw measurement protocol: {path}"
            )
        source = (
            str(path.resolve().relative_to(root))
            if path.resolve().is_relative_to(root)
            else str(path.resolve())
        )
        measurements[source] = digest(raw)
        compact = {
            key: report[key]
            for key in (
                "task_id",
                "task_id_as_trained",
                "checkpoint_sha256",
                "condition",
                "episodes",
                "mode",
                "clip",
            )
        }
        compact["per_joint"] = [
            {k: entry[k] for k in ("joint", "p1", "p99")}
            for entry in report["action_statistics"]["per_joint"]
        ]
        compact["source_report"] = {"path": source, "sha256": digest(raw)}
        compact["archive_note"] = (
            "Exact signed p1/p99 and rollout identity; raw actions and episode details remain in experiment storage."
        )
        for key in (
            "teacher_normalization",
            "teacher_manifest_sha256",
            "measurement_config_sha256",
        ):
            if key in report:
                compact[key] = report[key]
        name = (
            f"configs/action-boxes/measurements/{record_id}/{family}-{condition}.json"
        )
        payload = (json.dumps(compact, indent=2) + "\n").encode()
        archive[name] = digest(payload)
        outputs[root / name] = payload
        parsed.append(report)
    if len(seen) != 8:
        raise ValueError(
            "expected eight reports: four selected experts by two conditions"
        )
    record = derive(parsed, robot="go2")
    cap = robot_bounds("go2", "ctrlrange")
    record.update(
        schema_version=1,
        robot="go2",
        id=record_id,
        rule={
            "margin": 0.2,
            "floor": 1.0,
            "cap": "ctrlrange",
            "pool": "min p1, max p99",
        },
        measurements=measurements,
        measurement_archive=archive,
        teacher_manifest={
            "path": str(manifest_path.relative_to(root)),
            "sha256": digest(manifest_path.read_bytes()),
        },
        experts={
            f: {
                "task_id": t.task_id,
                "checkpoint": {"path": t.relative_path, "sha256": t.sha256},
            }
            for f, t in selected.items()
        },
        ctrlrange={
            "lower": list(cap.lower),
            "upper": list(cap.upper),
            "source": "robot_bounds(go2, ctrlrange)",
        },
        protocol={
            "conditions": ["play_headline", "training_bridge"],
            "episodes_per_condition": 100,
            "actions": "deterministic raw PPO means, unclipped",
        },
        derivation={
            "module": "src/scaldp/tooling/teacher_box.py",
            "sha256": digest((root / "src/scaldp/tooling/teacher_box.py").read_bytes()),
            "source_commit": subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip(),
            "builder_sha256": digest(
                (root / "scripts/derive_go2_action_box_record.py").read_bytes()
            ),
            "native_commit": subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD:unitree_rl_mjlab"],
                text=True,
            ).strip(),
        },
    )
    check_record(root, record, archive_payloads=outputs)
    return record, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-manifest", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("measurements", type=Path, nargs=8)
    args = parser.parse_args()
    try:
        tracked_inputs = [
            "src/scaldp/tooling/teacher_box.py",
            "src/scaldp/actions/bounds.py",
            "scripts/derive_go2_action_box_record.py",
            str(args.teacher_manifest),
        ]
        if subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", *tracked_inputs],
            text=True,
        ).strip():
            raise ValueError(
                "commit the derivation code and selected manifest before creating a record"
            )
        record, outputs = build_record(
            ROOT, args.teacher_manifest, args.measurements, args.id
        )
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / "configs/action-boxes"):
            raise ValueError("--output must be inside configs/action-boxes")
        outputs[output] = (json.dumps(record, indent=2) + "\n").encode()
        if any(path.exists() for path in outputs):
            raise ValueError(
                "artifact or archived report exists; choose a new version, do not overwrite"
            )
        for path, payload in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        check_record(ROOT, record)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"action-box derivation FAILED: {error}\n")
    print(f"{output.relative_to(ROOT)} sha256 {digest(output.read_bytes())}")
    print(
        "No recipe changed. Review this record before changing the campaign reference."
    )


if __name__ == "__main__":
    main()
