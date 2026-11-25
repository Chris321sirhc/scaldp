#!/usr/bin/env python
"""Verify transferred BX clips and assemble a start/middle/end contact sheet."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def main():
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected", type=int, default=21)
    args = parser.parse_args()
    paths = sorted(args.clips.glob("*.mp4"))
    if len(paths) != args.expected:
        raise SystemExit(f"expected {args.expected} clips, found {len(paths)}")
    records = []
    for path in paths:
        record = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["clip_sha256"]:
            raise SystemExit(f"hash mismatch: {path}")
        info = probe(path)
        duration = float(info["format"]["duration"])
        num, den = map(int, info["streams"][0]["avg_frame_rate"].split("/"))
        fps = num / den
        if abs(duration - record["seconds"]) > 1 / fps + 1e-6:
            raise SystemExit(f"duration mismatch: {path}")
        if (
            abs(fps - record["fps"]) > 1e-6
            or int(info["streams"][0]["nb_frames"]) != record["frames"]
        ):
            raise SystemExit(f"frame clock mismatch: {path}")
        record["ffprobe_seconds"] = duration
        records.append(record)
    if len({r["protocol_digest"] for r in records}) != 1:
        raise SystemExit("policy protocols differ")
    if args.expected == 21:
        expected = {
            (family, row, policy)
            for family, rows in [
                ("stairs", [0, 6]),
                ("slopes", [0, 6]),
                ("rough", [6]),
                ("waves", [0, 6]),
            ]
            for row in rows
            for policy in ["expert", "control", "kd"]
        }
        if {(r["family"], r["terrain_row"], r["policy"]) for r in records} != expected:
            raise SystemExit("wrong terrain/policy clip set")
    matched = {}
    for r in records:
        key = r["family"], r["terrain_row"]
        signature = (
            r["route"],
            r["command"],
            r["environment_seed"],
            r["deployment_seed"],
            r["ground_z"],
            r["root_trace"][0],
        )
        if key in matched and matched[key] != signature:
            raise SystemExit(f"matched starts differ: {key}")
        matched[key] = signature
    args.report.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (960, len(paths) * 205), "#17191c")
    draw = ImageDraw.Draw(sheet)
    with tempfile.TemporaryDirectory() as tmp:
        for index, (path, r) in enumerate(zip(paths, records)):
            draw.text((8, index * 205 + 5), path.stem, fill="white")
            for col, t in enumerate([0, r["seconds"] / 2, r["seconds"] - 1 / r["fps"]]):
                frame = Path(tmp) / f"{index}-{col}.png"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-ss",
                        str(t),
                        "-i",
                        str(path),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=320:180",
                        str(frame),
                    ],
                    check=True,
                )
                sheet.paste(Image.open(frame), (col * 320, index * 205 + 25))
    sheet_path = args.clips.parent / "contact-sheet.png"
    sheet.save(sheet_path)
    site = "KIT" if all(r["job_id"] is not None for r in records) else "development"
    lines = [
        "# BX obstacle crossing clips",
        "",
        f"{len(records)} {site} clips. Hashes, matched starts, frame counts and real-time durations verified with ffprobe.",
        "",
        f"Contact sheet: `{sheet_path}` (start, middle, end in each row).",
        "",
        "Rough uses row 6 once: a nontrivial rough surface, without separate difficulty groups.",
        "",
        "One continuous episode per clip. After termination the recorder holds the last pre-terminal frame; reset jumps never count as crossing. The criteria measure root projection through the terrain geometry, not foot contacts. A failed criterion stays visible as a failure.",
        "",
        "| Clip | Crosses | Progress (m) | Stair edges | Root z range (m) | Episode ends | Duration (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        c = r["crossing"]
        lines.append(
            f"| {r['path']} | {c['crosses']} | {c['distance_along_heading']:.3f} | {c['step_edges_crossed']} | {c['root_z_range']:.3f} | {len(r['episode_ends'])} | {r['ffprobe_seconds']:.3f} |"
        )
    lines += ["", "Criteria:", ""]
    for family in dict.fromkeys(r["family"] for r in records):
        r = next(r for r in records if r["family"] == family)
        lines.append(f"- {family}: {r['crossing']['criterion']}.")
    lines += ["", "Provenance:", ""]
    for policy in dict.fromkeys(r["policy"] for r in records):
        r = next(r for r in records if r["policy"] == policy)
        lines.append(
            f"- {policy}: `{r['checkpoint_path']}`, sha256 `{r['checkpoint_sha256']}`; code `{r['working_commit']}`, job `{r['job_id']}` on `{r['hostname']}`."
        )
    args.report.write_text("\n".join(lines) + "\n")
    print(args.report)


if __name__ == "__main__":
    main()
