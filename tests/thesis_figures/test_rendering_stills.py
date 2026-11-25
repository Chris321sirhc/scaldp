"""Clip stills: frame policy, adapter refusals, and R1-R3 sheets from synthetic clips."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx

FULL = all(
    importlib.util.find_spec(name)
    for name in ("numpy", "matplotlib", "yaml", "imageio", "imageio_ffmpeg")
)
FAMILIES = ("stairs", "waves")


def write_clip_set(
    out: Path, transitions: int, *, producer="student", perturbed=False, shade=40
):
    import imageio.v2 as imageio
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    records = []
    for index, family in enumerate(FAMILIES):
        tile = {"family": family, "row": 5, "column": index}
        prefix = (
            "clip"
            + ("_perturbed" if perturbed else "")
            + ("_teacher" if producer == "ppo" else "")
        )
        clip = out / f"{prefix}_posthoc_{family}_{transitions}_r5c{index}.mp4"
        with imageio.get_writer(clip, fps=10, macro_block_size=1) as writer:
            for frame in range(10):
                image = np.full((48, 64, 3), shade + 10 * index, dtype=np.uint8)
                image[:, frame * 6 : frame * 6 + 6] = 250
                writer.append_data(image)
        key = "posthoc/teacher_clip" if producer == "ppo" else "media/clip"
        clip.with_suffix(".metadata.json").write_text(json.dumps({"media_key": key}))
        records.append(
            {
                **tile,
                "path": f"/workspace/elsewhere/{clip.name}",
                "key": key,
                "producer": producer,
                "status": "ok",
            }
        )
    tag = "_teacher" if producer == "ppo" else ""
    manifest = out / f"posthoc_manifest{tag}_{transitions}.json"
    if perturbed:
        manifest = out / f"posthoc_manifest_perturbed_{transitions}.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "posthoc-clip-manifest/v1",
                "checkpoint": "c",
                "transitions": transitions,
                "producer": producer,
                "teacher": None,
                "records": records,
            }
        )
    )
    return manifest


class FramePolicyTests(unittest.TestCase):
    def test_floor_of_fraction_over_last_index(self):
        from scaldp.analysis.adapters.clip_stills import frame_indices

        self.assertEqual(frame_indices(10), [2, 4, 6])
        self.assertEqual(frame_indices(1), [0, 0, 0])
        self.assertEqual(frame_indices(301, (0.0, 1.0)), [0, 300])
        with self.assertRaises(ValueError):
            frame_indices(0)
        with self.assertRaises(ValueError):
            frame_indices(5, (1.5,))


@unittest.skipUnless(FULL, "needs the analysis and media extras")
class StillsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.campaign = self.root / "campaign"
        self.run_name = fx.run_name(0, 21)
        fx.write_run(
            self.campaign / "runs", self.run_name, identity={"cell": "zero_kd"}
        )
        self.renders = self.root / "renders"
        clips = self.renders / self.run_name
        write_clip_set(clips, 150_208_512)
        write_clip_set(clips, 150_208_512, producer="ppo", shade=90)
        write_clip_set(clips, 15_204_352, shade=20)
        write_clip_set(clips, 150_208_512, perturbed=True, shade=60)

    def render(self, name):
        from scaldp.reporting.thesis import render_all

        out = self.root / name
        index, _code = render_all.render(
            render_all.Inputs(
                campaigns=[self.campaign],
                out=out,
                cut="all",
                config_root=fx.ROOT,
                renders=self.renders,
            )
        )
        return out, {item["register_id"]: item for item in index["figures"]}

    def test_r1_r2_r3_each_own_their_sheet(self):
        _out, figures = self.render("a")
        for register_id, sheet in (
            ("R1", "stills-pair"),
            ("R2", "stills-perturbed"),
            ("R3", "stills-progress"),
        ):
            item = figures[register_id]
            self.assertEqual(
                item["state"], "rendered", (register_id, item.get("reason"))
            )
            ids = sorted({a["artifact_id"] for a in item["artifacts"]})
            self.assertEqual(ids, sorted([sheet, "stills"]), register_id)

    def test_stills_table_records_frame_indices_and_clip_hashes(self):
        import csv

        out, figures = self.render("a")
        table = next(a for a in figures["R1"]["artifacts"] if a["media"] == "csv")
        rows = list(csv.DictReader((out / table["relative_path"]).open()))
        self.assertEqual({row["frame_index"] for row in rows}, {"2", "4", "6"})
        teacher = [row for row in rows if row["producer"] == "ppo"]
        self.assertEqual(len(teacher), 2 * 3)
        clip = self.renders / self.run_name / teacher[0]["clip"]
        self.assertEqual(
            teacher[0]["clip_sha256"], hashlib.sha256(clip.read_bytes()).hexdigest()
        )

    def test_sheets_rerun_byte_identical(self):
        first, a = self.render("a")
        second, b = self.render("b")
        for register_id in ("R1", "R2", "R3"):
            for x, y in zip(a[register_id]["artifacts"], b[register_id]["artifacts"]):
                if x["media"] == "png":
                    self.assertEqual(
                        hashlib.sha256(
                            (first / x["relative_path"]).read_bytes()
                        ).hexdigest(),
                        hashlib.sha256(
                            (second / y["relative_path"]).read_bytes()
                        ).hexdigest(),
                    )

    def test_missing_sidecar_refuses_the_source(self):
        from scaldp.analysis.adapters.clip_stills import read_clip_stills_source
        from scaldp.analysis.errors import AnalysisError
        from scaldp.analysis.selector import SourceRef

        manifest = self.renders / self.run_name / "posthoc_manifest_150208512.json"
        (manifest.parent / "clip_posthoc_stairs_150208512_r5c0.metadata.json").unlink()
        source = SourceRef(
            "s",
            "clip_stills",
            manifest.name,
            None,
            "m",
            {},
            manifest.parent,
            resolved_path=manifest,
        )
        with self.assertRaises(AnalysisError):
            read_clip_stills_source(source, None)

    def test_without_teacher_clips_r1_is_unavailable_not_dropped(self):
        for path in (self.renders / self.run_name).glob("*teacher*"):
            path.unlink()
        _out, figures = self.render("c")
        self.assertEqual(figures["R1"]["state"], "unavailable")
        self.assertEqual(figures["R3"]["state"], "rendered")


if __name__ == "__main__":
    unittest.main()
