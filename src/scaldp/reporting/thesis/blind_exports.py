"""F26/T7: descriptive depth-minus-blind pairs from the tiered owner CSV."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from . import published_figures as pf
from .method_figures import TEXT_WIDTH_IN, _save, _write_csv
from .style import mpl
from . import style
from .table_layouts import _longtable, decimal, number

CPE = "travel_v1/command_progress_efficiency"
ARMS = ("zero", "kd", "am")
LABELS = {"zero": "Base", "kd": "Teacher loss", "am": "Teacher reward"}
CAPTION = (
    "Depth minus blind at the final checkpoint. One seed per twin; descriptive pairs only, "
    "no interval, resampling or seed-level test. Teacher loss uses lambda=0.02 and "
    "Teacher reward lambda=10, not the headline weights. Mixed all is the owner's "
    "equal-row mean. Both condition fingerprints remain in the CSV; differing "
    "fingerprints are segmented by side, not treated as an identical-condition overlay."
)


class TieredResults:
    """Read tiered CSVs through the shared manifest-file verification gate."""

    def __init__(self, root: Path):
        self.root = Path(root)
        path = self.root / "combined-manifest.json"
        if not path.is_file():
            raise pf.PublishedInputError(f"no combined-manifest.json in {self.root}")
        self.manifest = json.loads(path.read_text())
        if self.manifest.get("schema_version") != "results-combined-manifest/v1":
            raise pf.PublishedInputError("expected results-combined-manifest/v1")
        self._hashes = {r["path"]: r["sha256"] for r in self.manifest["outputs"]}
        self._read = {"combined-manifest.json": pf._sha256(path)}
        self._cache = {}

    def rows(self, name: str):
        if name not in self._cache:
            path = pf.verify_listed(self.root, name, self._hashes, self._read)
            with path.open(encoding="utf-8", newline="") as stream:
                self._cache[name] = list(csv.DictReader(stream))
        return self._cache[name]

    def provenance(self):
        return {
            "root": str(self.root),
            "scope_id": "tiered",
            "run_table_sha256": self.manifest.get("run_table_sha256"),
            "scaldp_commit": self.manifest.get("scaldp_commit"),
            "generated_at": self.manifest.get("generated_at"),
            "files": [{"path": p, "sha256": h} for p, h in sorted(self._read.items())],
        }


def checked_rows(results):
    rows = [r for r in results.rows("depth-blind-pairs.csv") if r["scope_id"] == "full"]
    variants = [(s, a) for s in pf.STUDENTS for a in ARMS]
    cells = [(c, str(row)) for c in pf.CONDITIONS for row in (0, 3, 6, 9)] + [("mixed", "all")]
    expected = {(s, a, c, r, m) for s, a in variants for c, r in cells for m in (pf.RETURN, CPE)}
    keys = [(r["student"], r["arm"], r["condition"], r["terrain_row"], r["metric"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise pf.CheckFailed("incomplete or duplicate full-scope depth/blind export")
    for r in rows:
        values = [float(r[k]) for k in ("depth", "blind", "estimate")]
        if not all(math.isfinite(x) for x in values) or not math.isclose(values[0] - values[1], values[2], abs_tol=1e-12):
            raise pf.CheckFailed("depth/blind subtraction differs from its saved sides")
        for side in ("depth", "blind"):
            if not json.loads(r[f"{side}_condition_fingerprints"]):
                raise pf.CheckFailed("missing side fingerprints")
    return rows, variants, cells


def render(register_id: str, results: TieredResults, out: Path):
    rows, variants, cells = checked_rows(results)
    out.mkdir(parents=True, exist_ok=True)
    header = list(rows[0])
    files = [_write_csv(out / f"{register_id}-data.csv", header, [[r[k] for k in header] for r in rows])]
    lookup = {(r["student"], r["arm"], r["condition"], r["terrain_row"], r["metric"]): r for r in rows}
    if register_id == "T7":
        body = []
        for student, arm in variants:
            for condition, terrain_row in cells:
                ret = lookup[student, arm, condition, terrain_row, pf.RETURN]
                cpe = lookup[student, arm, condition, terrain_row, CPE]
                body.append([pf.STUDENT_LABEL[student], LABELS[arm], decimal(ret["lambda"]),
                             condition, terrain_row, number(ret["estimate"], 1), number(cpe["estimate"], 2)])
        text = _longtable(["Student", "Arm", r"$\lambda$", "Family", "Row", r"$\Delta$ return", r"$\Delta$ CPE"],
                          body, CAPTION.replace("lambda=", r"$\lambda$="), (.13, .19, .07, .13, .06, .14, .14))
        path = out / "T7.tex"
        path.write_text(text)
        files.append(path)
    else:
        plt = mpl()
        from matplotlib.colors import TwoSlopeNorm
        import numpy as np
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 7.2), sharey=True)
        for ax, metric, title in zip(axes, (pf.RETURN, CPE), ("Return", "CPE")):
            data = np.array([[float(lookup[s, a, c, r, metric]["estimate"]) for s, a in variants] for c, r in cells])
            limit = max(float(abs(data).max()), 1e-12)
            ax.imshow(data, aspect="auto", cmap=style.difference_map(), norm=TwoSlopeNorm(0, -limit, limit))
            for i in range(len(cells)):
                for j in range(len(variants)):
                    value = data[i, j]
                    ax.text(j, i, f"{value:+.1f}" if metric == pf.RETURN else f"{value:+.2f}",
                            ha="center", va="center", fontsize=5.5,
                            color=style.INK)
            ax.set_title(title + " (depth − blind)", fontsize=9)
            ax.set_xticks(range(6), [f"{('G' if s == 'gaussian' else 'T')}\n" + {"zero": "Base", "kd": "KD", "am": "AM"}[a] for s, a in variants], fontsize=7)
            ax.set_yticks(range(len(cells)), [f"{c} {r}" for c, r in cells], fontsize=7)
            for boundary in (3.5, 7.5, 11.5, 15.5, 19.5):
                ax.axhline(boundary, color=style.SURFACE, linewidth=1.5)
        fig.text(.5, .01, "G: Gaussian / T: TruDi / KD: teacher loss / AM: teacher reward\nRed: negative (blind higher) / green: positive (depth higher) / white: zero", ha="center", fontsize=6.5)
        files += _save(fig, out, "F26", rect=(0, .025, 1, 1))
    caption = out / f"{register_id}-caption.txt"
    caption.write_text(CAPTION + "\n")
    check = out / f"{register_id}-checks.json"
    check.write_text(json.dumps({"complete_pairs": True, "saved_subtractions_match": True,
                                 "rows": len(rows), "intervals": False, "verdict": False}, indent=2) + "\n")
    return files + [caption, check]
