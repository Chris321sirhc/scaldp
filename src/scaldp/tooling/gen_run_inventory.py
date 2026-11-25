"""Generate the complete run inventory (``docs/continuous/run-inventory.md`` + full CSV) by
walking ``logs/`` and left-joining a hand-edited annotations CSV.

Three artefacts form the run inventory (see ``docs/continuous/run-overview.md`` tier block):

* ``docs/continuous/run-inventory.csv``        — hand-edited ANNOTATIONS (canonical human input).
  Columns: ``path,run_id,wandb,job_id,notes,lineage,type,date``. Optional
  ``type`` and ``date`` identify receipt-backed entries that discovery alone
  cannot classify (such as array roots or scheduler-only records).
* ``docs/continuous/run-inventory.md``         — GENERATED complete inventory, date desc, with
  clickable cross-links to ``docs/continuous/run-details.md`` Run-ID anchors.
* ``docs/continuous/run-inventory-full.csv``   — GENERATED complete machine-readable table.

The two generated files are emitted by this script; do not hand-edit them.
The annotations CSV owns only what cannot be inferred from disk (Run ID, wandb run
id, Slurm job id, free-form note). Status/narrative stay in the upper tiers.

Scope: run-shaped dirs under ``logs/`` and explicitly typed receipts.
``logs/wandb``, ``logs/depth_spike`` and ``logs/collect_dump`` are excluded.

Usage::

    python scripts/gen_run_inventory.py            # (re)generate MD + full CSV
    python scripts/gen_run_inventory.py --check     # exit 1 if generated files
                                                   # are stale (for CI / pre-commit)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ANNOT_COLUMNS = ["path", "run_id", "wandb", "job_id", "notes", "lineage", "type", "date"]
FULL_COLUMNS = ["path", "run_id", "date", "type", "algo", "task", "job_id", "wandb",
        "lineage", "referenced_by", "notes"]

EXCLUDED_TOP = {"wandb", "depth_spike", "collect_dump"}

# Producers = run types that emit a consumable checkpoint/model downstream.
PRODUCER_TYPES = {"train", "dp"}
# Source roots scanned for checkpoint-path references (the lineage cross-check).
SRC_SCAN_DIRS = ("configs", "scripts", "containers")
SRC_SCAN_EXCLUDED_PREFIXES = ("configs/artifacts/",)
SRC_SKIP_NAMES = {"gen_run_inventory.py"}  # do not self-scan

ARTIFACT_EXACT = {
  "manifest.json", "summary.json", "offline_dp.json", "expert.json",
  "teacher.json", "corrected_dp.json", "openloop_metrics.json",
  "closedloop_metrics.json",
}
ARTIFACT_SUFFIXES = (".onnx",)
MODEL_RE = re.compile(r"^model_.*\.pt$")
TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})")
DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def has_artifact(d: Path) -> bool:
  """A dir directly carries a run artefact file (model ckpt, onnx, manifest, metric json)."""
  try:
    for p in d.iterdir():
      if (
        p.name in ARTIFACT_EXACT or p.suffix in ARTIFACT_SUFFIXES or MODEL_RE.match(p.name)
      ) and p.is_file():
        return True
  except OSError:
    return False
  return False


def is_dp_train(d: Path) -> bool:
  """``dp/<name>/train`` dir: recognised structurally (has a checkpoints/ subdir)."""
  if d.name != "train":
    return False
  try:
    return any(c.is_dir() and c.name == "checkpoints" for c in d.iterdir())
  except OSError:
    return False


def discover_run_dirs(logs_root: Path) -> list[Path]:
  """Walk logs/, return leaf run dirs (candidates with no candidate descendant)."""
  candidates = set()
  for directory, dirs, _ in os.walk(logs_root):
    d = Path(directory)
    if d == logs_root:
      dirs[:] = [name for name in dirs if name not in EXCLUDED_TOP]
      continue
    if d.name != "exported" and (has_artifact(d) or is_dp_train(d)):
      candidates.add(d)
  nonleaves = {parent for candidate in candidates for parent in candidate.parents}
  return sorted(candidates - nonleaves)


def parse_date_from_name(path: Path) -> str:
  """Try the basename first, then any path component, for a YYYY-MM-DD_HH-MM-SS stamp."""
  for part in [path.name, *path.parts]:
    m = TS_RE.search(part)
    if m:
      return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m2 = DATE_RE.search(part)
    if m2:
      return f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
  return ""


def newest_artifact_mtime(d: Path) -> str:
  """Best-effort YYYY-MM-DD from the newest artefact file's mtime (empty if none)."""
  newest = 0.0
  try:
    for p in d.iterdir():
      if p.is_file() and (
        p.name in ARTIFACT_EXACT
        or p.suffix in ARTIFACT_SUFFIXES
        or MODEL_RE.match(p.name)
      ):
        newest = max(newest, p.stat().st_mtime)
  except OSError:
    pass
  if newest <= 0:
    # fall back to dir mtime, then to checkpoint files one level down (dp/train)
    try:
      newest = d.stat().st_mtime
    except OSError:
      return ""
  return datetime.fromtimestamp(newest, tz=timezone.utc).strftime("%Y-%m-%d")


def infer_type(rel: Path, name: str, has_model: bool, has_manifest: bool,
        has_eval_json: bool) -> str:
  low = str(rel).lower()
  if "_archive" in rel.parts:
    return "archived"
  if "smoke" in name.lower() or "demo" in name.lower():
    return "smoke"
  if rel.parts and rel.parts[0] == "validate":
    return "validate"
  if name == "train":
    return "dp"
  if "correction" in low:
    return "correction"
  if has_manifest and ("collect" in low or rel.parts[0] == "collect"):
    return "collect"
  if "eval" in low or has_eval_json:
    return "eval"
  if "collect" in low or has_manifest:
    return "collect"
  if has_model:
    return "train"
  return "other"


def infer_algo(rel: Path, rtype: str) -> str:
  low = str(rel).lower()
  if rtype == "dp":
     return "DP"
  for tok, label in (
    ("fasttd3", "FastTD3"), ("fastsac", "FastSAC"), ("reppo", "REPPO"),
    ("p3o", "P3O"), ("ppo", "PPO"),
  ):
    if tok in low:
      return label
  # Structural default: logs/rsl_rl/ is written exclusively by the mjlab RSL-RL
  # on-policy PPO trainer (train.py); the safe driver writes to logs/safe_rl/ and
  # the DP trainer to logs/dp/. So any rsl_rl run is PPO even if its dir name
  # lacks the "ppo" token (e.g. canon-flat, nav-obstacles-blindrough).
  if "rsl_rl" in low:
    return "PPO"
  return ""


def infer_task(rel: Path) -> str:
  low = str(rel).lower()
  for tok, label in (
    ("inverted", "inverted-pyramid"), ("pyramid", "pyramid"), ("rough", "rough"),
    ("flat", "flat"), ("obstacle", "navigation"), ("nav", "navigation"),
    ("merged_locomotion", "locomotion"), ("loco", "locomotion"),
  ):
    if tok in low:
      return label
  return ""


def load_annotations(csv_path: Path) -> dict[str, dict]:
  out: dict[str, dict] = {}
  if not csv_path.exists():
    return out
  with csv_path.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
      p = (row.get("path") or "").strip()
      if p:
        out[p] = {k: (row.get(k) or "").strip() for k in ANNOT_COLUMNS}
  return out


def build_rows(logs_root: Path, annotations: dict[str, dict]) -> list[dict]:
  rows: list[dict] = []
  paths = {d.relative_to(logs_root.parent): d for d in discover_run_dirs(logs_root)}
  for path, annotation in annotations.items():
    if annotation.get("type"):
      rel = Path(path)
      receipt = logs_root.parent / rel
      if receipt.exists():
        paths[rel] = receipt
  for rel, d in sorted(paths.items()):
    path_posix = rel.as_posix()
    has_model = False
    has_manifest = False
    has_eval_json = False
    try:
      for p in d.iterdir():
        if p.is_file():
          if MODEL_RE.match(p.name) or p.suffix == ".onnx":
            has_model = True
          elif p.name == "manifest.json":
            has_manifest = True
          elif p.name in {"offline_dp.json", "expert.json", "teacher.json",
                          "corrected_dp.json", "summary.json"}:
            has_eval_json = True
    except OSError:
      pass
    ann = annotations.get(path_posix, {})
    rtype = ann.get("type") or infer_type(rel, d.name, has_model, has_manifest, has_eval_json)
    date = ann.get("date") or parse_date_from_name(d) or newest_artifact_mtime(d)
    rows.append({
      "path": path_posix,
      "run_id": ann.get("run_id", ""),
      "date": date,
      "type": rtype,
      "algo": infer_algo(rel, rtype),
      "task": infer_task(rel),
      "job_id": ann.get("job_id", ""),
      "wandb": ann.get("wandb", ""),
      "notes": ann.get("notes", ""),
      "lineage": ann.get("lineage", ""),
      "referenced_by": "",
    })
  # stable order: date desc (empty last), then path asc
  rows.sort(key=lambda r: (r["date"] == "", r["date"]), reverse=False)
  # date desc among non-empty: negate by sorting then reversing is messy; do explicit
  dated = [r for r in rows if r["date"]]
  undated = [r for r in rows if not r["date"]]
  dated.sort(key=lambda r: r["date"], reverse=True)
  dated.sort(key=lambda r: r["date"], reverse=True)  # idempotent
  undated.sort(key=lambda r: r["path"])
  return dated + undated


def md_escape(s: str) -> str:
  return (s or "").replace("|", "\\|").replace("\n", " ")


def render_md(rows: list[dict], annotations: dict[str, dict],
       stale: list[str], unannotated: list[str], repo_root: Path) -> str:
  producers = [r for r in rows if r["type"] in PRODUCER_TYPES]
  with_lineage = sum(1 for r in producers if r["lineage"])
  lines = []
  lines.append("# Run Inventory (Generated)")
  lines.append("")
  lines.append("Structural map of run-shaped directories under `logs/` and explicitly registered receipts. "
         "GENERATED from `logs/` + `docs/continuous/run-inventory.csv` by "
         "`scripts/gen_run_inventory.py` — **do not hand-edit**; regenerate with:")
  lines.append("")
  lines.append("```")
  lines.append("python scripts/gen_run_inventory.py")
  lines.append("```")
  lines.append("")
  lines.append("Ownership: this file owns only the **path ↔ Run ID ↔ date ↔ type** map "
         "plus the **Used in** lineage (producer → downstream consumers). "
         "Status/next-actions live in `docs/continuous/run-overview.md`; per-run narrative + "
         "commands in `docs/continuous/run-details.md`; raw chronology in the `.agent/*-ledger.md`. "
         "A `Run ID` cell links to that run's `docs/continuous/run-details.md#<ID>` anchor. "
         "**Used in** is hand-curated in `docs/continuous/run-inventory.csv` (`lineage` column); "
         "the generator cross-checks it against checkpoint-path references in "
         "`configs/`/`scripts/`/`containers/`.")
  lines.append("")
  lines.append("Scope: run-shaped dirs and registered receipts (excludes `logs/wandb`, "
         "`logs/depth_spike`, `logs/collect_dump`). Undeclared dates fall back to "
         "the run timestamp or newest artifact mtime.")
  lines.append("")
  lines.append(f"Total: **{len(rows)}** entries. "
         f"Annotated (entries with a Run ID): "
         f"**{sum(1 for r in rows if r['run_id'])}**. "
         f"Producers with recorded lineage: **{with_lineage}/{len(producers)}**.")
  lines.append("")
  if stale:
    lines.append("> ⚠ **Stale annotations** — these `docs/continuous/run-inventory.csv` rows "
           "reference paths no longer on disk (remove or fix them):")
    for s in stale:
      lines.append(f"> - `{s}`")
    lines.append("")
  if unannotated:
    lines.append("> ⚠ **Lineage gap** — these producer runs are referenced in "
           "`configs/`/`scripts/`/`containers/` but have no `lineage` entry in "
           "`docs/continuous/run-inventory.csv` (add the downstream-usage annotation):")
    for path in unannotated:
      ref = next((r["referenced_by"] for r in rows if r["path"] == path), "")
      lines.append(f"> - `{path}`  ← {ref or '?'}")
    lines.append("")
  lines.append("| Date | Run ID | Type | Algo | Task | Job | wandb | Used in | Path | Notes |")
  lines.append("|---|---|---|---|---|---|---|---|---|---|")
  for r in rows:
    run_id = r["run_id"]
    run_cell = f"[{run_id}](run-details.md#{run_id})" if run_id else "—"
    lines.append(
      "| {date} | {rid} | {t} | {a} | {task} | {job} | {wb} | {lin} | `{p}` | {n} |".format(
        date=r["date"] or "—", rid=run_cell, t=r["type"], a=r["algo"] or "—",
        task=r["task"] or "—", job=r["job_id"] or "—", wb=r["wandb"] or "—",
        lin=md_escape(r["lineage"]) or "—",
        p=r["path"], n=md_escape(r["notes"]) or "—"))
  lines.append("")
  return "\n".join(lines)


def render_full_csv(rows: list[dict]) -> str:
  import io
  buf = io.StringIO()
  writer = csv.DictWriter(buf, fieldnames=FULL_COLUMNS, lineterminator="\n")
  writer.writeheader()
  for r in rows:
    writer.writerow({k: r.get(k, "") for k in FULL_COLUMNS})
  return buf.getvalue()


def find_stale(rows: list[dict], annotations: dict[str, dict]) -> list[str]:
  discovered = {r["path"] for r in rows}
  return [p for p in annotations if p not in discovered]


def scan_references(repo_root: Path, producer_paths: list[str]) -> dict[str, list[str]]:
  """For each producer path, find source files (under configs/scripts/containers)
  that reference it. Returns path -> sorted list of repo-relative source files.

  Used by the lineage cross-check: a producer referenced in source but with no
  ``lineage`` annotation is flagged (likely missed downstream-usage provenance).
  """
  sources: list[tuple[str, str]] = []
  for sub in SRC_SCAN_DIRS:
    root = repo_root / sub
    if not root.exists():
      continue
    for p in root.rglob("*"):
      if p.name.endswith("token.key") or p.name in SRC_SKIP_NAMES or not p.is_file():
        continue
      source_rel = p.relative_to(repo_root).as_posix()
      # Bundle specs declare planned durable copies, not downstream model
      # consumption. Exact verified bundle locations live in run-details.md.
      if source_rel.startswith(SRC_SCAN_EXCLUDED_PREFIXES):
        continue
      try:
        text = p.read_text(encoding="utf-8")
      except (OSError, UnicodeDecodeError):
        continue
      sources.append((source_rel, text))
  result = {pp: [] for pp in producer_paths}
  for src_rel, text in sources:
    for pp in producer_paths:
      if pp in text:
        result[pp].append(src_rel)
  return {k: sorted(set(v)) for k, v in result.items()}


def find_unannotated_producers(rows: list[dict]) -> list[str]:
  """Producer rows referenced in source but with no ``lineage`` annotation."""
  return [r["path"] for r in rows
      if r["type"] in PRODUCER_TYPES and r["referenced_by"] and not r["lineage"]]


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__,
                formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--repo-root", default=None,
           help="repo root (default: cwd / script parent[2])")
  p.add_argument("--logs-root", default=None,
           help="logs dir (default: <repo>/logs)")
  p.add_argument("--annotations", default=None,
           help="annotations CSV (default: <repo>/docs/continuous/run-inventory.csv)")
  p.add_argument("--out-md", default=None,
           help="output MD (default: <repo>/docs/continuous/run-inventory.md)")
  p.add_argument("--out-csv", default=None,
           help="output full CSV (default: <repo>/docs/continuous/run-inventory-full.csv)")
  p.add_argument("--check", action="store_true",
           help="exit 1 if generated files differ from what's on disk")
  args = p.parse_args(argv)

  repo_root = Path(args.repo_root).resolve() if args.repo_root else (
    Path(__file__).resolve().parents[3])
  logs_root = Path(args.logs_root).resolve() if args.logs_root else repo_root / "logs"
  docs_dir = repo_root / "docs" / "continuous"
  annot_path = Path(args.annotations).resolve() if args.annotations else docs_dir / "run-inventory.csv"
  out_md = Path(args.out_md).resolve() if args.out_md else docs_dir / "run-inventory.md"
  out_csv = Path(args.out_csv).resolve() if args.out_csv else docs_dir / "run-inventory-full.csv"

  annotations = load_annotations(annot_path)
  rows = build_rows(logs_root, annotations)
  stale = find_stale(rows, annotations)
  # lineage cross-check: which producers are referenced in source?
  producer_paths = [r["path"] for r in rows if r["type"] in PRODUCER_TYPES]
  refs = scan_references(repo_root, producer_paths)
  for r in rows:
    r["referenced_by"] = "; ".join(refs.get(r["path"], []))
  unannotated = find_unannotated_producers(rows)
  md_text = render_md(rows, annotations, stale, unannotated, repo_root)
  csv_text = render_full_csv(rows)

  if stale:
    print("⚠ stale annotations (paths not on disk):", file=sys.stderr)
    for s in stale:
      print(f"  {s}", file=sys.stderr)
  if unannotated:
    print("⚠ lineage gap (producers referenced in source but no lineage row):",
       file=sys.stderr)
    for p in unannotated:
      print(f"  {p}", file=sys.stderr)

  if args.check:
    bad = False
    for path, text in ((out_md, md_text), (out_csv, csv_text)):
      existing = path.read_text(encoding="utf-8") if path.exists() else None
      if existing != text:
        try:
          label = path.relative_to(repo_root)
        except ValueError:
          label = path
        print(f"STALE: {label} would change — regenerate.", file=sys.stderr)
        bad = True
    if stale or unannotated:
      bad = True
    return 1 if bad else 0

  out_md.write_text(md_text, encoding="utf-8")
  out_csv.write_text(csv_text, encoding="utf-8")
  for path in (out_md, out_csv):
    try:
      label = path.relative_to(repo_root)
    except ValueError:
      label = path
    print(f"wrote {label}")
  print(f"({len(rows)} rows)")
  if stale or unannotated:
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
