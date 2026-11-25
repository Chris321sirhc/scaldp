#!/usr/bin/env python3
"""Runtime receipts for a SIF built on site from containers/Apptainer.def.

The checkpoint-grid scorer accepts a run only when its runtime evidence names
the deployed source bytes and the image the job ran (scaldp.eval.cli
verify_runtime). This tool writes that evidence on an outside cluster:

  receipt.py image   --repo R --sif S --out D --builder TEXT
      after `apptainer build`: D/sif-build.json (definition + lock hashes, SIF hash)
  receipt.py runtime --repo R --sif S --out D
      before submitting: R/.scaldp-tree.sha256, D/host-verification.json,
      D/runtime-evidence.json and D/image-digest
  receipt.py inventory --repo R
      stage source inventory without logs or generated receipts (no image needed)
  receipt.py verify  --evidence E
      inside the image: runs the scorer's own verify_runtime on E

`image` and `runtime` use the standard library only and run on a login node.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

DEFINITION = "containers/Apptainer.def"
BUILD_INPUTS = (DEFINITION, "containers/pyproject.toml", "containers/uv.lock")
# The job binds LOGS over /workspace/logs and Slurm writes slurm-logs/ during
# the run; neither is deployed source.
SKIP_TOP = {"logs", "slurm-logs", ".git", ".scaldp-receipts"}
INVENTORY = ".scaldp-tree.sha256"
STAMPS = (".scaldp-commit", ".scaldp-mjlab-commit")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def ref(path: Path, shown: str | None = None) -> dict:
    return {"path": shown or path.name, "sha256": sha256(path)}


def bootstrap(definition: Path) -> str:
    fields = dict(
        re.findall(r"^(Bootstrap|From):\s*(\S+)", definition.read_text(), re.MULTILINE)
    )
    return f"{fields.get('Bootstrap', '?')}://{fields.get('From', '?')}"


def cmd_image(args: argparse.Namespace) -> None:
    repo, sif, out = args.repo.resolve(), args.sif, args.out
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "eval-sif-build/v1",
        "method": "apptainer-definition",
        "definition": DEFINITION,
        "inputs": {name: sha256(repo / name) for name in BUILD_INPUTS},
        "bootstrap": bootstrap(repo / DEFINITION),
        "builder": args.builder,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sif_sha256": sha256(sif),
    }
    write_json(out / "sif-build.json", record)
    print(out / "sif-build.json")


def tree_inventory(repo: Path) -> Path:
    paths = []
    for directory, children, files in os.walk(repo):
        base = Path(directory)
        children[:] = sorted(
            name for name in children
            if name != "__pycache__" and name != ".git"
            and not (base == repo and name in SKIP_TOP)
        )
        for name in files:
            p = base / name
            # A symlink is covered by its target; the scorer resolves links too.
            if p.is_symlink() or name == INVENTORY:
                continue
            if base == repo and (name in SKIP_TOP or p.suffix == ".out"):
                continue
            paths.append(p)
    inventory = repo / INVENTORY
    inventory.write_text(
        "".join(f"{sha256(p)}  {p.relative_to(repo).as_posix()}\n" for p in sorted(paths))
    )
    return inventory


def cmd_runtime(args: argparse.Namespace) -> None:
    repo, sif, out = args.repo.resolve(), args.sif, args.out
    for stamp in STAMPS:
        value = (repo / stamp).read_text().strip() if (repo / stamp).is_file() else ""
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            sys.exit(f"receipt: {repo / stamp} must hold a 40-hex commit (build.sh writes it)")
    build_path = out / "sif-build.json"
    if not build_path.is_file():
        sys.exit(f"receipt: {build_path} missing; run build.sh first")
    build = json.loads(build_path.read_text())
    sif_sha = sha256(sif)
    if build.get("sif_sha256") != sif_sha:
        sys.exit(f"receipt: {sif} changed since build.sh recorded it; rebuild")
    for name, expected in build.get("inputs", {}).items():
        if sha256(repo / name) != expected:
            sys.exit(f"receipt: {name} changed since the image was built; rebuild")
    inventory = tree_inventory(repo)
    write_json(
        out / "host-verification.json",
        {
            "schema": "eval-host-image-verification/v1",
            "sif_path": str(sif),
            "sif_sha256": sif_sha,
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    evidence = {
        "schema": "eval-runtime-evidence/v1",
        "kind": "apptainer",
        "tree": ref(inventory, "/workspace/" + INVENTORY),
        "image": {
            "build": ref(build_path),
            "sif_path": str(sif),
            "sif_sha256": sif_sha,
        },
        "host_verification": ref(out / "host-verification.json"),
    }
    write_json(out / "runtime-evidence.json", evidence)
    (out / "image-digest").write_text(f"sha256:{sif_sha}\n")
    print(out / "runtime-evidence.json")


def cmd_verify(args: argparse.Namespace) -> None:
    from scaldp.eval.cli import ROOT, verify_runtime
    from scaldp.eval.interfaces import RuntimePins

    evidence = json.loads(Path(args.evidence).read_text())
    pins = RuntimePins(
        (ROOT / STAMPS[0]).read_text().strip(),
        (ROOT / STAMPS[1]).read_text().strip(),
        "sha256:" + evidence["image"]["sif_sha256"],
    )
    result = verify_runtime(pins, args.evidence)
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory")
    p.add_argument("--repo", type=Path, required=True)
    for name in ("image", "runtime"):
        p = sub.add_parser(name)
        p.add_argument("--repo", type=Path, required=True)
        # Recorded exactly as given: the scorer compares it with APPTAINER_CONTAINER.
        p.add_argument("--sif", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "image":
            p.add_argument("--builder", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--evidence", required=True)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        print(tree_inventory(args.repo.resolve()))
    else:
        {"image": cmd_image, "runtime": cmd_runtime, "verify": cmd_verify}[args.command](args)


if __name__ == "__main__":
    main()
