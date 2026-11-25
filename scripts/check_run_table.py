#!/usr/bin/env python3
"""Check an existing run-table pickle against a dated CSV and a real notebook kernel."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scaldp.analysis.run_table import compare_seed_values  # noqa: E402


def check_notebook(pickle_path: Path, notebook: Path) -> dict:
    import nbformat
    from jupyter_client import KernelManager

    data = nbformat.read(notebook, as_version=4)
    nbformat.validate(data)
    if any(
        c.get("outputs") or c.get("execution_count") is not None for c in data.cells
    ):
        raise ValueError("notebook outputs/execution counts must be cleared")
    with tempfile.TemporaryDirectory(prefix="run-table-kernel-") as scratch:
        manager = KernelManager(connection_file=str(Path(scratch) / "kernel.json"))
        manager.kernel_spec.argv = [
            sys.executable,
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
        env = dict(
            os.environ,
            SCALDP_RUN_TABLE=str(pickle_path.resolve()),
            IPYTHONDIR=scratch,
            JUPYTER_RUNTIME_DIR=scratch,
        )
        manager.start_kernel(cwd=str(notebook.parent), env=env)
        client = manager.client()
        client.start_channels()
        executed, figures = 0, 0
        try:
            client.wait_for_ready(timeout=60)
            for cell in data.cells:
                if cell.cell_type != "code":
                    continue
                message_id = client.execute(cell.source)
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    message = client.get_iopub_msg(timeout=60)
                    if message.get("parent_header", {}).get("msg_id") != message_id:
                        continue
                    kind, content = message["msg_type"], message["content"]
                    if kind == "error":
                        raise RuntimeError(f"{content['ename']}: {content['evalue']}")
                    if kind in ("display_data", "execute_result"):
                        figures += int(
                            "application/vnd.plotly.v1+json" in content.get("data", {})
                        )
                    if kind == "status" and content["execution_state"] == "idle":
                        executed += 1
                        break
                else:
                    raise TimeoutError("notebook cell did not finish")
        finally:
            client.stop_channels()
            manager.shutdown_kernel(now=True)
    if figures != 1:
        raise AssertionError(f"expected one Plotly figure, saw {figures}")
    return {
        "kernel": "ipykernel",
        "code_cells": executed,
        "plotly_figures": figures,
        "errors": 0,
    }


def main(argv=None):
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickle", type=Path)
    parser.add_argument("--seed-values", required=True, type=Path)
    parser.add_argument(
        "--notebook", type=Path, default=ROOT / "notebooks/run_table_quickstart.ipynb"
    )
    args = parser.parse_args(argv)
    frames = pd.read_pickle(args.pickle)
    result = {
        "shapes": {k: list(v.shape) for k, v in frames.items()},
        "seed_values": compare_seed_values(frames, args.seed_values),
        "notebook": check_notebook(args.pickle, args.notebook),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
