"""Independent viewer selection arguments and port assignment."""

from __future__ import annotations

import argparse


def pair_arguments(args, directories):
    """Give each process one selected run and consecutive, non-overlapping ports."""
    if not 1 <= args.port <= 65534:
        raise ValueError("--pair requires a base --port in 1..65534")
    children = []
    for index, (run_id, directory) in enumerate(zip(args.pair, directories, strict=True)):
        child = argparse.Namespace(**vars(args))
        child.pair = None
        child.run_id = None
        child.run = directory
        child.port = args.port + index
        children.append((run_id, child))
    return children
