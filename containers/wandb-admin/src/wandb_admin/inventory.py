"""Read-only storage inventory of every run in a wandb entity.

Reports the byte total the wandb server itself accounts for each run
(`Run.storageBytes` over GraphQL — the same number the account's usage page is
built from), and splits that run's files into video / other-media / other so a
prune proposal can say what is actually costing the quota.

Nothing in this module mutates wandb state. It issues reads only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any, Iterator

from .wbapi import get_api, try_graphql

VIDEO_EXT = (".mp4", ".webm", ".gif", ".mov", ".avi")

ENTITY_STORAGE_QUERY = """
query EntityStorage($entity: String!) {
  entity(name: $entity) { storageBytes }
}
"""

PROJECTS_QUERY = """
query Projects($entity: String!, $cursor: String) {
  models(entityName: $entity, first: 100, after: $cursor) {
    edges { node { name createdAt } }
    pageInfo { hasNextPage endCursor }
  }
}
"""

RUNS_QUERY = """
query ProjectRuns($entity: String!, $project: String!, $cursor: String) {
  project(name: $project, entityName: $entity) {
    runs(first: 100, after: $cursor) {
      edges { node {
        name displayName state createdAt heartbeatAt storageBytes tags
      } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

FILES_QUERY = """
query RunFiles($entity: String!, $project: String!, $run: String!, $cursor: String) {
  project(name: $project, entityName: $entity) {
    run(name: $run) {
      files(first: 500, after: $cursor) {
        edges { node { name sizeBytes } }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""

CONFIG_QUERY = """
query RunConfig($entity: String!, $project: String!, $run: String!) {
  project(name: $project, entityName: $entity) {
    run(name: $run) { config summaryMetrics historyLineCount }
  }
}
"""


def classify(name: str) -> str:
    lower = name.lower()
    if lower.endswith(VIDEO_EXT):
        return "video"
    if lower.startswith("media/"):
        return "media_other"
    return "other"


def paginate(api, query: str, variables: dict, path: list[str]) -> Iterator[dict]:
    """Walk a Relay-style connection, yielding each node."""
    cursor = None
    while True:
        data = try_graphql(api, query, {**variables, "cursor": cursor})
        if not data:
            return
        node = data
        for key in path:
            if node is None:
                return
            node = node.get(key)
        if not node:
            return
        for edge in node["edges"]:
            yield edge["node"]
        page = node["pageInfo"]
        if not page["hasNextPage"]:
            return
        cursor = page["endCursor"]


def list_projects(api, entity: str) -> list[str]:
    names = [n["name"] for n in paginate(api, PROJECTS_QUERY, {"entity": entity}, ["models"])]
    if names:
        return names
    # Fall back to the documented client API if the raw query is unavailable.
    return [p.name for p in api.projects(entity)]


def run_files(api, entity: str, project: str, run: str) -> tuple[dict[str, int], dict[str, int], list]:
    buckets = {"video": 0, "media_other": 0, "other": 0}
    counts = {"video": 0, "media_other": 0, "other": 0, "all": 0}
    biggest: list[dict[str, Any]] = []
    for node in paginate(
        api, FILES_QUERY,
        {"entity": entity, "project": project, "run": run},
        ["project", "run", "files"],
    ):
        size = int(node.get("sizeBytes") or 0)
        kind = classify(node["name"])
        buckets[kind] += size
        counts[kind] += 1
        counts["all"] += 1
        biggest.append({"name": node["name"], "size": size, "kind": kind})
    biggest.sort(key=lambda d: d["size"], reverse=True)
    return buckets, counts, biggest[:5]


def run_config(api, entity: str, project: str, run: str) -> dict[str, Any]:
    """Fetch a run's config and summary. Used to map a run back to a Slurm job."""
    data = try_graphql(
        api, CONFIG_QUERY, {"entity": entity, "project": project, "run": run}
    )
    if not data:
        return {}
    node = (data.get("project") or {}).get("run") or {}
    out: dict[str, Any] = {"history_line_count": node.get("historyLineCount")}
    for key in ("config", "summaryMetrics"):
        raw = node.get(key)
        if raw:
            try:
                out[key] = json.loads(raw)
            except (TypeError, ValueError):
                pass
    return out


def collect(
    entity: str,
    projects: list[str] | None,
    with_files: bool,
    with_config: bool,
) -> dict[str, Any]:
    api = get_api()

    entity_bytes = None
    data = try_graphql(api, ENTITY_STORAGE_QUERY, {"entity": entity})
    if data:
        try:
            entity_bytes = int(data["entity"]["storageBytes"])
        except (KeyError, TypeError, ValueError):
            entity_bytes = None

    project_names = projects or list_projects(api, entity)
    runs_out: list[dict[str, Any]] = []
    byte_sources: set[str] = set()

    for project in project_names:
        nodes = list(
            paginate(api, RUNS_QUERY, {"entity": entity, "project": project},
                     ["project", "runs"])
        )
        print(f"  {project}: {len(nodes)} runs", file=sys.stderr)
        for node in nodes:
            run_id = node["name"]
            server_bytes = node.get("storageBytes")
            record: dict[str, Any] = {
                "project": project,
                "id": run_id,
                "display_name": node.get("displayName"),
                "state": node.get("state"),
                "created_at": node.get("createdAt"),
                "heartbeat_at": node.get("heartbeatAt"),
                "tags": node.get("tags") or [],
                "url": f"https://wandb.ai/{entity}/{project}/runs/{run_id}",
                "bytes_server": int(server_bytes) if server_bytes is not None else None,
            }
            if with_files:
                buckets, counts, biggest = run_files(api, entity, project, run_id)
                record.update(
                    file_count=counts["all"],
                    video_count=counts["video"],
                    bytes_file_sum=sum(buckets.values()),
                    bytes_video=buckets["video"],
                    bytes_media_other=buckets["media_other"],
                    bytes_other=buckets["other"],
                    largest_files=biggest,
                )
            if server_bytes is not None:
                record["bytes_total"] = int(server_bytes)
                byte_sources.add("server_storageBytes")
            else:
                record["bytes_total"] = record.get("bytes_file_sum", 0)
                byte_sources.add("file_sum")
            if with_config:
                record["provenance"] = run_config(api, entity, project, run_id)
            runs_out.append(record)
            print(
                f"    {project}/{run_id} {record['display_name']!r} "
                f"{record['bytes_total'] / 2**20:.1f} MiB",
                file=sys.stderr,
            )

    runs_out.sort(key=lambda r: r["bytes_total"], reverse=True)

    def total(key: str) -> int:
        return sum(r.get(key) or 0 for r in runs_out)

    return {
        "entity": entity,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "projects": project_names,
        "entity_storage_bytes": entity_bytes,
        "byte_source": "+".join(sorted(byte_sources)) or "none",
        "byte_source_note": (
            "server_storageBytes: the per-run byte total the wandb server reports "
            "(GraphQL Run.storageBytes) — an actual accounted figure, not an estimate. "
            "file_sum: used only where the server returned no per-run total; it is the "
            "sum of the run's logged file sizes and omits anything the file listing "
            "does not cover. The video/other split is always a file sum, so the split "
            "of a run can be slightly smaller than its accounted total."
        ),
        "runs": runs_out,
        "totals": {
            "run_count": len(runs_out),
            "bytes_total": total("bytes_total"),
            "bytes_video": total("bytes_video"),
            "bytes_media_other": total("bytes_media_other"),
            "bytes_other": total("bytes_other"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only wandb storage inventory.")
    ap.add_argument("--entity", default="christopher-gabrian")
    ap.add_argument("--project", action="append", dest="projects",
                    help="restrict to this project (repeatable); default is every project")
    ap.add_argument("--no-files", action="store_true",
                    help="skip the per-run file listing (fast; loses the video split)")
    ap.add_argument("--with-config", action="store_true",
                    help="also fetch each run's config/summary (slow; for provenance)")
    ap.add_argument("--out", default="wandb-inventory.json")
    args = ap.parse_args()

    doc = collect(args.entity, args.projects, not args.no_files, args.with_config)
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=2)
    t = doc["totals"]
    print(
        f"\n{t['run_count']} runs, {t['bytes_total'] / 2**30:.2f} GiB total, "
        f"{t['bytes_video'] / 2**30:.2f} GiB video -> {args.out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
