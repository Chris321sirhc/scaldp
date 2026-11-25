"""Turn an inventory JSON plus a tier plan into a markdown prune proposal.

Tier arithmetic comes from the dry-run manifest when one is supplied (exact,
resolved against the live account) and from the inventory otherwise (estimated
from mean clip size). Which of the two was used is stated in the output.

This module reads files. It never contacts wandb and never deletes anything.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

GIB = 2 ** 30


def human(n: int) -> str:
    return f"{n / GIB:.3f} GiB" if n >= GIB else f"{n / 2**20:.1f} MiB"


def gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def tier_of(run: dict, plan: dict) -> tuple[str, str]:
    """Return (tier key, per-run justification) for a run."""
    key = f"{run['project']}/{run['id']}"
    for tier, block in plan["tiers"].items():
        if key in (block.get("runs") or {}):
            return tier, block["runs"][key]
    for tier, block in plan["tiers"].items():
        if run["project"] in (block.get("projects") or []):
            return tier, ""
    return "unassigned", ""


def estimate_reclaim(run: dict, spec: dict) -> int:
    """Bytes a tier's action would free for one run, from inventory data alone."""
    mode = spec.get("mode", "none")
    if mode == "run":
        return run["bytes_total"]
    if mode != "files":
        return 0
    clips = run.get("video_count") or 0
    if not clips:
        return 0
    mean = run["bytes_video"] / clips
    return int(run["bytes_video"] - mean * min(int(spec.get("keep", 0)), clips))


def table(rs: list[dict], reasons: dict, manifest: dict) -> str:
    lines = [
        "| Run | Name | State | Total | Video | Other | Clips | Kept | Frees | Note |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rs:
        m = manifest.get(f"{r['project']}/{r['id']}", {})
        kept = "—" if m.get("delete_run") else m.get("keeping", "")
        frees = m.get("bytes", r.get("_reclaim", 0))
        lines.append(
            f"| [`{r['id']}`]({r['url']}) | `{r['display_name']}` | {r['state']} | "
            f"{human(r['bytes_total'])} | {human(r.get('bytes_video', 0))} | "
            f"{human(r.get('bytes_other', 0))} | {r.get('video_count', 0)} | {kept} | "
            f"{human(frees)} | {reasons.get(f'{r['project']}/{r['id']}', '')} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the tiered prune proposal.")
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--manifest", help="dry-run manifest JSON from wandb-prune --plan")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    inv = json.load(open(args.inventory))
    plan = json.load(open(args.tiers))
    quota = int(plan.get("quota_bytes", 5_000_000_000))

    manifest: dict[str, dict[str, Any]] = {}
    unresolved: list[dict] = []
    if args.manifest:
        mdoc = json.load(open(args.manifest))
        if mdoc.get("confirmed"):
            raise SystemExit("Refusing to report from a CONFIRMED prune manifest.")
        for rec in mdoc["runs"]:
            manifest[f"{rec['project']}/{rec['run_id']}"] = rec
        unresolved = mdoc.get("unresolved", [])

    reasons: dict[str, str] = {}
    buckets: dict[str, list[dict]] = {}
    for r in inv["runs"]:
        tier, why = tier_of(r, plan)
        key = f"{r['project']}/{r['id']}"
        reasons[key] = why
        spec = plan["tiers"].get(tier, {}).get("prune", {})
        m = manifest.get(key)
        r["_reclaim"] = m["bytes"] if m else estimate_reclaim(r, spec)
        buckets.setdefault(tier, []).append(r)
    for v in buckets.values():
        v.sort(key=lambda r: r["bytes_total"], reverse=True)

    total = inv["entity_storage_bytes"] or inv["totals"]["bytes_total"]
    source = "the dry-run manifest (resolved live)" if manifest else \
             "the inventory (estimated from mean clip size)"

    out = [
        f"# wandb prune proposal — `{inv['entity']}`",
        "",
        f"Inventory {inv['generated_at']}. Tier arithmetic from {source}. "
        "**Proposal only — nothing has been deleted.**",
        "",
        "## Account position",
        "",
        f"- Accounted storage: **{human(total)}** ({total:,} bytes / {gb(total)})",
        f"- Quota: **{quota / 1e9:.0f} GB** ({quota:,} bytes)",
        f"- Over by: **{gb(total - quota)}**",
        f"- Byte source: `{inv['byte_source']}`",
        "",
        inv["byte_source_note"],
        "",
        "## Tier arithmetic",
        "",
        "| Tier | Action | Runs | Frees | Account after (cumulative) |",
        "|---|---|---:|---:|---:|",
    ]

    running = total
    for tier, block in plan["tiers"].items():
        rs_t = buckets.get(tier, [])
        freed = sum(r["_reclaim"] for r in rs_t)
        running -= freed
        out.append(
            f"| {block['title']} | {block['action']} | {len(rs_t)} | "
            f"{human(freed)} | {gb(running)} |"
        )
    out += [
        "",
        f"**Result: {gb(running)} against a {quota / 1e9:.0f} GB quota — "
        f"{'UNDER, with ' + gb(quota - running) + ' of headroom' if running < quota else 'STILL OVER by ' + gb(running - quota)}.**",
        "",
    ]

    if unresolved:
        out += ["### Could not be resolved", ""]
        out += [f"- `{u['run']}` — {u['error']}" for u in unresolved] + [""]
    elif manifest:
        out += ["Every run in the plan resolved against the live account; "
                "nothing was unresolved.", ""]

    out += list(plan.get("caveats", [])) + [""]

    for tier, block in plan["tiers"].items():
        rs_t = buckets.get(tier, [])
        if not rs_t:
            continue
        freed = sum(r["_reclaim"] for r in rs_t)
        deleting = sum(m.get("deleting", 0) for k, m in manifest.items()
                       if m["tier"] == tier)
        detail = f" {deleting} media files would be deleted." if deleting else ""
        out += [
            f"## {block['title']}",
            "",
            f"{len(rs_t)} runs holding {human(sum(r['bytes_total'] for r in rs_t))}; "
            f"frees {human(freed)}.{detail}",
            "",
            table(rs_t, reasons, manifest),
            "",
        ]

    un = buckets.get("unassigned", [])
    if un:
        out += [
            "## Unassigned — not covered by the plan",
            "",
            f"{len(un)} runs holding {human(sum(r['bytes_total'] for r in un))}, of which "
            f"{human(sum(r.get('bytes_video', 0) for r in un))} is video. Untouched by "
            "every tier above. Listed by project rather than run:",
            "",
            "| Project | Runs | Total | Video |",
            "|---|---:|---:|---:|",
        ]
        per: dict[str, list[int]] = {}
        for r in un:
            e = per.setdefault(r["project"], [0, 0, 0])
            e[0] += 1
            e[1] += r["bytes_total"]
            e[2] += r.get("bytes_video", 0)
        for project, e in sorted(per.items(), key=lambda kv: -kv[1][1]):
            out.append(f"| `{project}` | {e[0]} | {human(e[1])} | {human(e[2])} |")
        out.append("")

    out += list(plan.get("footnotes", [])) + [""]

    with open(args.out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
