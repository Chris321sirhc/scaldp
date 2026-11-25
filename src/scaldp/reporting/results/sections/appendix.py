"""Data appendix for results that sit outside the short brief."""

from __future__ import annotations

import html
from pathlib import Path


def _available(bundle, analysis: str, media: str) -> list[dict]:
    return [
        record
        for record in bundle.record.get("artifacts", [])
        if record.get("analysis") == analysis
        and record.get("media") == media
        and record.get("status") == "available"
    ]


def _href(bundle, record: dict) -> str | None:
    raw = record.get("relative_path")
    if not isinstance(raw, str) or not raw:
        return None
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    path = (bundle.root / relative).resolve()
    if not path.is_relative_to(bundle.root.resolve()) or not path.is_file():
        return None
    return html.escape(relative.as_posix(), quote=True)


def _csv_link(bundle, analysis: str, artifact: str, label: str | None = None) -> str | None:
    records = [r for r in _available(bundle, analysis, "csv") if r.get("artifact_id") == artifact]
    if len(records) != 1:
        return None
    href = _href(bundle, records[0])
    if href is None:
        return None
    name = label or records[0].get("relative_path", artifact)
    return f'<a href="{href}">{html.escape(str(name))}</a>'


def _json_link(bundle, analysis: str, artifact: str, label: str | None = None) -> str | None:
    records = [r for r in _available(bundle, analysis, "json") if r.get("artifact_id") == artifact]
    if len(records) != 1:
        return None
    href = _href(bundle, records[0])
    if href is None:
        return None
    name = label or records[0].get("relative_path", artifact)
    return f'<a href="{href}">{html.escape(str(name))}</a>'


def _figure(bundle, analysis: str, artifact: str, label: str) -> str | None:
    records = [r for r in _available(bundle, analysis, "svg") + _available(bundle, analysis, "png")
               if r.get("artifact_id") == artifact]
    if len(records) != 1:
        return None
    record = records[0]
    href = _href(bundle, record)
    if href is None:
        return None
    # Resolve through the public figure accessor so hash, declaration and media checks stay active.
    bundle.figure(analysis, artifact, record["media"])
    return (f'<figure><a href="{href}"><img src="{href}" alt="{html.escape(label, quote=True)}">'
            f'</a><figcaption>{html.escape(label)}</figcaption></figure>')


def _links(bundle, rows: tuple[tuple[str, str], ...]) -> list[str]:
    out = []
    for analysis, artifact in rows:
        link = _csv_link(bundle, analysis, artifact)
        if link:
            out.append(f"<li>{link}</li>")
    return out


def _csv_index(bundle) -> str:
    groups: dict[str, list[tuple[str, str]]] = {}
    for record in bundle.record.get("artifacts", []):
        if record.get("media") != "csv" or record.get("status") != "available":
            continue
        href = _href(bundle, record)
        if href is None:
            continue
        analysis = str(record.get("analysis", ""))
        artifact = str(record.get("artifact_id", ""))
        groups.setdefault(analysis, []).append((artifact, href))

    body = []
    for analysis in sorted(groups):
        entries = sorted(groups[analysis])
        items = "".join(
            f'<li><a href="{href}">{html.escape(Path(href).name)}</a>'
            f' <span class="muted">({html.escape(artifact)})</span></li>'
            for artifact, href in entries
        )
        body.append(f"<h4>{html.escape(analysis)}</h4><ul>{items}</ul>")
    if not body:
        return "<p>No CSV artifacts are published in this bundle.</p>"
    return "".join(body)


def _compute_table(bundle) -> str | None:
    if not any(r.get("artifact_id") == "compute" for r in _available(bundle, "results_telemetry", "csv")):
        return None
    frame = bundle.table("results_telemetry", "compute")
    columns = [name for name in ("student", "run_id", "gpu", "transitions", "collection_seconds",
                                 "learning_seconds", "component_seconds") if name in frame.columns]
    if "run_id" not in columns:
        return None
    head = "".join(f"<th>{html.escape(name)}</th>" for name in columns)
    rows = []
    for values in frame.loc[:, columns].itertuples(index=False, name=None):
        cells = "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
        rows.append(f"<tr>{cells}</tr>")
    return ('<div class="tscroll"><table><thead><tr>' + head + '</tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def _owner_results_table(bundle) -> str | None:
    if not any(r.get("artifact_id") == "owner-results" for r in _available(bundle, "results_inventory", "csv")):
        return None
    frame = bundle.table("results_inventory", "owner-results")
    columns = ("group", "result", "ours", "reference", "gap", "status", "reading", "scope", "source")
    if any(name not in frame.columns for name in columns):
        return None
    head = "".join(f"<th>{html.escape(name)}</th>" for name in columns)
    rows = []
    for values in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        cells = "".join(f"<td>{html.escape('' if value is None else str(value))}</td>" for value in values)
        rows.append(f"<tr>{cells}</tr>")
    return ('<div class="tscroll"><table><thead><tr>' + head + '</tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


class AppendixSection:
    section_id = "sec-appendix"

    def render(self, bundle, claims) -> str:
        parts = ['<h2>8. Data appendix</h2>']

        parts.append('<details class="section"><summary>Corrected checkpoint curves</summary><div>')
        figures = []
        for student, label in (("gaussian", "Gaussian"), ("trudi", "TruDi")):
            figures.extend(
                figure for figure in (
                    _figure(bundle, "results_curves", f"curves-{student}", f"{label} corrected checkpoint curves"),
                ) if figure
            )
        parts.extend(figures)
        curve_links = _links(bundle, (("results_curves", "curve-rows"), ("results_curves", "curves"),
                                      ))
        comparability = _json_link(bundle, "results_curves", "curve-comparability")
        if comparability:
            curve_links.append(f"<li>{comparability}</li>")
        if curve_links:
            parts.append("<h3>Curve data</h3><ul>" + "".join(curve_links) + "</ul>")
        parts.append("</div></details>")

        parts.append('<details class="minor"><summary>AUC tables</summary><div><ul>')
        parts.extend(_links(bundle, (("results_curves", "auc"), ("results_curves", "auc-summaries"),
                                     ("results_curves", "common-window-auc"),
                                     ("results_curves", "common-window-auc-summaries"))))
        parts.append("</ul></div></details>")

        parts.append('<details class="minor"><summary>Contrasts, interactions, and difficulty effects</summary><div><ul>')
        parts.extend(_links(bundle, (("results_contrasts", "all-pairs"),
                                     ("results_contrasts", "all-pairs-cpe"),
                                     ("results_contrasts", "fixed-weight-interactions"),
                                     ("results_contrasts", "fixed-weight-interactions-cpe"),
                                     ("results_contrasts", "difficulty-differences"),
                                     ("results_contrasts", "quality-differences"))))
        parts.append("</ul><p>All-pairs Holm families are per metric: <code>all-pairs.csv</code> corrects task-return pairs among "
                     "themselves and <code>all-pairs-cpe.csv</code> corrects CPE pairs among themselves, so adding CPE leaves every "
                     "return-adjusted p unchanged.</p>")
        heatmap = _figure(bundle, "results_contrasts", "difficulty-effects", "Native-return difference by family and terrain row")
        if heatmap:
            parts.append(heatmap)
        parts.append("</div></details>")

        parts.append('<details class="minor"><summary>Telemetry summary and source records</summary><div><ul>')
        parts.extend(_links(bundle, (("results_telemetry", "compute"),
                                     ("results_telemetry", "diagnostic-histories"),
                                     ("results_telemetry", "training-series"),
                                     ("results_telemetry", "logged-final-diagnostics"),
                                     ("results_telemetry", "telemetry-sources"))))
        parts.append("</ul><p>Compute rows report collection and learner time from telemetry. Component seconds omit queue, evaluation, idle, and whole-job time; GPU/site differs by student.</p>")
        compute = _compute_table(bundle)
        if compute:
            parts.append(compute)
        parts.append("</div></details>")

        owner = _owner_results_table(bundle)
        if owner:
            parts.append('<details class="minor" id="sec-owner-results"><summary>Owner verdicts outside the run table '
                         '(DMC parity, Ant-Flat)</summary><div><ul>')
            parts.extend(_links(bundle, (("results_inventory", "owner-results"),)))
            parts.append("</ul><p>Transcribed from the dated scaldp reports named in <code>source</code>; the "
                         "publisher refuses a row whose owner line no longer carries its values. Each row keeps its "
                         "own protocol and uncertainty, which differ from the Go2 grid above.</p>")
            parts.append(owner)
            parts.append("</div></details>")

        parts.append('<details class="minor"><summary>Historical results and catalogue</summary><div><ul>')
        parts.extend(_links(bundle, (("results_inventory", "run-inventory"),
                                     ("results_inventory", "historical-critical-results"),
                                     ("results_inventory", "historical-milestones"),
                                     ("results_inventory", "historical-owner-values"),
                                     ("results_inventory", "historical-result-tables"),
                                     ("results_inventory", "selected-experts"),
                                     ("results_inventory", "other-results"),
                                     ("results_inventory", "catalogue-map"))))
        parts.append("</ul></div></details>")

        parts.append('<details class="minor"><summary>Glossary</summary><div><table><thead><tr><th>Term</th><th>Meaning</th></tr></thead><tbody>')
        for term, meaning in (
            ("PPO", "Proximal policy optimization; the expert-policy family."),
            ("Teacher loss", "Distillation loss on student-visited states (historical label: KD)."),
            ("Teacher reward", "Teacher action-distance reward penalty (historical label: AM)."),
            ("Base", "Teacher-free base RL training (λ = 0; historical label: scratch)."),
            ("IQM", "Interquartile mean; the mean of the middle half of seed values."),
            ("CI", "Confidence interval; the reported intervals are 95% seed-bootstrap intervals."),
            ("AUC", "Area under the curve; observed-checkpoint trapezoids divided by the transition span."),
            ("ODE", "Ordinary differential equation; the sampler used by the cited historical evaluation."),
            ("Holm", "Holm step-down adjustment across a family of comparison p-values."),
            ("eta / sigma", "TruDi's bounded diffusion eta and the Gaussian actor's per-joint pre-squash sigma."),
            ("TruDi", "TruDi is the diffusion student family."),
            ("Gaussian", "Gaussian student family."),
        ):
            parts.append(f"<tr><th>{html.escape(term)}</th><td>{html.escape(meaning)}</td></tr>")
        parts.append("</tbody></table></div></details>")

        parts.append('<details class="minor"><summary>Metric key</summary><div><p>Metric names and units follow the scaldp logging authority. Better direction is a reading aid; it does not change the reported measurements.</p><table><thead><tr><th>Key</th><th>Definition</th><th>Unit</th><th>Direction</th></tr></thead><tbody>')
        metrics = (
            ("fall_v1", "Fraction of episodes with a fall event.", "episode_fraction", "lower is better"),
            ("survival_seconds_v1", "Episode survival duration.", "s", "higher is better"),
            ("survived_to_horizon_v1", "Fraction of episodes reaching the episode horizon.", "fraction", "higher is better"),
            ("task_return_v1", "Native task return; distinct from shaped training reward.", "native_reward", "higher is better"),
            ("tracking_xy_v1", "Mean planar velocity tracking error.", "m/s", "lower is better"),
            ("tracking_yaw_v1", "Mean yaw-rate tracking error.", "rad/s", "lower is better"),
            ("travel_v1/command_progress", "Progress along the commanded direction.", "m", "context-dependent"),
            ("travel_v1/command_progress_efficiency", "Command-direction progress relative to commanded path.", "ratio", "context-dependent"),
            ("travel_v1/commanded_path", "Distance implied by the commanded velocity.", "m", "context-dependent"),
            ("travel_v1/displacement", "Net displacement from the starting position.", "m", "context-dependent"),
            ("travel_v1/displacement_efficiency", "Net displacement relative to commanded path.", "ratio", "context-dependent"),
            ("travel_v1/path_efficiency", "Path length relative to commanded path.", "ratio", "context-dependent"),
            ("travel_v1/path_length", "Distance traveled along the trajectory.", "m", "context-dependent"),
            ("travel_v1/straightness", "Net displacement relative to path length.", "ratio", "context-dependent"),
        )
        for key, definition, unit, direction in metrics:
            parts.append("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in (key, definition, unit, direction)) + "</tr>")
        parts.append("</tbody></table></div></details>")

        parts.append('<details class="minor"><summary>Published CSV index</summary><div>')
        parts.append(_csv_index(bundle))
        parts.append("</div></details>")
        return "\n".join(parts)


SECTION = AppendixSection()
