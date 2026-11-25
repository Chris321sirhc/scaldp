"""Build one presentation-only W&B Saved View from a JSON layout.

The declarative manifest is deliberately independent of the W&B package. This
keeps the default dry-run local; live mutation is limited to explicit apply or
repair commands.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from typing import Any, Mapping

RUN_IDS = ("csm2x9h1", "s0xwwdgk", "lkh0cogf", "bl0kh55j")
SECTION_COUNT = 6
PANEL_COUNT = 14
PANEL_TYPES = {"line", "scalar", "media", "table"}


class LayoutError(ValueError):
    """Raised when a layout could violate the presentation-only contract."""


def load_layout(path: Path) -> dict[str, Any]:
    try:
        layout = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LayoutError(f"cannot read layout {path}: {exc}") from exc
    if not isinstance(layout, dict):
        raise LayoutError("layout root must be an object")
    validate_layout(layout)
    return layout


def _series_keys(panel: Mapping[str, Any]) -> list[str]:
    keys: list[str] = []
    for selector in panel.get("series", []):
        if not isinstance(selector, Mapping) or not selector.get("key"):
            raise LayoutError(f"panel {panel.get('id', '<unnamed>')} has an invalid series selector")
        keys.append(str(selector["key"]))
    return keys


def _panel_type(panel: Mapping[str, Any], section_id: str = "") -> str:
    """Resolve a panel kind without changing the designer's layout schema."""

    declared = panel.get("panel_type")
    if declared:
        return str(declared)
    if panel.get("media_product"):
        return "table" if str(panel.get("id", "")).startswith("qualitative-") else "media"
    return "line"


def validate_layout(layout: Mapping[str, Any]) -> None:
    if layout.get("schema") != "wandb-workspace-layout":
        raise LayoutError("unsupported layout schema")
    if layout.get("presentation_only") is not True:
        raise LayoutError("layout must set presentation_only=true")
    if not layout.get("name"):
        raise LayoutError("layout needs a name")
    sections = layout.get("sections")
    if not isinstance(sections, list) or len(sections) != SECTION_COUNT:
        raise LayoutError(f"layout must contain exactly {SECTION_COUNT} sections")

    total_panels = 0
    section_ids: set[str] = set()
    panel_ids: set[str] = set()
    for section in sections:
        if not isinstance(section, Mapping):
            raise LayoutError("each section must be an object")
        section_id = str(section.get("id", ""))
        if not section_id or section_id in section_ids:
            raise LayoutError("section ids must be present and unique")
        if not section.get("title"):
            raise LayoutError(f"section {section_id or '<unnamed>'} needs a title")
        section_ids.add(section_id)
        panels = section.get("panels")
        if not isinstance(panels, list):
            raise LayoutError(f"section {section_id} must use a panels list")
        occupied: list[dict[str, int]] = []
        for panel in panels:
            if not isinstance(panel, Mapping):
                raise LayoutError(f"section {section_id} contains a non-object panel")
            panel_id = str(panel.get("id", ""))
            if not panel_id or panel_id in panel_ids:
                raise LayoutError("panel ids must be present and unique")
            if not panel.get("title"):
                raise LayoutError(f"panel {panel_id or '<unnamed>'} needs a title")
            panel_type = _panel_type(panel, section_id)
            if panel_type not in PANEL_TYPES:
                raise LayoutError(f"panel {panel_id} has unsupported panel_type {panel_type!r}")
            panel_ids.add(panel_id)
            total_panels += 1
            keys = _series_keys(panel)
            if not keys:
                raise LayoutError(f"panel {panel_id} must select at least one series")
            panel_layout = _panel_layout(panel)
            for other in occupied:
                separated = (
                    panel_layout["x"] + panel_layout["w"] <= other["x"]
                    or other["x"] + other["w"] <= panel_layout["x"]
                    or panel_layout["y"] + panel_layout["h"] <= other["y"]
                    or other["y"] + other["h"] <= panel_layout["y"]
                )
                if not separated:
                    raise LayoutError(f"panels in section {section_id} overlap")
            occupied.append(panel_layout)
            is_evaluation = section_id == "evaluation" or panel.get("comparison_scope") == "evaluation"
            if (is_evaluation or panel_type in {"line", "scalar"}) and _clip_is_selected(panel):
                raise LayoutError("clips (media/clip, evaluation/clip) are media and cannot appear in a scalar panel")

    if total_panels != PANEL_COUNT:
        raise LayoutError(f"layout must contain exactly {PANEL_COUNT} titled panels, got {total_panels}")


def _selector_payload(selector: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "match": selector["match"],
        "key": selector["key"],
        "contextual": bool(selector.get("contextual", False)),
    }
    if "note" in selector:
        result["note"] = selector["note"]
    return result


def _selector_matches(selector: Mapping[str, Any], key: str) -> bool:
    selected = str(selector.get("key", ""))
    return key == selected if selector.get("match") == "exact" else key.startswith(selected)


# Both sides of the ratified clip rename (docs/plans/clip-key-retirement.md): historical
# runs carry evaluation/clip, later runs media/clip only. Either one is media.
CLIP_KEYS = ("media/clip", "evaluation/clip")


def _clip_is_selected(panel: Mapping[str, Any]) -> bool:
    for clip in CLIP_KEYS:
        included = any(_selector_matches(selector, clip) for selector in panel["series"])
        excluded = any(_selector_matches(selector, clip) for selector in panel.get("excludes", []))
        if included and not excluded:
            return True
    return False


def _metric_regex(panel: Mapping[str, Any]) -> str:
    """Compile exact/prefix selectors into one anchored, exclusion-safe regex."""

    def expression(selector: Mapping[str, Any]) -> str:
        key = re.escape(str(selector["key"]))
        return key if selector["match"] == "exact" else key + r".*"

    includes = "(?:" + "|".join(expression(selector) for selector in panel["series"]) + ")"
    excludes = panel.get("excludes", [])
    if not excludes:
        return rf"^{includes}$"
    excluded = "(?:" + "|".join(expression(selector) for selector in excludes) + ")"
    return rf"^(?!{excluded}$){includes}$"


def _panel_layout(panel: Mapping[str, Any]) -> dict[str, int]:
    layout = panel.get("layout")
    if not isinstance(layout, Mapping):
        raise LayoutError(f"panel {panel.get('id', '<unnamed>')} needs an explicit layout")
    try:
        values = {key: int(layout[key]) for key in ("x", "y", "w", "h")}
    except (KeyError, TypeError, ValueError) as exc:
        raise LayoutError(f"panel {panel.get('id', '<unnamed>')} has an invalid layout") from exc
    if values["x"] < 0 or values["y"] < 0 or values["w"] <= 0 or values["h"] <= 0:
        raise LayoutError(f"panel {panel.get('id', '<unnamed>')} has an invalid layout")
    if values["x"] + values["w"] > 24:
        raise LayoutError(f"panel {panel.get('id', '<unnamed>')} exceeds the 24-column grid")
    return values


def build_manifest(layout: Mapping[str, Any], *, entity: str | None = None, project: str | None = None) -> dict[str, Any]:
    """Return the complete dry-run manifest without importing or contacting W&B."""

    validate_layout(layout)
    sections: list[dict[str, Any]] = []
    for section in layout["sections"]:
        panels: list[dict[str, Any]] = []
        for panel in section["panels"]:
            item: dict[str, Any] = {
                "id": panel["id"],
                "title": panel["title"],
                "type": _panel_type(panel, section["id"]),
                "series": [_selector_payload(selector) for selector in panel["series"]],
                "layout": _panel_layout(panel),
            }
            for key in ("comparison_scope", "media_product", "note", "required_keys", "excludes"):
                if key in panel:
                    item[key] = panel[key]
            panels.append(item)
        section_item = {
            "id": section["id"],
            "title": section["title"],
            "panels": panels,
            "is_open": True,
            "layout_settings": {"columns": 2, "rows": 2},
        }
        if "note" in section:
            section_item["note"] = section["note"]
        sections.append(section_item)

    return {
        "schema": "wandb-workspace-manifest",
        "presentation_only": True,
        "saved_view_count": 1,
        "name": layout["name"],
        "entity": entity,
        "project": project,
        "runset": {
            "filters": [{"metric": "ID", "operator": "in", "values": list(RUN_IDS)}],
        },
        "sections": sections,
        "section_count": len(sections),
        "panel_count": sum(len(section["panels"]) for section in sections),
    }


def _construct(cls: Any, **kwargs: Any) -> Any:
    """Pass only fields supported by the installed preview SDK version."""

    try:
        parameters = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return cls(**kwargs)
    if any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values()):
        return cls(**kwargs)
    supported = {key: value for key, value in kwargs.items() if key in parameters}
    return cls(**supported)


def _presentation_title(panel: Mapping[str, Any]) -> str:
    """Keep layout notes visible where the v0.4.8 panel API has no subtitle."""

    marker = panel.get("note") or panel.get("media_product")
    contextual = [selector["key"] for selector in panel["series"] if selector.get("contextual")]
    if contextual and not marker:
        marker = "Context: " + ", ".join(contextual)
    if marker:
        return f"{panel['title']}: {marker}"
    return str(panel["title"])


def _panel_object(reports_v2: Any, panel: Mapping[str, Any], section_id: str = "") -> Any:
    panel_type = _panel_type(panel, section_id)
    class_names = {
        "line": ("LinePlot",),
        "scalar": ("ScalarChart",),
        "media": ("MediaBrowser",),
        "table": ("WeavePanelSummaryTable",),
    }[panel_type]
    panel_class = next((getattr(reports_v2, name, None) for name in class_names if getattr(reports_v2, name, None)), None)
    if panel_class is None:
        raise LayoutError(f"the W&B preview SDK does not expose a {panel_type} panel class")

    keys = _series_keys(panel)
    common: dict[str, Any] = {
        "title": _presentation_title(panel),
        "layout": _construct(reports_v2.Layout, **_panel_layout(panel)),
    }
    has_prefix = any(
        selector["match"] == "prefix"
        for selector in [*panel["series"], *panel.get("excludes", [])]
    )
    if panel_type in {"line", "scalar"} and has_prefix:
        common["metric_regex"] = _metric_regex(panel)
    elif panel_type == "line":
        excluded = {
            selector["key"] for selector in panel.get("excludes", []) if selector["match"] == "exact"
        }
        common.update(x="Step", y=[key for key in keys if key not in excluded])
    elif panel_type == "scalar":
        common.update(metric=keys[0])
    elif panel_type == "media":
        common.update(media_keys=keys)
    else:
        common.update(table_name=keys[0])
    return _construct(panel_class, **common)


def _runset_settings(ws: Any) -> Any:
    # Keep this expression exact: ID is a runset metric, not a run API lookup.
    return ws.RunsetSettings(filters=[ws.Metric('ID').isin(['csm2x9h1', 's0xwwdgk', 'lkh0cogf', 'bl0kh55j'])])


def build_workspace(ws: Any, reports_v2: Any, layout: Mapping[str, Any], *, entity: str, project: str) -> Any:
    """Build an SDK Workspace object; this function itself performs no mutation."""

    validate_layout(layout)
    sections = []
    for section in layout["sections"]:
        panels = [_panel_object(reports_v2, panel, section["id"]) for panel in section["panels"]]
        section_kwargs = {
            "name": section["title"],
            "panels": panels,
            "is_open": True,
            "layout_settings": _construct(ws.SectionLayoutSettings, columns=2, rows=2),
        }
        if section.get("note"):
            section_kwargs["description"] = section["note"]
        sections.append(_construct(ws.Section, **section_kwargs))

    return _construct(
        ws.Workspace,
        entity=entity,
        project=project,
        name=layout["name"],
        sections=sections,
        runset_settings=_runset_settings(ws),
        auto_generate_panels=False,
    )


def apply_workspace(ws: Any, reports_v2: Any, layout: Mapping[str, Any], *, entity: str, project: str) -> str:
    """Create exactly one new Saved View and return its URL."""

    workspace = build_workspace(ws, reports_v2, layout, entity=entity, project=project)
    result = workspace.save_as_new_view()
    if isinstance(result, str):
        return result
    for candidate in (result, workspace):
        for attribute in ("url", "view_url", "display_url"):
            value = getattr(candidate, attribute, None)
            if value:
                return str(value)
    raise RuntimeError("W&B did not return a Saved View URL")


def repair_workspace(
    ws: Any,
    reports_v2: Any,
    layout: Mapping[str, Any],
    *,
    view_url: str,
    entity: str,
    project: str,
) -> str:
    """Replace one existing view's configuration and save it exactly once."""

    desired = build_workspace(ws, reports_v2, layout, entity=entity, project=project)
    workspace = ws.Workspace.from_url(view_url)
    for attribute in ("name", "sections", "settings", "runset_settings"):
        setattr(workspace, attribute, getattr(desired, attribute))
    result = workspace.save()
    if isinstance(result, str):
        return result
    for candidate in (result, workspace):
        for attribute in ("url", "view_url", "display_url"):
            value = getattr(candidate, attribute, None)
            if value:
                return str(value)
    return view_url
