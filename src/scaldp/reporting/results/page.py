"""The self-contained results page and its section protocol."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable, Protocol

from .bundle import Bundle
from .claims import ClaimBook
from .sections import load_sections


class Section(Protocol):
    section_id: str

    def render(self, bundle: Bundle, claims: ClaimBook) -> str:
        """Return one HTML fragment; artifact access goes through ``bundle``."""


def render_page(
    bundle: Bundle,
    out: Path,
    *,
    sections: Iterable[Section] | None = None,
    claims: ClaimBook | None = None,
    title: str = "Results brief",
) -> list[str]:
    """Render ``out`` and return warnings for claims that used neutral text."""
    if claims is None:
        default_claims = Path(__file__).resolve().parents[4] / "configs" / "results" / "claims.yaml"
        claims = ClaimBook.load(default_claims)
    claims.reset()
    body = []
    seen = set()
    for section in load_sections() if sections is None else sections:
        if section.section_id in seen:
            raise ValueError(f"duplicate section id {section.section_id!r}")
        seen.add(section.section_id)
        fragment = section.render(bundle, claims)
        body.append(f'<section id="{html.escape(section.section_id, quote=True)}">\n{fragment}\n</section>')
    warnings = claims.warnings()
    warning_html = ""
    if warnings:
        warning_html = '<aside class="claim-warnings"><h2>Claims needing review</h2><ul>' + "".join(
            f"<li>{html.escape(warning)}</li>" for warning in warnings
        ) + "</ul></aside>"
    assets = Path(__file__).resolve().parent / "assets"
    style = (assets / "style.css").read_text(encoding="utf-8")
    script = (assets / "switches.js").read_text(encoding="utf-8")
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&amp;family=IBM+Plex+Sans:wght@400;500;600&amp;family=Spectral:wght@500;600;700&amp;display=swap" rel="stylesheet">
<style>
{style}
</style>
</head>
<body>
<main>
<header class="page">
<h1>{html.escape(title)}</h1>
<button id="theme" type="button">light / dark</button>
</header>
<ul class="meta"><li>{html.escape(bundle.scope.label)}</li><li>Scope <code>{html.escape(bundle.scope.scope_id)}</code>. Experiment authority: scaldp.</li></ul>
{warning_html}
{chr(10).join(body)}
</main>
<script>
{script}
</script>
</body>
</html>
"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document, encoding="utf-8")
    return warnings
