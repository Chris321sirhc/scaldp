"""Extract the historical matrix and comparison tables into A2's fixture.

Usage: python tests/results/fixtures/extract_brief_matrix.py <collection> <brief-index> <output>
The collection and brief are read-only inputs from the hub's 2026-10-27 and
2026-10-28 result packages. Values remain text so printed precision is exact.
"""

from __future__ import annotations

import json
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.results.extract_brief_elements import extract_elements


def _markdown_table(text: str, heading: str) -> list[list[str]]:
    section = text.split(heading, 1)[1].split("\n### ", 1)[0]
    lines = [line.strip() for line in section.splitlines() if line.strip().startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines
            if not re.fullmatch(r"\|[\s|:-]+\|", line)]


def _html_section(text: str, heading: str, next_heading: str) -> dict:
    start = text.index(heading)
    end = text.index(next_heading, start)
    return extract_elements(text[start:end])


def extract(collection: Path, brief_index: Path) -> dict:
    markdown = (collection / "results.md").read_text(encoding="utf-8")
    html = brief_index.read_text(encoding="utf-8")
    collection_file = collection / "results.md"
    return {
        "source": {
            "collection": "2026-10-27-results-collection/results.md",
            "brief": "2026-10-28-results-brief/index.html",
            "collection_sha256": hashlib.sha256(collection_file.read_bytes()).hexdigest(),
            "brief_sha256": hashlib.sha256(brief_index.read_bytes()).hexdigest(),
            "precision": "printed text, preserved exactly",
        },
        "native_return_matrix": _markdown_table(markdown, "### Native return comparison matrix"),
        "brief_section_2": _html_section(html, "<h2>2. KD − base RL", "<h2>3."),
        "brief_section_4": _html_section(html, "<h2>4. Comparison matrix", "<h2>5."),
    }


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        raise SystemExit(__doc__)
    data = extract(Path(args[0]), Path(args[1]))
    Path(args[2]).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
