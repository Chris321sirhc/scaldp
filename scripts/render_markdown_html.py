#!/usr/bin/env python
"""Render a Markdown file to a standalone HTML file.

Local images are inlined as base64 data URIs, so the output stands alone.
Plain stylesheet: bordered tables, images at max-width 100%.

Usage:
    python scripts/render_markdown_html.py DOC.md [-o DOC.html]

Requires the `markdown` package (e.g. `uv run --with markdown python ...`).
"""

import argparse
import base64
import mimetypes
from pathlib import Path

import markdown

CSS = """\
body { font-family: sans-serif; max-width: 60em; margin: 2em auto; padding: 0 1em;
       line-height: 1.5; color: #1a1a1a; }
pre, code { font-family: monospace; font-size: 0.92em; background: #f4f4f4; }
pre { padding: 0.8em; overflow-x: auto; }
table { border-collapse: collapse; margin: 1em 0; }
th, td { border: 1px solid #999; padding: 0.3em 0.6em; text-align: left; }
th { background: #eee; }
img { max-width: 100%; }
blockquote { border-left: 4px solid #bbb; margin-left: 0; padding-left: 1em; color: #444; }
"""

IMAGE_SRC = ("http://", "https://", "data:")


def _inline_images(html: str, base_dir: Path) -> str:
    """Replace local image srcs/hrefs with base64 data URIs resolved from base_dir."""
    import re

    def embed(match: re.Match) -> str:
        attr, src = match.group(1), match.group(2)
        if src.startswith(IMAGE_SRC) or src.startswith("#"):
            return match.group(0)
        path = (base_dir / src.split("#")[0]).resolve()
        if not path.is_file():
            print(f"[render] warning: image not found, left as link: {src}")
            return match.group(0)
        mime = mimetypes.guess_type(path.name)[0]
        if mime is None or not mime.startswith("image/"):
            return match.group(0)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'{attr}="data:{mime};base64,{data}"'

    return re.sub(r'(src|href)="([^"]+)"', embed, html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="default: input path with .html suffix")
    args = parser.parse_args()

    output = args.output or args.input.with_suffix(".html")
    text = args.input.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    body = _inline_images(body, args.input.resolve().parent)
    output.write_text(
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{args.input.stem}</title>\n<style>{CSS}</style>\n"
        f"</head>\n<body>\n{body}\n</body>\n</html>\n",
        encoding="utf-8",
    )
    print(f"[render] {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
