"""Package a rendered supervisor brief as one HTML file and a ZIP archive.

Usage: python scripts/brief/package.py OUT_DIR
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit


SOURCE_TAG = re.compile(r"<source\b[^>]*>", re.IGNORECASE)
SOURCE_ATTR = re.compile(r"\bsrc\s*=\s*([\"'])(.*?)\1", re.IGNORECASE)
ASSET_ATTR = re.compile(r"\b(src|poster)\s*=\s*([\"'])(.*?)\2", re.IGNORECASE)


def _asset_path(out_dir: Path, uri: str) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"expected a local asset path, got {uri!r}")
    path = (out_dir / unquote(parsed.path)).resolve()
    if not path.is_relative_to(out_dir.resolve()):
        raise ValueError(f"asset path escapes report directory: {uri!r}")
    if not path.is_file():
        raise FileNotFoundError(f"report asset does not exist: {path}")
    return path


def _data_uri(out_dir: Path, uri: str) -> str:
    asset = _asset_path(out_dir, uri)
    mime = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
    payload = base64.b64encode(asset.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def inline_assets(out_dir: Path, page: str) -> str:
    """Inline local video/poster sources and drop MP4 fallback sources."""

    def inline_source(match: re.Match[str]) -> str:
        tag = match.group(0)
        attr = SOURCE_ATTR.search(tag)
        if not attr:
            return tag
        uri = attr.group(2)
        if uri.lower().split("?", 1)[0].endswith(".mp4"):
            return ""
        if uri.lower().split("?", 1)[0].endswith(".webm"):
            data = _data_uri(out_dir, uri)
            return tag[: attr.start(2)] + data + tag[attr.end(2) :]
        return tag

    page = SOURCE_TAG.sub(inline_source, page)

    def inline_asset(match: re.Match[str]) -> str:
        name, quote, uri = match.groups()
        if not uri.startswith("assets/"):
            return match.group(0)
        data = _data_uri(out_dir, uri)
        return f"{name}={quote}{data}{quote}"

    page = ASSET_ATTR.sub(inline_asset, page)
    if "assets/" in page:
        raise ValueError("single-file HTML still contains a relative assets/ reference")
    return page


def package(out_dir: Path) -> tuple[Path, Path]:
    out_dir = out_dir.resolve()
    index = out_dir / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"rendered brief not found: {index}")
    name = out_dir.name or "report"
    single = out_dir / f"{name}.html"
    archive = out_dir / f"{name}-archive.zip"

    page = inline_assets(out_dir, index.read_text(encoding="utf-8"))
    single.write_text(page, encoding="utf-8")

    bundle = [index]
    assets = out_dir / "assets"
    if assets.exists():
        bundle.extend(sorted(path for path in assets.rglob("*") if path.is_file()))
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in bundle:
            zf.write(path, path.relative_to(out_dir).as_posix())
    return single, archive


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Package a rendered supervisor brief")
    parser.add_argument(
        "out", type=Path, help="rendered brief directory containing index.html"
    )
    args = parser.parse_args(argv)
    try:
        single, archive = package(args.out)
    except (FileNotFoundError, ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    for path in (single, archive):
        size = path.stat().st_size
        print(f"wrote {path} ({size:,} bytes, {size / 1024 / 1024:.2f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
