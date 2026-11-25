"""Selected variant clips, tied to the run and file declared by A9."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path

from ..labels import arm_label, student_label


class ClipsSection:
    section_id = "sec-clips"

    def render(self, bundle, claims) -> str:
        rows = bundle.table("results_clip_selection", "clip-selection")
        out = [
            "<h2>5. Variant clips</h2>",
            '<p class="test">One run per student × arm, ranked on mixed native return and CPE. '
            "Videos are descriptive media, not evaluation results.</p>",
            '<div class="clipgrid">',
        ]
        for row in rows.to_dict("records"):
            student, arm = str(row["student"]), str(row["arm"])
            title = f"{student_label(student)} {arm_label(arm)}"
            clip_path = row.get("clip_path")
            clip_hash = row.get("clip_sha256")
            run_id = html.escape(str(row.get("run_id", "")))
            caption = (
                f'<figcaption><b>{html.escape(title)}</b> · λ {float(row["lambda"]):g} · '
                f'seed {html.escape(str(row["seed"]))}<br>'
                f'rank of selected run: native return {html.escape(str(row["task_return_v1_rank"]))}, '
                f'CPE {html.escape(str(row["cpe_rank"]))}<br><code>{run_id}</code></figcaption>'
            )
            source = _verified_clip(bundle, clip_path, clip_hash)
            if source:
                out.append(f'<figure class="clip"><video controls preload="none" src="{html.escape(source, quote=True)}"></video>{caption}</figure>')
            else:
                out.append(f'<figure class="clip"><div class="clip-pending">render pending</div>{caption}</figure>')
        out.append("</div>")
        return "\n".join(out)


def _verified_clip(bundle, raw_path, expected_hash) -> str | None:
    """Expose only the exact hashed file selected by A9; unresolved files stay pending."""
    if not isinstance(raw_path, str) or not raw_path or not isinstance(expected_hash, str) or not expected_hash:
        return None
    path = Path(raw_path)
    candidates = [path] if path.is_absolute() else [bundle.root / path, Path.cwd() / path]
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_file():
                continue
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            if digest != expected_hash:
                continue
            # Keep the artifact's reference when it is already a page-relative path.
            if not path.is_absolute():
                return path.as_posix()
            return resolved.as_uri()
        except (OSError, RuntimeError):
            continue
    return None


SECTION = ClipsSection()
