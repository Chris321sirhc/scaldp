"""The explicit, opt-in W&B fetch path.

Importing this module never imports the wandb SDK and never touches the
network: the SDK is imported lazily inside fetch_wandb_export, which runs
only when a reader is called with fetch=True and no local cache file
exists. Offline imports of scaldp.analysis.adapters never reach here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import AnalysisError, NeedsFetch
from .hashing import sha256_bytes
from .selector import SourceRef


def fetch_wandb_export(
    source: SourceRef,
    *,
    fetch: bool,
    cache_dir: Path | None,
    dry_run: bool = False,
) -> tuple[Path, dict[str, Any] | None]:
    """Resolve a W&B export to a local file, fetching only when explicitly
    asked.

    The local cache path is returned as is when it exists. Otherwise a
    missing cache raises NeedsFetch (dry-run reports `needs_fetch` instead
    and does not claim validation). With fetch=True, the wandb SDK is
    imported lazily, a complete paginated scan is stored content-addressed
    and immutable in cache_dir, and the returned metadata records hash,
    query, keys, SDK version, retrieval time, remote path. Never records
    credentials or credential paths.

    Moved verbatim from read_wandb_source's fetch block (R5); the only new
    lines are the signature, the initial two assignments and the return.
    """
    path = source.resolved_path
    fetch_meta: dict[str, Any] | None = None
    if path is None or not path.is_file():
        remote = source.remote or source.declared_path
        if dry_run or not fetch:
            raise NeedsFetch(source.source_id, remote)
        if not source.remote:
            raise AnalysisError(
                f"source {source.source_id!r}: --fetch-wandb requires a fully qualified "
                "remote 'entity/project/run_id'"
            )
        entity, project, run_id = source.remote.split("/")
        import wandb  # lazy: the offline default never imports the SDK

        api = wandb.Api()
        fetched = api.run(source.remote)
        rows = [dict(row) for row in fetched.scan_history()]  # complete paginated scan
        payload = {
            "id": fetched.id,
            "name": fetched.name,
            "config": dict(fetched.config),
            "rows": rows,
        }
        data = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = sha256_bytes(data)
        base = (
            Path(cache_dir) if cache_dir is not None else Path.cwd() / "analysis-cache"
        )
        cache_root = base / "wandb"
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_file = cache_root / f"{digest}.json"
        if not cache_file.exists():
            tmp = cache_file.with_name(f"{cache_file.name}.tmp")
            tmp.write_bytes(data)
            tmp.replace(cache_file)  # immutable content-addressed cache entry
        fetch_meta = {
            "sdk_version": wandb.__version__,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "remote": source.remote,
            "cache_sha256": digest,
            "query": {"entity": entity, "project": project, "run_id": run_id},
        }
        path = cache_file
    return path, fetch_meta
