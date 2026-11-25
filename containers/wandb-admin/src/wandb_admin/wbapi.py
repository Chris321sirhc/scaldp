"""Authentication and low-level wandb access shared by the scripts here.

Credential rule: the API key is read by the wandb client itself, from
``~/.netrc`` (machine ``api.wandb.ai``) or from ``$WANDB_API_KEY``. This module
never reads the key into a variable it owns, never logs it, and never writes it
anywhere. If a key file exists at ``$HOME/wandb-api-key.key`` it is loaded into
the environment for the wandb client and nothing else.
"""

from __future__ import annotations

import os
from pathlib import Path

import wandb


def ensure_credentials() -> str:
    """Make a credential available to the wandb client and report its source.

    Returns a human-readable source label. Never returns or logs the key.
    """
    if os.environ.get("WANDB_API_KEY"):
        return "WANDB_API_KEY environment variable"

    netrc = Path.home() / ".netrc"
    if netrc.is_file() and "api.wandb.ai" in netrc.read_text(errors="ignore"):
        return "~/.netrc (machine api.wandb.ai)"

    keyfile = Path.home() / "wandb-api-key.key"
    if keyfile.is_file():
        os.environ["WANDB_API_KEY"] = keyfile.read_text().strip()
        return "$HOME/wandb-api-key.key"

    raise SystemExit(
        "No wandb credential found. Expected ~/.netrc with an api.wandb.ai entry, "
        "$WANDB_API_KEY, or $HOME/wandb-api-key.key."
    )


def get_api(timeout: int = 60) -> "wandb.Api":
    ensure_credentials()
    return wandb.Api(timeout=timeout)


def try_graphql(api: "wandb.Api", query: str, variables: dict) -> dict | None:
    """Run a raw GraphQL query, returning None if the server rejects it.

    Used to probe for server-side byte totals that the documented public API
    does not surface. A rejection is expected and is not an error.
    """
    # wandb >= 0.22 routes GraphQL through the wandb-core sidecar; older
    # clients expose a gql client directly on the Api object.
    service = getattr(api, "_service_api", None)
    if service is not None and hasattr(service, "execute_graphql"):
        try:
            return service.execute_graphql(query, variables)
        except Exception:
            return None

    try:
        from wandb_gql import gql
    except ImportError:  # older clients vendor gql differently
        try:
            from gql import gql  # type: ignore[no-redef]
        except ImportError:
            return None

    try:
        return api.client.execute(gql(query), variable_values=variables)
    except Exception:
        return None
