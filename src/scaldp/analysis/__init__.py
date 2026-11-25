"""scaldp local analysis runner (v1).

Offline-first analysis over explicit run evidence. See
docs/plans/analysis-runner-contract.md for the ratified contract this package
implements. No simulator, trainer, checkpoint, replay, pickle, or wandb-SDK
imports at module import time; optional dependencies are imported lazily.
"""

__version__ = "1.0.0"

BUNDLE_SCHEMA = "analysis-bundle/v1"
REQUEST_SCHEMA = "analysis-request/v1"
RUNS_MANIFEST_SCHEMA = "analysis-runs/v1"
RUN_RECORD_SCHEMA = "analysis-run/v1"
METRICS_SCHEMA = "analysis-metrics/v1"
FIGURE_PROVENANCE_SCHEMA = "analysis-figure-provenance/v1"
REGISTRY_SCHEMA = "analysis-registry/v1"
ENVIRONMENT_PROFILE_SCHEMA = "environment-profile/v1"
INPUT_SIDECAR_NAME = "analysis-inputs.json"
