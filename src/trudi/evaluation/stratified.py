"""Compatibility forwarder. Logic lives in scaldp.training_eval.stratified.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.training_eval.stratified import (
    Any,
    DEFAULT_STRATIFIED_ROWS,
    DIFFICULTY_INDEPENDENT,
    DIFFICULTY_PARAMETERS,
    MIN_COMMANDED_PATH_M,
    STRATIFIED_EVALUATION_PROFILE,
    TRAIN_TERRAIN_ROWS,
    TRAVEL_METRIC_DEFINITIONS,
    _linear,
    _scalar_fields,
    efficiency,
    math,
    resolve_sub_terrain,
    resolve_sub_terrains,
    straightness,
    stratified_difficulty_band,
    validate_stratified_rows,
)

__all__ = [
    "Any",
    "DEFAULT_STRATIFIED_ROWS",
    "DIFFICULTY_INDEPENDENT",
    "DIFFICULTY_PARAMETERS",
    "MIN_COMMANDED_PATH_M",
    "STRATIFIED_EVALUATION_PROFILE",
    "TRAIN_TERRAIN_ROWS",
    "TRAVEL_METRIC_DEFINITIONS",
    "_linear",
    "_scalar_fields",
    "efficiency",
    "math",
    "resolve_sub_terrain",
    "resolve_sub_terrains",
    "straightness",
    "stratified_difficulty_band",
    "validate_stratified_rows",
]
