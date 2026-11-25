"""Compatibility forwarder. Logic lives in scaldp.policies.depth.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.depth import (
    DepthCnn,
    DepthEncoder,
    build_depth_cnn,
)

__all__ = ["DepthCnn", "DepthEncoder", "build_depth_cnn"]
