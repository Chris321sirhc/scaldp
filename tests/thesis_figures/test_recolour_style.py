"""Signed contrasts must not imply a direction when their interval touches zero."""
import pytest

from scaldp.reporting.thesis import style


@pytest.mark.parametrize("interval, role", [
    ((1, 2), "BETTER"),
    ((-2, -1), "WORSE"),
    ((-1, 1), "INK"),
    ((0, 1), "INK"),
    ((-1, 0), "INK"),
    ((0, 0), "INK"),
    (None, "INK"),
])
def test_contrast_interval_direction_includes_zero_endpoints(interval, role):
    assert style.interval_colour(interval) == getattr(style, role)


def test_difference_map_uses_negative_worse_and_positive_better():
    pytest.importorskip("matplotlib")
    from matplotlib.colors import to_rgba

    cmap = style.difference_map()
    assert cmap(0.0) == to_rgba(style.WORSE)
    assert cmap(0.5) == to_rgba(style.SURFACE)
    assert cmap(1.0) == to_rgba(style.BETTER)
    assert style.BETTER not in style.ARM_COLOUR.values()
    assert style.WORSE not in style.CLASS_COLOUR.values()


def test_plot_builders_can_be_imported_before_style():
    # A fresh interpreter is needed: the test runner already imported style.
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c",
                    "from scaldp.reporting.thesis import core_figures"], check=True)
