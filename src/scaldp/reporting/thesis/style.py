"""White thesis figures in the deck palette, isolated from analysis styling."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
from pathlib import Path
import re

from scaldp.analysis.figures import smooth

# Live Omarchy palette, 2026-11-08; edit this block to switch themes.
SURFACE = "#ffffff"
INK = INK_2 = "#000000"
KD = "#547fb8"
AM = "#8f8ac7"
BASE = INK_3 = "#686163"
REFERENCE = "#605e7c"
LIGHT_FILL = "#e1efed"
GRID = "#a9b3b2"
GRID_ALPHA = 0.4
BETTER = "#1a9850"
WORSE = "#d73027"
ARM_COLOUR = dict(zero=BASE, kd=KD, am=AM)
CLASS_COLOUR = dict(gaussian=INK, trudi=KD)
PALETTE = (KD, AM, REFERENCE, BASE, INK, REFERENCE, BASE, INK)
SEQUENTIAL_COLOURS = (SURFACE, KD)
DIFFERENCE_COLOURS = (WORSE, SURFACE, BETTER)
SCENE_SCAN = BASE
SCENE_FRUSTUM = KD
SCENE_STAIRS = LIGHT_FILL
# Illumination intensities, separate from material/annotation colours.
SCENE_LIGHT = (0.6, 0.6, 0.6)
SCENE_HEADLIGHT = (0.55, 0.55, 0.55)
SCENE_AMBIENT = (0.35, 0.35, 0.35)

_scope = ContextVar("thesis_figure_scope", default="full")


@lru_cache(maxsize=1)
def font_paths():
    """Register actual TTF files; bypass fontconfig's monospace substitution."""
    from matplotlib import font_manager
    folder = Path(os.environ.get("SCALDP_THESIS_FONT_DIR", Path.home() / ".local/share/fonts/NordwandMono"))
    paths = tuple(sorted(folder.glob("*.ttf")))
    if not paths or not (folder / "NordwandMono-Regular.ttf").is_file():
        raise FileNotFoundError(f"Nordwand Mono TTF files missing: {folder}; set SCALDP_THESIS_FONT_DIR")
    for path in paths:
        font_manager.fontManager.addfont(str(path))
    return folder


def mpl():
    from scaldp.analysis import figures
    from matplotlib import font_manager
    plt = figures.mpl()
    regular = font_paths() / "NordwandMono-Regular.ttf"
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=regular).get_name(),
        "font.size": 8, "mathtext.fontset": "dejavusans", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.alpha": GRID_ALPHA, "grid.linewidth": .6, "legend.frameon": False,
    })
    return plt


@contextmanager
def scope(value):
    # Do not leak thesis rcParams to the synthetic/analysis pass.
    from matplotlib import rc_context
    token = _scope.set(value)
    try:
        with rc_context():
            mpl()
            yield
    finally:
        _scope.reset(token)


def scope_tag():
    return "· " + _scope.get()


def class_style(student):
    return dict(marker="s", markerfacecolor="none", linestyle=":") if student == "gaussian" else dict(marker="o", linestyle="-")


def arm_colour(label):
    lower = label.lower()
    arm = "kd" if "kd" in lower or "teacher loss" in lower else "am" if "am" in lower or "teacher reward" in lower else "zero"
    return ARM_COLOUR[arm]


def stable_colours(labels):
    return {label: arm_colour(label) for label in labels}


def style_axes_eval(ax, xlabel, ylabel, scale=1.0):
    """Thesis axes; ``scale`` multiplies text, tick and grid sizes (deck exports)."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, alpha=GRID_ALPHA, linewidth=.6 * scale)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=8 * scale, length=3 * scale)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9 * scale)
    ax.set_ylabel(ylabel, fontsize=9 * scale)


def interval_colour(interval):
    """Strictly above/below zero; an endpoint at zero remains neutral."""
    if interval is None:
        return INK
    low, high = interval
    return BETTER if low > 0 else WORSE if high < 0 else INK


def interval_legend(scale=1.0):
    from matplotlib import rcParams
    from matplotlib.lines import Line2D
    size = rcParams["lines.markersize"] * scale
    return [Line2D([], [], color=c, marker="o", markersize=size, lw=2 * scale, label=label)
            for c, label in ((BETTER, "interval above zero"),
                             (WORSE, "interval below zero"),
                             (INK, "interval includes zero"))]


def sequential_map():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("absolute_return", SEQUENTIAL_COLOURS)


def difference_map():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("depth_blind", DIFFERENCE_COLOURS, N=257)


def rgba(colour):
    """RGBA tuple for the software-GL scene, without importing Matplotlib."""
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (1.0,)


def xml_colour(colour, *, alpha=False):
    return " ".join(f"{v:.6g}" for v in (rgba(colour) if alpha else rgba(colour)[:3]))


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, dy), textcoords="offset points", fontsize=8)


def _math_glyphs(text):
    # Leave existing mathtext alone. Nordwand omits these scientific glyphs.
    mapping = {"λ": r"$\lambda$", "ω": r"$\omega$", "−": "$-$", "≥": r"$\geq$", "ℓ": r"$\ell$"}
    chunks = re.split(r"(\$[^$]*\$)", text)
    return "".join(c.replace(r"\mathdefault", r"\mathrm") if c.startswith("$") else "".join(mapping.get(ch, r"$\cdot$" if ch == "·" else ch) for ch in c) for c in chunks)


def finish(fig):
    """Pin each text artist to its TTF, including ticks created during draw."""
    from matplotlib.text import Text
    from matplotlib.ticker import Formatter

    class GlyphFormatter(Formatter):
        _thesis_glyphs = True

        def __init__(self, original):
            self.original = original

        def __call__(self, value, pos=None):
            return _math_glyphs(self.original(value, pos))

        def set_locs(self, locs):
            self.original.set_locs(locs)

        def get_offset(self):
            return _math_glyphs(self.original.get_offset())

    from matplotlib.font_manager import FontProperties
    fig.patch.set_facecolor(SURFACE)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for kind in ("major", "minor"):
                getter = getattr(axis, f"get_{kind}_formatter")
                setter = getattr(axis, f"set_{kind}_formatter")
                if not getattr(getter(), "_thesis_glyphs", False):
                    setter(GlyphFormatter(getter()))
        ax.spines[["top", "right"]].set_visible(False)
    for text in fig.findobj(Text):
        weight = text.get_fontweight()
        bold = weight in ("bold", "heavy", "semibold") or isinstance(weight, (int, float)) and weight >= 600
        italic = text.get_fontstyle() in ("italic", "oblique")
        name = "BoldItalic" if bold and italic else "Bold" if bold else "Italic" if italic else "Regular"
        text.set_fontproperties(FontProperties(fname=font_paths() / f"NordwandMono-{name}.ttf", size=text.get_fontsize()))
        text.set_text(_math_glyphs(text.get_text()))
