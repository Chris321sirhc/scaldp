"""The thesis figure register as data: register id -> how the pipeline builds it.

The human authority is the hub catalogue
(`planning/analysis/2026-10-21-thesis-figure-catalogue.md`, accepted at 25adb3c)
and the data contract's §4 register; ids are theirs. Every register id is
listed here, including the ones that cannot be built yet, so the figure index
names each absence with its reason instead of leaving it out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Source ids the runs manifest gives each run (runs_manifest.py).
METRICS = "metrics"
GRID = "grid"
STILLS = "stills"  # prefix: one clip_stills source per clip manifest

CUTS = ("main", "appendix", "all")


@dataclass(frozen=True)
class PlanEntry:
    register_id: str
    title: str
    venue: str  # main | appendix
    kind: str  # analysis | generator | method | published | repro | blocked
    analysis: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    sources: tuple[str, ...] = ()  # source ids each selected run must carry
    blocked_reason: str | None = None
    artifacts: tuple[str, ...] = ()  # artifact ids this entry owns; empty = all
    figures: tuple[str, ...] = ()  # owned figure ids that must render, else unavailable
    # method only: the thesis-constants/v1 block it draws, or None for a self-contained toy
    constants: str | None = None


PLAN: tuple[PlanEntry, ...] = (
    PlanEntry("F26", "Depth minus blind: return and CPE per family and row", "main", "published"),
    PlanEntry("T7", "Descriptive depth-minus-blind pairs", "main", "published"),
    # Published-results figures read one results scope folder, hash-checked against
    # its manifest (published_figures.py); render takes it as --results.
    PlanEntry(
        "F19",
        "Per-family final return: every student, arm and weight; routed teachers",
        "main",
        "published",
    ),
    PlanEntry(
        "F20",
        "Failure modes per condition at the headline weights",
        "main",
        "published",
    ),
    PlanEntry(
        "F21",
        "Return against terrain difficulty row per family, headline weights",
        "main",
        "published",
    ),
    PlanEntry(
        "F22",
        "Action matching: teacher-matching share of the shaped reward over training",
        "appendix",
        "published",
    ),
    PlanEntry(
        "F23",
        "Guided KD: per-family loss over training; score error by step; projection",
        "appendix",
        "published",
    ),
    PlanEntry(
        "T6",
        "Normalized AUC of the return curve, full span and common window",
        "appendix",
        "published",
    ),
    PlanEntry(
        "F24",
        "Training compute against final mixed return, per GPU type",
        "appendix",
        "published",
    ),
    PlanEntry(
        "F25",
        "Teacher term against task reward by absolute effect size over training",
        "appendix",
        "published",
    ),
    # Method figures read code and config constants, never runs (method_figures.py).
    PlanEntry(
        "F15",
        "The TruDi chain: step coefficients and one latent noised along it",
        "main",
        "method",
        constants="trudi_chain",
    ),
    PlanEntry(
        "F16",
        "Go2 action box against per-expert teacher demand; the latent projection",
        "main",
        "method",
        constants="action_box",
    ),
    PlanEntry(
        "F17",
        "Go2 observation footprints, top-down: teacher scan, critic scan, camera",
        "main",
        "method",
        constants="observation_footprints",
    ),
    PlanEntry(
        "F18",
        "Mode averaging toy: MSE, Gaussian and diffusion fits to two expert modes",
        "main",
        "method",
    ),
    PlanEntry(
        "T5", "Protocol map: cell x arm x lambda x seed x grid", "appendix", "generator"
    ),
    PlanEntry(
        "F10",
        "Managed checkpoint-grid curves per cell (context, not verdict)",
        "appendix",
        "analysis",
        analysis="managed_grid_curves",
        sources=(GRID,),
    ),
    PlanEntry(
        "F11",
        "Student training diagnostics from the metrics mirror",
        "appendix",
        "analysis",
        analysis="training_diagnostics",
        sources=(METRICS,),
    ),
    PlanEntry(
        "F12",
        "Reward terms as logged, per cell",
        "appendix",
        "analysis",
        analysis="reward_terms_logged",
        sources=(METRICS,),
    ),
    PlanEntry(
        "F3",
        "Cumulative training wall clock per student, GPU named",
        "main",
        "published",
    ),
    PlanEntry(
        "F2",
        "Transitions to threshold, censored seeds marked",
        "main",
        "published",
    ),
    PlanEntry(
        "T2",
        "Sample-efficiency table (F2 as numbers)",
        "appendix",
        "published",
    ),
    PlanEntry(
        "F1",
        "Final return at declared headline weights, seed IQM + 95% seed-bootstrap CI",
        "main",
        "published",
    ),
    PlanEntry(
        "F6",
        "Supporting whole lambda sweep per arm; D7.3 selection rings",
        "main",
        "published",
    ),
    PlanEntry(
        "F7",
        "KD minus AM per student at declared headline weights; TruDi weight sensitivity",
        "main",
        "published",
    ),
    PlanEntry(
        "F8",
        "T-KD minus G-KD at declared headline weights; supporting 2x2 interaction",
        "main",
        "published",
    ),
    PlanEntry(
        "T1",
        "Main results table",
        "main",
        "published",
    ),
    PlanEntry(
        "T3",
        "Interaction table (F8b as numbers)",
        "appendix",
        "published",
    ),
    # CPE twins of F1/F7/F8/T1: the second headline result (Chris, 2026-11-24) on the same
    # cells, declared weights and encoding. F8's interaction is published for return only,
    # so F29 holds the direct contrast alone.
    PlanEntry(
        "F27",
        "Final CPE at declared headline weights, seed IQM + 95% seed-bootstrap CI",
        "main",
        "published",
    ),
    PlanEntry(
        "F28",
        "CPE: KD minus AM per student at declared headline weights",
        "main",
        "published",
    ),
    PlanEntry(
        "F29",
        "CPE: T-KD minus G-KD at declared headline weights",
        "main",
        "published",
    ),
    PlanEntry("T8", "Main results table on CPE", "main", "published"),
    # T3 on CPE; its interaction row reads fixed-weight-interactions-cpe.csv (Chris, 2026-11-24).
    PlanEntry("T10", "Interaction table on CPE (T3 twin)", "appendix", "published"),
    # Reads the tiered folder (combined-manifest.json), like F26/T7.
    PlanEntry(
        "T9",
        "H1 teacher-loss students against generalist depth PPO (150M, 983M)",
        "main",
        "published",
    ),
    PlanEntry(
        "R1",
        "Per-terrain stills, student vs teacher",
        "main",
        "analysis",
        analysis="rendering_stills",
        sources=(STILLS,),
        artifacts=("stills-pair", "stills"),
        figures=("stills-pair",),
    ),
    PlanEntry(
        "R2",
        "Perturbed-input clip strips",
        "appendix",
        "analysis",
        analysis="rendering_stills",
        sources=(STILLS,),
        artifacts=("stills-perturbed", "stills"),
        figures=("stills-perturbed",),
    ),
    PlanEntry(
        "R3",
        "Early vs final checkpoint stills",
        "appendix",
        "analysis",
        analysis="rendering_stills",
        sources=(STILLS,),
        artifacts=("stills-progress", "stills"),
        figures=("stills-progress",),
    ),
    PlanEntry(
        "F4",
        "Per-family return contrast, four minus single-terrain",
        "main",
        "published",
    ),
    PlanEntry(
        "F5",
        "Disagreement vs gain scatter",
        "main",
        "published",
    ),
    PlanEntry("T4", "Disagreement table", "appendix", "published"),
    PlanEntry(
        "F9",
        "Teacher reference band on F1/F4",
        "main",
        "published",
    ),
    # Main text since 2026-11-04 (Chris): Ch1 names F13 as the direct test of the H2
    # mechanism, so the thesis places it in Ch6 H2 (overleaf-thesis PR #5).
    PlanEntry(
        "F13",
        "Per-joint action distributions, diffusion vs Gaussian",
        "main",
        "action_probe",
    ),
    # The pinned DMC parity run set (configs/results/f14-repro-run-set.json,
    # repro_figure.py); render takes the paper-repro directory as --repro.
    PlanEntry(
        "F14",
        "Reproduction overlay vs reference implementation",
        "main",
        "repro",
    ),
)


def entries(cut: str) -> list[PlanEntry]:
    if cut not in CUTS:
        raise ValueError(f"unknown cut {cut!r}; known: {', '.join(CUTS)}")
    return [entry for entry in PLAN if cut == "all" or entry.venue == cut]


def by_id(register_id: str) -> PlanEntry:
    for entry in PLAN:
        if entry.register_id == register_id:
            return entry
    raise KeyError(register_id)
