from __future__ import annotations

from typing import Any, Callable

from .base import AnalysisContext, AnalysisOutput

# Registry name -> module run(ctx) function. The runner dispatches analysis
# names through it.
RUNNERS: dict[str, Callable[[AnalysisContext], AnalysisOutput]] = {}


def register(name: str, fn: Callable[[AnalysisContext], AnalysisOutput]) -> None:
    RUNNERS[name] = fn


def runner_for(name: str) -> Callable[[AnalysisContext], AnalysisOutput]:
    from ..errors import RequestError

    if name not in RUNNERS and name in _results_modules():
        _load_results_module(name)
    try:
        return RUNNERS[name]
    except KeyError:
        raise RequestError(
            f"analysis {name!r} has no implementation registered"
        ) from None


def _results_modules() -> dict[str, str]:
    from ..registry_results import RESULTS_MODULES

    return RESULTS_MODULES


def _results_module(name: str) -> Any:
    # Static lazy imports, one per declared analysis, so the boundary checker
    # sees every edge; a module that has not landed is checked for first.
    if name == "results_final_rows":
        from . import results_final_rows as module
    elif name == "results_matrix_views":
        from . import results_matrix_views as module
    elif name == "results_contrasts":
        from . import results_contrasts as module
    elif name == "results_verdicts":
        from . import results_verdicts as module
    elif name == "results_curves":
        from . import results_curves as module
    elif name == "results_teacher_reference":
        from . import results_teacher_reference as module
    elif name == "results_threshold_crossings":
        from . import results_threshold_crossings as module
    elif name == "results_lambda_selection":
        from . import results_lambda_selection as module
    elif name == "results_clip_selection":
        from . import results_clip_selection as module
    elif name == "results_telemetry":
        from . import results_telemetry as module
    elif name == "results_inventory":
        from . import results_inventory as module
    else:
        raise KeyError(name)
    return module


def _load_results_module(name: str) -> None:
    """Import a declared `results_*` module on first use and register its run().

    The spec table declares all eleven analyses up front; a module that has
    not landed yet is "declared, not implemented", never a silent skip.
    """
    from importlib.util import find_spec

    from ..errors import RequestError

    module_name = f"{__name__}.{_results_modules()[name]}"
    if find_spec(module_name) is None:
        raise RequestError(f"analysis {name!r} is declared, not implemented")
    run = getattr(_results_module(name), "run", None)
    if not callable(run):
        raise RequestError(f"analysis {name!r}: module {module_name} has no run()")
    register(name, run)


# Import each analysis module and register its run() under the registry name.
# Module import stays matplotlib- and numpy-free; those move only when a
# figure renders or a series helper needs an array.
from . import (  # noqa: E402
    action_distributions,
    eval_curves,
    g1_monitor_occupancy,
    managed_grid_curves,
    managed_grid_tables,
    ppo_training_curves,
    rendering_stills,
    reward_composition,
    run_comparison,
    shared_metrics,
    term_sizes,
    thesis_results,
    thesis_training,
)

register("reward_composition", reward_composition.run)
register("term_sizes", term_sizes.run)
register("eval_curves", eval_curves.run)
register("run_comparison", run_comparison.run)
register("action_distributions", action_distributions.run)
register("g1_monitor_occupancy", g1_monitor_occupancy.run)
register("shared_metrics", shared_metrics.run)
register("ppo_training_curves", ppo_training_curves.run)
register("managed_grid_tables", managed_grid_tables.run)
register("managed_grid_curves", managed_grid_curves.run)
register("training_diagnostics", thesis_training.run_training_diagnostics)
register("reward_terms_logged", thesis_training.run_reward_terms_logged)
register("wall_clock", thesis_training.run_wall_clock)
register("rendering_stills", rendering_stills.run)
register("final_return_intervals", thesis_results.run_final_return_intervals)
register("sweep_curves", thesis_results.run_sweep_curves)
register("arm_contrasts", thesis_results.run_arm_contrasts)
register("threshold_crossings", thesis_results.run_threshold_crossings)
