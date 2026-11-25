"""Ratified display labels (H-R10 / H-R11, 2026-11-02).

Display only. Keys stay: config blocks, logging keys, analysis keys
('zero'/'kd'/'am'), CSV column values, run-name tokens, W&B names,
hypothesis ids (H1, H1b, H2...).
"""

from __future__ import annotations

STUDENT_DISPLAY: dict[str, str] = {
    "trudi": "TruDi",
    "gaussian": "Gaussian",
}

ARM_DISPLAY: dict[str, str] = {
    "zero": "Base",
    "kd": "loss",
    "am": "reward",
}

ARM_PROSE: dict[str, str] = {
    "zero": "Base (λ = 0)",
    "kd": "teacher loss",
    "am": "teacher reward",
}


def student_label(student: str) -> str:
    """Class name in full, never single-letter abbreviation."""
    return STUDENT_DISPLAY.get(student.lower(), student)


def arm_label(arm: str) -> str:
    """Arm in one word: Base, loss, reward. No 'naive', no 'guided'."""
    return ARM_DISPLAY.get(arm.lower(), arm)


def single_arm_label(student: str, arm: str, weight: float | None = None) -> str:
    """Legend form: class in full, arm one word, λ last.

    Examples:
      TruDi · Base
      Gaussian · loss · λ=0.01
      TruDi · reward · λ=1
    """
    st = student_label(student)
    ar = arm_label(arm)
    if arm == "zero" or (weight is not None and float(weight) == 0.0):
        return f"{st} · Base"
    if weight is None:
        return f"{st} · {ar}"
    return f"{st} · {ar} · λ={float(weight):g}"


def contrast_label(
    student_a: str,
    arm_a: str,
    weight_a: float | None,
    student_b: str,
    arm_b: str,
    weight_b: float | None,
) -> str:
    """Legend form for contrasts. In contrasts the shared factor goes before the colon.

    Examples:
      TruDi: reward − loss
      Gaussian: loss − Base
      loss: TruDi − Gaussian
      Gaussian: loss λ=0.005 − reward λ=0.1
    """
    st_a, st_b = student_label(student_a), student_label(student_b)
    ar_a, ar_b = arm_label(arm_a), arm_label(arm_b)
    if st_a == st_b:
        term_a = ar_a if weight_a is None or arm_a == "zero" else f"{ar_a} λ={float(weight_a):g}"
        term_b = ar_b if weight_b is None or arm_b == "zero" else f"{ar_b} λ={float(weight_b):g}"
        return f"{st_a}: {term_a} − {term_b}"
    if ar_a == ar_b:
        term_a = st_a if weight_a is None or arm_a == "zero" else f"{st_a} λ={float(weight_a):g}"
        term_b = st_b if weight_b is None or arm_b == "zero" else f"{st_b} λ={float(weight_b):g}"
        return f"{ar_a}: {term_a} − {term_b}"
    return f"{st_a} {ar_a} − {st_b} {ar_b}"


_HEADLINE_KEYS = (
    # (key after the student token, arms of the contrast) in headlines.py's
    # exact f-strings. The keys stay in the CSV; this table only reads them.
    (" KD − scratch", ("kd", "zero")),
    (" KD − AM", ("kd", "am")),
)


def headline_comparison_label(comparison: str) -> str:
    """Ratified display label for one `headline-contrasts` `comparison` key.

    Display only: the CSV key, question ids and run-name tokens stay; the scope
    pages name their rows through this owner. A key this owner does not know
    returns unchanged, so already-ratified rows (the H1a.2 evidence questions
    and declared question text) pass through. A "; …" suffix is kept.
    """
    head, sep, tail = comparison.partition("; ")
    head = _headline_key_label(head)
    return f"{head}{sep}{tail}" if sep else head


def _headline_key_label(key: str) -> str:
    if key == "TruDi KD − Gaussian KD":
        return contrast_label("trudi", "kd", None, "gaussian", "kd", None)
    for suffix, (arm_a, arm_b) in _HEADLINE_KEYS:
        if key.endswith(suffix):
            student = key[: -len(suffix)]
            if student in STUDENT_DISPLAY:
                return contrast_label(student, arm_a, None, student, arm_b, None)
    for suffix, phrase in (
        (" − routed teacher", " − routed teacher"),
        (": four-terrain − single-terrain", ": four-terrain − single-terrain training"),
    ):
        if key.endswith(suffix):
            student, sep, arm = key[: -len(suffix)].partition(" ")
            if student in STUDENT_DISPLAY and arm in ARM_DISPLAY:
                return f"{single_arm_label(student, arm)}{phrase}"
    return key
