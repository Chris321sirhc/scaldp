"""Ratified display labels for headline-contrasts comparison keys (H-R10/H-R11)."""

import pytest

from scaldp.analysis.results.labels import (
    ARM_PROSE,
    headline_comparison_label,
    single_arm_label,
)

# The brief's raw-token rows and their ratified legend forms.
KEYS = [
    ("gaussian KD − scratch", "Gaussian: loss − Base"),
    ("trudi KD − scratch", "TruDi: loss − Base"),
    ("gaussian KD − AM", "Gaussian: loss − reward"),
    ("trudi KD − AM", "TruDi: loss − reward"),
    ("TruDi KD − Gaussian KD", "loss: TruDi − Gaussian"),
    ("gaussian am − routed teacher", "Gaussian · reward − routed teacher"),
    ("trudi kd − routed teacher", "TruDi · loss − routed teacher"),
    ("gaussian zero − routed teacher", "Gaussian · Base − routed teacher"),
    ("gaussian kd: four-terrain − single-terrain",
     "Gaussian · loss: four-terrain − single-terrain training"),
    ("trudi am: four-terrain − single-terrain",
     "TruDi · reward: four-terrain − single-terrain training"),
]


@pytest.mark.parametrize("key,label", KEYS)
def test_headline_keys_map_to_the_legend_convention(key, label):
    assert headline_comparison_label(key) == label


@pytest.mark.parametrize("key,label", KEYS)
def test_labels_never_abbreviate_the_class_or_the_teacher(key, label):
    for banned in (" G ", " T ", "G-KD", "T-KD", "G-AM", "T-AM", " KD", " AM"):
        assert banned not in label


@pytest.mark.parametrize("key", [
    "Gaussian: teacher loss − Base (λ = 0), four-terrain training",
    "TruDi: teacher loss − Base (λ = 0), single-terrain training",
    "Gaussian: expert disagreement vs teacher loss − Base (λ = 0), four-terrain training",
    "loss − Base; fixed-weight sweep",
    "loss: TruDi − Gaussian; fixed-weight sweep",
    "matched final-suite student − teacher",
])
def test_ratified_and_declared_rows_pass_through(key):
    assert headline_comparison_label(key) == key


def test_sample_efficiency_suffix_survives_the_mapping():
    key = "gaussian KD − scratch; first observed group return-curve crossing"
    assert headline_comparison_label(key) == (
        "Gaussian: loss − Base; first observed group return-curve crossing"
    )


def test_single_arm_forms_keep_lambda_last():
    assert single_arm_label("trudi", "am", 1.0) == "TruDi · reward · λ=1"
    assert single_arm_label("gaussian", "kd", 0.005) == "Gaussian · loss · λ=0.005"
    assert single_arm_label("gaussian", "zero", 0.0) == "Gaussian · Base"
    assert ARM_PROSE == {"zero": "Base (λ = 0)", "kd": "teacher loss", "am": "teacher reward"}
