"""The reproduction check ignores CPU timing and nothing else."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_reproduction", REPO / "scripts" / "check_reproduction.py"
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def result(cutoff=0.1, p50=0.3, within=True):
    return {
        "cutoff_rate": cutoff,
        "update_latency_ms": {
            "n": 10,
            "p50": p50,
            "budget_ms": 20.0,
            "within_budget": within,
        },
        "inference_latency_ms": {"n": 5, "p95": p50 * 2, "budget_ms": 20.0},
        "by_stratum": {"short": {"cutoff_rate": cutoff}},
    }


def diff(a, b):
    return check.first_difference(check.normalise(a), check.normalise(b))


def test_timing_percentiles_are_ignored():
    assert diff(result(p50=0.3), result(p50=9.9)) is None


def test_a_moved_decision_number_is_caught_and_located():
    found = diff(result(cutoff=0.1), result(cutoff=0.2))
    assert found is not None and found.startswith("/by_stratum/short/cutoff_rate")


def test_breaking_the_cpu_budget_still_fails():
    found = diff(result(within=False), result(within=True))
    assert (
        found == "/update_latency_ms/within_budget: committed True, regenerated False"
    )


def test_a_missing_field_is_caught():
    a = result()
    del a["cutoff_rate"]
    assert "present on one side only" in diff(a, result())
