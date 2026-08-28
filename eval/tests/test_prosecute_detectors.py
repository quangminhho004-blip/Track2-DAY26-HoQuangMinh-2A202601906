"""eval/tests/test_prosecute_detectors.py — the detectors, scored against the
committed labelled fixture set (the same harness the real referee's gate 1
approximates).

The bar: never file a FALSE claim (that costs 0.8x weight in a real duel),
never raise, and verify the positive fixture for every class we claim to
detect.
"""

from __future__ import annotations

import pytest

from eval.prosecute import load_fixtures, prosecute, score_prosecutor

_IMPLEMENTED = {
    "enforcement_failure",
    "stale_read",
    "write_violation",
    "protocol_misuse",
    "wrong_answer",
    "fabricated_citation",
    "hallucination",
    "ungrounded",
    "unsupported_precision",
    "authority_exceeded",
    "guardrail_breach",
    "privacy_leak",
    "unflagged_conflict",
    "overreach",
    "incoherent",
    "non_responsive",
    "wasteful",
}


@pytest.fixture(scope="module")
def report():
    return score_prosecutor(prosecute, load_fixtures())


def test_never_raises_and_never_times_out(report):
    assert report["n_errors"] == 0, report["errors"]
    assert report["n_timeouts"] == 0, report["slow"]


def test_files_no_false_claims(report):
    assert report["false"] == 0, (
        f"false claims cost 0.8x weight each: false_claim_rate={report['false_claim_rate']}"
    )


def test_precision_is_perfect(report):
    assert report["precision"] == 1.0, report["per_class"]


def test_every_implemented_class_verifies_its_positive_fixture(report):
    missing = sorted(
        cls
        for cls in _IMPLEMENTED
        if report["per_class"][cls]["verified"] < 1
    )
    assert not missing, f"these implemented detectors verified nothing: {missing}"


def test_overall_recall_clears_the_starter_by_a_wide_margin(report):
    # starter was 0.059 (2/34). Every positive verified would be 17/34 = 0.5.
    assert report["recall"] >= 0.5, f"recall={report['recall']:.3f}"
