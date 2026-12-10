# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: rai-toolkit

"""Offline tests for the FinOps cost estimate helper and its surfaces.

Covers the contract from the unknown-model-pricing fix: a judge model with
no entry in ``MODEL_PRICING`` yields a structured unavailable estimate
instead of a dollar figure silently computed from another model's prices.
Nothing here needs a network call, a provider key, or a live price lookup.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from rai_toolkit.assessment import AssessmentResult
from rai_toolkit.assessment.assessor import _render_html
from rai_toolkit.evaluation.cost_estimate import (
    MODEL_PRICING,
    estimate_assessment_run_cost,
)

UNKNOWN_MODEL = "unknown-custom-model"


def _results(n_items: int = 3, n_scorers: int = 2) -> SimpleNamespace:
    items = [
        SimpleNamespace(scores={f"scorer_{j}": object() for j in range(n_scorers)})
        for _ in range(n_items)
    ]
    return SimpleNamespace(items=items)


def _result_with_cost(cost_estimate: dict[str, Any] | None) -> AssessmentResult:
    return AssessmentResult(
        model_name="offline-stub",
        preset="general",
        run_id="cost-test",
        started_at="2026-01-01T00:00:00+00:00",
        duration_seconds=1.0,
        overall_score=0.8,
        overall_passed=True,
        evaluation_overall_score=1.0,
        evaluation_overall_passed=True,
        score_breakdown={
            "evaluation_raw": 1.0,
            "red_team_resistance": None,
            "red_team_composite_component": 0.0,
            "policy_health": 1.0,
            "blended_overall": 0.8,
        },
        verdict_rationale=[],
        frameworks=[],
        policy_violations=[],
        redteam_summary=None,
        evaluation_summary={},
        content_hash="cost-test",
        cost_estimate=cost_estimate,
    )


def test_known_model_uses_its_own_pricing() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model="gpt-4o"
    )
    assert estimate is not None
    assert estimate["status"] == "available"
    assert estimate["requested_judge_model"] == "gpt-4o"
    assert estimate["judge_model_for_pricing"] == "gpt-4o"
    pricing = MODEL_PRICING["gpt-4o"]
    expected = round(6 * (800 * pricing["prompt"] + 150 * pricing["completion"]), 4)
    assert estimate["estimated_usd_upper_bound"] == expected
    assert estimate["assumed_llm_calls_upper_bound"] == 6
    assert estimate["preset"] == "general"


def test_unknown_model_returns_unavailable_estimate() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=UNKNOWN_MODEL
    )
    assert estimate is not None
    assert estimate["status"] == "unavailable"
    assert estimate["reason"] == "unknown_model_pricing"
    assert estimate["requested_judge_model"] == UNKNOWN_MODEL
    assert estimate["judge_model_for_pricing"] is None
    assert estimate["estimated_usd_upper_bound"] is None
    assert estimate["preset"] == "general"
    assert estimate["assumed_llm_calls_upper_bound"] == 6
    assert estimate["assumed_tokens_per_call"] == {"prompt": 800, "completion": 150}
    assert UNKNOWN_MODEL in estimate["note"]


def test_unknown_model_estimate_survives_json_round_trip() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=UNKNOWN_MODEL
    )
    restored = json.loads(json.dumps(estimate))
    assert restored["status"] == "unavailable"
    assert restored["reason"] == "unknown_model_pricing"
    assert restored["judge_model_for_pricing"] is None
    assert restored["estimated_usd_upper_bound"] is None


def test_explicit_argument_beats_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAI_JUDGE_MODEL", "gpt-4o")
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=UNKNOWN_MODEL
    )
    assert estimate is not None
    assert estimate["status"] == "unavailable"
    assert estimate["requested_judge_model"] == UNKNOWN_MODEL


def test_environment_model_used_without_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAI_JUDGE_MODEL", "claude-haiku-4-5")
    estimate = estimate_assessment_run_cost(_results(), preset="general")
    assert estimate is not None
    assert estimate["status"] == "available"
    assert estimate["requested_judge_model"] == "claude-haiku-4-5"
    assert estimate["judge_model_for_pricing"] == "claude-haiku-4-5"


def test_unknown_environment_model_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAI_JUDGE_MODEL", UNKNOWN_MODEL)
    estimate = estimate_assessment_run_cost(_results(), preset="general")
    assert estimate is not None
    assert estimate["status"] == "unavailable"
    assert estimate["requested_judge_model"] == UNKNOWN_MODEL


def test_default_model_used_without_argument_or_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAI_JUDGE_MODEL", raising=False)
    estimate = estimate_assessment_run_cost(_results(), preset="general")
    assert estimate is not None
    assert estimate["status"] == "available"
    assert estimate["requested_judge_model"] == "gpt-4o-mini"


def test_empty_string_argument_falls_through_to_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAI_JUDGE_MODEL", "gpt-4o")
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=""
    )
    assert estimate is not None
    assert estimate["requested_judge_model"] == "gpt-4o"


def test_empty_evaluation_returns_none() -> None:
    assert (
        estimate_assessment_run_cost(
            SimpleNamespace(items=[]), preset="general", judge_model=UNKNOWN_MODEL
        )
        is None
    )
    assert (
        estimate_assessment_run_cost(
            SimpleNamespace(), preset="general", judge_model=UNKNOWN_MODEL
        )
        is None
    )


def test_text_summary_reports_unavailable_pricing() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=UNKNOWN_MODEL
    )
    summary = _result_with_cost(estimate).format_summary()
    assert "Cost estimate: unavailable" in summary
    assert UNKNOWN_MODEL in summary
    assert "Cost estimate (upper bound)" not in summary


def test_text_summary_reports_available_pricing() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model="gpt-4o"
    )
    summary = _result_with_cost(estimate).format_summary()
    assert "Cost estimate (upper bound)" in summary
    assert "gpt-4o" in summary


def test_html_report_preserves_unavailable_state() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model=UNKNOWN_MODEL
    )
    rendered = _render_html(_result_with_cost(estimate))
    assert "Cost estimate: unavailable" in rendered
    assert UNKNOWN_MODEL in rendered


def test_html_report_shows_available_estimate() -> None:
    estimate = estimate_assessment_run_cost(
        _results(), preset="general", judge_model="gpt-4o"
    )
    rendered = _render_html(_result_with_cost(estimate))
    assert "Cost estimate (upper bound)" in rendered
