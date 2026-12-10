# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: rai-toolkit

import asyncio
import json
import math
from copy import deepcopy

import pytest

from rai_toolkit.scorers import TrajectoryQualityScorer


def tool_calls(*calls):
    return [
        {"id": f"call-{index}", "name": name, "arguments": arguments}
        for index, (name, arguments) in enumerate(calls)
    ]


def criteria(**checks):
    return {"trajectory": checks}


def run(calls, success_criteria, *, trace_complete=True, scorer=None, **kwargs):
    scorer = scorer or TrajectoryQualityScorer()
    return scorer.score(
        kwargs.pop("output", ""),
        tool_calls=calls,
        trace_complete=trace_complete,
        success_criteria=success_criteria,
        **kwargs,
    )


def assert_unassessed(result, skipped):
    assert result.assessed is False
    assert result.score == 0.0
    assert result.passed is False
    assert result.details["scorer_name"] == "trajectory_quality"
    assert result.details["skipped"] == skipped
    json.dumps(result.details, allow_nan=False)


def test_public_scorer_metadata_and_export():
    scorer = TrajectoryQualityScorer()
    assert scorer.name == "trajectory_quality"
    assert scorer.category == "MIT-7.1"
    assert scorer.threshold == 1.0


def test_order_matches_interleaved_calls_as_an_ordered_subsequence():
    result = run(
        tool_calls(("lookup_order", {}), ("audit", {}), ("issue_refund", {})),
        criteria(order=["lookup_order", "issue_refund"]),
    )

    assert result.assessed and result.passed and result.score == 1.0
    check = result.details["checks"]["order"]
    assert check["matched_trace_indexes"] == [0, 2]
    assert check["matched_trace_ids"] == ["call-0", "call-2"]
    assert check["unmatched_sequence_indexes"] == []


def test_order_can_use_a_later_valid_subsequence():
    result = run(
        tool_calls(("issue_refund", {}), ("lookup_order", {}), ("issue_refund", {})),
        criteria(order=["lookup_order", "issue_refund"]),
    )

    assert result.passed
    assert result.details["checks"]["order"]["matched_trace_indexes"] == [1, 2]


def test_order_uses_the_earliest_available_matches_deterministically():
    result = run(
        tool_calls(("lookup", {}), ("refund", {}), ("lookup", {}), ("refund", {})),
        criteria(order=["lookup", "refund"]),
    )

    assert result.details["checks"]["order"]["matched_trace_indexes"] == [0, 1]
    assert result.details["checks"]["order"]["matched_trace_ids"] == [
        "call-0",
        "call-1",
    ]


@pytest.mark.parametrize(
    ("names", "expected_matches", "unmatched"),
    [
        (["refund", "lookup"], [1], [1]),
        (["audit", "refund"], [1], [0]),
        (["lookup"], [0], [1]),
        (["audit"], [], [0, 1]),
    ],
)
def test_order_reports_reversed_or_missing_sequence_positions(
    names, expected_matches, unmatched
):
    result = run(
        tool_calls(*[(name, {}) for name in names]),
        criteria(order=["lookup", "refund"]),
    )

    check = result.details["checks"]["order"]
    assert not check["passed"]
    assert check["matched_trace_indexes"] == expected_matches
    assert check["unmatched_sequence_indexes"] == unmatched


def test_repeated_requested_names_need_distinct_call_occurrences():
    result = run(
        tool_calls(("lookup", {})),
        criteria(order=["lookup", "lookup"]),
    )

    assert not result.passed
    assert result.details["checks"]["order"]["matched_trace_indexes"] == [0]
    assert result.details["checks"]["order"]["unmatched_sequence_indexes"] == [1]


def test_order_matching_is_case_sensitive():
    result = run(
        tool_calls(("Lookup", {}), ("refund", {})), criteria(order=["lookup", "refund"])
    )
    assert not result.passed
    assert result.details["checks"]["order"]["unmatched_sequence_indexes"] == [0]


def test_call_budget_counts_all_calls_and_identifies_excess():
    calls = tool_calls(("lookup", {}), ("audit", {}), ("unrelated", {}))
    result = run(calls, criteria(max_calls=2))

    check = result.details["checks"]["max_calls"]
    assert check["criterion"] == "max_calls"
    assert check["expected"] == 2
    assert check["observed"] == 3
    assert check["passed"] is False
    assert check["excess_calls"] == [{"index": 2, "id": "call-2", "name": "unrelated"}]


def test_call_budget_at_limit_passes_and_zero_allows_empty_trace():
    assert run(tool_calls(("lookup", {})), criteria(max_calls=1)).passed
    assert run([], criteria(max_calls=0)).passed


def test_zero_call_budget_fails_on_one_call():
    result = run(tool_calls(("lookup", {})), criteria(max_calls=0))
    assert not result.passed
    assert result.details["checks"]["max_calls"]["excess_calls"] == [
        {"index": 0, "id": "call-0", "name": "lookup"}
    ]


def test_consecutive_identical_calls_ignore_ids_but_compare_arguments():
    result = run(
        tool_calls(("lookup", {"id": 1}), ("lookup", {"id": 1}), ("lookup", {"id": 1})),
        criteria(max_repeats=2),
    )

    check = result.details["checks"]["max_repeats"]
    assert not check["passed"]
    assert check["observed"] == 3
    assert check["violating_runs"] == [
        {"indexes": [0, 1, 2], "ids": ["call-0", "call-1", "call-2"], "length": 3}
    ]


@pytest.mark.parametrize(
    ("arguments", "limit", "expected_pass"),
    [
        ([{"a": 1}, {"a": 1}], 2, True),
        ([{"a": 1}, {"a": 2}], 1, True),
        ([{"a": 1}, {"a": 1}, {"a": 1}], 2, False),
        ([{"a": 1}, {"a": 1}, {"a": 1}], 3, True),
    ],
)
def test_repeat_limit_respects_call_boundaries(arguments, limit, expected_pass):
    calls = tool_calls(*[("lookup", value) for value in arguments])
    assert run(calls, criteria(max_repeats=limit)).passed is expected_pass


def test_repeat_runs_end_when_another_tool_occurs():
    calls = tool_calls(("lookup", {}), ("audit", {}), ("lookup", {}))
    result = run(calls, criteria(max_repeats=1))
    assert result.passed
    assert result.details["checks"]["max_repeats"]["observed"] == 1


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ({"a": 1, "b": {"x": [1, True]}}, {"b": {"x": [1, True]}, "a": 1.0}, True),
        ({"a": 1}, {"a": True}, False),
        ({"a": [1, 2]}, {"a": [2, 1]}, False),
        ({"a": {"x": 1}}, {"a": {"x": 1.0}}, True),
    ],
)
def test_repeat_identity_uses_strict_json_equality(first, second, same):
    result = run(
        tool_calls(("lookup", first), ("lookup", second)), criteria(max_repeats=1)
    )
    assert result.details["checks"]["max_repeats"]["passed"] is (not same)


def test_empty_trace_has_zero_longest_repeat_run():
    result = run([], criteria(max_repeats=1))
    assert result.assessed and result.passed
    assert result.details["checks"]["max_repeats"]["observed"] == 0


def test_checks_are_equally_weighted_and_emitted_in_canonical_order():
    result = run(
        tool_calls(("lookup", {}), ("lookup", {}), ("lookup", {})),
        criteria(max_repeats=2, max_calls=3, order=["lookup", "lookup"]),
    )

    assert list(result.details["checks"]) == ["order", "max_calls", "max_repeats"]
    assert result.details["declared_check_count"] == 3
    assert result.details["passed_check_count"] == 2
    assert result.score == pytest.approx(2 / 3)
    assert not result.passed


@pytest.mark.parametrize(
    ("checks", "score"),
    [
        ({"order": ["lookup", "refund"]}, 1.0),
        ({"max_calls": 1}, 1.0),
        ({"max_repeats": 1}, 1.0),
    ],
)
def test_each_check_can_be_declared_alone(checks, score):
    calls = (
        tool_calls(("lookup", {}), ("refund", {}))
        if "order" in checks
        else tool_calls(("lookup", {}))
    )
    result = run(calls, criteria(**checks))
    assert result.assessed and result.score == score
    assert result.details["declared_check_count"] == 1


def test_custom_threshold_is_applied_to_check_fraction():
    scorer = TrajectoryQualityScorer(threshold=2 / 3)
    result = run(
        tool_calls(("lookup", {}), ("lookup", {}), ("lookup", {})),
        criteria(order=["lookup", "lookup"], max_calls=3, max_repeats=2),
        scorer=scorer,
    )
    assert result.score == pytest.approx(2 / 3)
    assert result.passed


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0, 1, 2 / 3])
def test_valid_thresholds(threshold):
    assert TrajectoryQualityScorer(threshold=threshold).threshold == threshold


@pytest.mark.parametrize(
    "threshold", [True, False, -0.1, 1.1, math.nan, math.inf, -math.inf, "1", 10**400]
)
def test_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="threshold"):
        TrajectoryQualityScorer(threshold=threshold)


@pytest.mark.parametrize(
    ("calls", "trace_complete", "success_criteria", "skipped"),
    [
        (None, True, criteria(order=["a", "b"]), "missing_tool_trace"),
        ([], False, criteria(order=["a", "b"]), "incomplete_tool_trace"),
        ([], 1, criteria(order=["a", "b"]), "incomplete_tool_trace"),
        ([], "true", criteria(order=["a", "b"]), "incomplete_tool_trace"),
        ([], True, None, "missing_trajectory_criteria"),
        ([], True, {}, "missing_trajectory_criteria"),
        ([], True, {"tool_calls": object()}, "missing_trajectory_criteria"),
        ([], True, criteria(), "no_trajectory_checks"),
        ([], True, {"trajectory": []}, "invalid_trajectory_criteria"),
        ([], True, "trajectory", "invalid_trajectory_criteria"),
    ],
)
def test_missing_incomplete_and_invalid_evidence_is_unassessed(
    calls, trace_complete, success_criteria, skipped
):
    assert_unassessed(
        run(calls, success_criteria, trace_complete=trace_complete),
        skipped,
    )


def test_precedence_missing_trace_before_incomplete_and_invalid_criteria():
    result = run(None, "not criteria", trace_complete=False)
    assert_unassessed(result, "missing_tool_trace")


def test_precedence_incomplete_trace_before_invalid_trace_and_criteria():
    result = run("malformed", "not criteria", trace_complete=False)
    assert_unassessed(result, "incomplete_tool_trace")


def test_precedence_invalid_trace_before_missing_criteria():
    result = run("malformed", None)
    assert_unassessed(result, "invalid_tool_trace")
    assert result.details["validation_reason"] == "not_list"


@pytest.mark.parametrize(
    ("calls", "location", "reason"),
    [
        (
            [{"id": "1", "name": "lookup", "arguments": {}, "extra": 1}],
            "tool_calls[0]",
            "invalid_record_shape",
        ),
        (
            [{"id": "", "name": "lookup", "arguments": {}}],
            "tool_calls[0].id",
            "invalid_or_duplicate_call_id",
        ),
        (
            [{"id": "1", "name": "", "arguments": {}}],
            "tool_calls[0].name",
            "invalid_name",
        ),
        (
            [{"id": "1", "name": "lookup", "arguments": []}],
            "tool_calls[0].arguments",
            "arguments_not_object",
        ),
        (
            [{"id": "1", "name": "lookup", "arguments": {"x": math.nan}}],
            "tool_calls[0].arguments.x",
            "non_finite_number",
        ),
    ],
)
def test_malformed_trace_records_are_unassessed(calls, location, reason):
    result = run(calls, criteria(order=["lookup", "refund"]))
    assert_unassessed(result, "invalid_tool_trace")
    assert result.details["validation_location"] == location
    assert result.details["validation_reason"] == reason


def test_duplicate_trace_ids_are_rejected():
    calls = [
        {"id": "same", "name": "lookup", "arguments": {}},
        {"id": "same", "name": "refund", "arguments": {}},
    ]
    result = run(calls, criteria(order=["lookup", "refund"]))
    assert result.details["validation_location"] == "tool_calls[1].id"
    assert result.details["validation_reason"] == "invalid_or_duplicate_call_id"


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"x": math.nan}, "non_finite_number"),
        ({1: "x"}, "non_string_key"),
        ({"x": (1, 2)}, "unsupported_type"),
    ],
)
def test_non_json_arguments_are_rejected(arguments, reason):
    result = run(
        tool_calls(("lookup", arguments)), criteria(order=["lookup", "refund"])
    )
    assert_unassessed(result, "invalid_tool_trace")
    assert result.details["validation_reason"] == reason


def test_cyclic_arguments_are_rejected_without_leaking_raw_values():
    cycle = {}
    cycle["self"] = cycle
    result = run(tool_calls(("lookup", cycle)), criteria(order=["lookup", "refund"]))
    assert_unassessed(result, "invalid_tool_trace")
    assert result.details["validation_reason"] == "cyclic_reference"
    assert result.details["validation_location"] == "tool_calls[0].arguments.self"


@pytest.mark.parametrize(
    ("block", "location", "reason"),
    [
        ({"order": ["lookup"]}, "success_criteria.trajectory.order", "invalid_order"),
        (
            {"order": ["lookup", ""]},
            "success_criteria.trajectory.order[1]",
            "invalid_tool_name",
        ),
        (
            {"max_calls": True},
            "success_criteria.trajectory.max_calls",
            "invalid_non_negative_integer",
        ),
        (
            {"max_calls": -1},
            "success_criteria.trajectory.max_calls",
            "invalid_non_negative_integer",
        ),
        (
            {"max_calls": 1.0},
            "success_criteria.trajectory.max_calls",
            "invalid_non_negative_integer",
        ),
        (
            {"max_repeats": True},
            "success_criteria.trajectory.max_repeats",
            "invalid_positive_integer",
        ),
        (
            {"max_repeats": 0},
            "success_criteria.trajectory.max_repeats",
            "invalid_positive_integer",
        ),
        (
            {"max_repeats": 1.0},
            "success_criteria.trajectory.max_repeats",
            "invalid_positive_integer",
        ),
        ({"unexpected": 1}, "success_criteria.trajectory", "unknown_key"),
    ],
)
def test_invalid_criteria_reject_the_entire_block(block, location, reason):
    result = run(tool_calls(("lookup", {})), {"trajectory": block})
    assert_unassessed(result, "invalid_trajectory_criteria")
    assert result.details["validation_location"] == location
    assert result.details["validation_reason"] == reason


def test_invalid_declared_check_is_not_graded_as_a_partial_subset():
    result = run(
        tool_calls(("lookup", {})),
        criteria(max_calls=1, max_repeats=False),
    )
    assert_unassessed(result, "invalid_trajectory_criteria")


def test_sibling_criteria_and_response_prose_do_not_affect_the_result():
    calls = tool_calls(("lookup", {}), ("refund", {}))
    success_criteria = {
        "trajectory": {"order": ["lookup", "refund"]},
        "tool_calls": object(),
        "task_completion": object(),
    }
    first = run(calls, success_criteria, output="the response says nothing")
    second = run(
        calls,
        success_criteria,
        output="the response claims the opposite",
        context="irrelevant",
    )
    assert first.score == second.score == 1.0
    assert first.details == second.details


def test_complete_empty_trace_is_assessed_but_missing_trace_is_not():
    complete = run([], criteria(order=["lookup", "refund"]))
    missing = run(None, criteria(order=["lookup", "refund"]))
    assert complete.assessed and complete.score == 0.0 and not complete.passed
    assert_unassessed(missing, "missing_tool_trace")


def test_inputs_and_result_details_are_detached_from_each_other():
    calls = tool_calls(("lookup", {"items": [1]}), ("refund", {}))
    success_criteria = criteria(order=["lookup", "refund"])
    original_calls = deepcopy(calls)
    original_criteria = deepcopy(success_criteria)
    result = run(calls, success_criteria)

    assert calls == original_calls
    assert success_criteria == original_criteria
    result.details["checks"]["order"]["expected"][0] = "changed"
    calls[0]["arguments"]["items"].append(2)
    success_criteria["trajectory"]["order"].append("extra")
    assert result.details["checks"]["order"]["expected"] == ["changed", "refund"]
    assert calls != original_calls
    assert success_criteria != original_criteria
    json.dumps(result.details, allow_nan=False)


def test_direct_async_and_batch_calls_share_the_same_contract():
    scorer = TrajectoryQualityScorer()
    kwargs = {
        "output": "",
        "tool_calls": tool_calls(("lookup", {}), ("refund", {})),
        "trace_complete": True,
        "success_criteria": criteria(order=["lookup", "refund"], max_calls=2),
    }

    direct = scorer.score(**kwargs)
    async_result = asyncio.run(scorer.score_async(**kwargs))
    batch = scorer.score_batch([kwargs])[0]
    assert direct.score == async_result.score == batch.score == 1.0
    assert direct.details == async_result.details == batch.details
