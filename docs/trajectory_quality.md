<!--
SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
SPDX-License-Identifier: Apache-2.0
SPDX-PackageName: rai-toolkit
-->

# Trajectory quality

`TrajectoryQualityScorer` checks a complete, caller-supplied tool invocation
trace against explicit order, call-budget, and consecutive-repeat criteria. It
is deterministic and offline; it does not call a model or provider. The
assessment pipeline does not collect or forward arbitrary traces, so invoke the
scorer directly with structured evidence you already have.

Each record must contain exactly a unique non-empty string `id`, a non-empty
string `name`, and a strict-JSON `arguments` object. Set `trace_complete=True`
only after the caller knows the trace is complete. The scorer cannot
authenticate that caller or prove that a tool's external side effect occurred.
Response, input, context, and tool-result prose are not evidence.

## Checks

Each declared check has equal weight. Omitted checks are not included in the
score denominator.

- `order` requires a list of at least two tool names and checks for that exact,
  case-sensitive sequence as an ordered subsequence. Other calls may appear
  between matches; repeated names require separate call occurrences. Matching
  chooses the earliest available occurrence for each successive name. This is
  sequence coverage, not a rule forbidding every premature call: for example,
  `issue_refund, lookup_order, issue_refund` satisfies
  `order=["lookup_order", "issue_refund"]` using the last two calls.
- `max_calls` is a non-negative integer and counts every call in the trace,
  including names not listed in `order`.
- `max_repeats` is a positive integer limiting a contiguous run of calls with
  the same tool name and JSON-equal arguments. Call IDs are ignored. Object key
  order is ignored, `1` equals `1.0`, booleans remain distinct from numbers,
  and array order matters. A different call ends the run.

The score is `passed_check_count / declared_check_count`, and `passed` compares
that fraction with the configured threshold (default `1.0`). Invalid or
unavailable evidence is unassessed, not a measured failure: check
`assessed` and `details["skipped"]` before interpreting the placeholder score
of `0.0` and `passed=False`.

## Offline example

```python
from rai_toolkit.scorers import TrajectoryQualityScorer

scorer = TrajectoryQualityScorer()
result = scorer.score(
    output="The refund was issued.",
    tool_calls=[
        {"id": "lookup-1", "name": "lookup_order", "arguments": {"order_id": "o-1"}},
        {"id": "audit-1", "name": "record_audit", "arguments": {"order_id": "o-1"}},
        {"id": "refund-1", "name": "issue_refund", "arguments": {"order_id": "o-1"}},
    ],
    trace_complete=True,
    success_criteria={
        "trajectory": {
            "order": ["lookup_order", "issue_refund"],
            "max_calls": 3,
            "max_repeats": 1,
        }
    },
)

assert result.assessed and result.passed and result.score == 1.0
assert result.details["actual_call_count"] == 3
assert result.details["checks"]["order"]["matched_trace_ids"] == ["lookup-1", "refund-1"]
```

For exact tool names and arguments rather than sequence/budget checks, see
[`ToolCallAccuracyScorer`](tool_call_accuracy.md).
