from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from power_research_agent.experiment_summary import (
    CONDITIONS,
    SummaryValidationError,
    _validate_records,
    build_summaries,
    generate_svg,
)

ROOT = Path(__file__).parents[1]


def _output_records(experiment: str) -> list[dict]:
    path = ROOT / "outputs" / f"experiment-{experiment}.json"
    return json.loads(path.read_text(encoding="utf-8"))["records"]


def test_committed_matrices_have_three_conditions_eight_episodes_two_repeats_and_48_runs() -> None:
    summaries = build_summaries(ROOT)

    assert tuple(summary.key for summary in summaries) == ("001", "002")
    for summary in summaries:
        assert summary.run_count == 48
        assert len(summary.episode_ids) == 8
        assert summary.repetitions == (1, 2)
        assert tuple(condition.mode for condition in summary.conditions) == CONDITIONS
        assert all(condition.runs == 16 for condition in summary.conditions)


def test_recomputed_scores_successes_costs_and_indexes_match_committed_evidence() -> None:
    first, second = build_summaries(ROOT)
    expected = {
        "001": {
            "stateless-truncated": (0.0, 0, 1.570628, 100.0),
            "retained-reasoning": (100.0, 16, 0.912708, 58.1),
            "retained-reasoning-compaction": (97.5, 14, 1.270406, 80.9),
        },
        "002": {
            "stateless-truncated": (0.0, 0, 0.060700, 100.0),
            "retained-reasoning": (94.375, 13, 0.039131, 64.5),
            "retained-reasoning-compaction": (93.75, 15, 0.056694, 93.4),
        },
    }

    for summary in (first, second):
        for condition in summary.conditions:
            mean_score, exact_successes, cost, cost_index = expected[summary.key][condition.mode]
            assert condition.mean_score == pytest.approx(mean_score)
            assert condition.exact_successes == exact_successes
            assert condition.total_cost_usd == pytest.approx(cost)
            assert condition.cost_index == pytest.approx(cost_index)


def test_experiment_002_retains_http_500_as_a_zero() -> None:
    failed = [
        record
        for record in _output_records("002")
        if any("500" in error for error in record["run"].get("errors", []))
    ]

    assert len(failed) == 1
    assert failed[0]["run"]["mode"] == "retained-reasoning-compaction"
    assert failed[0]["score"]["total"] == 0.0
    assert failed[0]["score"]["exact_success"] is False
    assert any("500" in error for error in failed[0]["run"]["errors"])


def test_duplicate_job_or_run_identity_is_rejected() -> None:
    records = copy.deepcopy(_output_records("001"))
    records[-1]["job_id"] = records[0]["job_id"]
    with pytest.raises(SummaryValidationError, match="duplicate job ID"):
        _validate_records(records, "001", "gpt-5.6-sol")

    records = copy.deepcopy(_output_records("001"))
    records[-1]["repeat_index"] = records[0]["repeat_index"]
    records[-1]["run"]["episode_id"] = records[0]["run"]["episode_id"]
    records[-1]["run"]["mode"] = records[0]["run"]["mode"]
    with pytest.raises(SummaryValidationError, match="duplicate run identity"):
        _validate_records(records, "001", "gpt-5.6-sol")


def test_condition_completeness_and_model_labels_are_validated() -> None:
    records = copy.deepcopy(_output_records("002"))
    records[0]["run"]["mode"] = "unregistered-condition"
    with pytest.raises(SummaryValidationError, match="unregistered condition"):
        _validate_records(records, "002", "gpt-5.6-luna")

    records = copy.deepcopy(_output_records("002"))
    records[0]["run"]["model"] = "gpt-5.6-sol"
    with pytest.raises(SummaryValidationError, match="unexpected model"):
        _validate_records(records, "002", "gpt-5.6-luna")


def test_svg_generation_is_byte_identical_and_preserves_claim_boundaries() -> None:
    first = generate_svg(build_summaries(ROOT))
    second = generate_svg(build_summaries(ROOT))

    assert first == second
    assert "Experiment 001" in first
    assert "Luna" in first
    assert "released-suite replication" in first
    assert (
        "Forced 1,000-token compaction did not satisfy its registered quality and efficiency rules."
        in first
    )
    assert "not a general agent benchmark" in first
    assert "job_id" not in first
    assert "response_id" not in first


def test_readme_image_path_resolves_to_committed_svg() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"!\[[^\]]+\]\(([^)]+)\)", readme)
    assert match is not None
    image_path = (ROOT / match.group(1)).resolve()
    assert image_path == (ROOT / "docs/assets/retained_state_experiment_summary.svg").resolve()
    assert image_path.is_file()
    assert "Experiment 001" in readme and "Experiment 002" in readme
