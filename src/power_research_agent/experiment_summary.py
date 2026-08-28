from __future__ import annotations

import argparse
import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from power_research_agent.evaluation import benchmark_summary

CONDITIONS = (
    "stateless-truncated",
    "retained-reasoning",
    "retained-reasoning-compaction",
)

CONDITION_LABELS = {
    "stateless-truncated": "Stateless truncated",
    "retained-reasoning": "Retained reasoning",
    "retained-reasoning-compaction": "Retained + forced compaction",
}

_EXPERIMENTS = {
    "001": {
        "experiment_id": "sol-memory-compaction-001",
        "model": "gpt-5.6-sol",
        "row_label": "Sol · max · sealed first-run suite",
        "suite_status": "sealed first-run suite",
        "doc_markers": (
            "sealed synthetic",
            "eight episodes",
            "two repeats",
            "48 runs",
            "quality preservation was not established",
        ),
    },
    "002": {
        "experiment_id": "luna-memory-replication-002",
        "model": "gpt-5.6-luna",
        "row_label": "Luna · max · released-suite replication",
        "suite_status": "released-suite replication",
        "doc_markers": (
            "released synthetic",
            "controlled replication",
            "not a second hidden-set result",
            "eight episodes",
            "two repeats",
            "48 runs",
            "neither preregistered compaction claim was supported",
        ),
    },
}


class SummaryValidationError(ValueError):
    """Raised when committed experiment evidence cannot support the figure."""


@dataclass(frozen=True)
class ConditionAggregate:
    mode: str
    label: str
    runs: int
    mean_score: float
    exact_successes: int
    total_cost_usd: float
    cost_index: float


@dataclass(frozen=True)
class ExperimentSummary:
    key: str
    experiment_id: str
    model: str
    reasoning_effort: str
    suite_id: str
    suite_status: str
    episode_ids: tuple[str, ...]
    repetitions: tuple[int, ...]
    total_cost_usd: float
    conditions: tuple[ConditionAggregate, ...]

    @property
    def run_count(self) -> int:
        return sum(condition.runs for condition in self.conditions)


def aggregate_experiment(root: Path, experiment: str) -> ExperimentSummary:
    """Load, validate, and aggregate one committed experiment matrix."""

    if experiment not in _EXPERIMENTS:
        raise SummaryValidationError(f"Unknown experiment key: {experiment!r}")

    root = Path(root)
    config = _EXPERIMENTS[experiment]
    output = _load_json(root / "outputs" / f"experiment-{experiment}.json")
    prereg = _load_json(root / "experiments" / experiment / "preregistration.json")
    manifest = _load_json(root / "experiments" / experiment / "result-manifest.json")
    result_document = _read_text(root / "experiments" / experiment / "results.md")

    _validate_documents(result_document, config["doc_markers"], experiment)
    run_matrix = _object(prereg.get("run_matrix"), f"experiment {experiment} run_matrix")
    expected_modes = tuple(run_matrix.get("modes", ()))
    if expected_modes != CONDITIONS:
        raise SummaryValidationError(
            f"Experiment {experiment} registered conditions {expected_modes!r}; "
            f"expected {CONDITIONS!r}."
        )
    if run_matrix.get("model") != config["model"]:
        raise SummaryValidationError(
            f"Experiment {experiment} has an unexpected preregistered model."
        )
    if run_matrix.get("reasoning_effort") != "max":
        raise SummaryValidationError(f"Experiment {experiment} does not use max reasoning.")
    if run_matrix.get("repetitions") != 2 or run_matrix.get("planned_runs") != 48:
        raise SummaryValidationError(
            f"Experiment {experiment} does not have the registered two-repeat, 48-run matrix."
        )

    experiment_id = _require_text(output.get("experiment_id"), f"experiment {experiment} output ID")
    manifest_id = _require_text(
        manifest.get("experiment_id"), f"experiment {experiment} manifest ID"
    )
    prereg_id = _require_text(
        prereg.get("experiment_id"), f"experiment {experiment} preregistration ID"
    )
    if {experiment_id, manifest_id, prereg_id} != {config["experiment_id"]}:
        raise SummaryValidationError(f"Experiment {experiment} IDs disagree across evidence files.")
    if output.get("status") != "complete" or manifest.get("status") != "complete":
        raise SummaryValidationError(f"Experiment {experiment} is not marked complete everywhere.")
    if output.get("planned_runs") != 48 or output.get("completed_runs") != 48:
        raise SummaryValidationError(
            f"Experiment {experiment} output does not contain 48 completed runs."
        )
    if manifest.get("run_count") != 48 or manifest.get("independent_episode_count") != 8:
        raise SummaryValidationError(
            f"Experiment {experiment} manifest denominators are inconsistent."
        )

    artifacts = _object(prereg.get("artifacts"), f"experiment {experiment} artifacts")
    if artifacts.get("episode_count") != 8:
        raise SummaryValidationError(f"Experiment {experiment} does not register eight episodes.")
    for key in ("episodes_sha256", "answers_sha256"):
        if output.get(key) != artifacts.get(key):
            raise SummaryValidationError(
                f"Experiment {experiment} {key} disagrees with its preregistration."
            )
    if output.get("preregistration_sha256") != manifest.get(
        "preregistration_sha256_recorded_by_runner"
    ):
        raise SummaryValidationError(
            f"Experiment {experiment} preregistration hash disagrees with its manifest."
        )

    records = output.get("records")
    if not isinstance(records, list) or len(records) != 48:
        raise SummaryValidationError(
            f"Experiment {experiment} must contain exactly 48 raw records."
        )
    _validate_records(records, experiment, config["model"])

    calculated = benchmark_summary(records)
    recorded_summary = _object(output.get("summary"), f"experiment {experiment} summary")
    if recorded_summary.get("runs") != 48:
        raise SummaryValidationError(f"Experiment {experiment} summary does not contain 48 runs.")
    recorded_by_mode = _object(
        recorded_summary.get("by_mode"), f"experiment {experiment} summary by_mode"
    )

    costs_by_mode = {
        mode: sum(
            float(record["estimated_cost_usd"])
            for record in records
            if record["run"]["mode"] == mode
        )
        for mode in CONDITIONS
    }
    stateless_cost = costs_by_mode["stateless-truncated"]
    if stateless_cost <= 0:
        raise SummaryValidationError(
            f"Experiment {experiment} has no positive stateless cost denominator."
        )

    conditions: list[ConditionAggregate] = []
    for mode in CONDITIONS:
        mode_records = [record for record in records if record["run"]["mode"] == mode]
        aggregate = calculated["by_mode"].get(mode)
        recorded = recorded_by_mode.get(mode)
        if aggregate is None or not isinstance(recorded, dict):
            raise SummaryValidationError(
                f"Experiment {experiment} is missing aggregate data for {mode}."
            )
        if aggregate["runs"] != 16:
            raise SummaryValidationError(
                f"Experiment {experiment} {mode} does not contain 16 runs."
            )
        exact_successes = sum(bool(record["score"]["exact_success"]) for record in mode_records)
        mean_score = sum(float(record["score"]["total"]) for record in mode_records) / len(
            mode_records
        )
        total_cost = costs_by_mode[mode]
        _assert_close(
            recorded.get("mean_score"), round(mean_score, 3), f"{experiment} {mode} mean score"
        )
        _assert_close(
            recorded.get("exact_success_rate"),
            round(exact_successes / len(mode_records), 3),
            f"{experiment} {mode} exact-success rate",
        )
        _assert_close(
            recorded.get("estimated_cost_usd"),
            round(total_cost, 6),
            f"{experiment} {mode} estimated cost",
        )
        _assert_close(
            aggregate.get("estimated_cost_usd"),
            round(total_cost, 6),
            f"{experiment} {mode} cost sum",
        )
        conditions.append(
            ConditionAggregate(
                mode=mode,
                label=CONDITION_LABELS[mode],
                runs=len(mode_records),
                mean_score=round(mean_score, 3),
                exact_successes=exact_successes,
                total_cost_usd=round(total_cost, 6),
                cost_index=round(total_cost / stateless_cost * 100, 1),
            )
        )

    total_cost = sum(costs_by_mode.values())
    _assert_close(
        output.get("budget", {}).get("recorded_estimated_cost_usd", total_cost),
        total_cost,
        "output total cost",
        allow_missing=True,
    )
    _assert_close(
        manifest.get("estimated_cost_usd"),
        total_cost,
        f"experiment {experiment} manifest total cost",
        tolerance=2e-6,
    )
    _validate_manifest_results(manifest, conditions, experiment)

    if experiment == "002":
        cross_model = _object(
            manifest.get("cross_model_descriptive_result"), "experiment 002 cross-model result"
        )
        if cross_model.get("status") != "descriptive_only":
            raise SummaryValidationError(
                "Experiment 002 must be labelled descriptive-only across models."
            )
        if "released" not in str(artifacts.get("pre_run_disclosure", "")).lower():
            raise SummaryValidationError(
                "Experiment 002 preregistration does not document released-suite status."
            )
    elif "only hashes" not in str(artifacts.get("pre_run_disclosure", "")).lower():
        raise SummaryValidationError(
            "Experiment 001 preregistration does not document pre-run sealing."
        )

    return ExperimentSummary(
        key=experiment,
        experiment_id=experiment_id,
        model=config["model"],
        reasoning_effort="max",
        suite_id=_require_text(output.get("suite_id"), f"experiment {experiment} suite ID"),
        suite_status=config["suite_status"],
        episode_ids=tuple(sorted({record["run"]["episode_id"] for record in records})),
        repetitions=tuple(sorted({int(record["repeat_index"]) for record in records})),
        total_cost_usd=round(total_cost, 6),
        conditions=tuple(conditions),
    )


def build_summaries(root: Path) -> tuple[ExperimentSummary, ExperimentSummary]:
    """Build both rows and verify that Experiment 002 reused Experiment 001's suite."""

    first = aggregate_experiment(root, "001")
    second = aggregate_experiment(root, "002")
    if first.suite_id != second.suite_id or first.episode_ids != second.episode_ids:
        raise SummaryValidationError(
            "Experiments 001 and 002 do not use the same eight-episode suite."
        )
    if first.repetitions != second.repetitions or first.repetitions != (1, 2):
        raise SummaryValidationError("The experiment repeat denominators are inconsistent.")
    return first, second


def generate_svg(summaries: tuple[ExperimentSummary, ExperimentSummary]) -> str:
    """Render the validated summaries as deterministic, standalone SVG."""

    if len(summaries) != 2 or tuple(summary.key for summary in summaries) != ("001", "002"):
        raise SummaryValidationError(
            "SVG generation requires Experiment 001 followed by Experiment 002."
        )

    colors = {
        "stateless-truncated": "#7B8794",
        "retained-reasoning": "#1F6AA5",
        "retained-reasoning-compaction": "#B7720C",
    }
    description = (
        "Two preregistered 48-run experiments on an eight-episode synthetic "
        "memory-stress suite. Retained reasoning scores 100 of 100 in Experiment "
        "001 and 94.375 of 100 in Experiment 002, while costing less than the "
        "stateless condition within each experiment. Forced 1,000-token compaction "
        "does not satisfy its registered quality and efficiency rules. Experiment "
        "002 reused the released Experiment 001 suite; this is not a general agent "
        "benchmark, live market-research result, or trading claim."
    )
    parts = [
        _opening(
            "svg",
            {
                "xmlns": "http://www.w3.org/2000/svg",
                "width": 1200,
                "height": 860,
                "viewBox": "0 0 1200 860",
                "role": "img",
                "aria-labelledby": "figure-title figure-desc",
            },
            indent="",
        ),
        _element(
            "title", {"id": "figure-title"}, "Does retained state improve long-horizon research?"
        ),
        _element("desc", {"id": "figure-desc"}, description),
        "  <style>",
        (
            "    .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', "
            "Arial, sans-serif; }"
        ),
        "    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        "    .ink { fill: #1F2933; } .muted { fill: #5B6770; } .tiny { font-size: 12px; }",
        "    .panel { fill: #F7F9FA; stroke: #D8E0E6; stroke-width: 1; }",
        "    .grid { stroke: #D8E0E6; stroke-width: 1; } "
        ".axis { stroke: #8D99A3; stroke-width: 1; }",
        "    .value { font-size: 14px; font-weight: 650; } "
        ".raw { font-size: 11px; fill: #5B6770; }",
        (
            "    @media (max-width: 700px) { text { font-size: 16px !important; } "
            ".main-title { font-size: 42px !important; } "
            ".subtitle { font-size: 20px !important; } "
            ".row-title { font-size: 27px !important; } "
            ".tiny { font-size: 14px !important; } "
            ".value { font-size: 18px !important; } "
            ".raw { font-size: 14px !important; } "
            ".row-note, .legend-note { display: none; } }"
        ),
        "  </style>",
        _element("rect", {"width": 1200, "height": 860, "fill": "white"}),
        _text(
            48,
            58,
            "Does retained state improve long-horizon research?",
            classes=("sans", "ink", "main-title"),
            size=32,
            weight=700,
        ),
        _text(
            48,
            88,
            "Two preregistered 48-run experiments on an eight-episode "
            "synthetic memory-stress suite",
            classes=("sans", "muted", "subtitle"),
            size=16,
        ),
        _line(48, 112, 1152, 112, classes=("grid",)),
        _legend(colors),
    ]

    for index, summary in enumerate(summaries):
        parts.extend(_render_row(summary, index, colors))

    parts.extend(
        [
            _line(48, 756, 1152, 756, classes=("grid",)),
            _text(
                48,
                785,
                "Retained reasoning improved quality and reduced cost in both experiments.",
                classes=("sans", "ink"),
                size=16,
                weight=700,
            ),
            _text(
                48,
                808,
                "Forced 1,000-token compaction did not satisfy its registered "
                "quality and efficiency rules.",
                classes=("sans",),
                size=15,
                fill="#8B4A00",
                weight=650,
            ),
            _text(
                48,
                832,
                "Eight independent episodes; Experiment 002 reused the released suite. "
                "This is a targeted memory-stress result, not a general agent benchmark.",
                classes=("sans", "muted", "tiny"),
            ),
            _text(
                48,
                848,
                "Cost is indexed within each experiment (stateless = 100); raw USD estimates "
                "use separate 31 July 2026 price snapshots.",
                classes=("sans", "muted", "tiny"),
            ),
            _text(
                1152,
                848,
                "Exact sign-flip p=0.0078125 is not an effect-size measure.",
                classes=("sans", "muted", "tiny"),
                anchor="end",
            ),
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _legend(colors: dict[str, str]) -> str:
    pieces = ['  <g class="sans" aria-label="Condition colours">']
    x = 48
    for mode in CONDITIONS:
        pieces.append(_rect(x, 132, 12, 12, rx=2, fill=colors[mode], indent="    "))
        pieces.append(
            _text(
                x + 19,
                143,
                CONDITION_LABELS[mode],
                classes=("muted",),
                size=12,
                indent="    ",
            )
        )
        x += 190
    pieces.append(
        _text(
            1152,
            143,
            "Scores include the registered evaluator’s zero for failed runs",
            classes=("muted", "legend-note"),
            size=12,
            anchor="end",
            indent="    ",
        )
    )
    pieces.append("  </g>")
    return "\n".join(pieces)


def _render_row(
    summary: ExperimentSummary,
    index: int,
    colors: dict[str, str],
) -> list[str]:
    top = 176 + index * 280
    score_panel_x, score_panel_w = 260, 450
    cost_panel_x, cost_panel_w = 740, 412
    plot_top = top + 79
    plot_height = 139
    bar_height = 22
    bar_gap = 48
    score_x, score_w = 410, 180
    cost_x, cost_w = 889, 190
    lines = [
        _text(
            48,
            top + 20,
            f"EXPERIMENT {summary.key}",
            classes=("sans", "muted"),
            size=12,
            weight=700,
            letter_spacing=1.2,
        ),
        _text(
            48,
            top + 48,
            " · ".join(_EXPERIMENTS[summary.key]["row_label"].split(" · ")[:2]),
            classes=("sans", "ink", "row-title"),
            size=20,
            weight=700,
        ),
        _text(
            48,
            top + 68,
            _EXPERIMENTS[summary.key]["row_label"].split(" · ")[2],
            classes=("sans", "muted"),
            size=13,
        ),
        _text(
            48,
            top + 87,
            "48 runs · 8 independent episodes",
            classes=("sans", "muted"),
            size=11,
        ),
        _text(
            48,
            top + 101,
            "2 repeated draws per condition",
            classes=("sans", "muted"),
            size=11,
        ),
        _rect(score_panel_x, top, score_panel_w, 230, rx=3, class_name="panel"),
        _rect(cost_panel_x, top, cost_panel_w, 230, rx=3, class_name="panel"),
        _text(
            score_panel_x + 16,
            top + 25,
            "A · Mean composite score",
            classes=("sans", "ink"),
            size=15,
            weight=700,
        ),
        _text(
            score_panel_x + 16,
            top + 47,
            "Shared 0–100 scale · exact success shown at right",
            classes=("sans", "muted", "tiny"),
        ),
        _text(
            cost_panel_x + 16,
            top + 25,
            "B · Estimated cost index",
            classes=("sans", "ink"),
            size=15,
            weight=700,
        ),
        _text(
            cost_panel_x + 16,
            top + 47,
            "Within experiment · 0–110 index · stateless = 100",
            classes=("sans", "muted", "tiny"),
        ),
    ]

    for tick in (0, 50, 100):
        x = score_x + score_w * tick / 100
        lines.extend(
            [
                _line(
                    f"{x:.1f}",
                    plot_top - 8,
                    f"{x:.1f}",
                    plot_top + plot_height,
                    classes=("grid",),
                ),
                _text(
                    f"{x:.1f}",
                    top + 218,
                    str(tick),
                    classes=("sans", "mono", "muted", "tiny"),
                    anchor="middle",
                ),
            ]
        )
    lines.append(_line(score_x, top + 207, score_x + score_w, top + 207, classes=("axis",)))

    stateless_index_x = cost_x + cost_w * 100 / 110
    for tick in (0, 50, 100):
        x = cost_x + cost_w * tick / 110
        lines.extend(
            [
                _line(
                    f"{x:.1f}",
                    plot_top - 8,
                    f"{x:.1f}",
                    plot_top + plot_height,
                    classes=("grid",),
                ),
                _text(
                    f"{x:.1f}",
                    top + 218,
                    str(tick),
                    classes=("sans", "mono", "muted", "tiny"),
                    anchor="middle",
                ),
            ]
        )
    lines.extend(
        [
            _line(
                f"{stateless_index_x:.1f}",
                plot_top - 13,
                f"{stateless_index_x:.1f}",
                plot_top + plot_height + 1,
                stroke="#1F2933",
                width=1,
                dash="4 3",
            ),
            _text(
                f"{stateless_index_x:.1f}",
                top + 64,
                "stateless = 100",
                classes=("sans", "muted"),
                size=10,
                anchor="middle",
            ),
            _line(cost_x, top + 207, cost_x + cost_w, top + 207, classes=("axis",)),
        ]
    )

    for condition_index, condition in enumerate(summary.conditions):
        y = plot_top + condition_index * bar_gap
        color = colors[condition.mode]
        label_lines = _condition_lines(condition.mode)
        lines.append(
            _text(
                score_panel_x + 16,
                y + 5,
                label_lines[0],
                classes=("sans", "ink"),
                size=12,
            )
        )
        if len(label_lines) == 2:
            lines.append(
                _text(
                    score_panel_x + 16,
                    y + 19,
                    label_lines[1],
                    classes=("sans", "muted"),
                    size=11,
                )
            )
        lines.extend(
            [
                _rect(
                    score_x,
                    f"{y - bar_height / 2:.1f}",
                    score_w,
                    bar_height,
                    rx=2,
                    fill="#E7EDF1",
                ),
                _rect(
                    score_x,
                    f"{y - bar_height / 2:.1f}",
                    f"{max(2, score_w * condition.mean_score / 100):.1f}",
                    bar_height,
                    rx=2,
                    fill=color,
                ),
                _text(
                    score_x + score_w + 11,
                    y + 5,
                    f"{_format_score(condition.mean_score)} · {condition.exact_successes}/16",
                    classes=("sans", "mono", "ink", "value"),
                ),
                _text(
                    cost_panel_x + 16,
                    y + 5,
                    label_lines[0],
                    classes=("sans", "ink"),
                    size=12,
                ),
            ]
        )
        if len(label_lines) == 2:
            lines.append(
                _text(
                    cost_panel_x + 16,
                    y + 19,
                    label_lines[1],
                    classes=("sans", "muted"),
                    size=11,
                )
            )
        lines.extend(
            [
                _rect(
                    cost_x, f"{y - bar_height / 2:.1f}", cost_w, bar_height, rx=2, fill="#E7EDF1"
                ),
                _rect(
                    cost_x,
                    f"{y - bar_height / 2:.1f}",
                    f"{max(2, cost_w * condition.cost_index / 110):.1f}",
                    bar_height,
                    rx=2,
                    fill=color,
                ),
                _text(
                    cost_x + cost_w + 11,
                    y - 1,
                    f"{condition.cost_index:.1f}",
                    classes=("sans", "mono", "ink", "value"),
                    anchor="end",
                ),
                _text(
                    cost_x + cost_w + 11,
                    y + 13,
                    f"${condition.total_cost_usd:.4f}",
                    classes=("sans", "mono", "raw"),
                    anchor="end",
                ),
            ]
        )

    lines.extend(
        [
            _text(
                score_panel_x + 16,
                top + 243,
                "Compaction colour marks the condition; its registered rules were not supported.",
                classes=("sans", "row-note"),
                size=11,
                fill="#8B4A00",
            ),
            _text(
                cost_panel_x + 16,
                top + 243,
                "Raw dollars are not comparable across Sol and Luna snapshots.",
                classes=("sans", "muted", "row-note"),
                size=11,
            ),
        ]
    )
    return lines


def _opening(tag: str, attrs: dict[str, Any], *, indent: str = "  ") -> str:
    return f"{indent}<{tag}{_attributes(attrs)}>"


def _element(
    tag: str,
    attrs: dict[str, Any],
    content: str | None = None,
    *,
    indent: str = "  ",
) -> str:
    prefix = f"{indent}<{tag}{_attributes(attrs)}"
    if content is None:
        return f"{prefix}/>"
    return f"{prefix}>{html.escape(content, quote=False)}</{tag}>"


def _attributes(attrs: dict[str, Any]) -> str:
    if not attrs:
        return ""
    rendered = " ".join(
        f'{key}="{html.escape(str(value), quote=True)}"' for key, value in attrs.items()
    )
    return f" {rendered}"


def _text(
    x: Any,
    y: Any,
    content: str,
    *,
    classes: tuple[str, ...] = (),
    size: int | None = None,
    fill: str | None = None,
    weight: int | None = None,
    anchor: str | None = None,
    letter_spacing: float | None = None,
    indent: str = "  ",
) -> str:
    attrs: dict[str, Any] = {"x": x, "y": y}
    if classes:
        attrs["class"] = " ".join(classes)
    if size is not None:
        attrs["font-size"] = size
    if fill is not None:
        attrs["fill"] = fill
    if weight is not None:
        attrs["font-weight"] = weight
    if anchor is not None:
        attrs["text-anchor"] = anchor
    if letter_spacing is not None:
        attrs["letter-spacing"] = letter_spacing
    return _element("text", attrs, content, indent=indent)


def _rect(
    x: Any,
    y: Any,
    width: Any,
    height: Any,
    *,
    rx: int | None = None,
    fill: str | None = None,
    class_name: str | None = None,
    indent: str = "  ",
) -> str:
    attrs: dict[str, Any] = {"x": x, "y": y, "width": width, "height": height}
    if rx is not None:
        attrs["rx"] = rx
    if fill is not None:
        attrs["fill"] = fill
    if class_name is not None:
        attrs["class"] = class_name
    return _element("rect", attrs, indent=indent)


def _line(
    x1: Any,
    y1: Any,
    x2: Any,
    y2: Any,
    *,
    classes: tuple[str, ...] = (),
    stroke: str | None = None,
    width: int | None = None,
    dash: str | None = None,
    indent: str = "  ",
) -> str:
    attrs: dict[str, Any] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    if classes:
        attrs["class"] = " ".join(classes)
    if stroke is not None:
        attrs["stroke"] = stroke
    if width is not None:
        attrs["stroke-width"] = width
    if dash is not None:
        attrs["stroke-dasharray"] = dash
    return _element("line", attrs, indent=indent)


def _condition_lines(mode: str) -> tuple[str, ...]:
    if mode == "retained-reasoning-compaction":
        return ("Retained + forced", "compaction")
    return (CONDITION_LABELS[mode],)


def _format_score(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else f"{value:.1f}"


def _validate_records(records: list[Any], experiment: str, expected_model: str) -> None:
    job_ids: set[str] = set()
    run_keys: set[tuple[str, int, str]] = set()
    mode_counts: Counter[str] = Counter()
    episode_ids: set[str] = set()
    repeat_by_mode_episode: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for record in records:
        record_object = _object(record, f"experiment {experiment} record")
        job_id = _require_text(record_object.get("job_id"), f"experiment {experiment} job ID")
        if job_id in job_ids:
            raise SummaryValidationError(
                f"Experiment {experiment} contains duplicate job ID {job_id!r}."
            )
        job_ids.add(job_id)
        run = _object(record_object.get("run"), f"experiment {experiment} run")
        mode = _require_text(run.get("mode"), f"experiment {experiment} run mode")
        if mode not in CONDITIONS:
            raise SummaryValidationError(
                f"Experiment {experiment} contains unregistered condition {mode!r}."
            )
        model = _require_text(run.get("model"), f"experiment {experiment} run model")
        effort = _require_text(
            run.get("reasoning_effort"), f"experiment {experiment} reasoning effort"
        )
        if model != expected_model or effort != "max":
            raise SummaryValidationError(
                f"Experiment {experiment} contains an unexpected model or reasoning label."
            )
        episode_id = _require_text(run.get("episode_id"), f"experiment {experiment} episode ID")
        repeat_index = record_object.get("repeat_index")
        if (
            not isinstance(repeat_index, int)
            or isinstance(repeat_index, bool)
            or repeat_index not in (1, 2)
        ):
            raise SummaryValidationError(f"Experiment {experiment} has an invalid repeat index.")
        key = (episode_id, repeat_index, mode)
        if key in run_keys:
            raise SummaryValidationError(
                f"Experiment {experiment} contains duplicate run identity {key!r}."
            )
        run_keys.add(key)
        mode_counts[mode] += 1
        episode_ids.add(episode_id)
        repeat_by_mode_episode[(mode, episode_id)].append(repeat_index)

        score = _object(record_object.get("score"), f"experiment {experiment} score")
        total = score.get("total")
        if not _finite_number(total) or not 0 <= float(total) <= 100:
            raise SummaryValidationError(f"Experiment {experiment} contains an invalid score.")
        if not isinstance(score.get("exact_success"), bool):
            raise SummaryValidationError(
                f"Experiment {experiment} exact-success values must be booleans."
            )
        cost = record_object.get("estimated_cost_usd")
        if not _finite_number(cost) or float(cost) < 0:
            raise SummaryValidationError(
                f"Experiment {experiment} contains an invalid recorded cost."
            )
        usage = _object(run.get("usage"), f"experiment {experiment} usage")
        for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
            if not isinstance(usage.get(field), int) or usage[field] < 0:
                raise SummaryValidationError(f"Experiment {experiment} contains invalid {field}.")
        if not _finite_number(run.get("duration_seconds")) or float(run["duration_seconds"]) < 0:
            raise SummaryValidationError(f"Experiment {experiment} contains invalid duration.")

    if len(job_ids) != len(records):
        raise SummaryValidationError(f"Experiment {experiment} job IDs are not unique.")
    if len(episode_ids) != 8:
        raise SummaryValidationError(
            f"Experiment {experiment} must contain eight unique episode IDs."
        )
    if set(mode_counts) != set(CONDITIONS) or any(mode_counts[mode] != 16 for mode in CONDITIONS):
        raise SummaryValidationError(
            f"Experiment {experiment} must contain 16 runs per registered condition."
        )
    for key, repeats in repeat_by_mode_episode.items():
        if sorted(repeats) != [1, 2]:
            raise SummaryValidationError(
                f"Experiment {experiment} does not have two repeats for {key!r}."
            )

    errors = [
        error for record in records for error in _object(record["run"], "run").get("errors", [])
    ]
    if not all(isinstance(error, str) for error in errors):
        raise SummaryValidationError(f"Experiment {experiment} error records must be strings.")
    if experiment == "002":
        http_500_records = [
            record
            for record in records
            if any("500" in error for error in record["run"].get("errors", []))
        ]
        if len(http_500_records) != 1:
            raise SummaryValidationError(
                "Experiment 002 must retain exactly one recorded HTTP 500 failure."
            )
        failed = http_500_records[0]
        if failed["run"]["mode"] != "retained-reasoning-compaction":
            raise SummaryValidationError(
                "Experiment 002 HTTP 500 must belong to the compaction condition."
            )
        if float(failed["score"]["total"]) != 0 or failed["score"]["exact_success"]:
            raise SummaryValidationError(
                "Experiment 002 HTTP 500 must remain recorded as a zero, not be omitted or rerun."
            )


def _validate_manifest_results(
    manifest: dict[str, Any], conditions: list[ConditionAggregate], experiment: str
) -> None:
    by_mode = {condition.mode: condition for condition in conditions}
    primary = _object(manifest.get("primary_result"), f"experiment {experiment} primary result")
    if (
        primary.get("control") != "stateless-truncated"
        or primary.get("treatment") != "retained-reasoning"
    ):
        raise SummaryValidationError(
            f"Experiment {experiment} primary comparison is not retention versus stateless."
        )
    _assert_close(
        primary.get("mean_score_control"),
        by_mode["stateless-truncated"].mean_score,
        "primary control score",
    )
    _assert_close(
        primary.get("mean_score_treatment"),
        by_mode["retained-reasoning"].mean_score,
        "primary treatment score",
    )
    _assert_close(
        primary.get("paired_delta"),
        by_mode["retained-reasoning"].mean_score - by_mode["stateless-truncated"].mean_score,
        "primary score delta",
    )
    if primary.get("status") != "supported":
        raise SummaryValidationError(
            f"Experiment {experiment} primary result is not marked supported."
        )
    compaction = _object(
        manifest.get("compaction_result"), f"experiment {experiment} compaction result"
    )
    expected_delta = (
        by_mode["retained-reasoning-compaction"].mean_score
        - by_mode["retained-reasoning"].mean_score
    )
    _assert_close(
        compaction.get("score_delta_vs_retained"), expected_delta, "compaction score delta"
    )
    if (
        compaction.get("quality_noninferiority_status") != "not_supported"
        or compaction.get("output_token_reduction_status") != "not_supported"
    ):
        raise SummaryValidationError(
            f"Experiment {experiment} compaction decisions are not both marked not supported."
        )


def _validate_documents(document: str, markers: tuple[str, ...], experiment: str) -> None:
    plain = re.sub(r"[*_`]", "", document)
    lowered = re.sub(r"\s+", " ", plain).lower()
    missing = [marker for marker in markers if marker.lower() not in lowered]
    if missing:
        raise SummaryValidationError(
            f"Experiment {experiment} result document is missing markers: {missing}."
        )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SummaryValidationError(f"Could not load {path}: {exc}") from exc
    return _object(value, str(path))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SummaryValidationError(f"Could not load {path}: {exc}") from exc


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SummaryValidationError(f"{label} must be a JSON object.")
    return value


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SummaryValidationError(f"{label} must be a non-empty string.")
    return value


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _assert_close(
    actual: Any,
    expected: float,
    label: str,
    *,
    tolerance: float = 1e-6,
    allow_missing: bool = False,
) -> None:
    if actual is None and allow_missing:
        return
    if not _finite_number(actual) or abs(float(actual) - expected) > tolerance:
        raise SummaryValidationError(
            f"{label} mismatch: calculated {expected!r}, recorded {actual!r}."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic experiment-summary SVG."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assets/retained_state_experiment_summary.svg"),
        help="SVG path, relative to --root unless absolute.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    summaries = build_summaries(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generate_svg(summaries), encoding="utf-8", newline="\n")
    print(f"generated {output}")
    for summary in summaries:
        print(
            f"experiment {summary.key}: {summary.run_count} runs, "
            f"{len(summary.episode_ids)} episodes"
        )
        for condition in summary.conditions:
            print(
                f"  {condition.mode}: score={condition.mean_score} "
                f"exact={condition.exact_successes}/16 "
                f"cost=${condition.total_cost_usd:.6f} index={condition.cost_index:.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
