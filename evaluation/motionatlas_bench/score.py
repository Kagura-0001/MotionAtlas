from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from .io_utils import read_jsonl

ASPECT_ORDER = ("SPATIAL", "PARTS", "KINEMATICS", "INTERACTION", "STATE", "CAMERA")


def load_aspect_labels(path: Path) -> dict[str, str]:
    aspect_map: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = str(row.get("id", "")).strip()
            aspect = str(row.get("aspect", "")).strip().upper()
            if qid and aspect:
                aspect_map[qid] = aspect
    return aspect_map


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    answered = sum(1 for item in results if item.get("pred_index") is not None)
    correct = sum(1 for item in results if item.get("is_correct") is True)

    metrics: dict[str, Any] = {
        "total": total,
        "answered": answered,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "answered_accuracy": correct / answered if answered else 0.0,
    }

    by_video_type: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "answered": 0, "correct": 0})
    for item in results:
        key = str(item.get("video_type", "unknown"))
        by_video_type[key]["total"] += 1
        if item.get("pred_index") is not None:
            by_video_type[key]["answered"] += 1
        if item.get("is_correct") is True:
            by_video_type[key]["correct"] += 1

    metrics["by_video_type"] = {
        key: {
            **value,
            "accuracy": value["correct"] / value["total"] if value["total"] else 0.0,
            "answered_accuracy": value["correct"] / value["answered"] if value["answered"] else 0.0,
        }
        for key, value in sorted(by_video_type.items())
    }
    return metrics


def _finalize_bucket(bucket: dict[str, int]) -> dict[str, Any]:
    total = bucket["total"]
    correct = bucket["correct"]
    wrong = bucket["wrong"]
    attempted = correct + wrong
    return {
        **bucket,
        "accuracy": correct / total if total else 0.0,
        "recall": attempted / total if total else 0.0,
        "precision": correct / attempted if attempted else 0.0,
        "weighted_score": (correct - 0.5 * wrong) / total if total else 0.0,
    }


def compute_judge_metrics(
    results: list[dict[str, Any]],
    aspect_labels: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    total = len(results)
    correct = 0
    miss = 0
    wrong = 0
    error = 0
    answered = 0

    by_video_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "answered": 0, "correct": 0, "miss": 0, "wrong": 0, "error": 0}
    )
    by_aspect: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "answered": 0, "correct": 0, "miss": 0, "wrong": 0, "error": 0}
    )
    for item in results:
        key = str(item.get("video_type", "unknown"))
        has_judge_index = item.get("judge_index") is not None
        classification = item.get("classification")
        if not has_judge_index or classification not in {"correct", "miss", "wrong"}:
            classification = "error"

        if has_judge_index:
            answered += 1
        if classification == "correct":
            correct += 1
        elif classification == "miss":
            miss += 1
        elif classification == "wrong":
            wrong += 1
        else:
            error += 1

        by_video_type[key]["total"] += 1
        if has_judge_index:
            by_video_type[key]["answered"] += 1
        by_video_type[key][classification] += 1

        aspect = None
        if aspect_labels is not None:
            aspect = aspect_labels.get(str(item.get("id", "")))
        if not aspect and item.get("aspect"):
            aspect = str(item["aspect"]).strip().upper()
        if aspect:
            by_aspect[aspect]["total"] += 1
            if has_judge_index:
                by_aspect[aspect]["answered"] += 1
            by_aspect[aspect][classification] += 1

    attempted = correct + wrong
    metrics: dict[str, Any] = {
        "total": total,
        "answered": answered,
        "correct": correct,
        "miss": miss,
        "wrong": wrong,
        "error": error,
        "accuracy": correct / total if total else 0.0,
        "recall": attempted / total if total else 0.0,
        "precision": correct / attempted if attempted else 0.0,
        "weighted_score": (correct - 0.5 * wrong) / total if total else 0.0,
    }

    metrics["by_video_type"] = {
        key: _finalize_bucket(value) for key, value in sorted(by_video_type.items())
    }
    if by_aspect:
        ordered_keys = [a for a in ASPECT_ORDER if a in by_aspect] + sorted(
            a for a in by_aspect if a not in ASPECT_ORDER
        )
        metrics["by_aspect"] = {key: _finalize_bucket(by_aspect[key]) for key in ordered_keys}
    return metrics


def format_metrics_summary(metrics: dict[str, Any]) -> str:
    parts = [
        f"Overall={metrics['accuracy'] * 100:.2f}% ({metrics['correct']}/{metrics['total']})",
        f"Recall={metrics['recall'] * 100:.1f}%",
        f"Precision={metrics['precision'] * 100:.1f}%",
    ]
    if metrics.get("error", 0):
        parts.append(f"Error={metrics['error']}")
    by_aspect = metrics.get("by_aspect") or {}
    if by_aspect:
        aspect_bits = [f"{k[:3].title()}={v['accuracy'] * 100:.1f}%" for k, v in by_aspect.items()]
        parts.append("Aspects[" + ", ".join(aspect_bits) + "]")
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score MotionAtlas-Bench judge_predictions.jsonl.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to judge_predictions.jsonl")
    parser.add_argument("--aspect-labels", type=Path, default=None, help="Optional aspect_labels.csv")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write metrics JSON")
    args = parser.parse_args()

    results = read_jsonl(args.predictions.resolve())
    aspect_map = load_aspect_labels(args.aspect_labels.resolve()) if args.aspect_labels else None
    metrics = compute_judge_metrics(results, aspect_labels=aspect_map)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(format_metrics_summary(metrics))


if __name__ == "__main__":
    main()
