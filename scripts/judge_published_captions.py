#!/usr/bin/env python3
"""Batch-judge published MotionAtlas-Bench captions from model_captions/manifest.json."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce MotionAtlas-Bench tables directly from published model_captions/*.jsonl."
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Downloaded motionatlas-bench directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for judge predictions and metrics")
    parser.add_argument(
        "--table",
        choices=["all", "table5", "table13", "appendix_a", "appendix_b", "appendix_c"],
        default="table5",
        help="Subset of manifest entries to judge (default: table5)",
    )
    parser.add_argument("--model-filter", default="", help="Optional case-insensitive substring filter on model name or slug")
    parser.add_argument("--setting", choices=["all", "first_mask", "overlay_all"], default="all")
    parser.add_argument("--num-frames", type=int, default=0, help="Optional frame count filter (8, 16, or 32)")
    parser.add_argument("--judge-provider", choices=["openai-compatible", "gemini"], default="openai-compatible")
    parser.add_argument("--judge-model", default="qwen3.8-27b-judge")
    parser.add_argument("--judge-base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--judge-api-key", default="EMPTY")
    parser.add_argument("--judge-workers", type=int, default=32)
    parser.add_argument("--judge-disable-thinking", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    manifest_path = data_root / "model_captions" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Download captions with: "
            "hf download maxLWSv2/motionatlas-bench --repo-type dataset "
            '--include "mcqs.jsonl" "aspect_labels.csv" "model_captions/*"'
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    selected = []
    q = args.model_filter.strip().lower()
    for entry in entries:
        if args.table != "all" and args.table not in entry.get("tables", []):
            continue
        if args.setting != "all" and entry["setting"] != args.setting:
            continue
        if args.num_frames and int(entry["num_frames"]) != args.num_frames:
            continue
        if q and q not in entry["model"].lower() and q not in entry["slug"].lower():
            continue
        selected.append(entry)

    if not selected:
        raise SystemExit("No manifest entries matched the requested filters.")

    print(f"Selected {len(selected)} caption file(s) from {manifest_path}")
    summary_rows = []
    for entry in selected:
        cap_file = data_root / entry["file"]
        run_out = args.output.resolve() / entry["id"]
        cmd = [
            sys.executable, "-m", "evaluation.motionatlas_bench.judge_captions",
            "--data-root", str(data_root),
            "--captions", str(cap_file),
            "--output", str(run_out),
            "--setting", entry["setting"],
            "--judge-provider", args.judge_provider,
            "--judge-model", args.judge_model,
            "--judge-base-url", args.judge_base_url,
            "--judge-api-key", args.judge_api_key,
            "--judge-workers", str(args.judge_workers),
        ]
        if args.judge_disable_thinking and args.judge_provider == "openai-compatible":
            cmd.append("--judge-disable-thinking")
        if args.resume:
            cmd.append("--resume")
        else:
            cmd.append("--overwrite")
        if args.dry_run:
            cmd.append("--dry-run")

        subprocess.run(cmd, check=True)
        metrics = json.loads((run_out / "metrics.json").read_text(encoding="utf-8"))
        got_acc = round(metrics["accuracy"] * 100.0, 2)
        exp_acc = entry.get("expected_acc")
        summary_rows.append((entry["model"], entry["num_frames"], entry["setting"], entry["prompt_preset"], got_acc, exp_acc))

    print("\n| Model | Frames | Setting | Prompt | Reproduced ACC | Reference ACC |")
    print("| --- | ---: | --- | --- | ---: | ---: |")
    for model, frames, setting, preset, got_acc, exp_acc in summary_rows:
        exp_str = f"{exp_acc:.2f}" if isinstance(exp_acc, (int, float)) else "-"
        print(f"| {model} | {frames}f | {setting} | {preset} | {got_acc:.2f} | {exp_str} |")


if __name__ == "__main__":
    main()
