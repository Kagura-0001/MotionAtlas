#!/usr/bin/env python3
r"""Compare caption prompts on MotionAtlas-Bench in First Mask and Overlay All modes.

From the repository root, with the caption and text judge endpoints running:

    python scripts/compare_caption_prompts.py --data-root ../motionatlas-bench-v1 --output outputs/ours \
        --prompt all --setting both --caption-model motionatlas-4b \
        --judge-provider openai-compatible --judge-model qwen3-14b \
        --judge-base-url http://127.0.0.1:8001/v1

Keep a separate output root for each caption model and judge. The Qwen runs
used non-thinking text judge servers. Each run scores its own question set.
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

# The script can live in scripts/ or be run from the repository root.
for root in (Path(__file__).resolve().parent.parent, Path.cwd()):
    if (root / "evaluation/motionatlas_bench/run_eval.py").is_file():
        sys.path.insert(0, str(root))
        break
else:
    raise SystemExit("Run from the MotionAtlas repository root or place this file in scripts/.")

from evaluation.motionatlas_bench import infer_captions, run_eval
from evaluation.motionatlas_bench.clients.openai_compatible import OpenAICompatibleClient
from evaluation.motionatlas_bench.io_utils import dump_json

PRESETS = ("short", "benchmark", "detailed")
SETTINGS = ("first_mask", "overlay_all")
SHORT = "Describe the highlighted object in detail."
GROUNDING = {
    "first_mask": (
        "Find the one frame with a green outline. It may appear partway through the sequence. "
        "Identify the outlined target there, then trace that same target backward and forward "
        "using its appearance and position. Only describe it where identifiable."
    ),
    "overlay_all": (
        "Green outlines mark the same target wherever a mask is available. "
        "Follow that target across the sequence. In unmarked frames, continue tracking "
        "only if its identity is clear. A missing outline alone does not mean it has left the scene."
    ),
}


def detailed_prompt(setting: str) -> str:
    return (
        "The numbered frames are chronological samples from a video. "
        f"{GROUNDING[setting]} The outline is an annotation.\n"
        "Write one factual motion caption in English. Briefly identify the target, its initial "
        "position, orientation and pose. Describe successive phases in chronological order, "
        "using a short paragraph for each distinct action. For each change, specify what moves, "
        "from where to where, and how the movement ends. Include visible changes in direction, "
        "speed, rotation, pauses and repetitions. Use screen left/right for image positions. "
        "For people, describe coordinated movements of the head, torso, arms, hands, legs and "
        "feet when visible, using the person's own left/right only when clear. For objects, "
        "describe moving parts and changes of shape or orientation. Explain visible contacts, "
        "releases and changes in support or relative position. End with the final visible state.\n"
        "Focus on the target and its direct interactions. Omit unsupported details, intentions "
        "and imagined actions between frames. Avoid repeating unchanged details. Output only the caption."
    )


def short_prompt(setting: str) -> str:
    return SHORT


def parse_args():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--prompt", choices=(*PRESETS, "training", "all"), default="benchmark")
    parser.add_argument("--setting", choices=(*SETTINGS, "both"), default="first_mask")
    selected, rest = parser.parse_known_args()
    if "--help" in rest or "-h" in rest:
        print(__doc__)
        print("Additional options for the 4B re-evaluation")
        print("  --prompt {short,training,benchmark,detailed,all}  Default benchmark. Training aliases short.")
        print("  --setting both  Run first_mask and overlay_all.")
        print("  Each run writes to OUTPUT/<setting>/<prompt>.\n")
    with patch.object(sys, "argv", [sys.argv[0], *rest]):
        base = run_eval.parse_args()
    if base.resume and base.overwrite:
        parser.error("Choose either --resume or --overwrite.")
    preset = "short" if selected.prompt == "training" else selected.prompt
    prompts = PRESETS if preset == "all" else (preset,)
    settings = SETTINGS if selected.setting == "both" else (selected.setting,)
    return base, prompts, settings


class UnnumberedFramesClient(OpenAICompatibleClient):
    def build_content(self, prompt, images, **kwargs):
        parts = super().build_content(prompt, images, **kwargs)
        frames = [part for part in parts if part["type"] == "image_url"]
        return frames + [{"type": "text", "text": prompt}]


def evaluate(args, preset):
    from evaluation.motionatlas_bench.clients import openai_compatible

    builder = {"benchmark": infer_captions.build_caption_prompt,
               "short": short_prompt, "detailed": detailed_prompt}[preset]
    client = UnnumberedFramesClient if preset == "short" else OpenAICompatibleClient
    metadata = {
        "caption_prompt": preset,
        "prompt_text": builder(args.setting),
        "frame_labels": preset != "short",
        "caption_system_prompt": args.caption_system_prompt,
    }
    previous = args.captions_path.exists() or args.judge_predictions_path.exists()
    if previous and not (args.resume or args.overwrite):
        raise SystemExit(f"Existing results in {args.output}. Use --resume or a fresh output root.")
    if previous and args.resume:
        saved = json.loads(args.config_path.read_text(encoding="utf-8")) if args.config_path.exists() else {}
        keys = ("setting", "caption_model", "judge_provider", "judge_model", "dry_run",
                "num_frames", "first_mask_within_frame_budget", "outline_thickness")
        expected = {**metadata, **{key: getattr(args, key) for key in keys}}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise SystemExit(f"Run configuration differs in {args.output}. Use a fresh output root.")

    run_eval.dump_run_config(args)
    config = json.loads(args.config_path.read_text(encoding="utf-8"))
    dump_json(args.config_path, {**config, **metadata, "outline_thickness": args.outline_thickness})
    print(f"{args.caption_model} / {args.setting} / {preset} -> {args.output}", flush=True)
    # Scope the two caption hooks to a single run. Text judging uses the stock client.
    with patch.object(infer_captions, "build_caption_prompt", builder), \
         patch.object(openai_compatible, "OpenAICompatibleClient", client):
        captions = run_eval.run_caption_inference(args)
    errors = [row for row in captions if row.get("error")]
    if errors:
        raise SystemExit(f"{len(errors)} caption errors. First error: {errors[0]['error']}")
    if args.dry_run:
        print(f"Rendered {len(captions)} samples. No API calls.")
        return

    _, metrics = run_eval.run_caption_judging(args)
    print(f"ACC {100 * metrics['accuracy']:.2f}% ({metrics['correct']}/{metrics['total']})"
          f"  Answered {metrics['answered']}/{metrics['total']}")


def main():
    base, presets, settings = parse_args()
    for setting in settings:
        for preset in presets:
            args = copy(base)
            args.setting = setting
            args.output = base.output / setting / preset
            evaluate(run_eval.normalize_args(args), preset)


if __name__ == "__main__":
    main()
