# Reproducing MotionAtlas-Bench Evaluations

This guide provides end-to-end serving, captioning, judging, and scoring commands to reproduce **MotionAtlas-Bench** results for our released **`MotionAtlas-4B`** checkpoint as well as off-the-shelf VLM baselines across scales (`4B`, `8B`, `27B`, `32B`, `35B-A3B`, `235B`, and `Molmo2`).

## 1. Benchmark Protocol & Grounding Modes

MotionAtlas-Bench consists of **107 target samples** (103 unique media: 57 MP4 clips of 1.6–23.4s, median 7.5s, and 50 ordered frame directories of 22–461 frames, median 50 frames) and **2,073 multiple-choice questions** across six motion aspects:

| Aspect | Spatial | Parts | Kinematics | Interaction | State | Camera | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Questions | 590 | 586 | 425 | 270 | 158 | 44 | 2,073 |

Each evaluation runs two grounding modes over `N` uniformly sampled frames (default `N = 16`):

- **`first_mask` (Single-Frame Grounding)**: Draws a 3px green contour only on the target's earliest annotated frame. By default, if that frame is not among the `N` uniform samples, it is inserted in chronological order (producing 17 frames for 20/107 targets at `N=16`). Pass `--first-mask-within-frame-budget` to enforce a strict `N`-frame budget by replacing the nearest sampled frame.
- **`overlay_all` (Full-Sequence Grounding)**: Samples up to `N` uniformly spaced frames (`min(N, total_frames)`; 3 frame-directory targets have 22–31 total frames). Every sampled frame with a non-empty target mask receives a 3px green contour; sampled frames without a mask (e.g., before entry, after exit, or during occlusion) are kept unmodified (at `N=16`, 73/107 targets have contours on all 16 frames and 34/107 have contours on 2–15 frames).

### Prompt Presets (`--prompt-preset`)

`evaluation/motionatlas_bench/run_eval.py` supports three prompt presets:

| Preset | Frame Labels (`Frame 1..N:`) | Intended Use |
| --- | :---: | --- |
| `benchmark` (default) | Enabled | Standard evaluation prompt for off-the-shelf VLM baselines |
| `short` | Disabled (`--no-frame-labels`) | Training-aligned prompt (`Describe the highlighted object in detail.`) required for `MotionAtlas-4B` |
| `detailed` | Enabled | Extended motion-centric prompt for cross-prompt sensitivity analysis |

> **Why `MotionAtlas-4B` uses `--prompt-preset short --no-frame-labels`:** Because fine-tuning used a single fixed user prompt without explicit `Frame k:` prefixes, `MotionAtlas-4B` overfits to that prompt template (switching to `benchmark` drops accuracy from `35.17% / 34.73%` to `22.96% / 22.77%`). Un-tuned base models show the opposite pattern (`Qwen3-VL-4B`: `12.20%` with `short` vs. `21.66%` with `benchmark`).

---

## 2. Unified Local Judge (`Qwen3.8-27B`)

To make every table fully locally reproducible without closed-API drift or content-filter drops, all main tables use **Qwen3.8-27B** as a deterministic text judge (`enable_thinking=false`, `temperature=0.0`, `max_tokens=256`, unmentioned/miss answers counted in the 2,073 denominator).

Start the local judge server on 2 GPUs (port `8001`):

```bash
MODEL_PROFILE=qwen38_judge \
MODEL_PATH=/path/to/Qwen3.8-27B \
TP_SIZE=2 \
PORT=8001 \
MAX_MODEL_LEN=16384 \
MAX_NUM_SEQS=96 \
EXTRA_VLLM_ARGS="--enforce-eager --mamba-cache-mode align" \
uv run bash scripts/serve_qwen3vl_vllm.sh
```

> If you prefer the Gemini API judge (`gemini-2.5-pro`), replace `--judge-provider openai-compatible ...` below with `--judge-provider gemini --judge-model gemini-2.5-pro` and export `GEMINI_API_KEY`.

---

## 3. Reproducing `MotionAtlas-4B`

### Step 1: Serve `maxLWSv2/MotionAtlas-4B`

```bash
MODEL_PROFILE=motionatlas4b \
MODEL_PATH=maxLWSv2/MotionAtlas-4B \
TP_SIZE=1 \
DP_SIZE=8 \
PORT=8000 \
MAX_NUM_SEQS=16 \
uv run bash scripts/serve_qwen3vl_vllm.sh
```

### Step 2: Run Single-Frame (`first_mask`) and Full-Sequence (`overlay_all`)

```bash
for SETTING in first_mask overlay_all; do
  uv run python -m evaluation.motionatlas_bench.run_eval \
    --data-root ../motionatlas-bench-v1 \
    --output outputs/motionatlas4b_${SETTING}_16f_qwen38judge \
    --setting "${SETTING}" \
    --num-frames 16 \
    --prompt-preset short \
    --no-frame-labels \
    --caption-model motionatlas-4b \
    --caption-base-url http://127.0.0.1:8000/v1 \
    --caption-api-key EMPTY \
    --caption-workers 32 \
    --judge-provider openai-compatible \
    --judge-model qwen3.8-27b-judge \
    --judge-base-url http://127.0.0.1:8001/v1 \
    --judge-api-key EMPTY \
    --judge-disable-thinking \
    --judge-workers 32
done
```

Expected accuracy under `Qwen3.8-27B` judge (`2,073` MCQs): **First `35.17%`**, **Full `34.73%`** (minor BF16 batching variance is typically within `±0.6%`).

---

## 4. Reproducing Off-the-Shelf Baselines Across Scales

All off-the-shelf VLM baselines use the default `--prompt-preset benchmark` (with `Frame 1..N:` labels). To also run the `Detailed` appendix protocol, pass `--prompt-preset detailed`.

### Serving Profiles by Scale

| Model | `MODEL_PROFILE` | Recommended Parallelism | Notes |
| --- | --- | --- | --- |
| `Qwen3-VL-4B-Instruct` | `qwen4b` | `TP_SIZE=1 DP_SIZE=8` | `max_pixels=229376` (default) |
| `Qwen3-VL-8B-Instruct` | `qwen8b` | `TP_SIZE=1 DP_SIZE=8` | `max_pixels=229376` (default) |
| `Qwen3-VL-32B-Instruct` | `qwen32b` | `TP_SIZE=4 DP_SIZE=2` | Use `--max-pixels 114688` at 32f for fixed visual budget |
| `Qwen3-VL-235B-A22B-Instruct-FP8` | `qwen235b` | `TP_SIZE=8` | Enables `--enable-expert-parallel` automatically |
| `Qwen3.6` / `Qwen3.8` / `Qwen4-35B-A3B` | `custom` | `TP_SIZE=2` or `4` | Pass `MODEL_PATH=...`; toggle thinking via `EXTRA_VLLM_ARGS` |
| `Molmo2-4B` / `Molmo2-8B` | `custom` | `TP_SIZE=1 DP_SIZE=8` | Evaluated via standard multi-image `2x2` input with `--prompt-preset benchmark` |

Example serving command for `Qwen3-VL-32B-Instruct` (4-GPU TP, 2 replicas on an 8-GPU node):

```bash
MODEL_PROFILE=qwen32b \
MODEL_PATH=Qwen/Qwen3-VL-32B-Instruct \
TP_SIZE=4 \
DP_SIZE=2 \
PORT=8000 \
uv run bash scripts/serve_qwen3vl_vllm.sh
```

Example evaluation command (works identically for `4B`, `8B`, `32B`, `235B`, and `custom` endpoints):

```bash
MODEL_NAME="qwen3-vl-32b"
for SETTING in first_mask overlay_all; do
  uv run python -m evaluation.motionatlas_bench.run_eval \
    --data-root ../motionatlas-bench-v1 \
    --output "outputs/${MODEL_NAME}_${SETTING}_16f_benchmark" \
    --setting "${SETTING}" \
    --num-frames 16 \
    --prompt-preset benchmark \
    --caption-model "${MODEL_NAME}" \
    --caption-base-url http://127.0.0.1:8000/v1 \
    --caption-api-key EMPTY \
    --caption-workers 16 \
    --judge-provider openai-compatible \
    --judge-model qwen3.8-27b-judge \
    --judge-base-url http://127.0.0.1:8001/v1 \
    --judge-api-key EMPTY \
    --judge-disable-thinking \
    --judge-workers 32
done
```

### Frame Scaling Ablation (`8 / 16 / 32` Frames)

Run the same loop with `--num-frames 8`, `16`, and `32`. For `Qwen3-VL-32B` under fixed visual token budget at 32 frames, pass `--max-pixels 114688`:

```bash
for NFRAMES in 8 16 32; do
  PIXELS=229376
  if [[ "${MODEL_NAME}" == "qwen3-vl-32b" && "${NFRAMES}" == "32" ]]; then
    PIXELS=114688
  fi
  for SETTING in first_mask overlay_all; do
    uv run python -m evaluation.motionatlas_bench.run_eval \
      --data-root ../motionatlas-bench-v1 \
      --output "outputs/${MODEL_NAME}_${SETTING}_${NFRAMES}f_benchmark" \
      --setting "${SETTING}" \
      --num-frames "${NFRAMES}" \
      --max-pixels "${PIXELS}" \
      --prompt-preset benchmark \
      --caption-model "${MODEL_NAME}" \
      --caption-base-url http://127.0.0.1:8000/v1 \
      --caption-api-key EMPTY \
      --caption-workers 16 \
      --judge-provider openai-compatible \
      --judge-model qwen3.8-27b-judge \
      --judge-base-url http://127.0.0.1:8001/v1 \
      --judge-api-key EMPTY \
      --judge-disable-thinking \
      --judge-workers 32
  done
done
```

---

## 5. Reproducing Tables Directly from Published Captions (Judge-Only)

Every row in the main leaderboard, 8/16/32-frame scaling table, and prompt-sensitivity appendix has a single 107-line JSONL file under `model_captions/` indexed by `model_captions/manifest.json`. You do not need to download benchmark videos or serve any VLM to reproduce all scores under `Qwen3.8-27B`.

### Step 1: Download Only MCQs, Aspect Labels, and Published Captions

```bash
uv run hf download maxLWSv2/motionatlas-bench --repo-type dataset \
  --include "mcqs.jsonl" "aspect_labels.csv" "model_captions/*" \
  --local-dir ../motionatlas-bench-v1
```

### Step 2: Re-Judge a Single Published Caption File

```bash
uv run python -m evaluation.motionatlas_bench.judge_captions \
  --data-root ../motionatlas-bench-v1 \
  --captions ../motionatlas-bench-v1/model_captions/16f_main/motionatlas_8b__16f__first_mask__training.jsonl \
  --output outputs/rejudge_ma8b_first \
  --setting first_mask \
  --judge-provider openai-compatible \
  --judge-model qwen3.8-27b-judge \
  --judge-base-url http://127.0.0.1:8001/v1 \
  --judge-api-key EMPTY \
  --judge-disable-thinking \
  --judge-workers 32
```

### Step 3: Batch Re-Judge an Entire Table from `manifest.json`

```bash
uv run python scripts/judge_published_captions.py \
  --data-root ../motionatlas-bench-v1 \
  --output outputs/rejudge_table5 \
  --table table5 \
  --judge-base-url http://127.0.0.1:8001/v1 \
  --judge-model qwen3.8-27b-judge \
  --judge-workers 32
```

Use `--table table13`, `--table appendix_a`, `--table appendix_b`, `--table appendix_c`, or `--table all` (with optional `--model-filter` / `--setting` / `--num-frames`) to judge any subset.

To recompute Overall + 6-aspect metrics directly from an existing `judge_predictions.jsonl`:

```bash
uv run python -m evaluation.motionatlas_bench.score \
  --predictions outputs/rejudge_ma8b_first/judge_predictions.jsonl \
  --aspect-labels ../motionatlas-bench-v1/aspect_labels.csv
```

---

## 6. Reference Results (Unified `Qwen3.8-27B` Judge, 2,073 MCQs)

### 16-Frame Main Results (Table 5)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left" width="250">Model</th>
      <th rowspan="2" align="center" width="90">Prompt</th>
      <th colspan="7" align="center">Single-Frame (First)</th>
      <th colspan="7" align="center">Full-Sequence (Full)</th>
    </tr>
    <tr>
      <th align="center" width="110">Overall</th><th align="center">Spa.</th><th align="center">Par.</th><th align="center">Kin.</th><th align="center">Int.</th><th align="center">Sta.</th><th align="center">Cam.</th>
      <th align="center" width="110">Overall</th><th align="center">Spa.</th><th align="center">Par.</th><th align="center">Kin.</th><th align="center">Int.</th><th align="center">Sta.</th><th align="center">Cam.</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="16" align="left"><i><b>Proprietary Frontier Models</b></i></td></tr>
    <tr>
      <td align="left">Gemini&nbsp;Neon&nbsp;(XHigh)</td>
      <td align="center">Benchmark</td>
      <td align="center">57.65</td>
      <td align="center">59.0</td>
      <td align="center">57.3</td>
      <td align="center">51.8</td>
      <td align="center">61.1</td>
      <td align="center">72.2</td>
      <td align="center">27.3</td>
      <td align="center">57.74</td>
      <td align="center">60.2</td>
      <td align="center">59.2</td>
      <td align="center">49.2</td>
      <td align="center">60.4</td>
      <td align="center">69.0</td>
      <td align="center">31.8</td>
    </tr>
    <tr>
      <td align="left">Gemini&nbsp;Helium&nbsp;(XHigh)</td>
      <td align="center">Benchmark</td>
      <td align="center">58.32</td>
      <td align="center">58.8</td>
      <td align="center">58.5</td>
      <td align="center">51.5</td>
      <td align="center">64.4</td>
      <td align="center">69.0</td>
      <td align="center">38.6</td>
      <td align="center">56.25</td>
      <td align="center">57.8</td>
      <td align="center">56.7</td>
      <td align="center">48.5</td>
      <td align="center">57.8</td>
      <td align="center">68.4</td>
      <td align="center">52.3</td>
    </tr>
    <tr><td colspan="16" align="left"><i><b>Recent Open-Source Baselines</b></i></td></tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Thinking&#8209;High)</td>
      <td align="center">Benchmark</td>
      <td align="center">41.49</td>
      <td align="center">43.2</td>
      <td align="center">40.8</td>
      <td align="center">35.3</td>
      <td align="center">44.4</td>
      <td align="center">53.8</td>
      <td align="center">25.0</td>
      <td align="center">40.47</td>
      <td align="center">41.2</td>
      <td align="center">41.1</td>
      <td align="center">34.8</td>
      <td align="center">42.2</td>
      <td align="center">51.9</td>
      <td align="center">25.0</td>
    </tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">24.12</td>
      <td align="center">25.6</td>
      <td align="center">23.4</td>
      <td align="center">19.3</td>
      <td align="center">25.2</td>
      <td align="center">36.1</td>
      <td align="center">11.4</td>
      <td align="center">25.81</td>
      <td align="center">25.1</td>
      <td align="center">24.7</td>
      <td align="center">23.3</td>
      <td align="center">27.8</td>
      <td align="center">38.6</td>
      <td align="center">15.9</td>
    </tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Thinking&#8209;Med)</td>
      <td align="center">Benchmark</td>
      <td align="center">41.82</td>
      <td align="center">42.0</td>
      <td align="center">42.2</td>
      <td align="center">33.6</td>
      <td align="center">45.6</td>
      <td align="center">55.7</td>
      <td align="center">40.9</td>
      <td align="center">40.04</td>
      <td align="center">40.5</td>
      <td align="center">40.8</td>
      <td align="center">32.0</td>
      <td align="center">42.6</td>
      <td align="center">54.4</td>
      <td align="center">34.1</td>
    </tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">32.66</td>
      <td align="center">33.9</td>
      <td align="center">31.9</td>
      <td align="center">26.6</td>
      <td align="center">35.6</td>
      <td align="center">41.8</td>
      <td align="center">34.1</td>
      <td align="center">30.73</td>
      <td align="center">28.8</td>
      <td align="center">32.6</td>
      <td align="center">24.7</td>
      <td align="center">33.0</td>
      <td align="center">43.0</td>
      <td align="center">31.8</td>
    </tr>
    <tr>
      <td align="left">Qwen3.6&#8209;35B&#8209;A3B&nbsp;(Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">26.05</td>
      <td align="center">28.0</td>
      <td align="center">25.6</td>
      <td align="center">18.6</td>
      <td align="center">28.5</td>
      <td align="center">38.0</td>
      <td align="center">20.5</td>
      <td align="center">26.34</td>
      <td align="center">27.6</td>
      <td align="center">26.5</td>
      <td align="center">20.2</td>
      <td align="center">27.0</td>
      <td align="center">36.7</td>
      <td align="center">25.0</td>
    </tr>
    <tr>
      <td align="left">Qwen3.6&#8209;35B&#8209;A3B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">22.24</td>
      <td align="center">21.9</td>
      <td align="center">22.4</td>
      <td align="center">17.6</td>
      <td align="center">22.6</td>
      <td align="center">36.7</td>
      <td align="center">15.9</td>
      <td align="center">18.33</td>
      <td align="center">17.5</td>
      <td align="center">20.3</td>
      <td align="center">15.3</td>
      <td align="center">17.8</td>
      <td align="center">26.6</td>
      <td align="center">6.8</td>
    </tr>
    <tr>
      <td align="left">Qwen3.6&#8209;27B&nbsp;(Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">28.32</td>
      <td align="center">32.5</td>
      <td align="center">25.6</td>
      <td align="center">23.3</td>
      <td align="center">28.5</td>
      <td align="center">37.3</td>
      <td align="center">22.7</td>
      <td align="center">24.94</td>
      <td align="center">27.8</td>
      <td align="center">23.9</td>
      <td align="center">16.5</td>
      <td align="center">26.7</td>
      <td align="center">36.1</td>
      <td align="center">31.8</td>
    </tr>
    <tr>
      <td align="left">Qwen3.6&#8209;27B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">Benchmark</td>
      <td align="center">19.59</td>
      <td align="center">20.8</td>
      <td align="center">20.3</td>
      <td align="center">14.1</td>
      <td align="center">18.9</td>
      <td align="center">27.8</td>
      <td align="center">20.5</td>
      <td align="center">18.28</td>
      <td align="center">17.3</td>
      <td align="center">17.9</td>
      <td align="center">17.2</td>
      <td align="center">15.6</td>
      <td align="center">29.7</td>
      <td align="center">22.7</td>
    </tr>
    <tr><td colspan="16" align="left"><i><b>Large Open-Source Baselines</b></i></td></tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;235B&#8209;FP8</td>
      <td align="center">Benchmark</td>
      <td align="center">33.48</td>
      <td align="center">30.2</td>
      <td align="center">36.0</td>
      <td align="center">29.2</td>
      <td align="center">34.8</td>
      <td align="center">46.2</td>
      <td align="center">31.8</td>
      <td align="center">31.16</td>
      <td align="center">28.0</td>
      <td align="center">31.2</td>
      <td align="center">28.7</td>
      <td align="center">34.8</td>
      <td align="center">44.9</td>
      <td align="center">25.0</td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;32B</td>
      <td align="center">Benchmark</td>
      <td align="center">32.75</td>
      <td align="center">28.8</td>
      <td align="center">34.8</td>
      <td align="center">27.5</td>
      <td align="center">35.9</td>
      <td align="center">50.6</td>
      <td align="center">25.0</td>
      <td align="center">32.75</td>
      <td align="center">31.7</td>
      <td align="center">34.3</td>
      <td align="center">28.0</td>
      <td align="center">35.2</td>
      <td align="center">41.8</td>
      <td align="center">25.0</td>
    </tr>
    <tr><td colspan="16" align="left"><i><b>Paired Base Models &amp; MotionAtlas Fine-Tuned Models</b></i></td></tr>
    <tr>
      <td align="left">Molmo2&#8209;4B</td>
      <td align="center">Benchmark</td>
      <td align="center">10.90</td>
      <td align="center">10.0</td>
      <td align="center">11.6</td>
      <td align="center">10.6</td>
      <td align="center">12.6</td>
      <td align="center">12.0</td>
      <td align="center">2.3</td>
      <td align="center">11.34</td>
      <td align="center">10.0</td>
      <td align="center">12.8</td>
      <td align="center">9.4</td>
      <td align="center">11.9</td>
      <td align="center">17.1</td>
      <td align="center">4.5</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>30.78</b>&nbsp;<sub>+19.9</sub></td>
      <td align="center"><b>29.3</b></td>
      <td align="center"><b>31.4</b></td>
      <td align="center"><b>28.9</b></td>
      <td align="center"><b>29.3</b></td>
      <td align="center"><b>40.5</b></td>
      <td align="center"><b>34.1</b></td>
      <td align="center"><b>29.04</b>&nbsp;<sub>+17.7</sub></td>
      <td align="center"><b>27.6</b></td>
      <td align="center"><b>28.8</b></td>
      <td align="center"><b>27.8</b></td>
      <td align="center"><b>30.4</b></td>
      <td align="center"><b>38.0</b></td>
      <td align="center"><b>22.7</b></td>
    </tr>
    <tr>
      <td align="left">Molmo2&#8209;8B</td>
      <td align="center">Benchmark</td>
      <td align="center">12.49</td>
      <td align="center">10.2</td>
      <td align="center">15.5</td>
      <td align="center">9.4</td>
      <td align="center">15.6</td>
      <td align="center">15.8</td>
      <td align="center">2.3</td>
      <td align="center">13.17</td>
      <td align="center">13.2</td>
      <td align="center">13.7</td>
      <td align="center">10.1</td>
      <td align="center">15.2</td>
      <td align="center">18.4</td>
      <td align="center">4.5</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>31.31</b>&nbsp;<sub>+18.8</sub></td>
      <td align="center"><b>32.0</b></td>
      <td align="center"><b>30.7</b></td>
      <td align="center"><b>30.6</b></td>
      <td align="center"><b>30.4</b></td>
      <td align="center"><b>34.8</b></td>
      <td align="center"><b>29.5</b></td>
      <td align="center"><b>31.07</b>&nbsp;<sub>+17.9</sub></td>
      <td align="center"><b>30.2</b></td>
      <td align="center"><b>29.0</b></td>
      <td align="center"><b>29.2</b></td>
      <td align="center"><b>33.7</b></td>
      <td align="center"><b>40.5</b></td>
      <td align="center"><b>38.6</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;4B</td>
      <td align="center">Benchmark</td>
      <td align="center">21.66</td>
      <td align="center">21.7</td>
      <td align="center">23.5</td>
      <td align="center">17.2</td>
      <td align="center">19.6</td>
      <td align="center">29.7</td>
      <td align="center">22.7</td>
      <td align="center">21.71</td>
      <td align="center">20.8</td>
      <td align="center">25.8</td>
      <td align="center">17.9</td>
      <td align="center">19.3</td>
      <td align="center">25.9</td>
      <td align="center">15.9</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&#8209;4B&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>35.17</b>&nbsp;<sub>+13.5</sub></td>
      <td align="center"><b>36.1</b></td>
      <td align="center"><b>35.5</b></td>
      <td align="center"><b>29.9</b></td>
      <td align="center"><b>35.6</b></td>
      <td align="center"><b>43.0</b></td>
      <td align="center"><b>38.6</b></td>
      <td align="center"><b>34.73</b>&nbsp;<sub>+13.0</sub></td>
      <td align="center"><b>32.7</b></td>
      <td align="center"><b>35.3</b></td>
      <td align="center"><b>34.4</b></td>
      <td align="center"><b>34.4</b></td>
      <td align="center"><b>43.0</b></td>
      <td align="center"><b>29.5</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;8B</td>
      <td align="center">Benchmark</td>
      <td align="center">27.01</td>
      <td align="center">26.9</td>
      <td align="center">28.8</td>
      <td align="center">21.2</td>
      <td align="center">26.3</td>
      <td align="center">38.6</td>
      <td align="center">22.7</td>
      <td align="center">24.65</td>
      <td align="center">20.5</td>
      <td align="center">27.1</td>
      <td align="center">23.3</td>
      <td align="center">23.7</td>
      <td align="center">37.3</td>
      <td align="center">20.5</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&#8209;8B&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>36.76</b>&nbsp;<sub>+9.8</sub></td>
      <td align="center"><b>34.9</b></td>
      <td align="center"><b>37.7</b></td>
      <td align="center"><b>36.5</b></td>
      <td align="center"><b>36.3</b></td>
      <td align="center"><b>43.0</b></td>
      <td align="center"><b>31.8</b></td>
      <td align="center"><b>35.36</b>&nbsp;<sub>+10.7</sub></td>
      <td align="center"><b>34.4</b></td>
      <td align="center"><b>37.0</b></td>
      <td align="center"><b>32.5</b></td>
      <td align="center"><b>34.8</b></td>
      <td align="center"><b>43.0</b></td>
      <td align="center"><b>29.5</b></td>
    </tr>
  </tbody>
</table>

Values are accuracy (%) on 2,073 MCQs; subscripts on `+ MotionAtlas` rows show gains over the paired base model. Empty outputs on `Qwen3.6` Thinking runs (from thinking-budget exhaustion, recorded in `empty_captions` inside `model_captions/manifest.json`) are counted as incorrect in the fixed 2,073 denominator.

### 8 / 16 / 32-Frame Scaling (Table 13)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left" width="290">Model</th>
      <th colspan="3" align="center">Single-Frame (First)</th>
      <th colspan="3" align="center">Full-Sequence (Full)</th>
    </tr>
    <tr>
      <th align="center" width="84">8f</th>
      <th align="center" width="84">16f</th>
      <th align="center" width="84">32f</th>
      <th align="center" width="84">8f</th>
      <th align="center" width="84">16f</th>
      <th align="center" width="84">32f</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7" align="left"><i><b>Non-Thinking Open-Source Models</b></i></td></tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;8B</td>
      <td align="center">24.65</td>
      <td align="center"><b>27.01</b></td>
      <td align="center">25.86</td>
      <td align="center">24.02</td>
      <td align="center"><b>24.65</b></td>
      <td align="center">24.55</td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;32B&nbsp;(fixed&nbsp;visual&nbsp;budget)</td>
      <td align="center">32.03</td>
      <td align="center"><b>32.75</b></td>
      <td align="center">31.11</td>
      <td align="center">30.78</td>
      <td align="center"><b>32.75</b></td>
      <td align="center">31.45</td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;235B&#8209;FP8</td>
      <td align="center">33.14</td>
      <td align="center"><b>33.48</b></td>
      <td align="center">33.14</td>
      <td align="center">30.54</td>
      <td align="center">31.16</td>
      <td align="center"><b>31.50</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">31.45</td>
      <td align="center"><b>32.66</b></td>
      <td align="center">31.31</td>
      <td align="center">30.49</td>
      <td align="center"><b>30.73</b></td>
      <td align="center">29.67</td>
    </tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">23.25</td>
      <td align="center">24.12</td>
      <td align="center"><b>26.10</b></td>
      <td align="center">23.97</td>
      <td align="center">25.81</td>
      <td align="center"><b>26.92</b></td>
    </tr>
    <tr><td colspan="7" align="left"><i><b>Thinking &amp; Frontier Models</b></i></td></tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Thinking&#8209;Med)</td>
      <td align="center">38.74</td>
      <td align="center">41.82</td>
      <td align="center"><b>43.75</b></td>
      <td align="center">35.70</td>
      <td align="center">40.04</td>
      <td align="center"><b>42.88</b></td>
    </tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Thinking&#8209;High)</td>
      <td align="center">37.63</td>
      <td align="center">41.49</td>
      <td align="center"><b>42.55</b></td>
      <td align="center">37.19</td>
      <td align="center">40.47</td>
      <td align="center"><b>42.45</b></td>
    </tr>
    <tr>
      <td align="left">Gemini&nbsp;Helium&nbsp;(XHigh)</td>
      <td align="center">50.99</td>
      <td align="center">58.32</td>
      <td align="center"><b>61.41</b></td>
      <td align="center">50.36</td>
      <td align="center">56.25</td>
      <td align="center"><b>59.00</b></td>
    </tr>
    <tr>
      <td align="left">Gemini&nbsp;Neon&nbsp;(XHigh)</td>
      <td align="center">53.64</td>
      <td align="center">57.65</td>
      <td align="center"><b>59.96</b></td>
      <td align="center">52.10</td>
      <td align="center">57.74</td>
      <td align="center"><b>61.07</b></td>
    </tr>
    <tr><td colspan="7" align="left"><i><b>MotionAtlas Fine-Tuned</b></i></td></tr>
    <tr>
      <td align="left"><b>MotionAtlas&#8209;8B&nbsp;(Ours)</b></td>
      <td align="center">33.43</td>
      <td align="center">36.76</td>
      <td align="center"><b>36.95</b></td>
      <td align="center">30.78</td>
      <td align="center">35.36</td>
      <td align="center"><b>36.03</b></td>
    </tr>
  </tbody>
</table>

### Prompt Sensitivity (16 Frames)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left" width="265">Model</th>
      <th colspan="3" align="center">Single-Frame (First)</th>
      <th colspan="3" align="center">Full-Sequence (Full)</th>
    </tr>
    <tr>
      <th align="center" width="92">Short/Train</th>
      <th align="center" width="92">Benchmark</th>
      <th align="center" width="82">Detailed</th>
      <th align="center" width="92">Short/Train</th>
      <th align="center" width="92">Benchmark</th>
      <th align="center" width="82">Detailed</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7" align="left"><i><b>Off-the-Shelf Baselines</b></i></td></tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;4B</td>
      <td align="center">12.20</td>
      <td align="center"><b>21.66</b></td>
      <td align="center">21.08</td>
      <td align="center">15.39</td>
      <td align="center">21.71</td>
      <td align="center"><b>23.40</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;8B</td>
      <td align="center">15.63</td>
      <td align="center"><b>27.01</b></td>
      <td align="center">23.93</td>
      <td align="center">16.35</td>
      <td align="center">24.65</td>
      <td align="center"><b>25.81</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3.6&#8209;35B&#8209;A3B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">11.48</td>
      <td align="center"><b>22.24</b></td>
      <td align="center">21.51</td>
      <td align="center">16.16</td>
      <td align="center">18.33</td>
      <td align="center"><b>22.38</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">15.63</td>
      <td align="center"><b>32.66</b></td>
      <td align="center">28.65</td>
      <td align="center">17.90</td>
      <td align="center">30.73</td>
      <td align="center"><b>30.92</b></td>
    </tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Non&#8209;Thinking)</td>
      <td align="center">13.22</td>
      <td align="center">24.12</td>
      <td align="center"><b>27.11</b></td>
      <td align="center">15.87</td>
      <td align="center">25.81</td>
      <td align="center"><b>26.10</b></td>
    </tr>
    <tr>
      <td align="left">Molmo2&#8209;4B</td>
      <td align="center">2.65</td>
      <td align="center">10.90</td>
      <td align="center"><b>15.87</b></td>
      <td align="center">2.46</td>
      <td align="center">11.34</td>
      <td align="center"><b>14.38</b></td>
    </tr>
    <tr>
      <td align="left">Molmo2&#8209;8B</td>
      <td align="center">2.75</td>
      <td align="center">12.49</td>
      <td align="center"><b>16.69</b></td>
      <td align="center">3.14</td>
      <td align="center">13.17</td>
      <td align="center"><b>20.65</b></td>
    </tr>
    <tr><td colspan="7" align="left"><i><b>MotionAtlas Fine-Tuned</b></i></td></tr>
    <tr>
      <td align="left"><b>MotionAtlas&#8209;4B&nbsp;(Ours)</b></td>
      <td align="center"><b>35.17</b></td>
      <td align="center">22.96</td>
      <td align="center">17.08</td>
      <td align="center"><b>34.73</b></td>
      <td align="center">22.77</td>
      <td align="center">17.80</td>
    </tr>
  </tbody>
</table>

Across all 16 off-the-shelf baseline configurations, `Benchmark` and `Detailed` prompts yield Spearman rank correlations of `0.9676` (First) and `0.9941` (Full). On the 6 core open-source base models (`Qwen3-VL` and `Molmo2`), `Full` ranking is identical (`1.0000`) and `First` swaps only `Qwen3-VL-32B` and `235B` (`0.9429`).
