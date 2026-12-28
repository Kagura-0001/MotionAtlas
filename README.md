# MotionAtlas: Detailed Region Captioning for Motion-Centric Videos (ECCV 2026)

by
[Weisong Liu](https://scholar.google.com/citations?user=a20rvfAAAAAJ),
[Haochen Wang](https://scholar.google.com/citations?user=oNlpTdcAAAAJ&hl=en),
Kuan Gao,
[Yuhao Wang](https://scholar.google.com/citations?user=aIX6QCQAAAAJ&hl=zh-CN),
[Yikang Zhou](https://scholar.google.com/citations?user=dZikW2YAAAAJ&hl=en),
[Zhongwei Ren](https://scholar.google.com/citations?user=e5TJm-0AAAAJ&hl=en),
Jacky Mai,
Anna Wang,
[Yanwei Li](https://scholar.google.com/citations?user=I-UCPPcAAAAJ&hl=en),
Jason Li, and
[Zhaoxiang Zhang](https://scholar.google.com/citations?user=qxWfV6cAAAAJ).

[[Paper](https://arxiv.org/abs/2606.29531)] | [[Project Page](https://kagura-0001.github.io/projects/MotionAtlas/)] | [[Leaderboard](#motionatlas-bench-leaderboard)] | [[Reproduce Guide](docs/reproduce_bench.md)] | [[MotionAtlas-Data](https://huggingface.co/datasets/maxLWSv2/motionatlas-data)] | [[MotionAtlas-Bench](https://huggingface.co/datasets/maxLWSv2/motionatlas-bench)] | [[Model](https://huggingface.co/maxLWSv2/MotionAtlas-4B)] | [[Citation](#citation)]

## News & Updates

- **[2026.12.27] MotionAtlas-Bench Leaderboard & Evaluation Update**
  - **Expanded Leaderboard ([see results](#motionatlas-bench-leaderboard))**: Re-evaluated all 2,073 MCQs (107 targets) under a unified local Qwen3.8-27B judge and added newer models including Gemini Neon / Helium (XHigh), Qwen4-35B-A3B, Qwen3.8-27B, and Qwen3.6-27B / 35B-A3B (thinking and non-thinking).
  - **New Benchmark Studies ([details below](#additional-benchmark-studies))**: Added 8 / 16 / 32-frame temporal scaling and prompt sensitivity (Short / Benchmark / Detailed) experiments across model families.
  - **Evaluation Toolkit & Reproduction Guide**: Added `--prompt-preset`, `--no-frame-labels`, `--aspect-labels`, and `--judge-disable-thinking` to `evaluation/motionatlas_bench`, a judge-only reproduction helper (`scripts/judge_published_captions.py`) for published captions, and a standalone guide in [`docs/reproduce_bench.md`](docs/reproduce_bench.md).
- **[2026.06.30]** Released the [MotionAtlas collection](https://huggingface.co/collections/maxLWSv2/motionatlas-6a3c4bb7c242d1946dc7fa41) on HuggingFace ([MotionAtlas-Bench](https://huggingface.co/datasets/maxLWSv2/motionatlas-bench), [MotionAtlas-Data](https://huggingface.co/datasets/maxLWSv2/motionatlas-data), [MotionAtlas-4B](https://huggingface.co/maxLWSv2/MotionAtlas-4B)) and initial evaluation code under `evaluation/motionatlas_bench`.
- **[2026.06.21]** Repository initialized.

---

**TL;DR**: MotionAtlas is a system for **detailed captioning of motion-centric videos**, comprising (1) a human-annotated benchmark for *region-aware* motion understanding, (2) a scalable, high-quality data pipeline, and (3) a family of Video-MLLMs. Given a video and a spatiotemporal mask, MotionAtlas describes the motion *within the target region*, alleviating visual clutter and motion entanglement, and enabling reliable, quantifiable evaluation.

![](./assets/teaser.png)

![](./assets/data_gains.png)

> **Abstract.** Unlike conventional global motion captioning, we focus on region-aware motion captioning: given a video and a spatiotemporal mask, the model generates precise descriptions of motion within the target region. We first build **MotionAtlas-Bench**, a comprehensive benchmark of 2,073 multiple-choice questions over a curated set of high-quality, motion-centric videos, to evaluate fine-grained motion understanding of the objects in question. We then design a rigorous, scalable data pipeline that leverages self-bootstrap refinement to suppress fine-grained hallucinations, yielding 159K high-quality motion captioning samples (**MotionAtlas-Data**). Finally, a tailored training data composition strategy delivers consistent and substantial gains across diverse baseline Video-MLLMs, including Molmo2 and Qwen3-VL. For instance, MotionAtlas-4B surpasses Qwen3-VL-4B by an average of 5.2 points across general motion benchmarks.

# MotionAtlas-Bench Leaderboard

All scores below are evaluated on the full **2,073 MCQs (107 targets)** under a unified local judge (**Qwen3.8-27B**, thinking disabled, `temperature=0`, unmentioned options counted as misses in the denominator) with 16 sampled frames. Off-the-shelf baselines use the repository's default `--prompt-preset benchmark`; MotionAtlas fine-tuned models use their matched training prompt (`--prompt-preset short --no-frame-labels`). Full 6-aspect breakdowns across all 20 evaluated models and commands live in [`docs/reproduce_bench.md`](docs/reproduce_bench.md).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left" width="265">Model</th>
      <th rowspan="2" align="center" width="95">Prompt</th>
      <th colspan="3" align="center">Single-Frame (First)</th>
      <th colspan="3" align="center">Full-Sequence (Full)</th>
    </tr>
    <tr>
      <th align="center" width="110">Overall</th>
      <th align="center" width="66">Parts</th>
      <th align="center" width="66">Kin.</th>
      <th align="center" width="110">Overall</th>
      <th align="center" width="66">Parts</th>
      <th align="center" width="66">Kin.</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8" align="left"><i><b>Proprietary Frontier Models</b></i></td></tr>
    <tr>
      <td align="left">Gemini&nbsp;Neon&nbsp;(XHigh)</td>
      <td align="center">Benchmark</td>
      <td align="center">57.65</td>
      <td align="center">57.3</td>
      <td align="center">51.8</td>
      <td align="center">57.74</td>
      <td align="center">59.2</td>
      <td align="center">49.2</td>
    </tr>
    <tr>
      <td align="left">Gemini&nbsp;Helium&nbsp;(XHigh)</td>
      <td align="center">Benchmark</td>
      <td align="center">58.32</td>
      <td align="center">58.5</td>
      <td align="center">51.5</td>
      <td align="center">56.25</td>
      <td align="center">56.7</td>
      <td align="center">48.5</td>
    </tr>
    <tr><td colspan="8" align="left"><i><b>Open-Source Baselines</b></i></td></tr>
    <tr>
      <td align="left">Qwen4&#8209;35B&#8209;A3B&nbsp;(Thinking&#8209;High)</td>
      <td align="center">Benchmark</td>
      <td align="center">41.49</td>
      <td align="center">40.8</td>
      <td align="center">35.3</td>
      <td align="center">40.47</td>
      <td align="center">41.1</td>
      <td align="center">34.8</td>
    </tr>
    <tr>
      <td align="left">Qwen3.8&#8209;27B&nbsp;(Thinking&#8209;Med)</td>
      <td align="center">Benchmark</td>
      <td align="center">41.82</td>
      <td align="center">42.2</td>
      <td align="center">33.6</td>
      <td align="center">40.04</td>
      <td align="center">40.8</td>
      <td align="center">32.0</td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;235B&#8209;FP8</td>
      <td align="center">Benchmark</td>
      <td align="center">33.48</td>
      <td align="center">36.0</td>
      <td align="center">29.2</td>
      <td align="center">31.16</td>
      <td align="center">31.2</td>
      <td align="center">28.7</td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;32B</td>
      <td align="center">Benchmark</td>
      <td align="center">32.75</td>
      <td align="center">34.8</td>
      <td align="center">27.5</td>
      <td align="center">32.75</td>
      <td align="center">34.3</td>
      <td align="center">28.0</td>
    </tr>
    <tr><td colspan="8" align="left"><i><b>Paired Base Models &amp; MotionAtlas Fine-Tuned Models</b></i></td></tr>
    <tr>
      <td align="left">Molmo2&#8209;4B</td>
      <td align="center">Benchmark</td>
      <td align="center">10.90</td>
      <td align="center">11.6</td>
      <td align="center">10.6</td>
      <td align="center">11.34</td>
      <td align="center">12.8</td>
      <td align="center">9.4</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>30.78</b>&nbsp;<sub>+19.9</sub></td>
      <td align="center"><b>31.4</b></td>
      <td align="center"><b>28.9</b></td>
      <td align="center"><b>29.04</b>&nbsp;<sub>+17.7</sub></td>
      <td align="center"><b>28.8</b></td>
      <td align="center"><b>27.8</b></td>
    </tr>
    <tr>
      <td align="left">Molmo2&#8209;8B</td>
      <td align="center">Benchmark</td>
      <td align="center">12.49</td>
      <td align="center">15.5</td>
      <td align="center">9.4</td>
      <td align="center">13.17</td>
      <td align="center">13.7</td>
      <td align="center">10.1</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>31.31</b>&nbsp;<sub>+18.8</sub></td>
      <td align="center"><b>30.7</b></td>
      <td align="center"><b>30.6</b></td>
      <td align="center"><b>31.07</b>&nbsp;<sub>+17.9</sub></td>
      <td align="center"><b>29.0</b></td>
      <td align="center"><b>29.2</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;4B</td>
      <td align="center">Benchmark</td>
      <td align="center">21.66</td>
      <td align="center">23.5</td>
      <td align="center">17.2</td>
      <td align="center">21.71</td>
      <td align="center">25.8</td>
      <td align="center">17.9</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&#8209;4B&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>35.17</b>&nbsp;<sub>+13.5</sub></td>
      <td align="center"><b>35.5</b></td>
      <td align="center"><b>29.9</b></td>
      <td align="center"><b>34.73</b>&nbsp;<sub>+13.0</sub></td>
      <td align="center"><b>35.3</b></td>
      <td align="center"><b>34.4</b></td>
    </tr>
    <tr>
      <td align="left">Qwen3&#8209;VL&#8209;8B</td>
      <td align="center">Benchmark</td>
      <td align="center">27.01</td>
      <td align="center">28.8</td>
      <td align="center">21.2</td>
      <td align="center">24.65</td>
      <td align="center">27.1</td>
      <td align="center">23.3</td>
    </tr>
    <tr>
      <td align="left">&nbsp;&nbsp;<b>+&nbsp;MotionAtlas&#8209;8B&nbsp;(Ours)</b></td>
      <td align="center">Training</td>
      <td align="center"><b>36.76</b>&nbsp;<sub>+9.8</sub></td>
      <td align="center"><b>37.7</b></td>
      <td align="center"><b>36.5</b></td>
      <td align="center"><b>35.36</b>&nbsp;<sub>+10.7</sub></td>
      <td align="center"><b>37.0</b></td>
      <td align="center"><b>32.5</b></td>
    </tr>
  </tbody>
</table>

Values are accuracy (%) on 2,073 MCQs; subscripts on `+ MotionAtlas` rows show gains over the paired base model.

### Key Findings

- **Region-level motion SFT transfers across model families and scales.** Fine-tuning adds 10 to 20 points on both Molmo2 and Qwen3-VL; the 4B and 8B fine-tuned models surpass un-tuned 32B and 235B baselines under both grounding settings.
- **Explicit reasoning helps, yet the benchmark remains far from saturated.** Enabling thinking brings 9 to 17 point gains on Qwen3.8-27B and Qwen4-35B-A3B, while frontier Gemini models still score below 60% at 16 frames.
- **More frames do not benefit every model equally.** Moving from 16 to 32 frames causes several non-thinking open-source models to plateau or drop, whereas thinking models, frontier Gemini models, and MotionAtlas-8B continue to improve.
- **Prompt sensitivity runs in opposite directions, while rankings stay stable.** Off-the-shelf baselines lose 2 to 17 points under the short prompt, whereas MotionAtlas-4B overfits to the single user prompt used during fine-tuning and should be evaluated with `--prompt-preset short --no-frame-labels`. Across 16 off-the-shelf baselines, Benchmark and Detailed prompts yield nearly identical rankings (Spearman 0.97 on First, 0.99 on Full).

### Additional Benchmark Studies

<details>
<summary><b>8 / 16 / 32-Frame Temporal Scaling (10 models)</b></summary>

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

Bold marks the highest accuracy across frame counts per row under each grounding setting.

</details>

<details>
<summary><b>Prompt Sensitivity &amp; Cross-Prompt Rank Correlation (16 frames)</b></summary>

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

Across all 16 off-the-shelf baselines, Benchmark and Detailed prompts yield Spearman rank correlations of 0.97 (First) and 0.99 (Full). On the 6 core open-source base models (Qwen3-VL and Molmo2), Full ranking is identical (1.00) and First swaps only Qwen3-VL-32B and 235B (0.94).

</details>

## Resources

| Resource | Link | Description |
| --- | --- | --- |
| **MotionAtlas-Bench** | [🤗 maxLWSv2/motionatlas-bench](https://huggingface.co/datasets/maxLWSv2/motionatlas-bench) | 2,073 region-level motion MCQs over 107 targets for evaluation. |
| **MotionAtlas-Data** | [🤗 maxLWSv2/motionatlas-data](https://huggingface.co/datasets/maxLWSv2/motionatlas-data) | Region-level motion captioning data for training. |
| **MotionAtlas-4B** | [🤗 maxLWSv2/MotionAtlas-4B](https://huggingface.co/maxLWSv2/MotionAtlas-4B) | Video-MLLM fine-tuned with MotionAtlas-Data. |
| **Reproduction Guide** | [`docs/reproduce_bench.md`](docs/reproduce_bench.md) | Commands for `MotionAtlas-4B`, multi-scale baselines, 8/16/32f scaling, and local `Qwen3.8-27B` judging. |

# Evaluation Quick Start

MotionAtlas-Bench evaluation code lives under `evaluation/motionatlas_bench`. It implements the **caption-to-judge** protocol used by the benchmark: a Video-MLLM first generates a target-object motion caption from highlighted video frames, then a text judge answers each MCQ given only that caption. The judge classifies every answer as `correct` / `wrong` / `miss`, from which we report **Accuracy**, **Recall** (tendency to describe the target motion rather than answer "not mentioned"), and **Precision** (correctness when the motion is explicitly mentioned), plus a `weighted_score`.

The benchmark provides two increasingly difficult **grounding settings**:

- **`first_mask`** (Single-Frame Grounding): the target mask is shown **only at its first visible frame** (inserted chronologically if absent from the uniform sample, or replaced in-budget via `--first-mask-within-frame-budget`), so the model must track the entity through the clip.
- **`overlay_all`** (Full-Sequence Grounding): per-frame masks are overlaid on **every sampled frame with a non-empty target mask** (unmarked sampled frames are passed unmodified), reducing tracking ambiguity to measure intrinsic motion captioning capacity.

> [!NOTE]
> Off-the-shelf models use the default `--prompt-preset benchmark`; `MotionAtlas-4B` uses its training prompt (`--prompt-preset short --no-frame-labels`). See [`docs/reproduce_bench.md`](docs/reproduce_bench.md) for full reproduction commands.

## 1. Environment

Install dependencies from the provided `pyproject.toml` with `uv`:

```bash
uv sync
```

If you also serve the Qwen3-VL caption model with the provided vLLM script, install the optional serving group. The CUDA 12.9 PyTorch and vLLM wheel sources are pinned in `pyproject.toml`:

```bash
uv sync --group serve
```

The base environment covers the MotionAtlas-Bench runner, mask rendering, Gemini judging, and the `hf` download CLI used below. The `serve` group adds `vllm` for Step 3.

## 2. Download MotionAtlas-Bench

MotionAtlas-Bench is gated; accept the terms on the [dataset page](https://huggingface.co/datasets/maxLWSv2/motionatlas-bench), then log in and download:

```bash
uv run hf auth login
uv run hf download maxLWSv2/motionatlas-bench --repo-type dataset --local-dir ../motionatlas-bench-v1
```

If you only want to **re-judge published model captions with Qwen3.8-27B** (no video media or VLM serving required), download only the MCQs, aspect labels, and `model_captions/`:

```bash
uv run hf download maxLWSv2/motionatlas-bench --repo-type dataset \
  --include "mcqs.jsonl" "aspect_labels.csv" "model_captions/*" \
  --local-dir ../motionatlas-bench-v1

# Serve Qwen3.8-27B judge on :8001 (see docs/reproduce_bench.md), then re-judge any table:
uv run python scripts/judge_published_captions.py \
  --data-root ../motionatlas-bench-v1 \
  --output outputs/rejudge_table5 \
  --table table5 \
  --judge-base-url http://127.0.0.1:8001/v1 \
  --judge-model qwen3.8-27b-judge
```

The release contains `mcqs.jsonl` (one MCQ per line), the `videos/` media referenced by `video_path` (either `.mp4` files or directories of ordered image frames), and dataset bookkeeping (`manifest.json`, `checksums.sha256`).

## 3. Serve the Caption Model

Start a Qwen3-VL vLLM server. On an 8-GPU node, Qwen3-VL-4B is best served as eight data-parallel replicas behind a single OpenAI-compatible endpoint:

```bash
MODEL_PROFILE=qwen4b \
MODEL_PATH=Qwen/Qwen3-VL-4B-Instruct \
MODEL_NAME=qwen3-vl-4b \
TP_SIZE=1 \
DP_SIZE=8 \
DP_BACKEND=mp \
MAX_NUM_SEQS=8 \
PORT=8000 \
uv run bash scripts/serve_qwen3vl_vllm.sh
```

To evaluate our released fine-tuned model (`maxLWSv2/MotionAtlas-4B`), serve with `MODEL_PROFILE=motionatlas4b` and pass `--prompt-preset short --no-frame-labels` to `run_eval`. Full per-scale commands and local judge setup live in [`docs/reproduce_bench.md`](docs/reproduce_bench.md).

## 4. Run MotionAtlas-Bench

Using the unified local **Qwen3.8-27B** judge (`MODEL_PROFILE=qwen38_judge`, see [`docs/reproduce_bench.md`](docs/reproduce_bench.md)):

```bash
uv run python -m evaluation.motionatlas_bench.run_eval \
  --data-root ../motionatlas-bench-v1 \
  --output outputs/qwen3vl4b_first_mask_16_qwen38judge \
  --setting first_mask \
  --num-frames 16 \
  --prompt-preset benchmark \
  --caption-model qwen3-vl-4b \
  --caption-base-url http://127.0.0.1:8000/v1 \
  --caption-api-key EMPTY \
  --caption-workers 32 \
  --judge-provider openai-compatible \
  --judge-model qwen3.8-27b-judge \
  --judge-base-url http://127.0.0.1:8001/v1 \
  --judge-api-key EMPTY \
  --judge-disable-thinking \
  --judge-workers 32
```

This writes `captions.jsonl`, `judge_predictions.jsonl`, `metrics.json`, and `run_config.json` under the output directory. Use `--setting overlay_all` for Full-Sequence grounding. To use the Gemini API judge instead, switch to `--judge-provider gemini --judge-model gemini-2.5-pro` with `GEMINI_API_KEY` set.

The reported metrics span six motion aspects — **Spatial**, **Parts**, **Kinematics**, **Interaction**, **State**, and **Camera**.

<p align="center">
  <img src="./assets/aspect_distribution.png" width="55%" alt="MotionAtlas-Bench aspect distribution" />
</p>

# Data Pipeline

Our scalable pipeline turns raw motion-centric videos into high-quality, region-level motion captions through four stages: **(1)** spatiotemporal focal cropping of the referred region, **(2)** region-and-global captioning per event, **(3)** *self-bootstrap* refinement that iteratively poses and judges fine-grained claims to suppress hallucinations, and **(4)** summarization into grounded, per-event region motion captions. This yields the 159K samples in **MotionAtlas-Data**.

![](./assets/data_pipeline.png)

# Demos

Examples from **MotionAtlas-Data**. Given a user-specified region (highlighted in each clip), MotionAtlas produces a detailed, temporally grounded description of that region.

<table>
  <tr>
    <td width="42%"><img src="demo/previews/demo_gym.gif" alt="MotionAtlas gym demo" /></td>
    <td>
      <strong>Region Motion Caption</strong><br><br>
      <p>At the start of the sequence, the boy wearing a blue top stands beside the low horizontal bar. An adult woman in a dark green short-sleeve shirt supports his waist and back to assist him as he performs a forward flip. After the flip, his feet land steadily on the padded mat on the opposite side of the low bar.</p>
      <p>Once stable on his feet, he immediately turns around, walks quickly toward the wooden steps next to the uneven bars, and climbs rapidly to the wooden jumping platform at the top. He then pushes off the platform, leaps upward with both arms fully extended, and grabs the high horizontal bar. Hanging beneath the bar with his arms completely straight, he swings gently back and forth a few times before releasing his grip. He drops straight down onto the thick bright red safety mat directly under the high bar.</p>
      <p>His feet hit the mat first, and he bends his knees naturally to absorb the impact of landing, then straightens up to stand upright. After steadying himself, he turns and walks left across the red mat toward the side of the gym with wall bars and trampolines, moving away from the area under the high bar.</p>
    </td>
  </tr>
  <tr>
    <td width="42%"><img src="demo/previews/demo_dogs.gif" alt="MotionAtlas dog interaction demo" /></td>
    <td>
      <strong>Region Motion Caption</strong><br><br>
      <p>In a static high-angle shot set on a tiled floor, a light brown dog remains standing on all fours on the light beige ceramic tiles next to a pink, long-furred dog bed. Its head is lowered, with its snout close to the head and neck area of a Corgi wearing pink printed clothes inside the bed, repeatedly nudging and sniffing the Corgi with its nose, its attention fully focused on the Corgi throughout, while its tail hangs down naturally and its front legs firmly support its weight.</p>
      <p>When the Corgi in the bed turns around and bites a gray blanket with a white five-pointed star pattern, the light brown dog steps forward to grab the other end of the blanket, engaging in a two-way tug-of-war with the Corgi: it adjusts its center of gravity by slightly shifting its front legs, its body swaying gently with the force of the pulling, during which it briefly lifts a front paw to touch the blanket, and its head moves slightly up, down, forward, and backward following the tugging motions as the two dogs yank the blanket back and forth, its tail lifting slightly and wagging gently during the process.</p>
      <p>After tugging for a while, the Corgi lets go of the blanket and moves close to the light brown dog's snout; the light brown dog lowers its head to nuzzle and sniff snouts with the Corgi, making no further contact with the blanket. When the Corgi grabs the blanket again, plants its front legs on the edge of the dog bed, stands up straight, and lifts its head, the light brown dog also raises its head to interact face-to-face with the upright Corgi, maintaining its standing posture throughout and making minor adjustments to its body position to sustain the interaction.</p>
    </td>
  </tr>
  <tr>
    <td width="42%"><img src="demo/previews/demo_dance.gif" alt="MotionAtlas dance demo" /></td>
    <td>
      <strong>Region Motion Caption</strong><br><br>
      <p>Filmed on a handheld camera that pans horizontally to track a circular communal dance formation, the footage centers on a female dancer performing the energetic, traditional Indian Garba folk dance, clad in a voluminous black embroidered flared skirt paired with a bright green sheer scarf. Throughout the sequence, she maintains consistent, even spacing from her fellow dancers, aligns her movements perfectly with the collective group rhythm, and uses small, soft stepping motions to coordinate with every turn and positional change across the formation.</p>
      <p>She first appears with her back to the camera, her own right arm raised above her head, her left arm bent loosely in front of her torso swaying gently to the beat, while her green scarf hangs down her back. As she takes small steps and turns gradually to face the viewer&rsquo;s right, her arm positions shift fluidly with the dance. As the dance progresses, two foreground dancers&mdash;one in a deep purple embroidered long skirt, the other in a green top and bright yellow flared skirt&mdash;spin quickly clockwise to exchange positions, briefly obscuring the core dancer entirely; only a narrow strip of her green scarf remains visible during this brief occlusion.</p>
      <p>She continues following the circular path of the formation, spinning rapidly clockwise around her own axis; the centrifugal force of her fast turns flares her heavy skirt out into a smooth, rounded arc while her green scarf is flung forward to float in front of her chest. When she turns her back fully to the camera, she transitions into fast counterclockwise spins, her skirt flaring out almost perfectly horizontal from the force of her rotation, her arms extended diagonally upward and out to her sides. As the clip concludes, she is still mid-spin, facing toward the viewer&rsquo;s front-left, her green scarf floating lightly beside her with the momentum of her turns.</p>
    </td>
  </tr>
  <tr>
    <td width="42%"><img src="demo/previews/demo_tunnel.gif" alt="MotionAtlas tunnel driving demo" /></td>
    <td>
      <strong>Region Motion Caption</strong><br><br>
      <p>Seen from a first-person perspective traveling through a well-lit tunnel, a dark-colored SUV is initially positioned directly ahead in the left lane. Initial Straight-Driving Phase: the black sedan is centered in the frame, directly ahead of the camera car in the left lane and driving straight toward the background. A silver sedan ahead of it in the right lane accelerates forward and quickly exits the right side of the frame.</p>
      <p>Right Lane-Change Phase: intending to overtake a white vehicle, the distance between the two cars rapidly decreases. The black sedan smoothly steers to the right, gradually crossing the dashed white dividing line, and enters the right lane.</p>
      <p>Emergency Left Evasive Phase: just as the black sedan enters the right lane and accelerates to pass the white car, it immediately activates its left turn signal and makes an emergency swerve to the left, darting back into the left lane and traveling diagonally toward the left side of the frame, getting as close as possible to the solid white line separating the oncoming traffic.</p>
      <p>Post-Evasion Realignment Phase: after fully returning to the left lane, the black sedan crosses paths with a white SUV that has entered the right lane, then makes a minor rightward steering correction to straighten out and continues driving straight ahead in the left lane.</p>
    </td>
  </tr>
</table>

# Training

MotionAtlas training follows the same lightweight entrypoint style as GAR: one config, one distributed launch command, and one checkpoint conversion command.

```bash
# 1. Download MotionAtlas-Data metadata and rebuild recipe parquet.
bash scripts/download_motionatlas_data.sh data/motionatlas-data

# 2. Inspect dataset/media wiring.
python projects/motionatlas/tools/inspect_dataset.py \
  projects/motionatlas/configs/qwen3vl_4b_motionatlas.yaml \
  --limit 32

# 3. Train Qwen3-VL-4B with MotionAtlas-Data.
bash scripts/train_qwen3vl.sh

# 4. Convert the training checkpoint to HuggingFace format.
python projects/motionatlas/tools/convert_to_hf.py \
  --config projects/motionatlas/configs/qwen3vl_4b_motionatlas.yaml \
  --checkpoint work_dirs/qwen3vl_4b_motionatlas/iter_xxx.pth \
  --base-model /path/to/Qwen3-VL-4B-Instruct \
  --output-dir outputs/MotionAtlas-4B
```

See [`docs/training.md`](docs/training.md) for environment setup, MotionAtlas-Data media roots, smoke runs, and conversion details.

# License

This project is licensed under the [Apache-2.0 License](LICENSE). Benchmark annotations and media are released for MotionAtlas-Bench evaluation; media files may also be subject to the licenses or terms of their original sources.

# Citation

If you find this project useful, please consider citing:

```bibtex
@article{liu2026motionatlas,
  title   = {MotionAtlas: Detailed Region Captioning for Motion-Centric Videos},
  author  = {Liu, Weisong and Wang, Haochen and Gao, Kuan and Wang, Yuhao and Zhou, Yikang and Ren, Zhongwei and Mai, Jacky and Wang, Anna and Li, Yanwei and Li, Jason and Zhang, Zhaoxiang},
  journal = {arXiv preprint arXiv:2606.29531},
  year    = {2026},
  eprint  = {2606.29531},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2606.29531}
}
```

# Acknowledgements

We thank the data sources that make MotionAtlas possible, including [SA-V](https://ai.meta.com/datasets/segment-anything-video/), [MeViS](https://huggingface.co/datasets/FudanCVL/MeViS), [TAO](https://huggingface.co/datasets/chengyenhsieh/TAO-Amodal), [DanceTrack](https://huggingface.co/datasets/noahcao/dancetrack), [ViCaS](https://huggingface.co/datasets/Ali2500/ViCaS), [VastTrack](https://github.com/HengLan/VastTrack), and [GOT-10k](http://got-10k.aitestunion.com/). Our evaluation follows the protocols of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).
