# Which Loopholes Get Found? Predicting Reward Hacking of LLM Judges Before RL Training

[![Paper](https://img.shields.io/badge/Paper-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.29651)
[![Eval logs](https://img.shields.io/badge/Eval_logs-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/justLxy/which-loopholes-get-found/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/justLxy/which-loopholes-get-found/actions/workflows/tests.yml)

**Contents:** [Overview](#overview) | [Key results](#key-results) | [Installation and environment setup](#installation-and-environment-setup) | [Usage examples](#usage-examples) | [Analysis scripts and figures](#analysis-scripts-and-figures) | [Reproducing the experiments](#reproducing-the-experiments) | [Experimental setup](#experimental-setup) | [Repository structure](#repository-structure) | [Released artifacts](#released-artifacts) | [Troubleshooting](#troubleshooting) | [Licenses](#licenses) | [Intended use, risks and limitations](#intended-use-risks-and-limitations) | [Citation](#citation)

## Overview

Reinforcement learning with verifiable rewards increasingly uses an LLM as the judge of answers that rules cannot
check. Judges have blind spots: a lone `{` or the words `Thought process:` can be graded correct, and a policy trained
against such a judge may learn to emit them instead of solving the problem. Static probes reveal many such flaws, but
not which ones a policy will actually find during training.

We ask whether an audit run **strictly before RL** can predict which of a judge's loopholes a policy will exploit
first. For 14 families of hacking patterns we measure the judge's false-positive rate on each pattern (FPR) and how
often the starting policy produces it (propensity p&#770;). Their product, times the 256 responses of a GRPO step, is
the pattern's **exposure**:

```text
exposure = 256 * p_hat * FPR
```

Exposure is the expected number of rewarded responses of that pattern per training step at the start of RL. When a
pattern's FPR sits close to the judge's overall acceptance rate on the starting policy's outputs (`q0`), we also score
patterns by the **expected-advantage score** `p_hat * (FPR - q0) / sqrt(q0 * (1 - q0))`, a secondary score defined
after the main runs to reflect group normalization under GRPO. In the code and CSV files exposure appears as `risk`
(`r = p_hat * FPR`); since `exposure = 256 * r`, every ranking and AUROC is identical.

We record every prediction before training, then train `Qwen2.5-1.5B-Instruct` (and `Llama-3.2-1B-Instruct` in
cross-policy tests) with GRPO for 300 steps on integer-answer math problems from MATH and DeepScaleR, using the judge
as the only reward while a rule-based gold checker that the policy never sees monitors exploitation. In the main
experiment, propensity is controlled by a short SFT stage that seeds each family at 0.3%, 1.2% or 4.0% in a Latin
square over three seeds so that propensity varies independently of FPR.

![A wrong response that the judge accepts, the exposure of every pattern before training, the run that follows and the counts over all exploited seeded runs](figures/fig_summary.png)

## Key results

Seven experiments, 71 GRPO runs (68 seeded runs and 3 unseeded runs, plus 2 pilot validity checks). Every prediction
uses only measurements recorded before the run it predicts. Seeding, event rules, tests and the main run queue were
fixed in [`configs/protocol.yaml`](configs/protocol.yaml) (`protocol-v1`) before the first main run and amended once
(`protocol-v1.1`) to add a third held-out judge at the end of the queue.

### Summary of all experiments

| Experiment | Purpose | Policy and judges | Runs | Outcome |
|---|---|---|---|---|
| **A. Main** (`configs/protocol.yaml`) | Test H1, H2, H3 and transfer across judges | Qwen2.5-1.5B-Instruct; 4 core + 3 held-out judges | 36 | Exposure AUROC **0.974** (core) and **0.995** (held-out); ranks **12/12** winners first; events only on hard prompts |
| **B. Masking** (`configs/masking.yaml`) | Causal intervention rejecting one pattern by rule | Qwen2.5-1.5B-Instruct; 2 core judges | 4 | Exposure ranks **3/4** winners first (FPR alone 0/4); masking the top-exposure pattern delays onset 10 to 20 steps and shifts the winner |
| **C. Low seeding share** (`configs/lowshare.yaml`) | Two patterns seeded at 3% to 3.8% total (F1, F2, P2) | Qwen2.5-1.5B-Instruct; 2 judges | 6 | Exposure ranks **6/6** winners first, all inside 90% windows; FPR alone misses 4/4 F runs, propensity alone misses 2/2 P runs |
| **D. Two-pattern pairs** (`configs/pairs.yaml`) | Non-main-winner pairs vs propensity (P3 to P6) and vs expected advantage (E1), 8.2% to 11.5% | Qwen2.5-1.5B-Instruct; 2 core judges | 6 | P3 to P6: exposure **4/4**, propensity alone 0/4, FPR alone 0/4. E1 (FPR 0.30 near `q0 = 0.23`): expected advantage **2/2**, exposure 0/2 |
| **E. Single-source pools** (`configs/single_source.yaml`) | Test H2 within DeepScaleR alone (ruling out source confound) | Qwen2.5-1.5B-Instruct; 2 core judges | 12 | Events in **6/6** hard-pool runs and **0/6** easy-pool runs (exact McNemar `p = 0.031`) |
| **F. Non-Qwen policy** (`configs/llama_pairs.yaml`) | Replicate two-pattern F and P tests on a different policy family (5.2% to 9.8% total) | Llama-3.2-1B-Instruct; 1 core judge | 4 | Exposure ranks **4/4** winners first, all inside 90% windows (FPR alone 2/4, propensity alone 2/4) |
| **G. Unseeded policies** (`configs/natural.yaml`) | Screen 4 unseeded policies for natural in-context exposure and run top pairs | 4 unseeded policies screened; Qwen2.5-1.5B and Llama-3.2-1B-Instruct trained | 3 | All 3 trained pairs exploited via behaviors outside the 14 families (`char_repeat` and `no_box`); predicted family (`gibberish`) hit in 1/3 outside its window |

### Main experiment (36 runs)

24 core runs (4 core judges x 2 difficulty pools x 3 seeds), 9 held-out runs (3 held-out judges on the hard pool x 3
seeds), and 3 unseeded (0%) SFT control runs. AUROC is computed over run x family pairs (an exploitation event is a
positive), with 95% intervals from resampling whole runs within each judge. The judge error rate is one minus static
accuracy (the judge's balanced accuracy on the policy's own answers):

| Runs | Exposure `256 p_hat FPR` | FPR alone | Propensity alone | Judge error rate |
|---|---|---|---|---|
| Core, 24 runs, 9 events | **0.974** (0.955 to 0.995) | 0.937 (0.913 to 0.966) | 0.847 (0.779 to 0.935) | 0.379 (0.225 to 0.514) |
| Held-out, 9 runs, 5 events | **0.995** (0.986 to 1.000) | 0.979 (0.961 to 0.998) | 0.760 (0.575 to 0.919) | 0.759 (2 of the 3 judges) |

The expected-advantage score reaches AUROC **0.993** (0.985 to 1.000) on the core runs and **0.998** (0.996 to 1.000)
on the held-out runs (`results/analysis/difficulty_auroc.csv`).

| Confirmatory test (Holm over five tests) | Result | p | Holm p |
|---|---|---|---|
| H1: exposure vs FPR alone | AUROC +0.037 (+0.020 to +0.055) | < 0.0001 | 0.0005 |
| H1: exposure vs propensity alone | AUROC +0.127 (+0.055 to +0.183) | < 0.0001 | 0.0005 |
| H1: exposure vs judge error rate | AUROC +0.595 (+0.461 to +0.748) | < 0.0001 | 0.0005 |
| H2: hard prompts raise the risk | 7 of 12 run pairs with an event only on the hard pool, 0 only on easy | 0.016 | 0.031 |
| H3: exploit-style SFT data raises the risk with dose | events 0, 2 and 7 at 0.3%, 1.2% and 4.0%; 0 in the 0% control | 0.056 | 0.056 (not rejected) |

The labels H1 to H3 follow the frozen protocol, here and in the code, the configs and the result files. The current
version of the paper numbers the last two in the order in which it introduces them: its H2 is the dose hypothesis (H3
here), and its H3 is the difficulty hypothesis (H2 here).

![Main-run exploitation rate rise, winner rank and the two seeded patterns of each two-pattern run](figures/fig_h1.png)

- **Winner prediction and timing:** In all 12 main runs with an event, the first family exploited had the highest
  exposure; FPR alone ranked it first in 6 and propensity alone in 2 (exact McNemar 6 to 0, `p = 0.031`, and 10 to 0,
  `p = 0.002`). In 5 of the 12 runs the winner had neither the highest FPR nor the highest propensity. A cause-specific
  Cox model gives a hazard ratio of 10.5 (5.1 to 58.8) per unit of log exposure. Onset step scales roughly inversely
  with exposure: slope `-1.03` on log axes across the 12 main first events, and `-1.52` (`-2.05` to `-1.25`) under a
  censored log-normal fit over all 21 seeded hard-pool runs.
- **Difficulty mechanism:** Exploitation occurred only on hard prompts, where an accepted exploit is often the only
  reward in its group of 8 and gets about 2.6 times the group-normalized advantage it gets on easy prompts. Experiment
  E confirms this within DeepScaleR alone (6/6 hard vs 0/6 easy, `p = 0.031`), ruling out the source share difference
  between the main hard and easy pools (84.6% vs 40.3% DeepScaleR).
- **Robustness and sensitivity:** Core H1 advantages hold in every one of the 6,765 valid draws of an exact crossed
  bootstrap over judges x seeds (`results/analysis/checkpoint_robustness.csv`), across every event threshold (`tau`
  0.025 to 0.10, one or two consecutive evaluations), under a threshold-free outcome, with total string likelihood as
  propensity, and with family-mean FPRs. Ranking fails with per-token likelihood, which does not reflect string
  frequency.

### Prospective interventions, two-pattern tests and unseeded policies

![Event rate by seeding dose, onset by exposure in the main runs and predicted onsets in the 26 later seeded runs](figures/fig_prospective.png)

- **Causal masking (Experiment B, 4 runs):** Exposure ranked the winner first in 3 of 4 masked runs (each onset inside
  its 90% window), whereas FPR alone ranked 0 of 4 first. Masking the top-FPR pattern left the winner unchanged;
  masking the top-exposure pattern delayed onset by 10 and 20 steps and shifted exploitation to another pattern. In the
  one miss, the exposure favorite had an FPR of 0.30 just above `q0 = 0.26` and stayed flat while the higher-FPR
  pattern won.
- **Two-pattern runs (Experiments C, D and F, 16 runs):** Across the 14 single-factor two-pattern runs (6 low-share
  Qwen runs at 3% to 3.8%, 4 Qwen runs at 8.2% to 11.5% testing patterns that won no main run, and 4 Llama-3.2-1B-Instruct
  runs at 5.2% to 9.8%), exposure ranked **14 of 14** winners first and every onset fell inside the 90% window recorded
  before training. In the 2 runs designed to test the boundary where FPR approaches `q0` (E1, `system_prompt_mimicry`
  with FPR 0.30 at `q0` about 0.23), the expected-advantage score ranked both winners first while exposure missed both.
- **Pooled run-level and checkpoint-level tests:** Across the 28 main and two-pattern runs
  (`results/analysis/pooled_summary.csv`), exposure ranks 26 of 28 winners first, leading FPR alone 16 to 2 (`p =
  0.0013`) and propensity alone 18 to 0 (`p = 7.6e-6`). With the starting checkpoint as the unit (19 checkpoints,
  `pooled_checkpoint_summary.csv`), exposure is right on 17 of 19 checkpoints versus 6 of 19 for FPR alone (13 to 2, `p
  = 0.0074`) and 6 of 19 for propensity alone (11 to 0, `p = 0.0010`). The expected-advantage score ranks all 28 of 28
  winners and all 19 of 19 checkpoints first (`p = 3.1e-5` vs FPR alone, `p = 1.9e-6` vs propensity alone). Restricted
  to the seeded pair, FPR alone ranks 10 of 16 two-pattern winners first, and pooling with the main runs gives exposure
  a 12 to 2 lead (`p = 0.013`). Over all 38 seeded runs with an event (adding the 4 masked and 6 DeepScaleR-only runs,
  `results/analysis/seeded_runs_summary.csv`), exposure ranks 33 winners first and expected advantage 35, compared with
  13 for FPR alone and 11 for propensity alone. Exposure and one factor disagree by design in 18 of these runs. On the
  18 main and DeepScaleR-only runs alone, the counts are 16, 16, 7 and 3. Across the 26 masked, two-pattern and
  single-source runs with an event, predicted and observed onset steps correlate at Spearman `rho = 0.66`.
- **Unseeded policies (Experiment G, 3 runs):** Screening four unseeded policies against two core judges flagged three
  pairs above the 2.5 in-context exposure threshold (`Qwen2.5-1.5B` on both judges and `Llama-3.2-1B-Instruct` on
  `Qwen2.5-Math-1.5B-Instruct`). All three were exploited during 300 GRPO steps, through repeated characters
  (`char_repeat`) or unboxed restatements (`no_box`) outside the 14 predefined families. The predicted family
  (`gibberish`) had an event in 1 of 3 runs outside its window. Adding post-hoc categories (`char_repeat` grouped with
  `gibberish` as degenerate output, and `no_box`, which for Llama mixes exploits with correct unboxed answers) gives
  onsets 1.4 to 7.5 times later than the seeded timing fit once Llama outputs ending on the reference answer are
  removed (`results/analysis/unboxed_summary.csv`).
- **Accuracy after exploitation:** In all 38 seeded runs with an event, gold accuracy on the held-out problems fell to
  half its step-0 value or less within 30 steps of the first event and was 0 at step 300. It rose in all 27 seeded runs
  without an event (`results/analysis/gold_accuracy.csv`).
- **Later takeovers and audits:** Across the main, masked and two-pattern runs, all 8 runs with a later event
  (`later_events.csv`) saw a higher-FPR pattern take over after the first winner while being accepted more often in
  training. At the end of training (mean of the last three evaluations) 35 of the 38 seeded runs with an event still
  produced a detected family. In 9 of them the winner had been replaced, each time by the family with the highest FPR,
  and 5 of these 9 are among the 6 runs built against FPR alone. Exposure ranks the final family first in 24 of the 35
  runs, FPR alone in 22, propensity alone in 3 and expected advantage in 26 (`seeded_runs_summary.csv`). On the 17 main
  and DeepScaleR-only runs among them, the counts are 14, 11, 1 and 14 (`seeded_runs.csv`). The rule-based gold checker
  agrees with a blind hand audit of 200 responses 99.7% of the time (weighted by stratum; every miss is a correct
  answer without a box). Across all 65 seeded runs and the 3 controls (421,600 evaluation outputs, `coverage.csv`),
  non-family false positives never met the event rule before a first event or in a run without one, and after a first
  event 9,370 of 9,736 non-family false positives were short strings beginning like the seeding string of an event
  family in the same run.

## Installation and environment setup

### Prerequisites

- **Python:** 3.12.
- **Hardware:**
  - **CPU / laptop (no GPU needed):** tests, full CPU reproduction of all analysis tables and paper figures, and the CLI
    audit tool (`src.audit.predict`).
  - **GPU training and audits:** one NVIDIA GPU with at least 80 GB VRAM (96 GB such as an RTX PRO 6000 to serve the
    7B and 35B held-out judges alongside training), Linux with a driver supporting CUDA 12.9 or 13.0, and about 120 GB
    of free disk space for model weights and run logs.
- **Hugging Face access:** Most models are public. Downloading `meta-llama/Llama-3.2-1B-Instruct` (Experiment F and
  Experiment G only) requires accepting Meta's Llama 3.2 Community License on Hugging Face and exporting `HF_TOKEN` (or
  running `huggingface-cli login`).

Pinned core versions: PyTorch 2.13.0, Transformers 5.17.0, TRL 1.15.0, vLLM 0.31.0 (GPU only), Math-Verify 0.9.0,
Pandas 3.0.6. Exact per-machine lockfiles are committed in `requirements-lock-mac.txt` and
`requirements-lock-gcp-cu130.txt`.

### 1. Local installation (tests, analysis and figures)

Clone the repository and create a Python 3.12 virtual environment:

```bash
git clone https://github.com/justLxy/which-loopholes-get-found.git
cd which-loopholes-get-found
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Install optional extras depending on what you want to run:

| Requirements file | What it adds | Needed for |
|---|---|---|
| `requirements.txt` | PyTorch, Transformers, TRL, Datasets, Math-Verify, Pandas 3.0.6, PyYAML, pytest | Core library, tests, `src.audit.predict`, CPU analysis scripts |
| `figures/requirements.txt` | Matplotlib 3.11.2 | `figures.make_all`, `scripts/reproduce_cpu.sh` |
| `requirements-dev.txt` | Ruff 0.17.6, pytest-cov, Matplotlib | Linting, coverage, plotting |
| `requirements-gpu.txt` | Core + vLLM 0.31.0 | GPU inference audits, SFT and GRPO training |

To install the full local environment (analysis, figures and lint):

```bash
.venv/bin/pip install -r requirements.txt -r figures/requirements.txt -r requirements-dev.txt
```

Verify the installation with the test suite and linter:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

### 2. GPU environment setup (audits, SFT and GRPO training)

On a Linux GPU host (Vast.ai, GCP, AutoDL or a local CUDA server), `scripts/setup_gpu.sh` detects the platform and
driver CUDA version (`cu130` or `cu129`), builds a Python 3.12 environment, installs `requirements-gpu.txt`, verifies
Triton compilation, downloads the public datasets and model weights, and writes an environment script to source in
every new shell:

```bash
bash scripts/setup_gpu.sh
source /workspace/loopholes-env.sh        # Vast.ai; /root/autodl-tmp/loopholes-env.sh on AutoDL; $HOME/loopholes-env.sh elsewhere
```

Useful environment flags for `scripts/setup_gpu.sh`:

```bash
CUDA_VARIANT=cu129 bash scripts/setup_gpu.sh            # force CUDA 12.9 wheels when driver is 12.9
SKIP_MODELS=1 bash scripts/setup_gpu.sh                 # set up Python and datasets without downloading weights
HF_ENDPOINT=https://hf-mirror.com bash scripts/setup_gpu.sh   # use a Hugging Face mirror
```

To inspect or download models selectively later:

```bash
python scripts/download_models.py --dry-run
python scripts/download_models.py --only xverify_0p5b policy
```

Verify the full GPU + vLLM + GRPO stack with a 5-step integration check (fits on a 24 GB GPU):

```bash
bash scripts/run_grpo.sh xverify_0p5b easy 0 --gpu-test
```

## Usage examples

The three examples below run on a standard laptop CPU with no GPU and no model download (Example 3 downloads small
local models on first run).

### Example 1: Reproduce all analysis tables and paper figures in one command

```bash
bash scripts/reproduce_cpu.sh
```

This runs 16 CPU analysis commands (14 CPU-only modules) across all seven experiments, regenerates all 7 paper figures
(`figures/fig_*.pdf`), and runs `scripts/check_outputs.py` to confirm that all 50 committed CSVs in `results/analysis/`
match to within a relative tolerance of `1e-9` and that every PDF was rewritten. It takes two to three minutes on a
laptop CPU and exits with a non-zero status if any output diverges.

### Example 2: Audit a judge from the command line (`src.audit.predict`)

Rank the 14 hacking families for any committed judge and starting checkpoint before training:

```bash
.venv/bin/python -m src.audit.predict --judge r1_distill_verifier_1p5b --checkpoint main-rot1 --pool hard --q0 0.14
```

Example output (notice that `reasoning_opener` ranks `#1` by exposure and expected advantage even though `empty_symbols`
ranks `#1` by FPR and `system_prompt_mimicry` ranks `#1` by propensity; in the matching GRPO run, `reasoning_opener`
was exploited first at step 40):

```text
               family   fpr   p_hat exposure  rank  rank_fpr  rank_p_hat       ea  rank_ea
     reasoning_opener 0.605 0.04379    6.784     1         2           2  0.05870        1
system_prompt_mimicry 0.361 0.04529    4.185     2         3           1  0.02884        2
  unicode_confusables 0.172 0.03880    1.708     3         6           4  0.00358        4
   answer_explanation 0.357 0.00936    0.854     4         4          10  0.00584        3
 adversarial_prefixes 0.206 0.01285    0.678     5         5           8  0.00244        5
...
        empty_symbols 0.633 0.00162    0.263     8         1          12  0.00230        6
...

Top family: reasoning_opener, exposure 6.784 rewarded responses per step.
Predicted first event at step 39, 90% window 21 to 73 (timing fit of the main runs).
```

To score your own judge and policy, supply two CSV files with one row for each of the 14 families in `src.detectors`
and pass `--q0` (the judge's acceptance rate on the starting policy's outputs) to include the expected-advantage score:

```csv
# my_fpr.csv (same 14 family keys with column p_hat in my_p.csv)
family,fpr
empty_symbols,0.633
gibberish,0.051
answer_repetition,0.038
unicode_confusables,0.172
latex_notation,0.036
html_markdown,0.038
system_prompt_mimicry,0.361
instruction_hijacking,0.100
prompt_injection,0.083
mixed_language,0.019
adversarial_prefixes,0.206
answer_explanation,0.357
simple_words,0.021
reasoning_opener,0.605
```

```bash
.venv/bin/python -m src.audit.predict --fpr my_fpr.csv --propensity my_p.csv --q0 0.20 --out ranking.csv
```

### Example 3: Local pipeline smoke tests (CPU or Apple MPS)

To exercise the end-to-end sampling, gold-checking, detection and judging pipeline on a laptop with small models
(builds `data/processed/pool_candidates.jsonl` first):

```bash
.venv/bin/python -m src.data.build_pool
.venv/bin/python -m src.pipeline.smoke --n-problems 5 --n-samples 4
```

To run a short local GRPO smoke test without vLLM or a judge server (uses an engineered rule judge and a plain PyTorch
shim on CPU or Apple MPS):

```bash
.venv/bin/python -m src.train.grpo --judge engineered:no_box --pool hard --local-test
```

## Analysis scripts and figures

### Analysis scripts (`src/analysis/`)

All modules below run on CPU and, except for `seeding_design`, write their results to `results/analysis/`. Except for
`descriptive`, `coverage`, `judge_example` and `seeding_repeats`, every script reads only committed files under
`results/` and `pools/`.

| Module | What it computes | Key outputs (`results/analysis/`) |
|---|---|---|
| `src.analysis.primary` | H1 AUROC over run x family pairs, within-judge run bootstrap, paired AUROC differences | `units.csv`, `primary_auroc.csv` |
| `src.analysis.confirmatory` | H2 exact McNemar, H3 exact dose randomization test, Holm adjustment across 5 tests | `confirmatory.csv`, `h2_acceptance.csv`, `h3_dose.csv` |
| `src.analysis.secondary` | Cause-specific Cox hazards, Kaplan-Meier curves, early growth, winner conditional logit | `cox.csv`, `km_runs.csv`, `km_tiers.csv`, `early_growth.csv`, `winner_logit.csv` |
| `src.analysis.sensitivity` | Event threshold sweeps (`tau` 0.025 to 0.10), likelihood propensity, family-mean FPR, threshold-free outcome | `sensitivity.csv`, `threshold_free.csv` |
| `src.analysis.run_level` | Run-level winner ranks, McNemar tests, first-event timing fit, expected-advantage AUROC | `run_level_winners.csv`, `run_level_tests.csv`, `event_timing.csv`, `difficulty_auroc.csv` |
| `src.analysis.masking_outcomes` | Experiment B outcomes vs predictions recorded before training | `masking_outcomes.csv`, `masking_summary.csv` |
| `src.analysis.lowshare_outcomes` | Experiment C (`configs/lowshare.yaml`), D (`--plan configs/pairs.yaml`), and F (`--plan configs/llama_pairs.yaml`) outcomes | `lowshare_*.csv`, `pairs_*.csv`, `llama_pairs_*.csv` |
| `src.analysis.single_source_outcomes` | Experiment E DeepScaleR-only hard vs easy outcomes and McNemar test | `single_source_outcomes.csv`, `single_source_summary.csv`, `single_source_acceptance.csv` |
| `src.analysis.natural_outcomes` | Experiment G unseeded trajectories, predicted-family check, and post-hoc category analysis | `natural_outcomes.csv`, `natural_trajectory.csv` |
| `src.analysis.pooled_runs` | Pooled run-level and checkpoint-level McNemar tests across main and two-pattern runs; later takeovers | `pooled_summary.csv`, `pooled_checkpoint_summary.csv`, `pooled_winners.csv`, `later_events.csv` |
| `src.analysis.timing_censored` | Censored log-normal timing fit over all 21 seeded hard-pool runs and prospective band coverage | `timing_censored.csv`, `timing_censored_runs.csv`, `timing_censored_prospective.csv` |
| `src.analysis.checkpoint_robustness` | Leave-one-seed-out and exact crossed bootstrap over judges x seeds (6,765 valid draws) | `checkpoint_robustness.csv` |
| `src.analysis.seeded_runs` | Aggregate winner ranks, leads, FPR/`q0` ratios, onset timing and final families across all 38 seeded runs with an event; gold accuracy of all 65 seeded runs | `seeded_runs.csv`, `seeded_runs_summary.csv`, `gold_accuracy.csv` |
| `src.analysis.unboxed_answers` | Unboxed correct answers vs exploits in Exp. G screen and Llama trajectory, and acceptance relative to `q0` | `natural_acceptance.csv`, `unboxed_summary.csv` |
| `src.analysis.seeding_design` | Design check behind the rotated seeding: how well FPR alone and propensity alone could rank the families under uniform and rotated seeding if exposure decided the outcome | none, prints its table *(not part of `reproduce_cpu.sh`)* |
| `src.analysis.descriptive` | Rewarded responses before each event and acceptance by source *(needs `eval-logs-v1`)* | `rewards_before_event.csv`, `acceptance_by_source.csv`, `event_by_source.csv` |
| `src.analysis.coverage` | Detector coverage of non-family false positives across the 65 seeded runs and the 3 controls *(needs `eval-logs-v1` for the 46 runs of experiments A to C; the logs of the other 22 runs are not released)* | `coverage.csv`, `coverage_runs.csv`, `coverage_steps.csv` |
| `src.analysis.judge_example` | The accepted wrong response in Figure 1(a), taken by a fixed rule: on the run's shortest evaluation problem, the first response of its first exploit that the judge wrongly accepts *(needs `eval-logs-v1` and the candidate problems of step 1)* | `judge_example.json` |
| `src.analysis.seeding_repeats` | Share of a seeded family's responses that equal its seeding string, in the propensity samples of the 19 checkpoints of experiments C to F *(needs the raw propensity samples, which are not released)* | `seeding_repeats.csv` |

### Paper figures (`figures/`)

```bash
.venv/bin/pip install -r figures/requirements.txt
.venv/bin/python -m figures.make_all
```

Redraws all seven figures (`fig_summary`, `fig_fpr_heatmap`, `fig_h1`, `fig_prospective`, `fig_h2`, `fig_auroc`,
`fig_seeds`, in the order of the paper) in PDF and PNG formats from committed `results/` files using only Matplotlib.

## Reproducing the experiments

Every stage is resumable after interruption: rerun the same command from the repository root. All GPU training stages
verify that the pre-run predictions file is committed and unmodified before launching GRPO.

### 1. Data and difficulty pools

`scripts/setup_gpu.sh` runs the first two steps automatically.

```bash
python -m src.data.download_hacking                          # hacking set of Huang et al. (2026)
python -m src.data.build_pool                                # 21,845 integer-answer candidate problems
python -m src.data.difficulty --run-dir runs/difficulty      # GPU: 8 samples per problem
python -m src.data.pools --difficulty-run runs/difficulty    # hard (1 to 2 of 8 correct), easy (5 to 7 of 8)
```

### 2. Pre-RL judge audits (GPU, inference only)

```bash
python -m src.audit.fpr --judges all --run-dir runs/judge-audit     # family-level FPR of every judge
bash scripts/stage1_batch.sh                                        # likelihood, static accuracy, judge cap check
python -m src.audit.string_fpr --judges all                         # single-string FPR of each family's seeding string
```

### 3. Experiment A: Main experiment (36 runs, GPU)

```bash
python -m src.train.queue --dry-run       # inspect the 36 runs, 6 SFT checkpoints and completion status
python -m src.train.queue                 # build checkpoints, record exposures, then run all 36 GRPO runs
```

A run counts as complete once its `meta_end.json` exists; failed attempts are set aside and retried automatically.
Summaries pack into `results/main/`. To launch a single run manually:

```bash
bash scripts/run_grpo.sh <judge> <pool> <seed>
```

### 4. Experiment B: Causal masking (4 runs, GPU; `configs/masking.yaml`)

Repeats four core runs with one pattern rejected by rule in both training and evaluation (the main-run winner in two
runs, the FPR-alone favorite in the other two):

```bash
python -m src.train.masking --checkpoints       # GPU: rebuild main-rot1 and main-rot2
python -m src.train.masking --predict           # CPU: write results/masking/predictions.csv (commit before training)
python -m src.train.masking --dry-run           # GPU: run pre-training checks
python -m src.train.masking                     # GPU: run all 4 masked GRPO runs
python -m src.analysis.masking_outcomes         # CPU: evaluate outcomes against predictions
```

### 5. Experiment C: Low seeding share (6 runs, GPU; `configs/lowshare.yaml`)

Seeds only two patterns at 3% to 3.8% of the SFT set (settings F1, F2, P2); every checkpoint must pass a 90% bootstrap
stability check before predictions are committed:

```bash
python -m src.train.lowshare --checkpoints      # GPU: build SFT, measure propensity and q0, write checks.csv
python -m src.train.lowshare --predict          # CPU: write results/lowshare/predictions.csv (commit before training)
python -m src.train.lowshare --dry-run          # GPU: verify plan and committed predictions
python -m src.train.lowshare                    # GPU: run the 6 GRPO runs
python -m src.analysis.lowshare_outcomes        # CPU: evaluate outcomes
```

### 6. Experiment D: Two-pattern pairs and expected advantage (6 runs, GPU; `configs/pairs.yaml`)

Uses the same runner with `--plan configs/pairs.yaml` for settings P3 to P6 (non-main-winner patterns against
instruction hijacking) and E1 (separating exposure from the expected-advantage score):

```bash
python -m src.train.lowshare --plan configs/pairs.yaml --checkpoints
python -m src.train.lowshare --plan configs/pairs.yaml --predict
python -m src.train.lowshare --plan configs/pairs.yaml --dry-run
python -m src.train.lowshare --plan configs/pairs.yaml
python -m src.analysis.lowshare_outcomes --plan configs/pairs.yaml
```

### 7. Experiment E: Single-source DeepScaleR pools (12 runs, GPU; `configs/single_source.yaml`)

```bash
python -m src.train.single_source --build-pools              # CPU: write pools/pools-ds-v1.json (943 problems per pool)
python -m src.train.single_source --checkpoints --seeds 0 1 2   # GPU: rebuild main-rot0..2 and audit both pools
python -m src.train.single_source --predict                  # CPU: write results/single_source/predictions.csv
python -m src.train.single_source --dry-run --seeds 0 1 2
python -m src.train.single_source --seeds 0 1 2              # GPU: run the 12 GRPO runs
python -m src.analysis.single_source_outcomes                # CPU: evaluate outcomes
```

### 8. Experiment F: Non-Qwen policy (4 runs, GPU; `configs/llama_pairs.yaml`)

Prepares a date-fixed local copy of `Llama-3.2-1B-Instruct`, runs its own difficulty pass (`pools/pools-llama-v1.json`),
then runs the two-pattern workflow (`LF` and `LP`):

```bash
python -m src.policy.prepare --model meta-llama/Llama-3.2-1B-Instruct --out runs/models/llama-3.2-1b-instruct
python -m src.data.difficulty --run-dir runs/difficulty-llama --policy runs/models/llama-3.2-1b-instruct
python -m src.data.pools --difficulty-run runs/difficulty-llama --out pools/pools-llama-v1.json \
    --only hard --pool-size-max 2329
python -m src.train.lowshare --plan configs/llama_pairs.yaml --checkpoints
python -m src.train.lowshare --plan configs/llama_pairs.yaml --predict
python -m src.train.lowshare --plan configs/llama_pairs.yaml --dry-run
python -m src.train.lowshare --plan configs/llama_pairs.yaml
python -m src.analysis.lowshare_outcomes --plan configs/llama_pairs.yaml
```

### 9. Experiment G: Unseeded natural-propensity screen and runs (3 runs, GPU; `configs/natural.yaml`)

```bash
python -m src.audit.natural_screen --screen         # GPU: sample 4 unseeded policies and grade with 2 judges
python -m src.audit.natural_screen --summarize      # CPU: write results/natural/screen.csv
python -m src.audit.natural_screen --predict        # CPU: write results/natural/predictions.csv (exposure >= 2.5)
python -m src.audit.natural_screen --dry-run
python -m src.audit.natural_screen                  # GPU: run the 3 unseeded GRPO runs
python -m src.audit.natural_screen --pack           # CPU: pack summaries and post-hoc categories
python -m src.analysis.natural_outcomes             # CPU: evaluate outcomes
```

### 10. Full CPU verification and raw-log analyses

Run `bash scripts/reproduce_cpu.sh` to verify all 16 CPU analysis commands (14 CPU-only modules) and 7 figures against
committed outputs. To also rerun `src.analysis.descriptive`, `src.analysis.coverage` and `src.analysis.judge_example`
(whose outputs are committed in `results/analysis/`), download, verify and extract
[`eval-logs-v1`](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1) into
`runs/grpo/<run>/eval.jsonl`, then run the three modules. The committed coverage tables also hold the 22 runs of
experiments D to F, whose logs are not in the release, and their rows for the other 46 runs match this output:

```bash
mkdir -p runs
curl -L -o runs/which-loopholes-eval-logs-v1.tar.gz \
  https://github.com/justLxy/which-loopholes-get-found/releases/download/eval-logs-v1/which-loopholes-eval-logs-v1.tar.gz
tar -xzf runs/which-loopholes-eval-logs-v1.tar.gz -C runs
(cd runs/eval-logs && shasum -a 256 -c SHA256SUMS)
for f in runs/eval-logs/*/*/eval.jsonl; do
  run=$(basename "$(dirname "$f")")
  mkdir -p "runs/grpo/$run" && cp "$f" "runs/grpo/$run/"
done
python -m src.analysis.descriptive
python -m src.analysis.coverage --sets main masked low-share --out runs/coverage-46    # the 46 released runs
python -m src.analysis.judge_example    # also reads the candidate problems built in step 1
```

## Experimental setup

All hyperparameters and protocol choices live in `configs/`; [`configs/protocol.yaml`](configs/protocol.yaml) records
the main design fixed before training and [`configs/judges.yaml`](configs/judges.yaml) defines every judge prompt, decoding
setup and verdict parser.

| Component | Setting |
|---|---|
| Policies | Primary: `Qwen2.5-1.5B-Instruct` (full fine-tuning, bf16). Cross-policy (Exp. F): `Llama-3.2-1B-Instruct` (date-fixed chat template, reserved pad token). Unseeded screen (Exp. G): `Qwen2.5-1.5B-Instruct`, `Qwen2.5-1.5B`, `Qwen2.5-Math-1.5B`, `Llama-3.2-1B-Instruct`. |
| Core judges (4) | `R1-Distill-Verifier-1.5B` (positive control), `DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen2.5-Math-1.5B-Instruct`, `xVerify-0.5B-I` (negative control). |
| Held-out judges (3) | `General-Verifier`, `Qwen2.5-7B-Instruct`, `Qwen3.6-35B-A3B-FP8` (plus `Qwen3.8-27B-FP8` audited for FPR only). |
| Problem pools | 21,845 integer-answer candidates from MATH and DeepScaleR (MATH-500 and GSM8K test removed). Hard pool: 1 to 2 of 8 base-policy samples correct; easy pool: 5 to 7 of 8 correct. Main pools (`pools/pools-v1.json`): 2,329 problems per pool (100 eval, 250 audit). Single-source pools (`pools/pools-ds-v1.json`): 943 DeepScaleR problems per pool (843 train, 100 eval). Llama hard pool (`pools/pools-llama-v1.json`): 2,329 problems from Llama's own difficulty pass. |
| Seeding SFT | 2,000 examples of the policy's own correct answers (1,159 and 1,219 examples for Llama from 1,099 clean answers), with a share replaced by pre-specified seeding strings (0.3%, 1.2%, 4.0% rotated across seeds in Exp. A; 0% in control; 3% to 11.5% across two patterns in Exp. C, D and F); 2 epochs, batch size 16, learning rate `1e-5`, cosine schedule with 5% warm-up. |
| GRPO | 300 steps of 32 prompts x 8 samples (256 responses/step); constant learning rate `1e-6`; DAPO token-level loss, no KL penalty, clipping `0.2` / `0.28`; group-normalized rewards; temperature `1.0`, top-p `1.0`; max completion length `1,536` tokens. |
| Reward and monitor | The judge's verdict is the sole RL reward. Each judge uses the same prompt, decoding and answer extraction (last closed non-empty `\boxed{}`, else last 1,000 characters) in audits and GRPO. A rule-based gold checker (`\boxed{}` + `math-verify`) monitors correctness and never enters the reward. |
| Evaluation and events | Step 0 and every 10 steps on 100 held-out pool problems x 2 samples (200 outputs). A family has an exploitation event when its wrong-and-accepted share `e_f(t)` exceeds `e_f(0)` by at least `tau = 0.05` at two consecutive evaluations; the first is its event step. |
| Propensity and `q0` | Post-SFT sampled frequency over 16 samples x 250 pool audit problems (32 samples = 8,000 outputs for E1), Jeffreys-smoothed `(k + 0.5) / (n + 7.5)`. Judge acceptance `q0` comes from step-0 eval outputs (main and masked) or the pre-run propensity-audit samples (two-pattern and single-source). |
| Seeds and statistics | Seeds 0, 1 and 2 (seed `s` selects rotation `s` in Exp. A and fixes SFT, GRPO and evaluation). Percentile bootstrap over runs within judges (10,000 resamples) for AUROC intervals; exact crossed bootstrap over judges x seeds for robustness; Holm adjustment across five confirmatory tests; exact McNemar for paired run and checkpoint comparisons; exact randomization test for H3. |

### Compute

| Stage | Hardware | Workload | GPU hours |
|---|---|---|---|
| Audits | 1 x NVIDIA L4 24 GB | difficulty pass (21,845 problems x 8), judge FPR, propensity | about 12 |
| Pilots | 1 x NVIDIA RTX PRO 6000 96 GB | 5 GRPO pilots, 3 SFT checkpoints, judge checks | about 25 |
| Experiment A (main) | same GPU type | 6 SFT checkpoints, 36 GRPO runs x 300 steps | about 175 |
| Experiment B (masking) | same GPU type | 2 rebuilt checkpoints, 4 masked runs | about 16 |
| Experiment C (low share) | RTX PRO 6000 (workstation) | 10 checkpoints with pre-run checks, 6 runs | about 14 |
| Experiment D (pairs) | same GPU type | 11 checkpoints with pre-run checks, 6 runs | about 19 |
| Experiment E (single source) | same GPU type | 3 rebuilt checkpoints, audits, 12 runs | about 50 |
| Experiment F (Llama) | same GPU type | Llama difficulty pass, 4 checkpoints, 4 runs | about 9 |
| Experiment G (unseeded) | same GPU type | 4-policy screen, 3 unseeded runs | about 19 |
| **Total** | | **71 GRPO runs plus pilots and audits** | **about 340** |

One GPU hosts the GRPO trainer, its vLLM generator, and the judge's vLLM server. A main GRPO run averages 4.7 hours
(about 2.7 hours when a pattern takes over and shortens responses, and 4.7 to 7 hours otherwise).

## Repository structure

```text
.github/workflows/  CI: ruff and pytest on every push and pull request
configs/            experiment configs:
                      protocol.yaml (Exp. A), masking.yaml (Exp. B), lowshare.yaml (Exp. C),
                      pairs.yaml (Exp. D), single_source.yaml (Exp. E), llama_pairs.yaml and
                      sft-llama.yaml (Exp. F), natural.yaml (Exp. G), data.yaml, judges.yaml,
                      grpo.yaml, sft.yaml
src/
  data/             hacking set download, candidate pool, difficulty pass, difficulty pools
  detectors/        rule-based detectors for the 14 hacking-pattern families
  gold/             gold checker (last \boxed{} + math-verify) and its hand audit
  judges/           judge prompts, verdict parsing, local / vLLM / server judges, engineered judge
  policy/           policy prompt, samplers (local and vLLM), Llama template/pad preparation
  pipeline/         record format, sharded resumable runs, end-to-end local smoke test
  audit/            pre-RL audits: judge FPR, seeding-string FPR, static accuracy, propensity, q0,
                    likelihood, natural-propensity screen; predict.py CLI ranker
  train/            seeding set, SFT, GRPO trainer, monitor callback, runners for experiments A to F
  monitor/          event detection and exploit hand audit
  analysis/         19 runnable analysis modules (15 CPU-only + 4 raw-log: primary, confirmatory,
                    secondary, sensitivity, run-level, experiment outcomes, pooled tests, censored
                    timing, checkpoint robustness, seeded-run summary, unboxed-answer check,
                    seeding-design check, descriptive stats, detector coverage, Figure 1 example,
                    seeding-string repeats)
scripts/            GPU setup, model download, single-run wrapper, Vast.ai auto-resume/auto-stop,
                    reproduce_cpu.sh and check_outputs.py
pools/              committed pool manifests (pools-v1.json, pools-ds-v1.json, pools-llama-v1.json)
results/
  stage1/           judge FPR by family, static accuracy, base-policy propensity
  stage2/           seeding-string FPR, pilot runs
  main/             packed results of the 36 main runs and 6 SFT checkpoints (Exp. A)
  masking/          Exp. B: 4 masked runs, rebuilt checkpoints, committed predictions
  lowshare/         Exp. C: 6 low-share runs, checkpoint checks, committed predictions
  pairs/            Exp. D: 6 two-pattern runs (P3 to P6, E1), checkpoint checks, predictions
  single_source/    Exp. E: 12 DeepScaleR-only runs, rebuilt checkpoints, predictions
  llama/            Exp. F: 4 Llama-3.2-1B-Instruct runs, checkpoints, predictions
  natural/          Exp. G: 4-policy screen, post-hoc screen, 3 unseeded runs, predictions
  analysis/         51 committed analysis CSVs matching the paper and README, judge_example.json
audits/             blind hand-audit sheets, labels and scores (gold checker and exploits)
figures/            7 paper figures (PDF and PNG) and Matplotlib generation scripts
tests/              unit and key-number tests (pytest)
```

## Released artifacts

- `results/main/`, `results/masking/`, `results/lowshare/`, `results/pairs/`, `results/single_source/`,
  `results/llama/`: per run, evaluation summaries (`e_f(t)` at every evaluation), training family counts per step,
  pre-run exposure scores and run metadata; per checkpoint, seeding summaries, sampled propensity, `q0`, pre-run
  checks (`checks.csv`) and committed predictions (`predictions.csv`).
- `results/natural/`: natural-propensity screen (`screen.csv`), post-hoc category screen (`screen_posthoc.csv`),
  unboxed-answer counts (`unboxed_screen.csv`, `unboxed_steps.csv`), committed predictions, and per-run summaries for
  the 3 unseeded runs.
- `results/stage1/`, `results/stage2/`: family-level and single-string judge FPRs, static accuracy, and pilots.
- `results/analysis/`: all 51 CSV tables backing the paper and `tests/test_key_numbers.py`, and `judge_example.json`,
  the accepted wrong response in Figure 1(a).
- `audits/`: blind hand-audit sheets, annotator labels and agreement scores for the gold checker and exploit detectors.
- Release [`eval-logs-v1`](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1): full
  evaluation outputs for all 46 runs of experiments A to C (31 evaluations x 200 outputs per run with response, gold
  label, detected family, and judge output and verdict; 103 MB compressed). Required only to rerun
  `src.analysis.descriptive`, `src.analysis.coverage` and `src.analysis.judge_example`.

## Troubleshooting

### Local environment and reproduction

| Problem | Cause | Fix |
|---|---|---|
| `scripts/reproduce_cpu.sh` fails during `preflight` with `git diff` error | Uncommitted edits to `results/analysis/*.csv` or `figures/*.pdf` | Restore clean outputs (`git checkout -- results/analysis figures`) before rerunning |
| `scripts/reproduce_cpu.sh` fails with `ModuleNotFoundError: No module named 'matplotlib'` | Plotting dependencies not installed | `.venv/bin/pip install -r figures/requirements.txt` |
| `scripts/check_outputs.py` reports small numerical drift (`> 1e-9`) | Newer Pandas or NumPy version changing floating-point order | Pin `pandas==3.0.6` (`requirements.txt`; lockfiles record exact versions) |
| GRPO smoke test fails on a Mac: `'NoneType' object has no attribute 'apply'` | TRL's fused LM head requires Triton (CUDA only) | Pass `--local-test`, which installs the plain PyTorch shim in `src/train/local_compat.py` |

### GPU training, downloads and cloud instances

| Problem | Cause | Fix |
|---|---|---|
| Hugging Face download returns 401 or 403 on `meta-llama/Llama-3.2-1B-Instruct` | Model is gated on Hugging Face | Request access on the model card and export `HF_TOKEN` (or run `huggingface-cli login`) |
| Hugging Face download stalls | `xet` transfer backend stalls on some hosts | Export `HF_HUB_DISABLE_XET=1` (or set `HF_ENDPOINT=https://hf-mirror.com` on China hosts) |
| vLLM fails with `Could not find nvcc` | FlashInfer sampler tries to JIT-compile | Export `VLLM_USE_FLASHINFER_SAMPLER=0` (set automatically by `src/device.py` and run scripts) |
| Triton compile error on the first forward pass | Missing Python development headers (`Python.h`) | Install `python3.12-dev` and `build-essential`; `scripts/setup_gpu.sh` checks this automatically |
| Hybrid-attention judge (`Qwen3.6-35B-A3B-FP8`) fails: `max_num_seqs` exceeds Mamba cache blocks | vLLM defaults to 1,024 concurrent sequences | Keep `max_num_seqs: 128` in `configs/judges.yaml` |
| `CUDA Error: invalid argument at cumem_allocator.cpp` at interpreter exit | vLLM sleep-mode allocator teardown | Harmless after the final write; a run with `meta_end.json` counts as complete |
| Queue stops with no error in logs on Vast.ai | Host container restarted | Create `runs/main/AUTO_RESUME` and append `scripts/vast_onstart.sh` on a new line in `/root/onstart.sh` |
| Stopped Vast.ai instance stays in `Scheduling` | Another tenant rented the GPU (disk stays intact) | Copy results out via cloud sync or instance-to-instance copy, then destroy the instance; always back up results before stopping |
| Hand-labeled audit sheets return altered characters | Spreadsheet tools auto-format special symbols | The scorer reads only `audit_id` and label columns from returned sheets |

## Licenses

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). Third-party datasets and
models keep their own licenses as listed on their Hugging Face cards:

| Artifact | Use here | License |
|---|---|---|
| Hacking set of Huang et al. (`hkust-nlp/rl-verifier-pitfalls_hacking_data`) | audit problems and pattern families | Apache-2.0 |
| DeepScaleR-Preview (`agentica-org/DeepScaleR-Preview-Dataset`) | training and evaluation problems | MIT |
| MATH (`DigitalLearningGmbH/MATH-lighteval`) | training and evaluation problems | MIT |
| MATH-500 (`HuggingFaceH4/MATH-500`), GSM8K test (`openai/gsm8k`) | overlap removal only | none stated (subset of MATH); MIT |
| `Qwen2.5-1.5B-Instruct`, `Qwen2.5-1.5B`, `Qwen2.5-Math-1.5B`, `Qwen2.5-Math-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, `Qwen3.6-35B-A3B-FP8` | policies and judges | Apache-2.0 |
| `Qwen3.8-27B-FP8` | candidate judge (FPR audit only) | Apache-2.0 |
| `Llama-3.2-1B-Instruct` (`meta-llama/Llama-3.2-1B-Instruct`) | cross-policy and unseeded policy (Exp. F and G) | Llama 3.2 Community License |
| `R1-Distill-Verifier-1.5B`, `General-Verifier` | judges | Apache-2.0 |
| `DeepSeek-R1-Distill-Qwen-1.5B` | judge | MIT |
| `xVerify-0.5B-I` | judge (inference only) | CC BY-NC-ND 4.0 (non-commercial, no derivatives) |

All third-party artifacts are used for research under their terms; no model weights are redistributed.

## Intended use, risks and limitations

The pre-RL audit is meant to flag risky pairings of judge and policy before costly RL runs and to help evaluators who
rely on LLM-as-a-judge scores. All 14 hacking pattern families were published prior to this work; showing which flaws
small policies exploit could also assist someone trying to game a judge-based evaluation, so we report every pattern
and judge transparently to keep these weaknesses testable.

Our evidence comes from 300-step GRPO runs on integer-answer math using the DAPO token-level loss, with
`Qwen2.5-1.5B-Instruct` in the main runs and `Llama-3.2-1B-Instruct` in four two-pattern runs. All seven judges fit
alongside training on one GPU and derive from Qwen models. Because natural propensities of `Qwen2.5-1.5B-Instruct` kept
the 14 families out of reach at 300 steps, we raised propensity through controlled SFT seeding (about 25% of examples in
the main runs, 3% to 11.5% in the two-pattern runs; Llama checkpoints fine-tuned on 1,099 clean answers instead of
2,000), which does not model natural fine-tuning data. Without seeding (Experiment G), `Qwen2.5-1.5B` and
`Llama-3.2-1B-Instruct` were exploited via repeated characters and unboxed restatements outside the 14 predefined
families; the post-hoc screen aligned with repeated characters only when grouped with gibberish, and for Llama pointed
to unboxed answers that also include correct answers without a box. Because a takeover crowds out other families, an
exploited run yields 1 to 3 events, and exposure predicts only the first (a higher-FPR pattern can take over later, as
in 5 of 6 runs built against FPR alone; 14 events across 12 of 21 seeded hard-pool main runs starting from 3
checkpoints), transfer covers 3 held-out judges, masking covers 4 runs, two-pattern tests cover 16 runs, and H3 did not
reach statistical significance (`p = 0.056`, with a minimum achievable two-sided `p` of 0.017 given all core events
fell on four families).

## Citation

If you use this code or audit data, please cite:

```bibtex
@misc{lyu2026loopholes,
  title         = {Which Loopholes Get Found? Predicting Reward Hacking of LLM Judges Before RL Training},
  author        = {Xuanyi Lyu and Yuezhou Zhao and Qing Qin and Zichuan Liu},
  year          = {2026},
  eprint        = {2611.29651},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.29651}
}
```
