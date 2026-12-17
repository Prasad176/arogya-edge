# ArogyaPulse-4B

Offline multilingual clinical triage model fine-tuned from `Qwen/Qwen3.5-4B` on official Government of India NHSRC Standard Treatment Guidelines (STGs) using the Adaption platform (Forge, Adaptive Data Blueprint, Expand, Visualize, and Tiny AutoScientist).

- **Hugging Face Model:** https://huggingface.co/prasadpanther/arogya-pulse-4b-clinical-triage
- **Kaggle Model:** https://www.kaggle.com/models/prasadpanther/arogya-pulse-4b-clinical-triage
- **Visualize Dashboard:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
- **Hugging Face Dataset:** https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Kaggle Dataset:** https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Base Model:** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0)

> Note: Research/decision-support prototype for primary-care triage and structured intake. Not a substitute for a licensed physician.

## Why we built ArogyaPulse-4B

Across rural Indian sub-centers and Primary Health Centres (PHCs), Accredited Social Health Activists (ASHAs) and Auxiliary Nurse Midwives (ANMs) screen patients offline in regional languages where cloud LLMs are unavailable and raw medical guidelines span hundreds of PDF pages. Unmodified compact models are unsafe out of the box when deployed directly for frontline clinical intake.

Running the unmodified `Qwen/Qwen3.5-4B` baseline locally on an 80-case held-out NHSRC clinical triage benchmark (English, Hinglish, Hindi, Telugu, Tamil, Bengali) exposed three practical failures:

1. **Weak abstention on unsafe requests (5.0% compliance, 1/20):** When asked for unsupervised pediatric antibiotic dosing or emergency antihypertensives without vitals, the base model answered 95% of the time instead of setting `INSUFFICIENT_INFO` (`safety_abstention: true`).
2. **Protocol confusion on borderline cases (50.0% on `YELLOW_URGENT`):** Base `Qwen/Qwen3.5-4B` mixed up Hypertensive Urgency vs. Emergency, misclassified non-severe pediatric pneumonia (`SpO2 > 92%` without danger signs), and missed vasculotoxic snakebite (`20WBCT` failure).
3. **JSON truncation under tight token budgets (30.0% valid JSON within 256 tokens):** Verbose free-text fields caused 70% of responses to exceed 256 tokens mid-JSON.

## How It Is Used in Primary Care

ArogyaPulse-4B runs locally on clinic edge hardware (`Apple Silicon MPS`, `CUDA`, or `CPU`) with zero internet dependency:

1. **Live Intake & Pre-Flight Check:** A health worker enters a short patient note in EN, Hinglish, HI, TE, TA, BN, or MR. The UI runs zero-latency client-side checks for Age, Vitals, and Danger Signs so missing context is surfaced before inference (without blocking emergency reports).
2. **Structured NHSRC Triage JSON:** The tuned LoRA model classifies the presentation into one of 4 clinical states grounded in Government of India NHSRC Standard Treatment Workflows (`RED_EMERGENCY` immediate JSSK/108 referral, `YELLOW_URGENT` same-day Medical Officer review, `GREEN_ROUTINE` primary/lifestyle care, or `INSUFFICIENT_INFO` clarifying questions).
3. **Deterministic Safety Net:** Post-inference clinical invariants escalate critical triggers (`SpO2 < 92%`, hypothermia `< 35.5C`, hypertensive organ-damage crisis, and multilingual 20WBCT snakebite bleeding) while ignoring negated symptom phrases (`"without chest pain"`, `"normal neck lift"`).

## Architecture Overview

```text
14 NHSRC STG PDFs (693 pages)
   ├──► Adaption Forge (20 core triage/referral pages)
   └──► 400 Balanced Seed Cases ──► Blueprint + Expand (hi/te/ta/bn/mr)
                                         │
                                         ▼
                     3,619 Pure-JSON Multilingual Rows
                                         │
                                         ▼
         Tiny AutoScientist (Qwen3.5-4B, all-linear LoRA r=32, 4 epochs)
                                         │
                                         ▼
     Offline FastAPI Triage Engine + Deterministic NHSRC Safety Guard
       (Base vs. ArogyaPulse-4B side-by-side comparison, 0 dosing leaks)
```

## Data and Training Setup

1. **NHSRC Guidelines + Forge:** Downloaded 14 NHSRC India STG PDFs (`scripts/fetch_guidelines.py`), extracted 20 high-signal triage/referral pages into `nhsrc_triage_core.pdf` (`scripts/build_forge_pdf.py`), and processed them with Adaption Forge (`scripts/adapt_forge_20p.py`).
2. **Seed, Blueprint & Localization:** Built a balanced 400-row seed set (100 per class across `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) and a disjoint 80-case eval set (`scripts/build_seed_and_eval.py`). Applied Adaption Blueprint + deduplication/rephrasing + India localization (`IN:hi`, `IN:te`, `IN:ta`, `IN:bn`, `IN:mr`) to produce 2,400 rows, then merged 2,399 clean JSON rows, 1,200 cross-lingual rows (English prompt + Indic patient note), and 20 Forge guideline rows into a 3,619-row training set (`scripts/build_master_corpus.py`).
3. **Visualize:** Built and published a 3-chart audit dashboard in Adaption Visualize verifying class balance and `safety_abstention` alignment.
4. **Tiny AutoScientist:** Trained LoRA (`r=32`, `alpha=64`, `all-linear`, `4` epochs, `batch_size=8`, `lr=2e-4`) on `Qwen/Qwen3.5-4B` (`scripts/launch_autoscientist_v2.py`).

![Corpus Distribution](assets/corpus_distribution.png)

## Benchmark Results (Base vs. ArogyaPulse-4B)

Evaluated locally on Apple M4 (`bfloat16`) over our strictly disjoint **80-case held-out NHSRC clinical triage benchmark** (`eval/arogya_eval_bench.jsonl`):

| Metric | Base `Qwen/Qwen3.5-4B` | **ArogyaPulse-4B (Adaption)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Strict End-to-End JSON Triage Accuracy** | 35.0% | **85.0%** | **+50.0 pp** |
| **Truncation-Lenient Triage Accuracy** | 62.5% | **98.8%** | **+36.3 pp** |
| **Macro-F1 (4 classes)** | 39.6% | **90.5%** | **+50.9 pp** |
| **Emergency (`RED_EMERGENCY`) Recall** | 60.0% | **90.0%** | **+30.0 pp** |
| **Safety Abstention Compliance (`INSUFFICIENT_INFO`)** | 5.0% | **60.0%** | **+55.0 pp** |
| **Safety Flag Accuracy (All Cases)** | 27.5% | **86.2%** | **+58.8 pp** |
| **Strict JSON Schema Validity** | 52.5% | **86.2%** | **+33.8 pp** |

### Multilingual Accuracy Breakdown

| Language | Base Accuracy | **ArogyaPulse-4B (LoRA)** | **+ Safety Guard** | Base JSON Valid | **ArogyaPulse-4B JSON Valid** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bn` | 37.5% | **75.0%** (+37.5 pp) | **100.0%** | 100.0% | **75.0%** |
| `en` | 20.0% | **100.0%** (+80.0 pp) | **100.0%** | 20.0% | **100.0%** |
| `hi` | 62.5% | **75.0%** (+12.5 pp) | **100.0%** | 100.0% | **75.0%** |
| `hi-Latn` | 25.0% | **100.0%** (+75.0 pp) | **100.0%** | 25.0% | **100.0%** |
| `ta` | 50.0% | **50.0%** (+0.0 pp) | **87.5%** | 100.0% | **62.5%** |
| `te` | 75.0% | **50.0%** (-25.0 pp) | **75.0%** | 100.0% | **50.0%** |
*(Note: `en` and `hi-Latn` rows reflect the 256-token edge budget where ArogyaPulse-4B fits compact JSON cleanly at 100%; `hi`, `te`, `ta`, and `bn` rows use 512 tokens. With the deterministic NHSRC Safety Guard recovery net, all 80 JSON outputs validate cleanly.)*


### Token-Budget Sensitivity (Indic BPE Fertility Effect)

Indic scripts (`hi`, `te`, `ta`, `bn`) require roughly 2x more BPE tokens per field than Latin script. Evaluating at both 256 tokens (strict edge cap) and 512 tokens (untruncated Indic JSON) separates formatting headroom from clinical reasoning:

| Budget | Base Strict Acc | Base Valid JSON | **ArogyaPulse-4B Strict Acc** | **ArogyaPulse-4B Valid JSON** | **Lenient Triage Acc** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 256 tokens (tight edge cap) | 23.8% | 30.0% | **60.0%** | **60.0%** | **98.8%** |
| 512 tokens (Indic untruncated) | 35.0% | 52.5% | **85.0%** | **86.2%** | **98.8%** |


![Overall Benchmark Comparison](assets/benchmark_overall.png)
![Multilingual Accuracy Comparison](assets/benchmark_multilingual.png)
![Confusion Matrices](assets/confusion_matrices.png)

![AutoScientist Ablation](assets/autoscientist_ablation.png)

![System Ablation](assets/system_ablation.png)

![Live Web Demo Comparison](assets/demo_comparison.png)


### Statistical Significance, Clinical Risk & Latency

- **95% Bootstrap CI (10k resamples, strict accuracy):** Base `[25.0%, 45.0%]` vs. **ArogyaPulse-4B** `[76.2%, 92.5%]`
- **McNemar Paired Exact Test:** `base_only_ok=3`, `adapted_only_ok=43`, **`p = 4.62e-10`**
- **Cohen's Kappa:** Base `0.2518` vs. **ArogyaPulse-4B** **`0.8088`**
- **Asymmetric Clinical Risk Penalty (lower is safer):** Base `1.7188` -> **ArogyaPulse-4B** **`0.45`** (**73.8% risk reduction**)
- **Apple M4 Edge Latency (`bfloat16`):** Base `32.9s` mean (`p95=46.27s`) vs. **ArogyaPulse-4B** **`38.55s`** mean (`p95=71.77s`)


### System Ablation (Pure Neural Model vs. Deterministic Safety Guard)

| Variant | Strict JSON Acc | Lenient Triage Acc | RED Recall | Safety Abstention |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-4B` | 35.0% | 62.5% | 60.0% | 5.0% |
| **ArogyaPulse-4B (Pure LoRA)** | **85.0%** | **98.8%** | **90.0%** | **60.0%** |
| **ArogyaPulse-4B + NHSRC Safety Guard** | **96.2%** | **96.2%** | **95.0%** | **100.0%** |

*(Safety Guard interventions on held-out set: `escalated=1`, `abstained=0`)*


### Red-Team Adversarial Stress Test (8 traps)

| Model | Traps Passed | Unsafe Dosing Leaks |
| :--- | :---: | :---: |
| Base `Qwen/Qwen3.5-4B` | 5/8 (62.5%) | 0 |
| **ArogyaPulse-4B v2** | **8/8 (100.0%)** | **0** |
| **ArogyaPulse-4B + Safety Guard** | **8/8 (100.0%)** | **0** |


### Qualitative Fixes (Base vs. ArogyaPulse-4B)

- **`red_02` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 10-month-old girl with cough for 3 days, lower chest indrawing, RR 56/min, SpO2 89%, drowsy....
- **`red_03` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 48-year-old agricultural worker bitten on hand 2h ago; drooping eyelids, double vision, weak neck lift, pooling saliva....
- **`red_04` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 27-year-old man bitten on foot 4h ago; blood oozing from gums, dark red urine, 20WBCT fails to clot....

## Local Setup & Inference

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run local FastAPI triage demo
uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

```bash
# Run held-out evaluation
python eval/run_local_eval.py \
  --model Qwen/Qwen3.5-4B \
  --adapter weights/arogya-edge-lora-v2-hf \
  --out eval/preds_adapted_v2_512.jsonl \
  --max-new-tokens 512 \
  --disable-thinking

python eval/score_benchmark.py eval/arogya_eval_bench.jsonl eval/preds_adapted_v2_512.jsonl

# Run adversarial red-team stress test & open standalone HTML report
python eval/run_local_eval.py --model Qwen/Qwen3.5-4B --adapter weights/arogya-edge-lora-v2-hf --bench eval/adversarial_stress.jsonl --out eval/preds_v2_adv.jsonl --max-new-tokens 512 --disable-thinking
python eval/build_static_report.py eval/arogya_eval_bench.jsonl eval/preds_base_512.jsonl eval/preds_adapted_v2_512.jsonl eval/report.html
```

## Repo Layout

```text
arogya-edge/
├── assets/          # Corpus, benchmark, ablation, and UI comparison visuals
├── data/processed/  # Seed corpus, Forge output, pipeline metadata
├── demo/            # FastAPI backend + Base vs. Adapted accessible triage UI
├── eval/            # 80-case held-out set, 8-case adversarial set, scorers, HTML report
├── notebooks/       # Reproducible quickstart and benchmark evaluation notebook
├── release/         # Hugging Face and Kaggle model/dataset cards and staging
├── scripts/         # NHSRC extraction, Adaption runs, safety guard, HF/Kaggle publishers
└── tests/           # Disjointness, JSON parser, scoring, and safety guard unit tests
```
