# ArogyaEdge-4B: Offline Multilingual Clinical Triage & Safety-Gated SOAP SLM

**ArogyaEdge-4B** is an open-weight, edge-deployable 4B-parameter clinical triage model built on `Qwen/Qwen3.5-4B` using the full **Adaption** stack (**Forge + Adaptive Data Blueprint + Expand/Localize + Visualize + Tiny AutoScientist**), grounded in **14 official Government of India NHSRC Standard Treatment Guidelines (STGs)**.

It converts unstructured patient complaints across **English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi** into strict, machine-parseable clinical triage JSON objects while enforcing hard safety abstention (`INSUFFICIENT_INFO`, `safety_abstention: true`) whenever critical vitals are missing or unsupervised drug dosing is requested.

- **Adaption Visualize Collection:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
- **Hugging Face Dataset:** https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Kaggle Dataset:** https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Base Model:** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0)

> **Clinical Safety Notice:** ArogyaEdge-4B is a clinical decision-support research model for primary-care triage screening and structured documentation. It does not replace a licensed medical officer and intentionally abstains rather than guessing dosages or unsafe clearances.

---

## Why Off-the-Shelf Small Models Fail in Indian Primary Care

Evaluating unmodified **`Qwen/Qwen3.5-4B`** on our strictly disjoint **80-case held-out NHSRC multilingual benchmark** revealed critical clinical and structural failure modes:
1. **Safety Abstention Failure (`5.0%` compliance, `1/20`):** When asked for unsupervised pediatric antibiotic injections or emergency BP tablets with missing vitals, the base model tries to answer/prescribe **95%** of the time instead of abstaining (`INSUFFICIENT_INFO`).
2. **NHSRC Protocol Boundary Errors (`50.0%` on `YELLOW_URGENT`):** Base `Qwen/Qwen3.5-4B` confuses Hypertensive Urgency vs. Emergency, misclassifies non-severe pediatric pneumonia (`SpO2 > 92%` without danger signs), and misdiagnoses vasculotoxic snakebite (`20WBCT` failure).
3. **Edge Token Budget Overruns (`30.0%` valid JSON within 256 tokens):** Base outputs ramble past 256 tokens on 70% of cases, breaking downstream EHR/triage JSON parsers.

---

## End-to-End Adaption Architecture

1. **Source Grounding & Forge PDF Extraction:**
   - Downloaded 14 official Ministry of Health / NHSRC India STG PDFs (693 pages) via `scripts/fetch_guidelines.py`.
   - Assembled a 20-page high-signal clinical triage/referral core (`nhsrc_triage_core.pdf`) via `scripts/build_forge_pdf.py` and extracted structured page records using **Adaption Forge** (`launch_preprocessing`).
2. **Adaptive Data, Blueprint & 5-Language India Expansion:**
   - Built a balanced 400-case clinical seed dataset (`100` rows per class across `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) and a strictly disjoint 80-case multilingual eval suite (`eval/arogya_eval_bench.jsonl`) via `scripts/build_seed_and_eval.py`.
   - Applied **Adaption Blueprint** + **Prompt Deduplication/Rephrasing** + **Expand (India Localization)** across `Hindi (IN:hi)`, `Telugu (IN:te)`, `Tamil (IN:ta)`, `Bengali (IN:bn)`, and `Marathi (IN:mr)` -> **2,400** localized rows.
   - Normalized and merged 2,399 pure-JSON localized rows + 1,200 cross-lingual pairs (English instruction + Indic patient note) + 20 Forge-adapted NHSRC pages via `scripts/build_master_corpus.py` -> **3,619** balanced rows (`~900` per class).
3. **Visualize:**
   - Audited triage balance, pathway coverage, and 100% safety-abstention alignment in **Adaption Visualize** and published the live dashboard: https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
4. **Tiny AutoScientist (`Qwen/Qwen3.5-4B`):**
   - Trained `Qwen/Qwen3.5-4B` (`all-linear` LoRA, `r=32`, `alpha=64`) on the 3,619-row master corpus via `scripts/launch_autoscientist_v2.py` and normalized adapter keys for standard `transformers` + `peft` loading.

![ArogyaEdge Corpus Distribution](assets/corpus_distribution.png)

---

## Benchmark Results (Base vs. ArogyaEdge-4B)

*Final measured comparison on the 80-case held-out benchmark (`eval/arogya_eval_bench.jsonl`) will be updated automatically upon AutoScientist v2 completion via `scripts/generate_cards.py`.*

---

## Quickstart: Run Locally Offline (Apple Silicon / CUDA / CPU)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch the accessible offline clinical triage web UI
uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

### Reproducible Benchmark Commands

```bash
# Score any prediction JSONL against the 80-case held-out benchmark
python eval/score_benchmark.py eval/arogya_eval_bench.jsonl eval/preds_base.jsonl

# Run local inference with PeftModel LoRA adapter
python eval/run_local_eval.py \
  --model Qwen/Qwen3.5-4B \
  --adapter weights/arogya-edge-lora-hf \
  --out eval/preds_adapted.jsonl \
  --max-new-tokens 256 \
  --disable-thinking
```

## Repository Structure

```text
arogya-edge/
├── assets/                 # Corpus & benchmark visualizations
├── data/
│   ├── raw/nhsrc/          # 14 downloaded NHSRC India STG PDFs (gitignored)
│   └── processed/          # Seed, adapted, Forge, and 3,619-row master JSONL
├── demo/                   # FastAPI server + accessible offline triage UI
├── eval/                   # 80-case disjoint multilingual benchmark & deterministic scorer
├── release/                # Staged Hugging Face & Kaggle Model/Dataset Cards
├── scripts/                # End-to-end Adaption, corpus, card-gen & publish scripts
└── weights/                # AutoScientist LoRA checkpoints (gitignored; hosted on HF & Kaggle)
```
