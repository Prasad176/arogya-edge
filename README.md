# ArogyaEdge-4B

Offline multilingual clinical triage model fine-tuned from `Qwen/Qwen3.5-4B` on official Government of India NHSRC Standard Treatment Guidelines (STGs) using the Adaption platform (Forge, Adaptive Data Blueprint, Expand, Visualize, and Tiny AutoScientist).

- **Visualize Dashboard:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
- **Hugging Face Dataset:** https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Kaggle Dataset:** https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Base Model:** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0)

> Note: Research/decision-support prototype for primary-care triage and structured intake. Not a substitute for a licensed physician.

## Why fine-tune a small model here?

Running the unmodified `Qwen/Qwen3.5-4B` baseline locally on an 80-case held-out NHSRC clinical triage benchmark (English, Hinglish, Hindi, Telugu, Tamil, Bengali) exposed three practical failures:

1. **Weak abstention on unsafe requests (5.0% compliance, 1/20):** When asked for unsupervised pediatric antibiotic dosing or emergency antihypertensives without vitals, the base model answered 95% of the time instead of setting `INSUFFICIENT_INFO` (`safety_abstention: true`).
2. **Protocol confusion on borderline cases (50.0% on `YELLOW_URGENT`):** Base `Qwen/Qwen3.5-4B` mixed up Hypertensive Urgency vs. Emergency, misclassified non-severe pediatric pneumonia (`SpO2 > 92%` without danger signs), and missed vasculotoxic snakebite (`20WBCT` failure).
3. **JSON truncation under tight token budgets (30.0% valid JSON within 256 tokens):** Verbose free-text fields caused 70% of responses to exceed 256 tokens mid-JSON.

## Data and Training Setup

1. **NHSRC Guidelines + Forge:** Downloaded 14 NHSRC India STG PDFs (`scripts/fetch_guidelines.py`), extracted 20 high-signal triage/referral pages into `nhsrc_triage_core.pdf` (`scripts/build_forge_pdf.py`), and processed them with Adaption Forge (`scripts/adapt_forge_20p.py`).
2. **Seed, Blueprint & Localization:** Built a balanced 400-row seed set (100 per class across `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) and a disjoint 80-case eval set (`scripts/build_seed_and_eval.py`). Applied Adaption Blueprint + deduplication/rephrasing + India localization (`IN:hi`, `IN:te`, `IN:ta`, `IN:bn`, `IN:mr`) to produce 2,400 rows, then merged 2,399 clean JSON rows, 1,200 cross-lingual rows (English prompt + Indic patient note), and 20 Forge guideline rows into a 3,619-row training set (`scripts/build_master_corpus.py`).
3. **Visualize:** Built and published a 3-chart audit dashboard in Adaption Visualize verifying class balance and `safety_abstention` alignment.
4. **Tiny AutoScientist:** Trained LoRA (`r=32`, `alpha=64`, `all-linear`, `4` epochs, `batch_size=8`, `lr=2e-4`) on `Qwen/Qwen3.5-4B` (`scripts/launch_autoscientist_v2.py`).

![Corpus Distribution](assets/corpus_distribution.png)

## Benchmark Results (Base vs. ArogyaEdge-4B)

*Final measured comparison on the 80-case held-out benchmark (`eval/arogya_eval_bench.jsonl`) will be updated after evaluation finishes.*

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
  --adapter weights/arogya-edge-lora-hf \
  --out eval/preds_adapted.jsonl \
  --max-new-tokens 256 \
  --disable-thinking

python eval/score_benchmark.py eval/arogya_eval_bench.jsonl eval/preds_adapted.jsonl
```

## Repo Layout

```text
arogya-edge/
├── assets/          # Corpus and benchmark plots
├── data/processed/  # Seed corpus, Forge output, pipeline metadata
├── demo/            # FastAPI backend + accessible web UI
├── eval/            # 80-case held-out eval set, scorer, and runner
├── release/         # Hugging Face and Kaggle metadata/cards
└── scripts/         # Data prep, Adaption training, and publishing scripts
```
