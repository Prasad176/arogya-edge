---
license: cc-by-sa-4.0
language:
- en
- hi
- te
- ta
- bn
- mr
tags:
- clinical-triage
- nhsrc
- india-healthcare
- multilingual
- adaption-forge
- safety-abstention
configs:
- config_name: default
  data_files:
  - split: train
    path: arogya_edge_master_v1.jsonl
- config_name: seed
  data_files:
  - split: train
    path: arogya_seed_train.jsonl
- config_name: eval_benchmark
  data_files:
  - split: test
    path: arogya_eval_bench.jsonl
---

# ArogyaPulse NHSRC Multilingual Clinical Triage Dataset

A multilingual, safety-gated primary-care clinical triage dataset grounded in **14 official Government of India NHSRC Standard Treatment Guidelines (STGs)** and adapted using **Adaption Forge, Blueprint, and Expand (India Localization)**.

- **GitHub Repository:** https://github.com/Prasad176/arogya-edge
- **Hugging Face Dataset:** https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Kaggle Dataset:** https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Hugging Face Model:** https://huggingface.co/prasadpanther/arogya-pulse-4b-clinical-triage
- **Kaggle Model:** https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
- **Adaption Visualize Dashboard:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/

![Corpus Distribution](corpus_distribution.png)

## Contents
- `arogya_edge_master_v1.jsonl`: Adapted & 5-language India-localized training corpus (3619 rows across English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi).
- `arogya_seed_train.jsonl`: 400 balanced English & Hinglish seed scenarios (100 per class: `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`).
- `arogya_eval_bench.jsonl`: Strictly disjoint 80-case held-out multilingual benchmark across 6 language modes (`en`, `hi-Latn`, `hi`, `te`, `ta`, `bn`).
