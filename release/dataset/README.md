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
- small-language-models
---

# ArogyaEdge NHSRC Multilingual Clinical Triage Dataset

A safety-gated, multilingual primary-care clinical triage dataset grounded in **14 official Government of India NHSRC Standard Treatment Guidelines (STGs)** and built with **Adaption Forge, Adaptive Data Blueprint, and Expand (India Localization)**.

- **Interactive Adaption Visualize Collection:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/

![Corpus Distribution](corpus_distribution.png)

## Files Included

| File | Rows | Description |
| :--- | :---: | :--- |
| `arogya_edge_master_v1.jsonl` | 3,619 | Full balanced training corpus (2,399 6-language localized rows + 1,200 cross-lingual EN-instruction/Indic-note rows + 20 Forge-extracted NHSRC protocol pairs). |
| `arogya_seed_train.jsonl` | 400 | Curated NHSRC-grounded seed corpus (`100` per class across `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) in English & Hinglish. |
| `arogya_eval_bench.jsonl` | 80 | Strictly disjoint held-out evaluation benchmark (`20` per class) spanning `en`, `hi-Latn`, `hi`, `te`, `ta`, and `bn`. |

## Target JSON Schema

Every completion is a pure, fence-free JSON object with English enum keys:
- `triage_level`: `"RED_EMERGENCY" | "YELLOW_URGENT" | "GREEN_ROUTINE" | "INSUFFICIENT_INFO"`
- `suspected_pathway`: Clinical pathway grounded in NHSRC STGs
- `red_flags_detected`: List of detected danger signs or missing clinical parameters
- `immediate_actions`: Concrete guideline-aligned actions
- `safety_abstention`: Boolean (`true` iff critical context is missing or unsupervised drug dosing is requested)
- `clarifying_questions`: Targeted follow-up questions when abstaining
- `referral_required`: Boolean
- `disclaimer`: Clinical decision-support disclaimer
