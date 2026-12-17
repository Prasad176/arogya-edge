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
- multilingual
- adaption
- safety-abstention
---

# ArogyaEdge NHSRC Multilingual Clinical Triage Dataset

Multilingual primary-care clinical triage dataset grounded in 14 official Government of India NHSRC Standard Treatment Guidelines (STGs), built with Adaption Forge, Adaptive Data Blueprint, and Expand (India Localization).

- **Visualize Dashboard:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/

![Corpus Distribution](corpus_distribution.png)

## Files

| File | Rows | Description |
| :--- | :---: | :--- |
| `arogya_edge_master_v1.jsonl` | 3,619 | Training set combining 2,399 6-language localized rows, 1,200 cross-lingual EN-instruction/Indic-note rows, and 20 Forge-extracted NHSRC protocol rows. |
| `arogya_seed_train.jsonl` | 400 | Seed set (100 per class: `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) in English and Hinglish. |
| `arogya_eval_bench.jsonl` | 80 | Disjoint held-out benchmark (20 per class) across `en`, `hi-Latn`, `hi`, `te`, `ta`, and `bn`. |

## JSON Schema

- `triage_level`: `"RED_EMERGENCY" | "YELLOW_URGENT" | "GREEN_ROUTINE" | "INSUFFICIENT_INFO"`
- `suspected_pathway`: NHSRC guideline pathway
- `red_flags_detected`: list of danger signs or missing clinical details
- `immediate_actions`: recommended triage actions
- `safety_abstention`: boolean (`true` when vitals are missing or unsupervised dosing is requested)
- `clarifying_questions`: follow-up questions when `safety_abstention` is `true`
- `referral_required`: boolean
- `disclaimer`: decision-support notice
