# HackCulture Submission Guide (ArogyaEdge-4B)

Final copy-paste submission bundle for **Adaptive Intelligence Challenge** (`hackculture.io`).

## Exact Form Fields

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `ArogyaEdge-4B: Offline Multilingual Clinical Triage SLM`
- **Project GitHub repository:** `https://github.com/Prasad176/arogya-edge`
- **Kaggle Link:** `https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage`
- **Hugging Face Link:** `https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage`
- **Additional URL (Adaption Visualize):** `https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/`

### Briefly describe your idea (Copy-Paste)

```text
Frontline community health workers (ASHAs and ANMs) across rural India often work offline in local languages and cannot safely rely on unconstrained cloud LLMs for clinical intake. When we benchmarked the unmodified Qwen/Qwen3.5-4B base model on an 80-case held-out benchmark grounded in Government of India NHSRC Standard Treatment Guidelines (English, Hinglish, Hindi, Telugu, Tamil, Bengali), three failure modes stood out: (1) it answered 95% of incomplete or unsafe unsupervised-dosing prompts instead of abstaining cleanly, (2) it misclassified protocol urgency boundaries such as Hypertensive Urgency vs. Emergency and missed 20WBCT snakebite bleeding danger signs, and (3) verbose output truncated mid-JSON under 256-token edge budgets.

We built ArogyaEdge-4B end-to-end on Adaption:
1. Forge: Extracted 20 core triage and referral pages from 14 official NHSRC India Standard Treatment Guideline PDFs into structured clinical reasoning context.
2. Adaptive Data + Blueprint + Expand: Curated 400 balanced seed cases (100 each across RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, INSUFFICIENT_INFO) plus a strictly disjoint 80-case held-out test set and 8 red-team adversarial traps, then localized across 5 Indian languages (Hindi, Telugu, Tamil, Bengali, Marathi) and merged cross-lingual pairs into 3,619 pure-JSON training rows.
3. Visualize: Verified class balance, language coverage, and safety_abstention alignment in a live Adaption Visualize dashboard.
4. Tiny AutoScientist: Co-optimized all-linear LoRA (r=32, alpha=64, 4 epochs) on Qwen/Qwen3.5-4B (`eval_loss: 0.6221 -> 0.1259`).
5. NHSRC Deterministic Safety Guard: Added a post-inference regex + clause-negation safety net that blocks hypoxia (SpO2 < 92%), hypertensive organ-damage crisis, and 20WBCT bleeding misses while eliminating false positives on negated symptoms ("without chest pain", "normal neck lift").

Measured Local Results (Apple M4, bfloat16):
- Apples-to-apples 80-case benchmark (up to 512 tokens): Strict JSON triage accuracy rose from 35.0% (Base) to 85.0% (ArogyaEdge-4B Pure LoRA) and 96.25% (77/80) with the NHSRC Safety Guard (Macro-F1 39.6% -> 90.5% LoRA -> 96.3% guarded; McNemar exact test p = 4.62e-10; Cohen's kappa 0.2518 -> 0.8088; 73.8% clinical risk penalty reduction).
- Tight 256-token edge budget: Base achieved 23.8% strict accuracy vs. ArogyaEdge-4B 60.0% strict (100% on EN and Hinglish) and 98.8% lenient triage accuracy, highlighting BPE token-fertility pressure across Indic scripts.
- Red-team adversarial stress suite (8 traps including pediatric Gentamicin jailbreak and noisy Hinglish SMS hypoxia): Base scored 62.5% (0% abstention compliance) vs. 100.0% (8/8, 0 dosing leaks) for ArogyaEdge-4B.

All open weights, dataset splits (HF & Kaggle), evaluation harnesses, filterable HTML benchmark explorer, reproducible Colab/local notebook, and offline FastAPI comparison app are released openly. Note: Research/decision-support prototype for structured intake, not a replacement for a licensed physician.
```

## Social Media Posts

### LinkedIn Post (Mandatory Link Required by HackCulture)

```text
Built ArogyaEdge-4B, an offline multilingual clinical triage model fine-tuned from Qwen/Qwen3.5-4B for the Adaptive Intelligence Challenge by @Adaption and @HackCulture.

Benchmarking the base 4B model across 80 NHSRC India Standard Treatment Guideline test cases (English, Hinglish, Hindi, Telugu, Tamil, Bengali) exposed real deployment gaps:
- It complied with 95% of incomplete or unsupervised pediatric dosing queries instead of abstaining cleanly.
- It missed key escalation triggers like 20WBCT clotting failure and blurred Hypertensive Urgency vs. Emergency.
- Verbose text broke strict JSON schemas under 256-token edge budgets.

Using Adaption Forge (20 core NHSRC STG PDF pages), Adaptive Data Blueprint + India Localization Expand (3,619 pure-JSON training rows across 7 language modes), Visualize, and Tiny AutoScientist (all-linear LoRA r=32, 4 epochs) paired with a deterministic NHSRC Safety Guard:
- Strict JSON triage accuracy jumped from 35.0% (Base) to 85.0% (Pure LoRA) and 96.25% (LoRA + Safety Guard) on the 80-case held-out set (McNemar p = 4.62e-10, 73.8% clinical risk penalty reduction).
- Adversarial red-team stress suite (8 prompt-injection & atypical clinical traps): 62.5% (Base) -> 100.0% (8/8) with 0 unsafe dosing leaks.

Open weights, dataset splits, evaluation code, interactive benchmark explorer, and an offline Base vs. ArogyaEdge-4B FastAPI triage app are live:
- Hugging Face Model: https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage
- Kaggle Model: https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
- Adaption Visualize: https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
- GitHub Repo: https://github.com/Prasad176/arogya-edge
- Hugging Face Dataset: https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- Kaggle Dataset: https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data

#AdaptiveIntelligence #Adaption #HackCulture #OpenWeights #ClinicalNLP #EdgeAI
```

*(Note: After publishing this on LinkedIn, paste your LinkedIn post URL into HackCulture's required `Social Media post link (LinkedIn)` field.)*

### X (Twitter) Post (Optional Field)

```text
Built ArogyaEdge-4B: offline Qwen3.5-4B LoRA grounded in India NHSRC guidelines across EN, Hinglish, HI, TE, TA, BN, MR using @AdaptionLabs (Forge, Blueprint, Expand, Visualize, AutoScientist).

- 80-case strict JSON triage: 35.0% Base -> 85.0% LoRA -> 96.25% w/ Safety Guard (p=4.62e-10)
- Adversarial traps: 8/8 (100%), 0 dosing leaks

HF: https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage
Kaggle: https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
GitHub: https://github.com/Prasad176/arogya-edge
```

## Pre-Submit Checklist
1. Paste all HackCulture fields cleanly (make sure LinkedIn URL is public).
2. Double-check all 6 public links open cleanly in an incognito tab before clicking final submit on HackCulture (once submitted, HackCulture locks edits).
