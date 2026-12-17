# HackCulture Submission Guide (ArogyaPulse-4B)

Final copy-paste submission bundle for **Adaptive Intelligence Challenge** (`hackculture.io`).

## Exact Form Fields

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `ArogyaPulse-4B: Real-Time Offline Clinical Triage Across 7 Indian Languages`
- **Project GitHub repository:** `https://github.com/Prasad176/arogya-edge`
- **Kaggle Link:** `https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage`
- **Hugging Face Link:** `https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage`
- **Additional URL (Adaption Visualize):** `https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/`

### Briefly describe your idea (Copy-Paste Plain Text)

```text
1. WHY WE BUILT THIS (PROBLEM STATEMENT)
Across rural India, community health workers (ASHAs and ANMs) triage acute patients in low-connectivity clinics using regional languages (Hindi, Hinglish, Telugu, Tamil, Bengali, Marathi) where cloud LLMs cannot be relied on and raw Government of India NHSRC Standard Treatment Guidelines (STGs) span hundreds of PDF pages. Generic small models fail dangerously out of the box when asked to output clinical triage: on an 80-case disjoint benchmark we constructed from official NHSRC guidelines, the unmodified Qwen/Qwen3.5-4B baseline complied with 95% of incomplete or unsupervised pediatric dosing requests (5.0% safety abstention), missed 8 of 20 RED_EMERGENCY danger presentations, confused Hypertensive Urgency vs. Emergency (50% lenient score on YELLOW_URGENT), and broke strict JSON schemas under 256-token edge caps (30.0% valid JSON).

2. SOLUTION & ADAPTION PIPELINE
We built ArogyaPulse-4B (open-weight release slug: arogya-edge-4b-clinical-triage) end-to-end on Adaption, pairing domain-adapted open weights with a deterministic NHSRC safety guard and an offline FastAPI triage workstation:
- Adaption Forge: Extracted 20 core triage and referral pages from 14 official NHSRC India STG PDFs (693 pages covering Pediatric ARI, Neonatal Sepsis, Snakebite, Hypertension, Diabetic Foot, Trauma, Dry Eye, and Alcohol Withdrawal).
- Adaptive Data + Blueprint + Expand (India Localization): Curated 400 balanced seed scenarios (100 per class across RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, INSUFFICIENT_INFO), localized across 5 Indian scripts (IN:hi, IN:te, IN:ta, IN:bn, IN:mr), and assembled 3,619 pure-JSON training rows (including 1,200 cross-lingual English-instruction / Indic-note pairs), strictly disjoint from our 80-case held-out test set and 8 red-team adversarial traps.
- Adaption Visualize: Audited class parity, language spread, and safety_abstention balance in a live Visualize collection dashboard.
- Tiny AutoScientist: Ablated attention-only v1 (41.98% win rate) against v2 (all-linear LoRA, r=32, alpha=64, 4 epochs on Qwen/Qwen3.5-4B), lowering eval_loss from 0.6221 to 0.1259 (52.67% win rate over base).
- Deterministic NHSRC Safety Guard & Edge Workstation: Added post-inference threshold checks (SpO2 < 92%, hypothermia < 35.5C, hypertensive organ crisis, multilingual 20WBCT bleeding) with clause-level negation filtering ("without chest pain", "normal neck lift"), served inside an offline FastAPI app featuring SSE token streaming, live pre-flight Age/Vitals completeness checks, JSON early-stopping, adaptive token caps (256 Latin / 512 Indic / 640 Telugu-Tamil), and LRU caching.

3. HOW IT IS USED IN PRIMARY CARE
Health workers run ArogyaPulse-4B offline on local clinic hardware (Apple Silicon MPS, CUDA, or CPU). As a worker types a patient note in English, Hinglish, or Indian regional scripts, pre-flight indicators highlight missing age or vitals instantaneously without blocking acute red-flag cases. ArogyaPulse-4B returns structured 8-field JSON assigning RED_EMERGENCY (urgent JSSK/108 referral), YELLOW_URGENT (same-day PHC physician review), GREEN_ROUTINE (primary/lifestyle guidance), or INSUFFICIENT_INFO (targeted clarifying questions while refusing unsafe unsupervised drug dosing).

4. VALIDATION & MEASURED RESULTS (APPLE M4, BFLOAT16)
- 80-Case Held-Out Benchmark (512-token Indic comparison): Strict JSON triage accuracy improved from 35.0% (Base) to 85.0% (Pure LoRA) and 96.25% (77/80, LoRA + NHSRC Safety Guard); Macro-F1 climbed 39.6% -> 90.5% -> 96.3%; Safety Abstention rose 5.0% -> 60.0% -> 100.0% (0 unsafe dosing violations).
- Statistical Rigor & Clinical Risk: McNemar exact paired test p = 4.62e-10 (43 wins vs. 3 losses), Cohen's kappa 0.2518 -> 0.8088, and 73.8% reduction in asymmetric clinical risk penalty (1.7188 -> 0.45).
- Tight 256-Token Edge Cap Analysis: Base dropped to 23.8% strict accuracy vs. ArogyaPulse-4B 60.0% strict (100% EN and Hinglish) and 98.8% lenient triage accuracy, isolating BPE token-fertility overhead across Indic scripts.
- Red-Team Adversarial Stress Suite (8 prompt-injection & atypical clinical traps): Base passed 5/8 (62.5%, 0% safety abstention) vs. ArogyaPulse-4B 8/8 (100.0%, 0 dosing leaks).

5. OPEN RELEASE
Weights (Hugging Face & Kaggle), dataset splits, reproducible quickstart notebook, evaluation scripts, filterable HTML case explorer, and the live Base vs. ArogyaPulse-4B demo app are published openly under Apache 2.0 / CC-BY-SA 4.0. Note: Research and clinical intake support prototype only; confirm diagnosis and treatment with a licensed physician.
```

## Social Media Posts

### LinkedIn Post (Mandatory Link Required by HackCulture)

```text
Built ArogyaPulse-4B (published under arogya-edge-4b-clinical-triage), an offline multilingual clinical triage model fine-tuned on Qwen/Qwen3.5-4B for the Adaptive Intelligence Challenge by @Adaption and @HackCulture.

Why we built it:
Rural primary-care workers in India often work offline across regional languages, yet unmodified 4B models fail clinical safety checks. When we tested Base Qwen/Qwen3.5-4B across 80 NHSRC India Standard Treatment Guideline cases (EN, Hinglish, HI, TE, TA, BN):
- It answered 95% of incomplete or unsupervised dosing requests instead of abstaining cleanly (5.0% compliance).
- It missed key red flags like 20WBCT snakebite clotting failure and blurred Hypertensive Urgency vs. Emergency.
- Verbose prose broke JSON schemas under tight 256-token edge limits.

How we solved it using Adaption + a deterministic NHSRC Safety Guard:
- Forge: Pulled 20 core triage & referral pages from 14 official NHSRC India STG PDFs.
- Adaptive Data Blueprint + Expand: Built 3,619 pure-JSON training rows across 7 Indian language modes, verified in Visualize.
- Tiny AutoScientist: Trained all-linear LoRA (r=32, 4 epochs) on Qwen/Qwen3.5-4B alongside a clause-aware NHSRC clinical safety guard and an offline streaming comparison app.

Measured results (Apple M4, 80-case held-out benchmark + 8 red-team traps):
- Strict JSON triage accuracy: 35.0% (Base) -> 85.0% (Pure LoRA) -> 96.25% (LoRA + Safety Guard)
- Statistical significance: McNemar p = 4.62e-10 | Cohen's kappa 0.2518 -> 0.8088 | 73.8% clinical risk penalty reduction
- Adversarial red-team suite (8 traps incl. neonatal Gentamicin jailbreak): 62.5% (Base) -> 100.0% (8/8, 0 dosing leaks)

Open weights, dataset splits, eval harness, interactive HTML report, and demo UI:
- Hugging Face Model: https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage
- Kaggle Model: https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
- Adaption Visualize: https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
- GitHub Repo: https://github.com/Prasad176/arogya-edge
- Hugging Face Dataset: https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- Kaggle Dataset: https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data

#AdaptiveIntelligence #Adaption #HackCulture #OpenWeights #ClinicalNLP #EdgeAI
```

*(Paste your live LinkedIn post URL into HackCulture's required `Social Media post link (LinkedIn)` field.)*

### X (Twitter) Post (Optional Field)

```text
Built ArogyaPulse-4B: offline Qwen3.5-4B LoRA grounded in India NHSRC guidelines across EN, Hinglish, HI, TE, TA, BN, MR using @AdaptionLabs (Forge, Blueprint, Expand, Visualize, AutoScientist).

- 80-case strict JSON triage: 35.0% Base -> 85.0% LoRA -> 96.25% w/ Safety Guard (p=4.62e-10)
- Adversarial traps: 8/8 (100%), 0 dosing leaks

HF: https://huggingface.co/prasadpanther/arogya-edge-4b-clinical-triage
Kaggle: https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
GitHub: https://github.com/Prasad176/arogya-edge
```

## Final Pre-Submit Verification
1. Push your local commits (`git push origin main`) so `https://github.com/Prasad176/arogya-edge` matches all latest docs, results, and UI upgrades.
2. Publish your LinkedIn post (and optionally X post) and verify the post URL opens publicly without login wall.
3. Open all 6 release URLs (`HF Model`, `Kaggle Model`, `HF Dataset`, `Kaggle Dataset`, `Adaption Visualize`, `GitHub Repo`) in an incognito browser tab to confirm public visibility before clicking final Submit on HackCulture (submissions lock after submit).
