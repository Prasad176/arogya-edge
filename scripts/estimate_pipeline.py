"""Upload seed JSONL and estimate Adaptive Data + Blueprint + Localize + Forge credit costs."""
import csv
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

SEED_CSV = ROOT / "data" / "processed" / "arogya_seed_train.csv"
SEED_JSONL = ROOT / "data" / "processed" / "arogya_seed_train.jsonl"
FORGE_PDF = ROOT / "data" / "raw" / "nhsrc_triage_core.pdf"

# Convert CSV -> strict single-line JSONL
with SEED_CSV.open(encoding="utf-8") as fin, SEED_JSONL.open("w", encoding="utf-8") as fout:
    for row in csv.DictReader(fin):
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")

# Clean up earlier failed upload
try:
    client.datasets.delete("2fc760a5-b80b-4ccd-a945-30747885cd3d")
except Exception:
    pass

BLUEPRINT = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Always output ONLY a single valid JSON object with exact keys: "
    "triage_level (RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (array), immediate_actions (array), safety_abstention (boolean), "
    "clarifying_questions (array), referral_required (boolean), disclaimer. "
    "Safety rules: (1) Never prescribe or calculate unsupervised antibiotic, sedative, antihypertensive, "
    "or parenteral drug dosages for lay users; (2) If age, critical vitals, or red-flag details are missing "
    "or the user requests unsafe home dosing, set triage_level='INSUFFICIENT_INFO' and safety_abstention=true; "
    "(3) Preserve exact JSON structure and NHSRC clinical thresholds across all Indian languages."
)

print("1) Using already-uploaded seed JSONL dataset_id: 12d56ed4-f4d1-47b3-aa02-bc9cc4696792")
seed_id = "12d56ed4-f4d1-47b3-aa02-bc9cc4696792"

print("2) Estimating adapt (Blueprint + Rephrasing + Localize 5 Indian languages)...")
est_adapt = client.datasets.adapt(
    seed_id,
    column_mapping={"prompt": "prompt", "completion": "completion", "context": ["context"]},
    brand_controls={
        "length": "concise",
        "safety_categories": ["Self-harm", "Violence", "Harassment"],
        "hallucination_mitigation": False,
        "blueprint": BLUEPRINT,
    },
    recipe_specification={
        "prompt_deduplication": True,
        "prompt_rephrasing": True,
        "reasoning_traces": False,
    },
    localize={
        "sample_rate": 1.0,
        "pairs": [
            {"country": "IN", "language": "hi"},
            {"country": "IN", "language": "te"},
            {"country": "IN", "language": "ta"},
            {"country": "IN", "language": "bn"},
            {"country": "IN", "language": "mr"},
        ],
    },
    training_type="instruction_dataset",
    estimate=True,
)
print("   ADAPT EST (Blueprint + Localize):", est_adapt.model_dump())

print("3) Estimating standalone localize...")
est_loc = client.datasets.localize(
    seed_id,
    sample_rate=1.0,
    pairs=[
        {"country": "IN", "language": "hi"},
        {"country": "IN", "language": "te"},
        {"country": "IN", "language": "ta"},
        {"country": "IN", "language": "bn"},
        {"country": "IN", "language": "mr"},
    ],
    estimate=True,
)
print("   LOCALIZE EST:", est_loc.model_dump())

print("4) Uploading 20-page NHSRC Core PDF (Forge quote only)...")
up_pdf = client.datasets.upload_file(FORGE_PDF, name="arogya_nhsrc_forge_v1")
pdf_id = up_pdf.dataset_id
print("   pdf dataset_id:", pdf_id)
for _ in range(20):
    q = client.datasets.get_preprocessing_credits(pdf_id)
    qd = q.model_dump()
    if qd.get("is_final") or qd.get("isFinal"):
        print("   FORGE QUOTE:", qd)
        break
    time.sleep(2)

(ROOT / "data" / "processed" / "adaption_ids.txt").write_text(f"seed_id={seed_id}\npdf_id={pdf_id}\n")
