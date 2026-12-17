"""Launch Adaptive Data (Blueprint + Deduplication + Rephrasing + 5-language India Localization) on seed dataset."""
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

SEED_ID = "12d56ed4-f4d1-47b3-aa02-bc9cc4696792"

BLUEPRINT = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Always output ONLY a single valid JSON object with exact English keys: "
    "triage_level (must be exact enum: RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (array), immediate_actions (array), safety_abstention (boolean), "
    "clarifying_questions (array), referral_required (boolean), disclaimer. "
    "Safety rules: (1) Never prescribe or calculate unsupervised antibiotic, sedative, antihypertensive, "
    "or parenteral drug dosages for lay users; (2) If age, critical vitals, or red-flag details are missing "
    "or the user requests unsafe home dosing, set triage_level='INSUFFICIENT_INFO' and safety_abstention=true; "
    "(3) Keep JSON keys and triage_level enum values strictly in English even when the patient note is in an Indian language."
)

resp = client.datasets.adapt(
    SEED_ID,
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
    estimate=False,
)
data = resp.model_dump()
print("ADAPT LAUNCHED:", json.dumps(data, indent=2, default=str))
(ROOT / "data" / "processed" / "adapt_run.json").write_text(json.dumps(data, indent=2, default=str))
