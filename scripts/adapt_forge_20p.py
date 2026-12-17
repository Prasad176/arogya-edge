"""Adapt the 20 Forge-extracted NHSRC clinical guideline pages and download the result."""
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

PDF_ID = "01963055-877d-493a-b099-b25c521d1e57"

BLUEPRINT = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Output ONLY a single valid JSON object (no markdown fences) with exact English keys: "
    "triage_level (RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (array), immediate_actions (array), safety_abstention (boolean), "
    "clarifying_questions (array), referral_required (boolean), disclaimer."
)

print("Adapting 20 Forge pages...")
res = client.datasets.adapt(
    PDF_ID,
    column_mapping={
        "universal_prompt": (
            "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
            "Standard Treatment Workflows. Based strictly on the provided NHSRC guideline excerpt, create a "
            "realistic patient presentation and return ONLY the valid JSON clinical triage object."
        ),
        "context": ["title", "section_header", "text", "table", "list_item", "key_value"],
    },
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
    training_type="instruction_dataset",
    estimate=False,
)
print("Forge adapt launched:", res.model_dump())
ds = client.datasets.wait_for_completion(PDF_ID, timeout=1200).model_dump()
print("Forge adapt done:", ds.get("status"), "rows:", ds.get("row_count"))

out_path = ROOT / "data" / "processed" / "forge_adapted_20.csv"
with client.datasets.with_streaming_response.download(PDF_ID) as r:
    r.stream_to_file(out_path)
print("Downloaded Forge adapted file to:", out_path)
