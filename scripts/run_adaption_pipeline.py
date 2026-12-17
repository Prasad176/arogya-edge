"""Resumable Adaption pipeline: Forge PDF extraction -> Adaptive Data (Blueprint + 5-lang India Localize) -> Combine -> AutoScientist."""
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption, RateLimitError

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

IDS_PATH = ROOT / "data" / "processed" / "adaption_ids.json"
STATE_PATH = ROOT / "data" / "processed" / "pipeline_state.json"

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


def load_state() -> dict:
    ids = json.loads(IDS_PATH.read_text())
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    state.setdefault("seed_id", ids["seed_id"])
    state.setdefault("pdf_id", ids["pdf_id"])
    return state


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def wait_dataset(dataset_id: str, label: str) -> dict:
    print(f"Waiting for {label} ({dataset_id})...")
    ds = client.datasets.wait_for_completion(dataset_id, timeout=7200)
    d = ds.model_dump()
    print(f"Completed {label}: status={d.get('status')}, rows={d.get('row_count')}")
    if d.get("evaluation_summary"):
        print(f"  Evaluation summary: {d['evaluation_summary']}")
    return d


def main() -> None:
    state = load_state()

    # Step 1: Forge PDF preprocessing (20 pages = 20 credits)
    if not state.get("forge_preprocessed"):
        print("Step 1: Launching Forge preprocessing on 20-page NHSRC PDF...")
        try:
            res = client.datasets.launch_preprocessing(
                state["pdf_id"],
                pages_to_process=20,
                preprocessing_mode="per_page",
            )
            print("  Forge launched:", res.model_dump())
            state["forge_preprocessed"] = True
            save_state(state)
        except RateLimitError as e:
            print("  Rate limited on Forge:", e)
            save_state(state)
            return

    if not state.get("forge_ready"):
        d = wait_dataset(state["pdf_id"], "Forge PDF extraction")
        state["forge_ready"] = True
        state["forge_info"] = d
        save_state(state)

    # Step 2: Adaptive Data on 400 balanced seed rows (Blueprint + Deduplication + Rephrasing + 5 Indian languages)
    if not state.get("seed_adapted_launched"):
        print("Step 2: Launching Adaptive Data (Blueprint + 5-lang India Localize) on 400 seed rows...")
        try:
            res = client.datasets.adapt(
                state["seed_id"],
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
            d = res.model_dump()
            print("  Adapt launched:", d)
            state["seed_adapted_launched"] = True
            state["adapted_dataset_id"] = d.get("dataset_id") or state["seed_id"]
            save_state(state)
        except RateLimitError as e:
            print("  Rate limited on Seed Adapt:", e)
            save_state(state)
            return

    if not state.get("seed_adapted_ready"):
        target_id = state.get("adapted_dataset_id") or state["seed_id"]
        d = wait_dataset(target_id, "Adapted Multilingual Seed")
        state["seed_adapted_ready"] = True
        state["adapted_info"] = d
        save_state(state)

    # Step 3: Adapt the 20 Forge-extracted NHSRC pages into clinical triage Q&A pairs using Blueprint
    if not state.get("forge_adapted_launched"):
        print("Step 3: Adapting 20 Forge-extracted NHSRC pages with Blueprint...")
        forge_ds = client.datasets.get(state["pdf_id"]).model_dump()
        print("  Forge dataset details:", forge_ds.get("status"), "rows:", forge_ds.get("row_count"))
        try:
            # Inspect downloaded sample to know exact column names from Forge
            forge_dl = ROOT / "data" / "processed" / "forge_raw.jsonl"
            with client.datasets.with_streaming_response.download(state["pdf_id"]) as resp:
                resp.stream_to_file(forge_dl)
            first_row = json.loads(forge_dl.read_text(encoding="utf-8").splitlines()[0])
            forge_cols = list(first_row.keys())
            print("  Forge columns:", forge_cols)
            ctx_col = [c for c in forge_cols if c in ("text", "content", "page_text", "context", "markdown")] or [forge_cols[0]]

            res = client.datasets.adapt(
                state["pdf_id"],
                column_mapping={
                    "universal_prompt": (
                        "Based strictly on this official NHSRC Standard Treatment Guideline excerpt, "
                        "create a realistic primary-care triage scenario and return ONLY the structured "
                        "ArogyaPulse JSON triage object."
                    ),
                    "context": ctx_col,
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
            fd = res.model_dump()
            print("  Forge Adapt launched:", fd)
            state["forge_adapted_launched"] = True
            state["forge_adapted_id"] = fd.get("dataset_id") or state["pdf_id"]
            save_state(state)
        except RateLimitError as e:
            print("  Rate limited on Forge Adapt (can skip or retry after cooldown):", e)
            save_state(state)
            return

    if state.get("forge_adapted_launched") and not state.get("forge_adapted_ready"):
        fid = state.get("forge_adapted_id") or state["pdf_id"]
        d = wait_dataset(fid, "Forge Adapted Guidelines")
        state["forge_adapted_ready"] = True
        state["forge_adapted_info"] = d
        save_state(state)

    # Step 4: Combine both ready datasets into final training dataset
    if not state.get("combined_id"):
        print("Step 4: Combining Forge Guidelines + Multilingual Triage datasets...")
        ds_ids = [state["adapted_dataset_id"], state["forge_adapted_id"]]
        comb = client.datasets.combine.create(dataset_ids=ds_ids, name="arogya_edge_master_v1")
        cd = comb.model_dump()
        print("  Combined:", cd)
        state["combined_id"] = cd.get("dataset_id") or cd.get("id")
        save_state(state)
        wait_dataset(state["combined_id"], "Combined Master Dataset")

    # Download combined dataset for inspection & HF/Kaggle publication
    master_path = ROOT / "data" / "processed" / "arogya_edge_master_v1.jsonl"
    if not master_path.exists():
        with client.datasets.with_streaming_response.download(state["combined_id"]) as resp:
            resp.stream_to_file(master_path)
        print("Downloaded master dataset to:", master_path)


if __name__ == "__main__":
    main()
