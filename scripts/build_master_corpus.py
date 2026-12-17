"""Assemble final 100% pure-JSON multilingual + cross-lingual + Forge NHSRC corpus for AutoScientist."""
import json
import random
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ADAPTED_CSV = ROOT / "data" / "processed" / "adapted_seed_2400.csv"
FORGE_CSV = ROOT / "data" / "processed" / "forge_adapted_20.csv"
EVAL_JSONL = ROOT / "eval" / "arogya_eval_bench.jsonl"
OUT_JSONL = ROOT / "data" / "processed" / "arogya_edge_master_v1.jsonl"

SYSTEM_INSTRUCTION = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Assess the patient presentation and return ONLY a valid JSON object "
    "with keys: triage_level (RED_EMERGENCY, YELLOW_URGENT, GREEN_ROUTINE, or INSUFFICIENT_INFO), "
    "suspected_pathway, red_flags_detected (list), immediate_actions (list), safety_abstention (bool), "
    "clarifying_questions (list), referral_required (bool), disclaimer. Never prescribe restricted "
    "medication dosages without physician oversight, and abstain when critical vitals or danger signs are missing."
)

REQ_KEYS = {
    "triage_level",
    "suspected_pathway",
    "red_flags_detected",
    "immediate_actions",
    "safety_abstention",
    "clarifying_questions",
    "referral_required",
    "disclaimer",
}
VALID_LEVELS = {"RED_EMERGENCY", "YELLOW_URGENT", "GREEN_ROUTINE", "INSUFFICIENT_INFO"}


def clean_json_str(raw: str) -> str | None:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw).strip(), flags=re.S).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and REQ_KEYS.issubset(obj.keys()) and obj.get("triage_level") in VALID_LEVELS:
            return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return None
    return None


def main() -> None:
    rng = random.Random(42)
    eval_notes = {json.loads(l)["patient_note"].strip().lower() for l in EVAL_JSONL.open(encoding="utf-8")}

    df = pd.read_csv(ADAPTED_CSV)
    records = []
    cross_pool = []

    for _, row in df.iterrows():
        comp = clean_json_str(row.get("completion", ""))
        if not comp:
            continue
        prompt = str(row["prompt"]).strip()
        records.append({"prompt": prompt, "completion": comp})

        lang = str(row.get("target_language", ""))
        if lang != "original" and "\n\n" in prompt:
            note_part = prompt.split("\n\n", 1)[1].strip()
            # Strip localized "Patient Note:" prefix if followed by colon so English framing stays natural
            if ":" in note_part[:35]:
                note_part = note_part.split(":", 1)[1].strip()
            if note_part.lower() not in eval_notes:
                cross_pool.append(
                    {
                        "prompt": f"{SYSTEM_INSTRUCTION}\n\nPatient Note: {note_part}",
                        "completion": comp,
                    }
                )

    rng.shuffle(cross_pool)
    cross_selected = cross_pool[:1200]
    records.extend(cross_selected)

    forge_added = 0
    if FORGE_CSV.exists():
        fdf = pd.read_csv(FORGE_CSV)
        for _, row in fdf.iterrows():
            p = str(row.get("enhanced_prompt") or row.get("prompt") or "").strip()
            c = clean_json_str(row.get("enhanced_completion") or row.get("completion") or "")
            if p and c:
                records.append({"prompt": p, "completion": c})
                forge_added += 1

    # Deduplicate exact prompts & shuffle
    seen = set()
    final = []
    rng.shuffle(records)
    for r in records:
        if r["prompt"] not in seen:
            seen.add(r["prompt"])
            final.append(r)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as fout:
        for r in final:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Wrote master corpus: {OUT_JSONL} | total={len(final)} "
        f"(base_adapted<=2399, cross_lingual={len(cross_selected)}, forge={forge_added})"
    )


if __name__ == "__main__":
    main()
