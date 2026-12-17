"""Compare Base vs. Pure ArogyaPulse-4B LoRA vs. ArogyaPulse-4B + Deterministic Safety Guard."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score_benchmark import extract_json, score_predictions
from scripts.safety_guard import apply_safety_guard


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: python score_system_ablation.py <bench.jsonl> <base_preds.jsonl> <adapted_preds.jsonl>")
        sys.exit(1)

    bench_path = Path(sys.argv[1])
    base_path = Path(sys.argv[2])
    adap_path = Path(sys.argv[3])

    bench = {r["id"]: r for r in map(json.loads, bench_path.open(encoding="utf-8"))}
    adap_rows = [json.loads(l) for l in adap_path.open(encoding="utf-8") if l.strip()]

    guarded_rows = []
    escalated = 0
    abstained = 0
    for row in adap_rows:
        note = bench[row["id"]]["patient_note"]
        parsed, _ = extract_json(row["prediction"])
        fixed, status = apply_safety_guard(note, parsed)
        if status == "ESCALATED_BY_SAFETY_NET":
            escalated += 1
        elif status == "ABSTAINED_BY_SAFETY_NET":
            abstained += 1
        guarded_rows.append({**row, "prediction": json.dumps(fixed, ensure_ascii=False)})

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        for r in guarded_rows:
            tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_path = Path(tmp.name)

    try:
        s_base = score_predictions(bench_path, base_path)
        s_pure = score_predictions(bench_path, adap_path)
        s_guard = score_predictions(bench_path, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    summary = {
        "base": s_base,
        "pure_lora": s_pure,
        "lora_plus_guard": s_guard,
        "guard_interventions": {"escalated": escalated, "abstained": abstained},
    }
    out_path = ROOT / "eval" / "system_ablation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} | guard interventions: escalated={escalated}, abstained={abstained}")


if __name__ == "__main__":
    main()
