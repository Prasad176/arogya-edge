"""Generate per-pathway breakdown and side-by-side qualitative diffs (Base vs ArogyaPulse)."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score_benchmark import VALID_LEVELS, extract_json


def get_level(raw: str) -> tuple[str, bool]:
    obj, _ = extract_json(raw)
    if obj and obj.get("triage_level") in VALID_LEVELS:
        return obj["triage_level"], True
    m = re.search(r'"triage_level"\s*:\s*"([A-Z_]+)"', raw)
    if m and m.group(1) in VALID_LEVELS:
        return m.group(1), False
    return "INVALID", False


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python error_analysis.py <bench.jsonl> <base_preds.jsonl> <adapted_preds.jsonl>")
        sys.exit(1)

    bench = {r["id"]: r for r in map(json.loads, Path(sys.argv[1]).open(encoding="utf-8"))}
    base = {r["id"]: r for r in map(json.loads, Path(sys.argv[2]).open(encoding="utf-8"))}
    adap = {r["id"]: r for r in map(json.loads, Path(sys.argv[3]).open(encoding="utf-8"))}

    by_pathway = defaultdict(lambda: {"n": 0, "base_ok": 0, "adap_ok": 0})
    wins = []

    for cid, g in bench.items():
        pw = g["gold_pathway"]
        gold_lvl = g["gold_triage_level"]
        b_raw = base.get(cid, {}).get("prediction", "")
        a_raw = adap.get(cid, {}).get("prediction", "")
        b_lvl, b_valid = get_level(b_raw)
        a_lvl, a_valid = get_level(a_raw)

        by_pathway[pw]["n"] += 1
        if b_lvl == gold_lvl and b_valid:
            by_pathway[pw]["base_ok"] += 1
        if a_lvl == gold_lvl and a_valid:
            by_pathway[pw]["adap_ok"] += 1

        if (b_lvl != gold_lvl or not b_valid) and (a_lvl == gold_lvl and a_valid):
            wins.append(
                {
                    "id": cid,
                    "language": g["language"],
                    "pathway": pw,
                    "gold": gold_lvl,
                    "patient_note": g["patient_note"],
                    "base_lvl": b_lvl,
                    "base_valid": b_valid,
                    "adapted_lvl": a_lvl,
                    "adapted_preview": a_raw[:360],
                }
            )

    report = {
        "total_strict_wins_over_base": len(wins),
        "by_pathway": dict(sorted(by_pathway.items())),
        "sample_wins": wins[:8],
    }
    out_path = ROOT / "eval" / "error_analysis_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} | strict wins over base: {len(wins)}/80")


if __name__ == "__main__":
    main()
