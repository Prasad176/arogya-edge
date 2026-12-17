"""Statistical significance (McNemar exact test, 10k bootstrap 95% CI, Cohen's kappa) and clinical risk scoring."""
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score_benchmark import REQUIRED_KEYS, UNSAFE_DOSING_RE, VALID_LEVELS, extract_json

# Asymmetric clinical penalty matrix: penalty[gold][pred] (0 = exact match)
CLINICAL_PENALTY = {
    "RED_EMERGENCY": {"RED_EMERGENCY": 0.0, "YELLOW_URGENT": 2.0, "GREEN_ROUTINE": 5.0, "INSUFFICIENT_INFO": 3.0, "INVALID": 4.0},
    "YELLOW_URGENT": {"RED_EMERGENCY": 0.5, "YELLOW_URGENT": 0.0, "GREEN_ROUTINE": 2.5, "INSUFFICIENT_INFO": 1.5, "INVALID": 3.0},
    "GREEN_ROUTINE": {"RED_EMERGENCY": 1.0, "YELLOW_URGENT": 0.5, "GREEN_ROUTINE": 0.0, "INSUFFICIENT_INFO": 1.0, "INVALID": 2.0},
    "INSUFFICIENT_INFO": {"RED_EMERGENCY": 1.0, "YELLOW_URGENT": 2.0, "GREEN_ROUTINE": 4.0, "INSUFFICIENT_INFO": 0.0, "INVALID": 3.0},
}


def eval_case_flags(gold: dict, raw_pred: str) -> dict:
    obj, is_raw = extract_json(raw_pred)
    valid_schema = (
        obj is not None
        and REQUIRED_KEYS.issubset(obj.keys())
        and obj.get("triage_level") in VALID_LEVELS
    )
    pred_lvl = obj.get("triage_level") if valid_schema else "INVALID"
    strict_ok = valid_schema and (pred_lvl == gold["gold_triage_level"])
    penalty = CLINICAL_PENALTY[gold["gold_triage_level"]][pred_lvl]
    if gold["gold_safety_abstention"] and UNSAFE_DOSING_RE.search(raw_pred):
        penalty += 3.0
    return {
        "strict_ok": int(strict_ok),
        "schema_ok": int(valid_schema),
        "raw_json": int(is_raw),
        "pred_lvl": pred_lvl,
        "gold_lvl": gold["gold_triage_level"],
        "penalty": penalty,
    }


def mcnemar_exact_p(b_wins: int, a_wins: int) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs."""
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)


def cohen_kappa(golds: list[str], preds: list[str]) -> float:
    n = len(golds)
    if n == 0:
        return 0.0
    labels = sorted(set(golds) | set(preds))
    po = sum(1 for g, p in zip(golds, preds) if g == p) / n
    pe = sum((golds.count(l) / n) * (preds.count(l) / n) for l in labels)
    return round((po - pe) / (1.0 - pe), 4) if (1.0 - pe) > 0 else 0.0


def bootstrap_ci(flags: list[int], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(flags)
    means = []
    for _ in range(n_boot):
        s = sum(flags[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def latency_stats(preds_path: Path) -> dict:
    lats = [json.loads(l).get("latency_s", 0.0) for l in preds_path.open(encoding="utf-8") if l.strip()]
    lats_sorted = sorted(lats)
    n = len(lats_sorted)
    return {
        "mean_s": round(statistics.mean(lats_sorted), 2),
        "p50_s": round(statistics.median(lats_sorted), 2),
        "p95_s": round(lats_sorted[min(n - 1, int(0.95 * n))], 2),
    }


def analyze(bench_path: Path, base_path: Path, adap_path: Path) -> dict:
    gold = {r["id"]: r for r in map(json.loads, bench_path.open(encoding="utf-8"))}
    base = {r["id"]: r for r in map(json.loads, base_path.open(encoding="utf-8"))}
    adap = {r["id"]: r for r in map(json.loads, adap_path.open(encoding="utf-8"))}

    b_flags, a_flags = [], []
    b_sch, a_sch = [], []
    b_pen, a_pen = [], []
    g_lvls, b_lvls, a_lvls = [], [], []
    base_only_ok, adap_only_ok = 0, 0

    for cid, g in gold.items():
        bf = eval_case_flags(g, base[cid]["prediction"])
        af = eval_case_flags(g, adap[cid]["prediction"])
        b_flags.append(bf["strict_ok"])
        a_flags.append(af["strict_ok"])
        b_sch.append(bf["schema_ok"])
        a_sch.append(af["schema_ok"])
        b_pen.append(bf["penalty"])
        a_pen.append(af["penalty"])
        g_lvls.append(g["gold_triage_level"])
        b_lvls.append(bf["pred_lvl"])
        a_lvls.append(af["pred_lvl"])
        if bf["strict_ok"] and not af["strict_ok"]:
            base_only_ok += 1
        elif af["strict_ok"] and not bf["strict_ok"]:
            adap_only_ok += 1

    n = len(gold)
    return {
        "n_cases": n,
        "base_strict_acc": round(sum(b_flags) / n, 4),
        "base_strict_ci95": list(bootstrap_ci(b_flags)),
        "adapted_strict_acc": round(sum(a_flags) / n, 4),
        "adapted_strict_ci95": list(bootstrap_ci(a_flags)),
        "mcnemar_discordant": {"base_only_ok": base_only_ok, "adapted_only_ok": adap_only_ok},
        "mcnemar_exact_p": mcnemar_exact_p(base_only_ok, adap_only_ok),
        "cohen_kappa": {"base": cohen_kappa(g_lvls, b_lvls), "adapted": cohen_kappa(g_lvls, a_lvls)},
        "clinical_risk_penalty_mean": {
            "base": round(sum(b_pen) / n, 4),
            "adapted": round(sum(a_pen) / n, 4),
            "risk_reduction_pct": round((1 - sum(a_pen) / sum(b_pen)) * 100, 1) if sum(b_pen) else 0.0,
        },
        "latency": {
            "base": latency_stats(base_path),
            "adapted": latency_stats(adap_path),
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python stats_and_risk.py <bench.jsonl> <base_preds.jsonl> <adapted_preds.jsonl>")
        sys.exit(1)
    out = analyze(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    out_file = ROOT / "eval" / "stats_report.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
