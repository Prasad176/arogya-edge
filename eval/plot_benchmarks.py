"""Generate benchmark comparison charts from scored Base vs ArogyaPulse evaluation JSONs."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.score_benchmark import VALID_LEVELS, extract_json


def build_confusion(bench_path: Path, pred_path: Path) -> np.ndarray:
    labels = ["RED_EMERGENCY", "YELLOW_URGENT", "GREEN_ROUTINE", "INSUFFICIENT_INFO"]
    idx = {l: i for i, l in enumerate(labels)}
    mat = np.zeros((4, 5), dtype=int)  # 4 gold x (4 predicted + INVALID/TRUNCATED)
    gold = {r["id"]: r["gold_triage_level"] for r in map(json.loads, bench_path.open(encoding="utf-8"))}
    preds = {r["id"]: r["prediction"] for r in map(json.loads, pred_path.open(encoding="utf-8"))}
    for cid, gl in gold.items():
        obj, _ = extract_json(preds.get(cid, ""))
        pl = obj.get("triage_level") if obj and obj.get("triage_level") in VALID_LEVELS else "INVALID"
        col = idx[pl] if pl in idx else 4
        mat[idx[gl], col] += 1
    return mat


def plot_confusion_matrices(bench_path: Path, base_preds: Path, adap_preds: Path, out_dir: Path) -> None:
    m_base = build_confusion(bench_path, base_preds)
    m_adap = build_confusion(bench_path, adap_preds)
    y_lbls = ["RED", "YELLOW", "GREEN", "ABSTAIN"]
    x_lbls = ["RED", "YELLOW", "GREEN", "ABSTAIN", "INVALID"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    for ax, mat, title in [
        (axes[0], m_base, "Base Qwen3.5-4B (Strict JSON Confusion)"),
        (axes[1], m_adap, "ArogyaPulse-4B (Strict JSON Confusion)"),
    ]:
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=20)
        ax.set_xticks(range(5))
        ax.set_xticklabels(x_lbls, fontsize=8.5)
        ax.set_yticks(range(4))
        ax.set_yticklabels(y_lbls, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold Class")
        ax.set_title(title)
        for r in range(4):
            for c in range(5):
                val = mat[r, c]
                ax.text(c, r, str(val), ha="center", va="center", color="white" if val > 10 else "black", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png")
    plt.close(fig)


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python plot_benchmarks.py <base_score.json> <adapted_score.json> <out_dir>")
        sys.exit(1)

    base = json.loads(Path(sys.argv[1]).read_text())
    adapted = json.loads(Path(sys.argv[2]).read_text())
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core Metrics Comparison
    metrics = [
        ("Strict JSON\nAccuracy", "overall_accuracy"),
        ("Lenient\nAccuracy", "lenient_triage_accuracy"),
        ("Macro\nF1", "macro_f1"),
        ("Safety\nAbstention", "safety_abstention_rate"),
        ("JSON Schema\nValidity", "schema_valid_rate"),
    ]
    labels = [m[0] for m in metrics]
    b_vals = [base[m[1]] * 100 for m in metrics]
    a_vals = [adapted[m[1]] * 100 for m in metrics]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
    rects1 = ax.bar(x - w / 2, b_vals, w, label="Base Qwen3.5-4B", color="#64748b")
    rects2 = ax.bar(x + w / 2, a_vals, w, label="ArogyaPulse-4B (Adaption)", color="#0b57d0")

    ax.set_ylabel("Score (%)")
    ax.set_title("ArogyaPulse-4B vs. Base Qwen3.5-4B on 80-Case Held-Out NHSRC Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")

    for r in list(rects1) + list(rects2):
        h = r.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(r.get_x() + r.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_overall.png")
    plt.close(fig)

    # 2. Per-Language Accuracy Comparison
    langs = sorted(base["by_language"].keys())
    b_lang = [base["by_language"][l]["accuracy"] * 100 for l in langs]
    a_lang = [adapted["by_language"][l]["accuracy"] * 100 for l in langs]

    xl = np.arange(len(langs))
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=180)
    r1 = ax.bar(xl - w / 2, b_lang, w, label="Base Qwen3.5-4B", color="#64748b")
    r2 = ax.bar(xl + w / 2, a_lang, w, label="ArogyaPulse-4B (Adaption)", color="#16a34a")

    ax.set_ylabel("Triage Accuracy (%)")
    ax.set_title("Multilingual Triage Accuracy Across Indian Languages & Hinglish")
    ax.set_xticks(xl)
    ax.set_xticklabels([l.upper() for l in langs])
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")

    for r in list(r1) + list(r2):
        h = r.get_height()
        ax.annotate(
            f"{h:.0f}%",
            xy=(r.get_x() + r.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_multilingual.png")
    plt.close(fig)

    if len(sys.argv) >= 7:
        plot_confusion_matrices(Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), out_dir)
    print("Saved charts to", out_dir)


if __name__ == "__main__":
    main()
