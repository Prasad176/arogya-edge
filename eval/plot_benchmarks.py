"""Generate benchmark comparison charts from scored Base vs ArogyaEdge evaluation JSONs."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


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
    rects2 = ax.bar(x + w / 2, a_vals, w, label="ArogyaEdge-4B (Adaption)", color="#0b57d0")

    ax.set_ylabel("Score (%)")
    ax.set_title("ArogyaEdge vs. Base Qwen3.5-4B on 80-Case Held-Out NHSRC Benchmark")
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
    r2 = ax.bar(xl + w / 2, a_lang, w, label="ArogyaEdge-4B (Adaption)", color="#16a34a")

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
    print("Saved charts to", out_dir)


if __name__ == "__main__":
    main()
