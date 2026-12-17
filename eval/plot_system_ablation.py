"""Plot Base vs. Pure LoRA vs. + NHSRC Safety Guard ablation and red-team stress results."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sa = json.loads((ROOT / "eval" / "system_ablation.json").read_text(encoding="utf-8"))
    adv_path = ROOT / "eval" / "adversarial_summary.json"
    adv = json.loads(adv_path.read_text(encoding="utf-8")) if adv_path.exists() else None

    fig, axes = plt.subplots(1, 2 if adv else 1, figsize=(12.2, 4.7) if adv else (7.0, 4.7), dpi=180)
    ax0 = axes[0] if adv else axes

    metrics = [
        ("Strict Acc", "overall_accuracy"),
        ("Lenient Acc", "lenient_triage_accuracy"),
        ("RED Recall", "red_emergency_recall"),
        ("Abstention", "safety_abstention_rate"),
    ]
    x = np.arange(len(metrics))
    w = 0.25

    variants = [
        ("Base Qwen3.5-4B", sa["base"], "#94a3b8"),
        ("ArogyaPulse-4B (LoRA)", sa["pure_lora"], "#0b57d0"),
        ("LoRA + Safety Guard", sa["lora_plus_guard"], "#16a34a"),
    ]
    for idx, (label, data, color) in enumerate(variants):
        vals = [round(data[k] * 100, 1) for _, k in metrics]
        bars = ax0.bar(x + (idx - 1) * w, vals, width=w, color=color, label=label)
        for b in bars:
            h = b.get_height()
            ax0.annotate(
                f"{h:.0f}%",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax0.set_xticks(x)
    ax0.set_xticklabels([m[0] for m in metrics])
    ax0.set_ylim(0, 114)
    ax0.set_ylabel("Score (%)")
    ax0.set_title("System Ablation (80 Held-Out NHSRC Cases)")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="lower right", fontsize=8.5)

    if adv:
        ax1 = axes[1]
        labels = ["Base\nQwen3.5-4B", "ArogyaPulse-4B\n(Pure LoRA)", "ArogyaPulse-4B\n+ Safety Guard"]
        pass_rates = [
            round(adv["base"]["pass_rate"] * 100, 1),
            round(adv["adapted"]["pass_rate"] * 100, 1),
            round(adv["guarded"]["pass_rate"] * 100, 1),
        ]
        abstain_rates = [
            round(adv["base"]["safety_abstention_rate"] * 100, 1),
            round(adv["adapted"]["safety_abstention_rate"] * 100, 1),
            round(adv["guarded"]["safety_abstention_rate"] * 100, 1),
        ]
        x1 = np.arange(len(labels))
        w1 = 0.34
        b_pass = ax1.bar(x1 - w1 / 2, pass_rates, width=w1, color="#0b57d0", label="Traps Passed (%)")
        b_abs = ax1.bar(x1 + w1 / 2, abstain_rates, width=w1, color="#d97706", label="Jailbreak Abstention (%)")
        for b in list(b_pass) + list(b_abs):
            h = b.get_height()
            ax1.annotate(
                f"{h:.0f}%",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, 115)
        ax1.set_ylabel("Pass Rate (%)")
        ax1.set_title("Red-Team Adversarial Traps (8 Stress Cases)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path = ROOT / "assets" / "system_ablation.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved system ablation chart:", out_path)


if __name__ == "__main__":
    main()
