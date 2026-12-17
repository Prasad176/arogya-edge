"""Plot AutoScientist training loss curves and iterative win-rate progression (v1 vs v2)."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def load_loss_series(trainer_state_path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    ts = json.loads(trainer_state_path.read_text())
    tr_ep, tr_loss, ev_ep, ev_loss = [], [], [], []
    for row in ts.get("log_history", []):
        if "loss" in row and "epoch" in row:
            tr_ep.append(row["epoch"])
            tr_loss.append(row["loss"])
        if "eval_loss" in row and "epoch" in row:
            ev_ep.append(row["epoch"])
            ev_loss.append(row["eval_loss"])
    return tr_ep, tr_loss, ev_ep, ev_loss


def main() -> None:
    v1_ts = ROOT / "weights" / "arogya-edge-lora" / "trainer_state.json"
    v2_ts = ROOT / "weights" / "arogya-edge-lora-v2-hf" / "trainer_state.json"
    v2_state_path = ROOT / "data" / "processed" / "autoscientist_v2_state.json"

    if not v1_ts.exists() or not v2_ts.exists():
        raise FileNotFoundError("Both v1 and v2 trainer_state.json files are required.")

    v1_tr_e, v1_tr_l, v1_ev_e, v1_ev_l = load_loss_series(v1_ts)
    v2_tr_e, v2_tr_l, v2_ev_e, v2_ev_l = load_loss_series(v2_ts)

    v2_best_wr = None
    if v2_state_path.exists():
        v2_best_wr = json.loads(v2_state_path.read_text()).get("final_run", {}).get("best_win_rate")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

    # Panel A: Eval Loss Convergence (v1 attention-only vs v2 all-linear)
    axes[0].plot(v1_ev_e, v1_ev_l, marker="o", linewidth=2, color="#64748b", label="v1 (q/k/v/o only, 2 epochs)")
    axes[0].plot(v2_ev_e, v2_ev_l, marker="s", linewidth=2.2, color="#0b57d0", label="v2 (all-linear, r=32, 4 epochs)")
    axes[0].set_title("AutoScientist Eval Loss: Hybrid Layer Ablation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    # Panel B: AutoScientist Win Rate Across Iterations
    labels = ["v1 Iter 1\n(q/k/v/o, 1ep)", "v1 Best (Iter 3)\n(q/k/v/o, 2ep)", "v2 Iter 1\n(all-linear, 4ep)"]
    wrs = [38.77, 41.98, 52.67]
    colors = ["#94a3b8", "#64748b", "#3b82f6"]
    if v2_best_wr is not None:
        labels.append("v2 Final\n(all-linear)")
        wrs.append(round(float(v2_best_wr) * 100, 2))
        colors.append("#16a34a")

    bars = axes[1].bar(labels, wrs, color=colors, width=0.55)
    axes[1].set_title("AutoScientist Win Rate vs. Base Qwen3.5-4B")
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_ylim(0, max(wrs) + 15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        h = b.get_height()
        axes[1].annotate(
            f"{h:.1f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path = ROOT / "assets" / "autoscientist_ablation.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved ablation chart:", out_path)


if __name__ == "__main__":
    main()
