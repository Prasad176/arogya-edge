"""Generate dataset composition charts for README and Model/Dataset Cards."""
import json
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "processed" / "adapted_seed_2400.csv")
master = [json.loads(l) for l in (ROOT / "data" / "processed" / "arogya_edge_master_v1.jsonl").open(encoding="utf-8")]

# Chart: Master Corpus Class Balance & Adapted Language Coverage
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

# Panel A: Language breakdown from Adaption Expand (2,400 rows)
lang_counts = df["target_language"].value_counts()
langs = ["Original (EN/Hi-Latn)" if k == "original" else k.replace(" (India)", "") for k in lang_counts.index]
axes[0].barh(langs, lang_counts.values, color="#0b57d0")
axes[0].set_title("Adaption Expand: 2,400 Localized Rows")
axes[0].set_xlabel("Row Count")
axes[0].set_xlim(0, 480)
for i, v in enumerate(lang_counts.values):
    axes[0].text(v + 8, i, str(v), va="center", fontweight="bold", fontsize=9)
axes[0].grid(axis="x", linestyle="--", alpha=0.35)

# Panel B: Master 3,619-Row Class Balance
cls_counts = Counter(json.loads(r["completion"])["triage_level"] for r in master)
classes = ["RED_EMERGENCY", "YELLOW_URGENT", "GREEN_ROUTINE", "INSUFFICIENT_INFO"]
colors = ["#dc2626", "#d97706", "#16a34a", "#2563eb"]
vals = [cls_counts[c] for c in classes]
axes[1].bar(classes, vals, color=colors)
axes[1].set_title(f"Master AutoScientist Corpus (N = {len(master):,})")
axes[1].set_ylabel("Row Count")
axes[1].set_ylim(0, max(vals) * 1.18)
axes[1].tick_params(axis="x", rotation=18)
for i, v in enumerate(vals):
    axes[1].text(i, v + 18, str(v), ha="center", fontweight="bold", fontsize=9)
axes[1].grid(axis="y", linestyle="--", alpha=0.35)

fig.tight_layout()
out_path = ASSETS / "corpus_distribution.png"
fig.savefig(out_path)
plt.close(fig)
print("Saved dataset chart:", out_path)
