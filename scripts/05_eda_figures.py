"""
Exploratory Data Analysis -> figures + stats for the research paper.

Outputs: reports/figures/fig_eda_*.png, reports/eda_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from manufacturing_ai import features as F  # noqa: E402

FIGS = ROOT / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

PALETTE = {"Low": "#d9534f", "Medium": "#f0ad4e", "High": "#5cb85c"}
ORDER = F.CLASS_ORDER

raw = F.load_dataset("/Users/skm/Downloads/Thales_Group_Manufacturing.csv")
df, X = F.prepare(raw)
stats: dict = {}

# --------------------------------------------------------------------------- #
# 1. Class distribution (imbalance)
# --------------------------------------------------------------------------- #
vc = df[F.TARGET].value_counts().reindex(ORDER)
stats["class_counts"] = vc.to_dict()
stats["class_share"] = (vc / len(df)).round(4).to_dict()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
sns.barplot(x=vc.index, y=vc.values, hue=vc.index, palette=PALETTE, legend=False, ax=axes[0])
for i, v in enumerate(vc.values):
    axes[0].text(i, v + 900, f"{v:,}\n({v/len(df):.1%})", ha="center", fontsize=11)
axes[0].set_title("Efficiency_Status class distribution")
axes[0].set_xlabel(""); axes[0].set_ylabel("Records")
axes[0].set_ylim(0, vc.max() * 1.18)

# imbalance ratio text + baseline accuracy
axes[1].axis("off")
imbalance_line = f"Imbalance ratio (Low : High) = {vc['Low']/vc['High']:.1f} : 1"
maj = vc.max() / len(df)
axes[1].text(0.0, 0.75, "Class imbalance summary", fontsize=14, fontweight="bold")
axes[1].text(0.0, 0.52,
             f"• {imbalance_line}\n"
             f"• Majority-class baseline accuracy = {maj:.1%}\n"
             f"• Mitigation: class weights / balanced sampling + macro-F1\n"
             f"• Evaluation emphasises per-class recall, not raw accuracy",
             fontsize=12, va="top", linespacing=1.8)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_class_distribution.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# 2. Feature vs target (all numeric features by class)
# --------------------------------------------------------------------------- #
plot_feats = F.RAW_NUMERIC + ["Network_Reliability_Score", "Energy_Intensity_kW_per_Unit",
                              "Output_Validity_Index", "Error_per_Unit"]
n = len(plot_feats)
ncol, nrow = 4, int(np.ceil(n / 4))
fig, axes = plt.subplots(nrow, ncol, figsize=(19, 3.3 * nrow))
axes = axes.ravel()
for ax, c in zip(axes, plot_feats):
    for cls in ORDER:
        sub = df.loc[df[F.TARGET] == cls, c]
        ax.hist(sub, bins=45, alpha=0.55, label=cls, color=PALETTE[cls],
                density=True, stacked=False)
    ax.set_title(c, fontsize=11)
    ax.set_yticks([])
for ax in axes[n:]:
    ax.axis("off")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=12,
           bbox_to_anchor=(0.99, 1.02))
fig.suptitle("Feature distributions by efficiency class", y=1.0, fontsize=16)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_features_by_class.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# 3. Correlation heatmap
# --------------------------------------------------------------------------- #
corr_cols = F.RAW_NUMERIC + ["Network_Reliability_Score", "Energy_Intensity_kW_per_Unit",
                             "Error_per_Unit", "Output_Validity_Index",
                             "Total_Failure_Rate_%", "Maintenance_Risk"]
cm = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(12.5, 10.2))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8.5})
ax.set_title("Pearson correlation — engineered + raw features")
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_correlation.png", dpi=160, bbox_inches="tight")
plt.close(fig)
stats["feature_corr_with_error_rate"] = cm["Error_Rate_%"].round(3).to_dict()

# --------------------------------------------------------------------------- #
# 4. THE decision structure: Error rate vs Production speed
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(11, 7))
sub = df.sample(6000, random_state=42)
for cls in ORDER:
    s = sub[sub[F.TARGET] == cls]
    ax.scatter(s["Error_Rate_%"], s["Production_Speed_units_per_hr"],
               s=9, alpha=0.5, label=f"{cls} (n={vc[cls]:,})", color=PALETTE[cls])
ax.axhline(400, ls="--", c="green", lw=1.2)
ax.axhline(200, ls="--", c="red", lw=1.2)
ax.axvline(2, ls="--", c="orange", lw=1.2)
ax.axvline(5, ls="--", c="black", lw=1.2)
ax.text(0.3, 505, "High band: Error ≤ 2 % & Speed ≥ 400 u/h", fontsize=10, color="green")
ax.text(5.4, 55, "Low band: Error > 5 % or Speed < 200 u/h", fontsize=10, color="red")
ax.set_xlabel("Error_Rate_%")
ax.set_ylabel("Production_Speed_units_per_hr")
ax.set_title("Label structure: efficiency classes in the Error-Rate × Production-Speed plane\n"
             "(6,000 sample points)")
ax.legend(fontsize=11, loc="upper right")
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_label_structure.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# verify and store the discovered rule
err, spd = df["Error_Rate_%"], df["Production_Speed_units_per_hr"]
high_rule = (err <= 2) & (spd >= 400)
low_rule = (err > 5) | (spd < 200)
rule_pred = np.where(high_rule, "High", np.where(low_rule, "Low", "Medium"))
rule_acc = float((rule_pred == df[F.TARGET].to_numpy()).mean())
stats["discovered_label_rule"] = {
    "High": "Error_Rate_% <= 2 AND Production_Speed >= 400",
    "Low": "Error_Rate_% > 5 OR Production_Speed < 200",
    "Medium": "otherwise",
    "accuracy_vs_ground_truth": round(rule_acc, 6),
    "n_disagreements": int((rule_pred != df[F.TARGET].to_numpy()).sum()),
}
print(f"Discovered rule reproduces labels at {rule_acc:.4%} accuracy")

# --------------------------------------------------------------------------- #
# 5. Network metrics (6G) distribution + link quality mix
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
sns.histplot(df, x="Network_Latency_ms", hue=F.TARGET, hue_order=ORDER,
             palette=PALETTE, kde=False, ax=axes[0], element="step", fill=False,
             legend=(True))
axes[0].set_title("6G network latency by class")
sns.histplot(df, x="Packet_Loss_%", hue=F.TARGET, hue_order=ORDER,
             palette=PALETTE, kde=False, ax=axes[1], element="step", fill=False)
axes[1].set_title("Packet loss by class")
nq = df["Network_Quality"].value_counts()
colors = {"Good": "#5cb85c", "Fair": "#f0ad4e", "Poor": "#d9534f"}
axes[2].bar(nq.index.astype(str), nq.values,
            color=[colors[str(i)] for i in nq.index])
for i, v in enumerate(nq.values):
    axes[2].text(i, v + 700, f"{v:,}\n({v/len(df):.1%})", ha="center", fontsize=10)
axes[2].set_title("Network quality categories")
axes[2].set_ylabel("Records")
fig.suptitle("6G network conditions in the dataset", y=1.03, fontsize=15)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_network.png", dpi=160, bbox_inches="tight")
plt.close(fig)
stats["network_quality_counts"] = nq.astype(int).to_dict()

# --------------------------------------------------------------------------- #
# 6. Operation mode x class
# --------------------------------------------------------------------------- #
ct = pd.crosstab(df["Operation_Mode"], df[F.TARGET], normalize="index").reindex(
    columns=ORDER)
ct_n = pd.crosstab(df["Operation_Mode"], df[F.TARGET]).reindex(columns=ORDER)
fig, ax = plt.subplots(figsize=(9, 5))
ct.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax, width=0.7)
for i, mode in enumerate(ct.index):
    y0 = 0
    for cls in ORDER:
        v = ct.loc[mode, cls]
        ax.text(i, y0 + v / 2, f"{v:.1%}", ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")
        y0 += v
ax.set_ylim(0, 1)
ax.set_ylabel("Share of records")
ax.set_title("Efficiency class mix by operation mode")
ax.set_xticklabels([f"{m}\n(n={ct_n.loc[m].sum():,})" for m in ct.index], rotation=0)
ax.legend(title="Efficiency", labels=ORDER)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_operation_mode.png", dpi=160, bbox_inches="tight")
plt.close(fig)
stats["operation_mode_class_share"] = ct.round(4).to_dict()

# --------------------------------------------------------------------------- #
# 7. Temporal trend (daily class share)
# --------------------------------------------------------------------------- #
d = df.copy()
d["day"] = d["datetime"].dt.date
daily = pd.crosstab(d["day"], d[F.TARGET], normalize="index").reindex(columns=ORDER)
daily_n = d.groupby("day").size()
fig, ax = plt.subplots(figsize=(13.5, 5))
daily.plot.area(stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax, alpha=0.85)
ax.set_ylabel("Share of daily records")
ax.set_title(f"Daily efficiency-class share — {daily.index[0]} to {daily.index[-1]} "
             f"({len(daily)} days)")
ax.legend(labels=ORDER, loc="upper right")
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_daily_trend.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# hourly share
hourly = pd.crosstab(d["datetime"].dt.hour, d[F.TARGET], normalize="index").reindex(
    columns=ORDER)
fig, ax = plt.subplots(figsize=(11, 4.8))
hourly.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax)
ax.set_ylabel("Share"); ax.set_xlabel("Hour of day")
ax.set_title("Efficiency class mix by hour of day")
ax.set_xticklabels([str(i) for i in hourly.index], rotation=0, fontsize=8)
ax.legend(labels=ORDER)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_hourly.png", dpi=160, bbox_inches="tight")
plt.close(fig)
stats["hourly_high_share"] = hourly["High"].round(4).to_dict()

# --------------------------------------------------------------------------- #
# 8. Per-machine profile
# --------------------------------------------------------------------------- #
mach = df.groupby("Machine_ID")[F.TARGET].value_counts(normalize=True).unstack()
mach = mach.reindex(columns=ORDER).fillna(0)
mach["High_share"] = mach["High"]
mach = mach.sort_values("High_share", ascending=False)
stats["machine_high_share_min"] = float(mach["High"].min())
stats["machine_high_share_max"] = float(mach["High"].max())

fig, ax = plt.subplots(figsize=(14, 4.8))
mach[ORDER].plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER],
                 ax=ax, width=0.85, legend=False)
ax.set_ylabel("Share of machine records")
ax.set_title(f"Per-machine efficiency profile (50 machines) — High share "
             f"{mach['High'].min():.1%} … {mach['High'].max():.1%}")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=7)
ax.legend(labels=ORDER, ncol=3, loc="upper right")
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_machine_profile.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# 9. Sensor stats overview
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 5, figsize=(20, 7.5))
for ax, c in zip(axes.ravel(), F.RAW_NUMERIC):
    sns.boxplot(y=df[c], ax=ax, color="#7fb3d5")
    ax.set_title(c, fontsize=11)
    ax.set_ylabel("")
fig.suptitle("Sensor & process metric box plots (outlier / range check)", y=1.01,
             fontsize=15)
fig.tight_layout()
fig.savefig(FIGS / "fig_eda_boxplots.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------------------- #
# 10. Basic data quality stats
# --------------------------------------------------------------------------- #
stats.update({
    "n_rows": int(len(df)),
    "n_machines": int(df["Machine_ID"].nunique()),
    "n_days": int(df["datetime"].dt.date.nunique()),
    "time_start": str(df["datetime"].min()),
    "time_end": str(df["datetime"].max()),
    # quality of the SOURCE file only (rolling features legitimately start as NaN)
    "missing_cells": int(raw.isna().sum().sum()),
    "duplicate_rows": int(raw.duplicated().sum()),
    "engineered_rolling_nan_rows": int(
        df["Temp_RollMean_30"].isna().sum()),
    "numeric_describe": {c: {k: round(float(v), 3) for k, v in
                             df[c].describe()[["mean", "std", "min", "max"]].items()}
                         for c in F.RAW_NUMERIC},
})

with open(ROOT / "reports" / "eda_stats.json", "w") as fh:
    json.dump(stats, fh, indent=2, default=str)
print("EDA figures + stats written to reports/")
for p in sorted(FIGS.glob("fig_eda_*.png")):
    print("  ", p.name)
