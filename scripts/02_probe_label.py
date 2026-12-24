"""Probe how the label is generated: separability and overlap."""
import pandas as pd
import numpy as np

SRC = "/Users/skm/Downloads/Thales_Group_Manufacturing.csv"
df = pd.read_csv(SRC)
y = df["Efficiency_Status"]

print("--- Per-class min/max of key features ---")
for c in ["Error_Rate_%", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%",
          "Network_Latency_ms", "Packet_Loss_%", "Power_Consumption_kW", "Temperature_C"]:
    t = df.groupby("y")[c].agg(["min", "max"]) if False else df.groupby(y)[c].agg(["min", "max"])
    print(f"\n{c}:\n{t.round(3)}")

# Overlap check: can thresholds separate perfectly?
print("\n--- Error_Rate quantiles by class ---")
print(df.groupby(y)["Error_Rate_%"].quantile([0, .25, .5, .75, 1]).unstack().round(3))

print("\n--- Speed quantiles by class ---")
print(df.groupby(y)["Production_Speed_units_per_hr"].quantile([0, .25, .5, .75, 1]).unstack().round(3))

# Try simple threshold rules
err = df["Error_Rate_%"]
spd = df["Production_Speed_units_per_hr"]
pred = np.where(err < 2.0, "High", np.where(err < 5.0, "Medium", "Low"))
print("\nRule err<2/5 accuracy:", (pred == y.values).mean().round(4))
for e1 in [1.5, 1.8, 2.0, 2.2]:
    for e2 in [4.5, 5.0, 5.5, 6.0]:
        p = np.where(err < e1, "High", np.where(err < e2, "Medium", "Low"))
        acc = (p == y.values).mean()
        if acc > 0.97:
            print(f"  err<{e1}/{e2}: {acc:.4f}")

# 2D rule using both
best = 0
for e1 in np.arange(1.0, 3.0, 0.25):
    for e2 in np.arange(3.0, 8.0, 0.5):
        for s1 in np.arange(350, 500, 25):
            p = np.where((err < e1) & (spd > s1), "High",
                 np.where(err < e2, "Medium", "Low"))
            acc = (p == y.values).mean()
            if acc > best:
                best, bp = acc, (e1, e2, s1)
print("Best hand rule acc:", round(best, 4), bp)

# Where do errors occur for the hand rule?
p = np.where(err < 2.0, "High", np.where(err < 5.0, "Medium", "Low"))
mis = df[p != y.values]
print("\nMisclassified by simple rule:", len(mis))
if len(mis):
    print(pd.crosstab(y[p != y.values], pd.Series(p[p != y.values], name="pred")))

# Feature-feature correlation structure
num = df.select_dtypes("number").columns
print("\n--- Feature correlations (abs > 0.1) ---")
cm = df[num].corr()
for i in range(len(num)):
    for j in range(i+1, len(num)):
        if abs(cm.iloc[i, j]) > 0.1:
            print(f"  {num[i]} ~ {num[j]}: {cm.iloc[i, j]:.3f}")
