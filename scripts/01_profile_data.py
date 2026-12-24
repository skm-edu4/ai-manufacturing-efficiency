"""Quick data profile to inform preprocessing and feature engineering."""
import pandas as pd
import numpy as np

SRC = "/Users/skm/Downloads/Thales_Group_Manufacturing.csv"

df = pd.read_csv(SRC)
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)

# Parse time
df["dt"] = pd.to_datetime(df["Date"] + " " + df["Timestamp"], format="%d-%m-%Y %H:%M:%S")
print("\nTime range:", df["dt"].min(), "->", df["dt"].max())

num = df.select_dtypes("number").columns.tolist()
print("\nDescribe:\n", df[num].describe().T.round(3))

print("\n--- Target by numeric feature (mean) ---")
g = df.groupby("Efficiency_Status")[num].mean().T
print(g.round(3))

print("\n--- Target by Operation_Mode ---")
print(pd.crosstab(df["Operation_Mode"], df["Efficiency_Status"], normalize="index").round(3))

print("\n--- Machines per status (top/bottom) ---")
ct = pd.crosstab(df["Machine_ID"], df["Efficiency_Status"])
ct["High_pct"] = (ct.get("High", 0) / ct.sum(axis=1) * 100).round(1)
print(ct.sort_values("High_pct", ascending=False).head(5))
print(ct.sort_values("High_pct").head(5))

# Check label rule hints: how do features differ by class monotonic?
print("\n--- Medians by class ---")
print(df.groupby("Efficiency_Status")[num].median().T.round(3))

# Correlation with target encoded
enc = df["Efficiency_Status"].map({"Low": 0, "Medium": 1, "High": 2})
print("\n--- Correlation with ordinal target ---")
print(df[num].corrwith(enc).sort_values(ascending=False).round(3))

# Rows per day
print("\nRows per date (first/last):")
vc = df["Date"].value_counts()
print(vc.head(3), "\n", vc.tail(3))
print("\nRows per machine:", df["Machine_ID"].value_counts().describe())
