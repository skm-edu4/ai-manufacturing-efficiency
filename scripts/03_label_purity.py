"""Is the label deterministic given features? Test purity of label in feature space."""
import pandas as pd
import numpy as np

SRC = "/Users/skm/Downloads/Thales_Group_Manufacturing.csv"
df = pd.read_csv(SRC)
y = df["Efficiency_Status"]

# Bucket purity: err x speed
err_b = pd.cut(df["Error_Rate_%"], bins=[0, 1, 2, 3, 5, 8, 11, 15])
spd_b = pd.cut(df["Production_Speed_units_per_hr"], bins=[50, 150, 250, 350, 400, 450, 500])
tab = df.groupby([err_b, spd_b], observed=True)["Efficiency_Status"].agg(
    lambda s: s.value_counts(normalize=True).idxmax())
cnt = df.groupby([err_b, spd_b], observed=True).size()
pur = df.groupby([err_b, spd_b], observed=True)["Efficiency_Status"].apply(
    lambda s: s.value_counts(normalize=True).max())
print("Mean purity (majority label share per bucket):", round(pur.mean(), 4))
out = pd.DataFrame({"majority": tab, "n": cnt, "purity": pur.round(3)})
print(out[out["n"] >= 100].to_string())

# Does adding all features via fast tree model reach ~100%?
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

feats = ["Error_Rate_%", "Production_Speed_units_per_hr"]
X = df[feats]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
m = HistGradientBoostingClassifier(random_state=42).fit(Xtr, ytr)
print("\n[err+speed] test acc:", round(accuracy_score(yte, m.predict(Xte)), 4))

Xall = df.drop(columns=["Efficiency_Status", "Date", "Timestamp", "Machine_ID", "Operation_Mode"])
Xtr, Xte, ytr, yte = train_test_split(Xall, y, test_size=0.25, random_state=42, stratify=y)
m2 = HistGradientBoostingClassifier(random_state=42).fit(Xtr, ytr)
print("[all numeric] test acc:", round(accuracy_score(yte, m2.predict(Xte)), 4))
print(classification_report(yte, m2.predict(Xte), digits=3))

# Check conditional: given err<=2 & spd>=400 what labels appear?
mask = (df["Error_Rate_%"] <= 2) & (df["Production_Speed_units_per_hr"] >= 400)
print("\nerr<=2 & spd>=400 label mix:\n", y[mask].value_counts())
mask2 = (df["Error_Rate_%"] > 5) | (df["Production_Speed_units_per_hr"] < 200)
print("\nerr>5 or spd<200 label mix:\n", y[mask2].value_counts())

# Check intermediate zone
mid = ~mask & ~mask2
print("\nOther zone label mix:\n", y[mid].value_counts())
