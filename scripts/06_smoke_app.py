"""Headless smoke test for app/ml.py — exercises predict + explain paths."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import ml

bundle = ml.load_bundle()
print("model:", bundle["model_name"], "| features:", len(bundle["feature_names"]))

raw = ml.load_raw()
pred = ml.load_predictions()
print("pred rows:", len(pred), "| cols:", list(pred.columns)[:8])

# attach metrics positionally (same as app.get_data)
for c in ml.METRIC_META:
    pred[c] = raw[c].to_numpy()

# 1. single-row prediction using a real observation
rr = raw.iloc[5000]
hist = raw[raw["Machine_ID"] == rr["Machine_ID"]].sort_values("datetime")
row = {"datetime": rr["datetime"], "Machine_ID": int(rr["Machine_ID"]),
       "Operation_Mode": rr["Operation_Mode"],
       **{c: float(rr[c]) for c in ml.METRIC_META}}
res = ml.predict_single(row, hist, bundle)
print(f"\nsingle -> predicted={res['label']}  actual={rr['Efficiency_Status']}  "
      f"conf={res['confidence']:.3f}")
print("probs:", {k: round(v, 3) for k, v in res["probabilities"].items()})
print("top contributions:")
print(res["contributions"].head(6)[["feature", "contribution", "group"]].round(4).to_string(index=False))
print("\nexplain_text:", ml.explain_text(res["contributions"], res["label"]))

# 2. agreement with saved predictions on the same rows
sample = pred.sample(300, random_state=0)
agree = (sample["y_pred"] == pred.loc[sample.index, "y_true"]).mean()
print(f"\nagreement (saved preds vs actual) on sample: {agree:.3f}")

# 3. batch predict through the model directly and compare to saved
import pandas as pd
from manufacturing_ai import features as F
dfE, X = F.prepare(raw)
proba = bundle["model"].predict_proba(X)
lab = [bundle["class_order"][i] for i in proba.argmax(axis=1)]
match = (pd.Series(lab, index=pred.index) == pred["y_pred"]).mean()
print(f"recomputed vs saved prediction match: {match:.5f}")
conf_match = (proba.max(axis=1) - pred["confidence"].to_numpy()).max()
print(f"max confidence difference: {abs(conf_match):.2e}")

# 4. filters + profile helpers
flt = ml.apply_filters(pred, machines=[5, 24], modes=["Active"], netq=["Good", "Fair"],
                       d0=pred["datetime"].dt.date.min(),
                       d1=pred["datetime"].dt.date.max())
print("\nfiltered rows:", len(flt))
prof = ml.machine_profile(flt)
print("profile cols:", list(prof.columns))
print(prof.round(3).to_string())

# 5. importance / shap artefacts
imp = ml.load_importance()
print("\nimportance shape:", imp.shape, "| groups:", sorted(imp["feature_group"].unique()))
try:
    sh = ml.load_shap_sample()
    print("shap sample:", sh["shap_values"].shape, "| features:", len(sh["features"]),
          "| classes:", sh["classes"])
except Exception as e:
    print("shap sample MISSING:", e)

print("\nALL SMOKE TESTS PASSED" if match > 0.999 else "\n*** MISMATCH DETECTED ***")
