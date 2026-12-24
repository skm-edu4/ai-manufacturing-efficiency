"""
Full model development pipeline.

Steps (mirrors the technical document methodology):
  1. Preprocessing  – time ordering, encoding, scaling, imbalance handling
  2. Feature engineering (via shared manufacturing_ai.features module)
  3. Time-based train/test split (temporal generalisation)
  4. Baseline model:  Logistic Regression (multinomial)
     Advanced models: Random Forest, XGBoost
  5. Comparison on accuracy / stability (5-fold CV) / interpretability
  6. Feature importance (Gini, Gain, Permutation) + SHAP
  7. Persist models, metrics, predictions and importance artefacts

Outputs:
  models/*.joblib, reports/metrics.json, reports/model_comparison.csv,
  reports/importance_*.csv, data/predictions_full.csv,
  reports/figures/fig_model_*.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance as sk_permutation_importance
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from manufacturing_ai import features as F  # noqa: E402

# Dataset: prefer the repo copy (data/), fall back to the original download.
RAW_PATH = next(
    (p for p in (ROOT / "data" / "Thales_Group_Manufacturing.csv",
                 Path.home() / "Downloads" / "Thales_Group_Manufacturing.csv")
     if p.exists()),
    ROOT / "data" / "Thales_Group_Manufacturing.csv",
)
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
OUT_DATA = ROOT / "data"
for p in (MODELS, REPORTS, FIGS, OUT_DATA):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER = F.CLASS_ORDER                     # Low, Medium, High
LABEL2ID = {c: i for i, c in enumerate(CLASS_ORDER)}
ID2LABEL = {i: c for c, i in LABEL2ID.items()}


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #
print("=" * 78)
print("STEP 1-2 | Loading data, time ordering, encoding, feature engineering")
raw = F.load_dataset(str(RAW_PATH))
df, X_all = F.prepare(raw)
y_all = df[F.TARGET].astype(str)
print(f"  rows={len(df):,}  features={X_all.shape[1]}  time={df['datetime'].min()} -> {df['datetime'].max()}")

# --------------------------------------------------------------------------- #
# 2. Time-based split (last 20 % of the timeline is the hold-out test set)
# --------------------------------------------------------------------------- #
split_ts = df["datetime"].quantile(0.80)
train_mask = df["datetime"] <= split_ts
test_mask = ~train_mask
X_tr, X_te = X_all[train_mask], X_all[test_mask]
y_tr, y_te = y_all[train_mask], y_all[test_mask]
print("=" * 78)
print("STEP 3 | Time-based split (80 % history / 20 % most-recent hold-out)")
print(f"  split timestamp : {split_ts}")
print(f"  train n={len(X_tr):,}  test n={len(X_te):,}")
print("  train class mix:\n" + y_tr.value_counts(normalize=True).round(4).to_string().replace("\n", "\n    "))
print("  test  class mix:\n" + y_te.value_counts(normalize=True).round(4).to_string().replace("\n", "\n    "))

ytr_id = y_tr.map(LABEL2ID).to_numpy()
yte_id = y_te.map(LABEL2ID).to_numpy()

# Imbalance handling ---------------------------------------------------------
class_counts = np.bincount(ytr_id, minlength=3)
n_train = len(ytr_id)
# sample weights for XGBoost: n / (k * n_c)
xgb_w = {c: n_train / (3 * cnt) for c, cnt in enumerate(class_counts)}
sample_w_tr = np.array([xgb_w[c] for c in ytr_id], dtype=np.float32)
print(f"  imbalance -> class weights (XGBoost) { {ID2LABEL[k]: round(v,3) for k,v in xgb_w.items()} }")

# --------------------------------------------------------------------------- #
# 3. Models
# --------------------------------------------------------------------------- #
pipe_lr = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                               solver="lbfgs", random_state=RANDOM_STATE)),
])

pipe_rf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=RANDOM_STATE,
                                   min_samples_leaf=2)),
])

xgb = XGBClassifier(
    n_estimators=400, learning_rate=0.08, max_depth=7, subsample=0.9,
    colsample_bytree=0.9, min_child_weight=3, reg_lambda=1.5,
    objective="multi:softprob", num_class=3, eval_metric="mlogloss",
    tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1,
)

MODELS_SPEC = [
    ("Logistic Regression (baseline)", pipe_lr, {}),
    ("Random Forest", pipe_rf, {}),
    ("XGBoost", xgb, {"sample_weight": sample_w_tr}),
]

# --------------------------------------------------------------------------- #
# 4. Train + evaluate + stability CV
# --------------------------------------------------------------------------- #
print("=" * 78)
print("STEP 4 | Training & evaluation")
results, fitted = {}, {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, model, fit_kw in MODELS_SPEC:
    t0 = time.time()
    model.fit(X_tr, ytr_id, **fit_kw)
    fit_s = time.time() - t0

    proba_te = model.predict_proba(X_te)
    pred_te = proba_te.argmax(axis=1)

    # stability: 5-fold stratified CV on the training window
    t0 = time.time()
    cv_acc = cross_val_score(model, X_tr, ytr_id, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_f1 = cross_val_score(model, X_tr, ytr_id, cv=cv, scoring="f1_macro", n_jobs=-1)
    cv_s = time.time() - t0

    results[name] = {
        "test_accuracy": float(accuracy_score(yte_id, pred_te)),
        "test_balanced_accuracy": float(balanced_accuracy_score(yte_id, pred_te)),
        "test_f1_macro": float(f1_score(yte_id, pred_te, average="macro")),
        "test_f1_weighted": float(f1_score(yte_id, pred_te, average="weighted")),
        "test_roc_auc_ovr_macro": float(roc_auc_score(yte_id, proba_te, multi_class="ovr",
                                                      average="macro")),
        "test_log_loss": float(log_loss(yte_id, proba_te, labels=[0, 1, 2])),
        "cv_accuracy_mean": float(cv_acc.mean()), "cv_accuracy_std": float(cv_acc.std()),
        "cv_f1_macro_mean": float(cv_f1.mean()), "cv_f1_macro_std": float(cv_f1.std()),
        "fit_seconds": round(fit_s, 2), "cv_seconds": round(cv_s, 2),
        "confusion_matrix": confusion_matrix(yte_id, pred_te).tolist(),
        "classification_report": classification_report(
            yte_id, pred_te, target_names=CLASS_ORDER, output_dict=True, zero_division=0),
    }

    results[name]["_test_pred"] = pred_te

    fitted[name] = model
    print(f"  {name:32s} acc={results[name]['test_accuracy']:.4f} "
          f"macroF1={results[name]['test_f1_macro']:.4f} "
          f"cv_acc={cv_acc.mean():.4f}±{cv_acc.std():.4f} "
          f"fit={fit_s:.1f}s")

# keep only the best model's full-sample predictions
best_name = max(results, key=lambda k: (results[k]["test_f1_macro"],
                                        results[k]["test_accuracy"]))
print(f"  BEST MODEL -> {best_name}")
best_model = fitted[best_name]
proba_best = best_model.predict_proba(X_all)
pred_best = proba_best.argmax(axis=1)
conf_best = proba_best.max(axis=1)

# --------------------------------------------------------------------------- #
# 5. Persist artefacts
# --------------------------------------------------------------------------- #
bundle = {
    "model": best_model,
    "model_name": best_name,
    "feature_names": list(X_all.columns),
    "class_order": CLASS_ORDER,
    "label_encoder": LABEL2ID,
    "split_timestamp": str(split_ts),
    "metrics": {k: {kk: vv for kk, vv in v.items()
                    if not kk.startswith("_")} for k, v in results.items()},
}
for name, model in fitted.items():
    slug = name.split()[0].lower().replace("(", "").replace(")", "")
    joblib.dump({"model": model, "feature_names": list(X_all.columns),
                 "class_order": CLASS_ORDER},
                MODELS / f"model_{slug}.joblib")
joblib.dump(bundle, MODELS / "model_bundle.joblib")

# best-model test predictions for evaluation plots
best_test_pred = results[best_name].pop("_test_pred")
for k in results:
    results[k].pop("_test_pred", None)

with open(REPORTS / "metrics.json", "w") as fh:
    json.dump({"best_model": best_name,
               "split_timestamp": str(split_ts),
               "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "class_distribution": y_all.value_counts().to_dict(),
               "models": results}, fh, indent=2)

cmp_df = pd.DataFrame(results).T[
    ["test_accuracy", "test_balanced_accuracy", "test_f1_macro", "test_f1_weighted",
     "test_roc_auc_ovr_macro", "test_log_loss",
     "cv_accuracy_mean", "cv_accuracy_std", "cv_f1_macro_mean", "cv_f1_macro_std",
     "fit_seconds"]
]
cmp_df.to_csv(REPORTS / "model_comparison.csv")
print("\n" + cmp_df.round(4).to_string())

# full-sample predictions (train+test) for the Streamlit dashboard
pred_df = pd.DataFrame({
    "datetime": df["datetime"].to_numpy(),
    "Date": df["Date"].to_numpy(),
    "Time": df["Timestamp"].to_numpy(),
    "Machine_ID": df["Machine_ID"].to_numpy(),
    "Operation_Mode": df["Operation_Mode"].to_numpy(),
    "Network_Quality": df["Network_Quality"].astype(str).to_numpy(),
    "y_true": y_all.to_numpy(),
    "y_pred": [ID2LABEL[i] for i in pred_best],
    "confidence": conf_best,
    "p_Low": proba_best[:, 0], "p_Medium": proba_best[:, 1], "p_High": proba_best[:, 2],
    "split": np.where(train_mask, "train", "test"),
})
pred_df.to_csv(OUT_DATA / "predictions_full.csv", index=False)
print(f"\n  saved predictions_full.csv ({len(pred_df):,} rows)")

# --------------------------------------------------------------------------- #
# 6. Feature importance
# --------------------------------------------------------------------------- #
print("=" * 78)
print("STEP 6 | Feature importance & explainability")

def gain_importance(model, cols):
    try:
        bo = model.named_steps["clf"] if hasattr(model, "named_steps") else model
        score = bo.get_booster().get_score(importance_type="gain")
        # xgboost keys are f0..fn unless feature_names set
        mapped = {}
        for k, v in score.items():
            if k.startswith("f") and k[1:].isdigit():
                mapped[cols[int(k[1:])]] = v
            else:
                mapped[k] = v
        if mapped:
            return pd.Series(mapped)
    except Exception:
        pass
    return None

rf_model = fitted["Random Forest"].named_steps["clf"]
imp_rf = pd.Series(rf_model.feature_importances_, index=X_all.columns, name="gini")

imp_gain = gain_importance(fitted["XGBoost"], list(X_all.columns))
if imp_gain is None:
    imp_gain = pd.Series(fitted["XGBoost"].feature_importances_, index=X_all.columns)
imp_gain = imp_gain.reindex(X_all.columns).fillna(0.0)
imp_gain.name = "gain"

# permutation importance on the held-out test set (model-agnostic, honest)
perm = sk_permutation_importance(best_model, X_te, yte_id, n_repeats=8,
                                 scoring="f1_macro", n_jobs=-1,
                                 random_state=RANDOM_STATE)
imp_perm = pd.Series(perm.importances_mean, index=X_all.columns, name="permutation")

# logistic regression |coefficients| (standardised scale)
lr = fitted["Logistic Regression (baseline)"]
lr_imp = pd.Series(np.abs(lr.named_steps["clf"].coef_).mean(axis=0),
                   index=X_all.columns, name="abs_coef")

imp = pd.DataFrame({"gini_rf": imp_rf, "gain_xgb": imp_gain,
                    "permutation": imp_perm, "abs_coef_lr": lr_imp})
imp["feature_group"] = [F.FEATURE_GROUPS.get(c, "Other") for c in imp.index]
imp = imp.sort_values("permutation", ascending=False)
imp.to_csv(REPORTS / "feature_importance.csv")
print("  top-10 by permutation importance:")
print(imp.head(10).round(4).to_string())

# SHAP for the best model (sampled test rows for speed)
shap_ok = False
try:
    import shap
    sample_n = min(3000, len(X_te))
    Xs = X_te.iloc[:sample_n].copy()
    # fill NaNs so TreeExplainer output is well defined
    Xs = Xs.fillna(Xs.median(numeric_only=True))
    est = best_model.named_steps["clf"] if hasattr(best_model, "named_steps") else best_model
    if est.__class__.__name__ in ("XGBClassifier", "RandomForestClassifier",
                                  "GradientBoostingClassifier"):
        expl = shap.TreeExplainer(est)
        sv = expl.shap_values(Xs)
    else:  # linear model -> exact LinearExplainer on standardised inputs
        bg = shap.sample(Xs, 300)
        expl = shap.LinearExplainer(est, bg)
        sv = expl.shap_values(Xs)

    if isinstance(sv, list):
        sv_arr = np.stack([np.asarray(s) for s in sv], axis=-1)  # (n, f, k)
    else:
        sv_arr = np.asarray(sv)
        if sv_arr.ndim == 3 and sv_arr.shape[-1] != 3:
            sv_arr = np.transpose(sv_arr, (0, 2, 1))
    np.savez_compressed(OUT_DATA / "shap_sample.npz",
                        shap_values=sv_arr.astype(np.float32),
                        X=Xs.to_numpy(dtype=np.float32),
                        features=np.array(Xs.columns),
                        classes=np.array(CLASS_ORDER))
    # mean |SHAP| per feature (averaged over classes)
    mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
    shap_imp = pd.Series(mean_abs, index=Xs.columns, name="shap")
    imp["shap"] = shap_imp
    imp.to_csv(REPORTS / "feature_importance.csv")
    shap_ok = True
    print("  SHAP values saved -> data/shap_sample.npz")
except Exception as e:  # pragma: no cover
    print(f"  SHAP step skipped: {e!r}")

# per-feature-group importance (network vs sensor comparison)
if "shap" in imp.columns:
    grp = imp.groupby("feature_group")[["shap", "permutation"]].sum()
else:
    grp = imp.groupby("feature_group")[["permutation", "gain_xgb"]].sum()
grp = grp.sort_values(grp.columns[0], ascending=False)
grp.to_csv(REPORTS / "importance_by_group.csv")
print("\n  importance by feature group:")
print(grp.round(4).to_string())

# --------------------------------------------------------------------------- #
# 7. Model figures
# --------------------------------------------------------------------------- #
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)

# 7a. confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, (name, _model, _kw) in zip(axes, MODELS_SPEC):
    cm = np.array(results[name]["confusion_matrix"])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cmn, annot=True, fmt=".2%", cmap="Blues", ax=ax, cbar=False,
                xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
                annot_kws={"size": 12})
    ax.set_title(f"{name}\nacc={results[name]['test_accuracy']:.3f}", fontsize=12)
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
fig.tight_layout()
fig.savefig(FIGS / "fig_model_confusion.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 7b. model comparison bars (accuracy + macro-F1 + CV stability)
fig, ax = plt.subplots(figsize=(11, 5.2))
names = list(results.keys())
x = np.arange(len(names)); w = 0.26
acc = [results[n]["test_accuracy"] for n in names]
f1m = [results[n]["test_f1_macro"] for n in names]
cvm = [results[n]["cv_accuracy_mean"] for n in names]
cvs = [results[n]["cv_accuracy_std"] for n in names]
ax.bar(x - w, acc, w, label="Test accuracy", color="#2b7bba")
ax.bar(x, f1m, w, label="Test macro-F1", color="#f2a541")
ax.bar(x + w, cvm, w, yerr=cvs, capsize=4, label="CV accuracy (5-fold, ±std)",
       color="#4c9f70", error_kw={"lw": 1.4})
for xi, v in zip(x - w, acc): ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
for xi, v in zip(x, f1m): ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
ax.set_ylim(0.7, 1.03); ax.set_ylabel("Score")
ax.set_title("Model comparison — accuracy, macro-F1 and cross-validation stability")
ax.legend(loc="lower right", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS / "fig_model_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 7c. feature importance (permutation + gain)
top = imp.head(16).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
sns.barplot(x="permutation", y=top.index, hue=top.index, palette="viridis",
            legend=False, ax=axes[0], data=top)
axes[0].set_title("Permutation importance (test set, model-agnostic)")
axes[0].set_xlabel("Δ macro-F1 when feature shuffled")
imp_gain_sorted = imp.sort_values("gain_xgb", ascending=False).head(16).iloc[::-1]
sns.barplot(x="gain_xgb", y=imp_gain_sorted.index, hue=imp_gain_sorted.index,
            palette="magma", legend=False, ax=axes[1], data=imp_gain_sorted)
axes[1].set_title("XGBoost gain importance")
axes[1].set_xlabel("Total gain")
for ax in axes:
    ax.set_ylabel(""); ax.tick_params(labelsize=10)
fig.suptitle(f"Feature importance — best model: {best_name}", y=1.02, fontsize=14)
fig.tight_layout()
fig.savefig(FIGS / "fig_model_importance.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 7d. SHAP summary
if shap_ok:
    import shap as shap_mod
    sv_arr = np.load(OUT_DATA / "shap_sample.npz", allow_pickle=True)
    feats = sv_arr["features"]
    Xs_arr = sv_arr["X"]
    classes = list(sv_arr["classes"])
    # explain the Medium-vs-rest decision? Use mean over classes for global plot,
    # but a per-class beeswarm for High is most informative for operators.
    for cls_name, cls_idx in [("Low", 0), ("High", 2)]:
        fig = plt.figure(figsize=(9, 6))
        shap_mod.summary_plot(sv_arr["shap_values"][:, :, cls_idx], Xs_arr,
                              feature_names=list(feats), show=False, max_display=16)
        plt.title(f"SHAP summary — P({cls_name})", fontsize=13)
        plt.tight_layout()
        fig.savefig(FIGS / f"fig_shap_summary_{cls_name.lower()}.png",
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

# 7e. confusion matrix detail for the best model (raw counts)
fig, ax = plt.subplots(figsize=(6.2, 5.2))
cm = np.array(results[best_name]["confusion_matrix"])
sns.heatmap(cm, annot=True, fmt=",d", cmap="Purples", ax=ax,
            xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
ax.set_title(f"Best model — {best_name}\nraw counts (time-based test set)")
ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
fig.tight_layout()
fig.savefig(FIGS / "fig_best_confusion_counts.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print("=" * 78)
print("DONE. Artefacts:")
for p in sorted(MODELS.glob("*.joblib")): print("  ", p.relative_to(ROOT))
for p in sorted(REPORTS.glob("*.csv")): print("  ", p.relative_to(ROOT))
print("  reports/metrics.json")
for p in sorted(OUT_DATA.glob("*")): print("  ", p.relative_to(ROOT))
for p in sorted(FIGS.glob("*.png")): print("  ", p.relative_to(ROOT))
