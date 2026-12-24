"""ML helper layer for the Streamlit app: loading, prediction, explanation.

Kept separate from app.py so the logic is testable and reusable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manufacturing_ai import features as F  # noqa: E402

FEATURE_GROUPS = F.FEATURE_GROUPS

# Dataset resolution: prefer the copy shipped in the repo (data/), fall back
# to the original download location. Keeps the app portable across machines
# (e.g. Streamlit Community Cloud, graders' laptops).
RAW_PATH = next(
    (p for p in (ROOT / "data" / "Thales_Group_Manufacturing.csv",
                 Path.home() / "Downloads" / "Thales_Group_Manufacturing.csv")
     if p.exists()),
    ROOT / "data" / "Thales_Group_Manufacturing.csv",
)
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DATA = ROOT / "data"

CLASS_ORDER = F.CLASS_ORDER
PALETTE = {"Low": "#d9534f", "Medium": "#f0ad4e", "High": "#5cb85c"}

# metric metadata for the prediction form / sensitivity sliders
METRIC_META = {
    "Temperature_C":            (30.0, 90.0, 60.0, "°C"),
    "Vibration_Hz":             (0.0, 5.0, 2.5, "Hz"),
    "Power_Consumption_kW":     (1.5, 10.0, 5.7, "kW"),
    "Network_Latency_ms":       (1.0, 50.0, 25.0, "ms"),
    "Packet_Loss_%":            (0.0, 5.0, 2.5, "%"),
    "Quality_Control_Defect_Rate_%": (0.0, 10.0, 5.0, "%"),
    "Production_Speed_units_per_hr": (50.0, 500.0, 275.0, "units/hr"),
    "Predictive_Maintenance_Score": (0.0, 1.0, 0.5, "score"),
    "Error_Rate_%":             (0.0, 15.0, 7.5, "%"),
}


# --------------------------------------------------------------------------- #
# Loaders (call through st.cache_resource / st.cache_data in the app)
# --------------------------------------------------------------------------- #
def load_bundle() -> dict:
    return joblib.load(MODELS / "model_bundle.joblib")


def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(DATA / "predictions_full.csv", parse_dates=["datetime"])
    return df


def load_raw() -> pd.DataFrame:
    return F.load_dataset(str(RAW_PATH))


def load_importance() -> pd.DataFrame:
    df = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0)
    if "feature_group" not in df.columns:
        df["feature_group"] = [F.FEATURE_GROUPS.get(c, "Other") for c in df.index]
    return df


def load_shap_sample() -> dict:
    z = np.load(DATA / "shap_sample.npz", allow_pickle=True)
    return {
        "shap_values": z["shap_values"],          # (n, n_features, n_classes)
        "X": z["X"],
        "features": [str(f) for f in z["features"]],
        "classes": [str(c) for c in z["classes"]],
    }


def load_metrics() -> dict:
    with open(REPORTS / "metrics.json") as fh:
        return json.load(fh)


def load_eda_stats() -> dict:
    with open(REPORTS / "eda_stats.json") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_single(raw: dict, history: pd.DataFrame, bundle: dict) -> dict:
    """Classify one observation.

    raw: dict with datetime + Operation_Mode + the 9 metric columns.
    history: raw frame rows of the same machine (for stability indicators).
    Returns {label, confidence, probabilities, features, contributions}.
    """
    row = F.engineer_single(raw, history)
    X = F.build_matrix(row, bundle["feature_names"])
    model = bundle["model"]
    proba = model.predict_proba(X)[0]
    label = CLASS_ORDER[int(np.argmax(proba))]
    contrib = explain_local(X, bundle, class_index=int(np.argmax(proba)))
    return {
        "label": label,
        "confidence": float(np.max(proba)),
        "probabilities": {c: float(p) for c, p in zip(CLASS_ORDER, proba)},
        "features": X.iloc[0],
        "contributions": contrib,
    }


def predict_frame(X: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Batch prediction over an already-engineered matrix."""
    proba = bundle["model"].predict_proba(X)
    return pd.DataFrame({
        "prediction": [CLASS_ORDER[i] for i in proba.argmax(axis=1)],
        "confidence": proba.max(axis=1),
        **{f"p_{c}": proba[:, i] for i, c in enumerate(CLASS_ORDER)},
    })


# --------------------------------------------------------------------------- #
# Local explanation (SHAP when available, transparent fallback otherwise)
# --------------------------------------------------------------------------- #
_EXPLAINER = None


def _get_explainer(bundle: dict):
    global _EXPLAINER
    if _EXPLAINER is not None:
        return _EXPLAINER
    try:
        import shap
        model = bundle["model"]
        if hasattr(model, "named_steps"):          # sklearn Pipeline (LR / RF)
            est = model.named_steps["clf"]
        else:
            est = model
        if est.__class__.__name__ == "XGBClassifier":
            _EXPLAINER = ("tree", shap.TreeExplainer(est))
        else:
            _EXPLAINER = ("tree", shap.TreeExplainer(est))
    except Exception:
        _EXPLAINER = ("none", None)
    return _EXPLAINER


def explain_local(X_row: pd.DataFrame, bundle: dict, class_index: int) -> pd.DataFrame:
    """Return per-feature contributions (SHAP values) for one row."""
    kind, expl = _get_explainer(bundle)
    features = list(X_row.columns)
    if kind == "tree" and expl is not None:
        try:
            vals = expl.shap_values(X_row)
            if isinstance(vals, list):
                sv = np.asarray(vals[class_index])[0]
            else:
                arr = np.asarray(vals)
                if arr.ndim == 3:                   # (n, f, k) or (n, k, f)
                    sv = arr[0, :, class_index] if arr.shape[-1] <= 3 else arr[0, class_index, :]
                else:
                    sv = arr[0]
            base = float(np.asarray(expl.expected_value).reshape(-1)[class_index]) \
                if np.ndim(expl.expected_value) else float(expl.expected_value)
            out = pd.DataFrame({"feature": features, "contribution": sv})
            out["abs"] = out["contribution"].abs()
            out["group"] = [F.FEATURE_GROUPS.get(f, "Other") for f in out.feature]
            out["base_value"] = base
            return out.sort_values("abs", ascending=False).reset_index(drop=True)
        except Exception:
            pass
    # Fallback: standardised deviation weighted by global importance direction
    imp = load_importance()
    imp_col = "permutation" if "permutation" in imp.columns else imp.columns[0]
    scale = X_row.std(axis=0).replace(0, 1)
    z = (X_row.iloc[0] - X_row.mean(axis=0)) / scale
    weights = imp.reindex(features)[imp_col].fillna(0).to_numpy()
    sv = z.to_numpy() * weights
    out = pd.DataFrame({"feature": features, "contribution": sv, "abs": np.abs(sv)})
    out["group"] = [F.FEATURE_GROUPS.get(f, "Other") for f in out.feature]
    out["base_value"] = 0.0
    return out.sort_values("abs", ascending=False).reset_index(drop=True)


def explain_text(contrib: pd.DataFrame, label: str, top_n: int = 4) -> str:
    """Plain-language explanation for operators."""
    pos = contrib[contrib.contribution > 0].head(top_n)
    neg = contrib[contrib.contribution < 0].head(top_n)
    pretty = lambda f: f.replace("_", " ")
    parts = [f"Predicted **{label}** efficiency."]
    if len(pos):
        drives = ", ".join(f"{pretty(r.feature)} (+{r.contribution:.3f})"
                           for r in pos.itertuples())
        if label == "Low":
            phrase = "pushes the classification toward Low"
        else:
            phrase = f"support the {label} classification"
        parts.append(f"Factors that {phrase}: {drives}.")
    if len(neg):
        opposes = ", ".join(f"{pretty(r.feature)} ({r.contribution:+.3f})"
                            for r in neg.itertuples())
        parts.append(f"Counter-acting factors: {opposes}.")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def apply_filters(df: pd.DataFrame, *, machines, modes, netq, d0, d1) -> pd.DataFrame:
    out = df
    if machines:
        out = out[out["Machine_ID"].isin(machines)]
    if modes and "All" not in modes:
        out = out[out["Operation_Mode"].isin(modes)]
    if netq and "All" not in netq:
        out = out[out["Network_Quality"].isin(netq)]
    if d0 is not None and d1 is not None:
        out = out[(out["datetime"].dt.date >= d0) & (out["datetime"].dt.date <= d1)]
    return out


def machine_profile(pred: pd.DataFrame) -> pd.DataFrame:
    """Per-machine classification trend table (KPI: Machine Efficiency Profile)."""
    g = pred.groupby("Machine_ID")
    prof = pd.DataFrame({
        "Records": g.size(),
        "Avg confidence": g["confidence"].mean(),
        "High %": g["y_pred"].apply(lambda s: (s == "High").mean() * 100),
        "Medium %": g["y_pred"].apply(lambda s: (s == "Medium").mean() * 100),
        "Low %": g["y_pred"].apply(lambda s: (s == "Low").mean() * 100),
        "True High %": g["y_true"].apply(lambda s: (s == "High").mean() * 100),
        "Accuracy": g.apply(lambda d: (d.y_pred == d.y_true).mean(), include_groups=False),
    })
    # trend: last 25 % of the machine's own timeline vs the rest
    def _trend(d):
        d = d.sort_values("datetime")
        cut = int(len(d) * 0.75)
        if cut < 10 or len(d) - cut < 10:
            return 0.0
        early = (d.iloc[:cut]["y_pred"] == "High").mean()
        late = (d.iloc[cut:]["y_pred"] == "High").mean()
        return float(late - early)
    prof["High trend (late−early)"] = g.apply(_trend, include_groups=False) * 100
    return prof.sort_values("High %", ascending=False)
