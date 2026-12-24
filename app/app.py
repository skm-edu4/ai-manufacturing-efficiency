"""
AI-Based Manufacturing Efficiency Classification — Streamlit Dashboard

Modules (per technical document):
  1. Efficiency Prediction Dashboard  — real-time classification + confidence
  2. Machine-Level Insights           — per-machine trends & historical patterns
  3. Explainability Panel             — feature importance, why it dropped/improved
  4. Operational Monitoring View      — operation-mode & network-vs-sensor impact

Run:  streamlit run app/app.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

import ml  # noqa: E402  (app/ml.py)

st.set_page_config(page_title="Manufacturing Efficiency AI", page_icon="🏭",
                   layout="wide", initial_sidebar_state="expanded")

PALETTE = {"Low": "#d9534f", "Medium": "#f0ad4e", "High": "#5cb85c"}
ORDER = ml.CLASS_ORDER


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained model…")
def get_bundle() -> dict:
    return ml.load_bundle()


@st.cache_data(show_spinner="Loading dataset & predictions…")
def get_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (raw engineered frame, prediction frame with raw metrics attached).

    Both frames are produced by the same time-sorted pipeline, so rows align
    positionally — we attach metrics directly instead of joining on keys
    (the Date/Timestamp/Machine key is not strictly unique: 28 duplicates).
    """
    raw = ml.load_raw()
    pred = ml.load_predictions()
    if len(pred) == len(raw):
        for col in list(ml.METRIC_META.keys()):
            pred[col] = raw[col].to_numpy()
    else:  # defensive fallback: left-join on the (Date, Time, Machine) key
        left = pred.rename(columns={"Time": "Timestamp"})
        right = raw[["Date", "Timestamp", "Machine_ID",
                     *ml.METRIC_META.keys()]].drop_duplicates(
            subset=["Date", "Timestamp", "Machine_ID"], keep="first")
        pred = left.merge(right, on=["Date", "Timestamp", "Machine_ID"], how="left")
    return raw, pred


@st.cache_data(show_spinner=False)
def get_importance() -> pd.DataFrame:
    return ml.load_importance()


@st.cache_data(show_spinner=False)
def get_shap_sample() -> dict:
    try:
        return ml.load_shap_sample()
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    try:
        return ml.load_metrics()
    except Exception:
        return {}


bundle = get_bundle()
raw, pred = get_data()
importance = get_importance()
shap_sample = get_shap_sample()
metrics = get_metrics()
MODEL_NAME = bundle.get("model_name", "model")

ALL_MACHINES = sorted(raw["Machine_ID"].unique().tolist())
ALL_MODES = sorted(raw["Operation_Mode"].unique().tolist())
NETQ = ["Good", "Fair", "Poor"]
DATE_MIN = pred["datetime"].dt.date.min()
DATE_MAX = pred["datetime"].dt.date.max()


# --------------------------------------------------------------------------- #
# Sidebar — global filters (network quality, machines, time window, mode)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🏭 Efficiency AI")
    st.caption("Real-time classification for smart-factory IIoT / 6G operations.")

    st.markdown("### 🔎 Global filters")
    time_window = st.selectbox(
        "Time window",
        ["Full history", "Last 7 days", "Last 3 days", "Last 24 hours",
         "Custom range"],
        index=0,
        help="Restricts every module to the selected period.",
    )
    if time_window == "Custom range":
        picked = st.date_input(
            "Date range",
            value=(DATE_MIN, DATE_MAX),
            min_value=DATE_MIN, max_value=DATE_MAX,
        )
        if isinstance(picked, tuple):
            # streamlit returns a growing tuple while the user is still selecting
            if len(picked) == 0:
                d0, d1 = DATE_MIN, DATE_MAX
            elif len(picked) == 1:
                d0, d1 = picked[0], DATE_MAX
            else:
                d0, d1 = picked[0], picked[1]
        else:
            d0, d1 = picked, DATE_MAX
        if d0 > d1:
            d0, d1 = d1, d0
    else:
        d0, d1 = DATE_MIN, DATE_MAX
        if time_window != "Full history":
            days = {"Last 7 days": 7, "Last 3 days": 3, "Last 24 hours": 1}[time_window]
            d1 = DATE_MAX
            d0 = max(DATE_MIN, DATE_MAX - dt.timedelta(days=days - 1))

    machines = st.multiselect(
        "Machine selector", ALL_MACHINES, default=[],
        help="Empty = all 50 machines.",
    )
    modes = st.multiselect(
        "Operation mode", ALL_MODES, default=[],
        help="Empty = all modes.",
    )
    netq = st.multiselect(
        "Network quality (6G)", NETQ, default=[],
        help="Good / Fair / Poor link quality based on latency + packet loss.",
    )

    st.markdown("### 🤖 Model")
    if metrics:
        best = metrics.get("best_model", MODEL_NAME)
        mm = metrics.get("models", {}).get(best, {})
        st.write(f"**Chosen model:** {best}")
        c1, c2 = st.columns(2)
        c1.metric("Test accuracy", f"{mm.get('test_accuracy', 0):.4f}")
        c2.metric("Macro-F1", f"{mm.get('test_f1_macro', 0):.4f}")
        c3, c4 = st.columns(2)
        c3.metric("CV accuracy", f"{mm.get('cv_accuracy_mean', 0):.4f} "
                                 f"± {mm.get('cv_accuracy_std', 0):.4f}")
        c4.metric("ROC-AUC (ovr)", f"{mm.get('test_roc_auc_ovr_macro', 0):.4f}")

    st.caption(f"Data: {DATE_MIN} → {DATE_MAX} · 100,000 records · 50 machines")

    st.markdown("### ⚙️ Metric sensitivity")
    error_weight = st.slider(
        "Error_Rate sensitivity (alert threshold)", 0.0, 15.0, 5.0, 0.5,
        help="Rows with Error_Rate above this value that are predicted Low "
             "are flagged as critical alerts.",
    )
    conf_floor = st.slider(
        "Minimum prediction confidence", 0.5, 1.0, 0.5, 0.01,
        help="Predictions below this confidence are shown as 'uncertain'.",
    )

# apply global filters
flt = ml.apply_filters(pred, machines=machines, modes=modes, netq=netq, d0=d0, d1=d1)

if flt.empty:
    st.warning("No records match the current filters — relax the selection.")
    st.stop()


# --------------------------------------------------------------------------- #
# Header KPIs
# --------------------------------------------------------------------------- #
st.title("Real-Time Manufacturing Efficiency Classification")
st.caption(
    "AI-based efficiency state detection from sensor, production and 6G network "
    "telemetry — Low / Medium / High with confidence and explainability."
)

latest = flt.sort_values("datetime").iloc[-1]
share = flt["y_pred"].value_counts(normalize=True).reindex(ORDER).fillna(0)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Records in view", f"{len(flt):,}")
k2.metric("High-efficiency share", f"{share['High']:.1%}",
          delta=f"{(share['High'] - 0.03) * 100:+.1f} pts vs full data"
          if abs(share["High"] - 0.03) > 1e-3 else "≈ baseline")
k3.metric("Low-efficiency share", f"{share['Low']:.1%}")
k4.metric("Mean confidence", f"{flt['confidence'].mean():.3f}")
crit = ((flt["y_pred"] == "Low") & (flt["Error_Rate_%"] > error_weight)
        if "Error_Rate_%" in flt.columns else pd.Series(False, index=flt.index))
k5.metric("Critical alerts", f"{int(crit.sum()):,}",
          help=f"Predicted Low with Error_Rate > {error_weight}%")

tabs = st.tabs(["① Efficiency Prediction Dashboard", "② Machine-Level Insights",
                "③ Explainability Panel", "④ Operational Monitoring View"])

# =========================================================================== #
# TAB 1 — Efficiency Prediction Dashboard
# =========================================================================== #
with tabs[0]:
    st.subheader("Real-time efficiency classification")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### 🎛️ Input a live observation")
        st.caption("Adjust the sensor / production / network metrics — the model "
                   "returns the efficiency class, confidence and drivers instantly.")
        mc1, mc2 = st.columns(2)
        with mc1:
            in_mode = st.selectbox("Operation mode", ALL_MODES)
            in_machine = st.selectbox("Machine", ALL_MACHINES,
                                      index=ALL_MACHINES.index(
                                          int(flt["Machine_ID"].mode().iloc[0]))
                                      if len(flt) else 0)
        with mc2:
            in_time = st.time_input("Timestamp", dt.time(12, 0))
            in_date = st.date_input("Date", DATE_MAX,
                                    min_value=DATE_MIN, max_value=DATE_MAX)

        vals = {}
        sc1, sc2 = st.columns(2)
        for i, (m, (lo, hi, defv, unit)) in enumerate(ml.METRIC_META.items()):
            target_col = sc1 if i % 2 == 0 else sc2
            with target_col:
                vals[m] = st.slider(
                    f"{m} [{unit}]", min_value=float(lo), max_value=float(hi),
                    value=float(defv),
                    step=float((hi - lo) / 100),
                )

        run = st.button("⚡ Classify now", type="primary", use_container_width=True)

        if run:
            hist = raw[raw["Machine_ID"] == in_machine].sort_values("datetime")
            row = {
                "datetime": dt.datetime.combine(in_date, in_time),
                "Machine_ID": int(in_machine),
                "Operation_Mode": in_mode,
                **vals,
            }
            res = ml.predict_single(row, hist, bundle)
            st.session_state["last_pred"] = res
            st.session_state["last_input"] = row

    with right:
        res = st.session_state.get("last_pred")
        if res is None:
            st.info("Set the metrics on the left and press **Classify now** to run "
                    "a real-time prediction.")
            st.markdown(
                "**KPIs delivered per prediction**\n\n"
                "| KPI | Meaning |\n|---|---|\n"
                "| Efficiency Class | High / Medium / Low state |\n"
                "| Prediction Confidence | model certainty (max probability) |\n"
                "| Feature Contribution | SHAP drivers behind the call |\n"
                "| Machine Profile | feeds the per-machine trends in module ② |"
            )
        else:
            lab = res["label"]
            conf = res["confidence"]
            c1, c2 = st.columns([1, 1])
            c1.markdown(
                f"<div style='text-align:center;padding:18px;border-radius:14px;"
                f"background:{PALETTE[lab]};color:white'>"
                f"<div style='font-size:0.85rem;opacity:.9'>EFFICIENCY STATUS</div>"
                f"<div style='font-size:2.6rem;font-weight:700'>{lab.upper()}</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            c2.plotly_chart(
                go.Figure(go.Indicator(
                    mode="gauge+number", value=conf * 100,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "Prediction confidence"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": PALETTE[lab]},
                        "steps": [
                            {"range": [0, 60], "color": "#f2f2f2"},
                            {"range": [60, 85], "color": "#e6e6e6"},
                            {"range": [85, 100], "color": "#dcdcdc"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3},
                                      "thickness": 0.8, "value": conf * 100},
                    },
                )).update_layout(height=260, margin=dict(t=40, b=10, l=30, r=30)),
                use_container_width=True,
            )

            st.markdown("#### Class probabilities")
            prob_df = pd.DataFrame({
                "Efficiency": ORDER,
                "Probability": [res["probabilities"][c] for c in ORDER],
            })
            st.plotly_chart(
                px.bar(prob_df, x="Probability", y="Efficiency", orientation="h",
                       color="Efficiency", color_discrete_map=PALETTE,
                       text=prob_df["Probability"].map(lambda p: f"{p:.1%}"),
                       range_x=[0, 1]).update_layout(height=230,
                                                      showlegend=False,
                                                      yaxis={"categoryorder": "array",
                                                             "categoryarray": ORDER[::-1]}),
                use_container_width=True,
            )

            st.markdown("#### Feature contributions (SHAP)")
            contrib = res["contributions"].copy()
            contrib["direction"] = np.where(contrib["contribution"] >= 0,
                                            "Supports", "Opposes")
            top = contrib.head(10).iloc[::-1].copy()
            st.plotly_chart(
                px.bar(top, x="contribution", y="feature", orientation="h",
                       color="direction",
                       color_discrete_map={"Supports": "#4c9f70",
                                           "Opposes": "#d9534f"},
                       labels={"contribution": "SHAP value → push toward higher class",
                               "feature": "", "color": "Direction"},
                       ).update_layout(height=340),
                use_container_width=True,
            )
            st.markdown(ml.explain_text(contrib, lab))
            if conf < conf_floor:
                st.warning(f"Confidence {conf:.1%} is below your threshold "
                           f"{conf_floor:.0%} — treat as *uncertain* and route "
                           f"for operator review.")

    st.divider()
    st.markdown("#### 📡 Live stream — latest classified events in view")
    stream = flt.sort_values("datetime", ascending=False).head(50)
    show_cols = ["datetime", "Machine_ID", "Operation_Mode", "Network_Quality",
                 "y_pred", "confidence", "y_true"]
    show_cols = [c for c in show_cols if c in stream.columns]
    st.dataframe(
        stream[show_cols].rename(columns={
            "datetime": "Timestamp", "Machine_ID": "Machine",
            "Operation_Mode": "Mode", "Network_Quality": "Network",
            "y_pred": "Predicted", "confidence": "Confidence",
            "y_true": "Actual"}).style.format({"Confidence": "{:.1%}"}),
        use_container_width=True, height=340,
    )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Efficiency state timeline")
        # pandas 3.x: resample().apply(value_counts) no longer yields a MultiIndex,
        # so build the hourly class-share table with groupby().value_counts().
        tl = (flt.set_index("datetime")["y_pred"]
              .groupby(pd.Grouper(freq="h"))
              .value_counts(normalize=True)
              .unstack(fill_value=0)
              .reindex(columns=ORDER, fill_value=0)
              .reset_index())
        tl_m = tl.melt("datetime", var_name="Efficiency", value_name="Share")
        st.plotly_chart(
            px.area(tl_m, x="datetime", y="Share", color="Efficiency",
                    color_discrete_map=PALETTE,
                    category_orders={"Efficiency": ORDER}).update_layout(
                height=320, yaxis_tickformat=".0%"),
            use_container_width=True,
        )
    with m2:
        st.markdown("#### Confidence distribution")
        st.plotly_chart(
            px.histogram(flt, x="confidence", nbins=40, color="y_pred",
                         color_discrete_map=PALETTE,
                         category_orders={"y_pred": ORDER},
                         labels={"confidence": "Prediction confidence",
                                 "y_pred": "Predicted class"},
                         ).update_layout(height=320, bargap=0.1),
            use_container_width=True,
        )

# =========================================================================== #
# TAB 2 — Machine-Level Insights
# =========================================================================== #
with tabs[1]:
    st.subheader("Machine-level efficiency profiles & historical patterns")

    if machines:
        sel_machines = machines
    else:
        sel_machines = st.multiselect(
            "Machine selectors (empty = all in view)", ALL_MACHINES,
            default=flt["Machine_ID"].value_counts().head(3).index.tolist(),
        )
    msub = flt[flt["Machine_ID"].isin(sel_machines)] if sel_machines else flt

    prof = ml.machine_profile(msub)

    st.markdown("#### Machine Efficiency Profile (KPI)")
    st.dataframe(
        prof.style.format({"Avg confidence": "{:.3f}", "High %": "{:.1f}",
                           "Medium %": "{:.1f}", "Low %": "{:.1f}",
                           "True High %": "{:.1f}", "Accuracy": "{:.4f}",
                           "High trend (late−early)": "{:+.1f}"}),
        use_container_width=True, height=360,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Efficiency trend per machine (% High over time)")
        per_day = (msub.assign(day=msub["datetime"].dt.date)
                   .groupby(["day", "Machine_ID"])["y_pred"]
                   .apply(lambda s: (s == "High").mean() * 100)
                   .reset_index(name="High %"))
        fig = px.line(per_day, x="day", y="High %", color="Machine_ID",
                      markers=False)
        fig.update_layout(height=380, showlegend=False,
                          xaxis_title="", yaxis_title="% records predicted High")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### Mean confidence per machine")
        conf_m = (msub.groupby("Machine_ID")["confidence"].mean()
                  .reset_index().sort_values("confidence"))
        st.plotly_chart(
            px.bar(conf_m, x="confidence", y="Machine_ID", orientation="h",
                   color="confidence", color_continuous_scale="Teal",
                   range_x=[conf_m["confidence"].min() - 0.01, 1.0],
                   ).update_layout(height=380, showlegend=False,
                                   yaxis={"dtick": 1}),
            use_container_width=True,
        )

    st.markdown("#### Historical classification pattern — machine × day (share of Low)")
    heat = (msub.assign(day=msub["datetime"].dt.date)
            .groupby(["Machine_ID", "day"])["y_pred"]
            .apply(lambda s: (s == "Low").mean())
            .unstack())
    # keep the plot readable: last 30 days at most
    if heat.shape[1] > 30:
        heat = heat[sorted(heat.columns)[-30:]]
    st.plotly_chart(
        px.imshow(heat, labels=dict(x="Date", y="Machine", color="% Low"),
                  color_continuous_scale=["#5cb85c", "#f0ad4e", "#d9534f"],
                  zmin=0, zmax=1, aspect="auto",
                  x=[str(c) for c in heat.columns]).update_layout(height=420),
        use_container_width=True,
    )

    st.markdown("#### Class mix per selected machine")
    mix = (msub.groupby("Machine_ID")["y_pred"].value_counts(normalize=True)
           .unstack().reindex(columns=ORDER).fillna(0).reset_index()
           .melt("Machine_ID", var_name="Efficiency", value_name="Share"))
    st.plotly_chart(
        px.bar(mix, x="Machine_ID", y="Share", color="Efficiency",
               color_discrete_map=PALETTE, barmode="stack",
               category_orders={"Efficiency": ORDER},
               ).update_layout(height=340, yaxis_tickformat=".0%",
                                xaxis={"dtick": 1}),
        use_container_width=True,
    )

# =========================================================================== #
# TAB 3 — Explainability Panel
# =========================================================================== #
with tabs[2]:
    st.subheader("Why was this efficiency state predicted?")

    imp_cols = [c for c in ["permutation", "shap", "gain_xgb", "gini_rf",
                            "abs_coef_lr"] if c in importance.columns]
    label_map = {"permutation": "Permutation (Δ macro-F1)",
                 "shap": "SHAP |value|",
                 "gain_xgb": "XGBoost gain",
                 "gini_rf": "Random Forest Gini",
                 "abs_coef_lr": "|Logistic Regression coef|"}

    m1, m2 = st.columns([2, 1])
    with m1:
        st.markdown("#### Global feature importance")
        metric_imp = st.selectbox("Importance method",
                                  [label_map[c] for c in imp_cols])
        col = [k for k, v in label_map.items() if v == metric_imp][0]
        top_n = st.slider("Top features to display", 5, 35, 16, 1)
    with m2:
        st.markdown("#### Group by")
        group_by = st.radio("Aggregation", ["Feature group", "Individual feature"],
                            horizontal=True)

    if group_by == "Feature group":
        grp = (importance.groupby("feature_group")[col].sum()
               .sort_values(ascending=False).reset_index())
        fig = px.bar(grp, x=col, y="feature_group", orientation="h",
                     color="feature_group", text=grp[col].map(lambda v: f"{v:,.3f}"),
                     labels={col: metric_imp, "feature_group": ""})
        fig.update_layout(height=420, showlegend=False)
    else:
        top = importance.sort_values(col, ascending=False).head(top_n).iloc[::-1]
        fig = px.bar(top.reset_index(), x=col, y="index", orientation="h",
                     color="feature_group", labels={col: metric_imp, "index": ""},
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=max(320, top_n * 24), showlegend=True,
                          legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    if "feature_group" in importance.columns:
        grp_tot = importance.groupby("feature_group")[col].sum()
        net_v = float(grp_tot.get("Network 6G", 0.0))
        sen_v = float(grp_tot.get("Sensor", 0.0))
        prod_v = float(grp_tot.get("Production", 0.0))
        qual_v = float(grp_tot.get("Quality & Error", 0.0))
        st.caption(
            f"**Network vs sensor impact on this scale** — Quality & Error: "
            f"{qual_v:.3f} · Production: {prod_v:.3f} · Sensor: {sen_v:.3f} · "
            f"Network 6G: {net_v:.3f}. "
            f"Sensor/network deviations act *indirectly* through error rate and "
            f"output speed, which is why the direct signal concentrates there."
        )

    st.divider()
    st.markdown("#### 🔍 Sample-level explanation — why Low / Medium / High")

    e1, e2, e3 = st.columns([2, 1, 1])
    # build the candidate view FIRST: the selectbox format_func is called once per
    # option, so it must not re-sort the whole frame each time.
    view = flt.sort_values("datetime", ascending=False).reset_index(drop=True)
    only_disagree = e3.toggle("Only misclassified", False)
    if only_disagree:
        view = view[view["y_pred"] != view["y_true"]].reset_index(drop=True)
        if view.empty:
            st.success("No misclassified events under the current filters — the model "
                       "agrees with every actual label in this view.")
            st.stop()

    sample_pos = e1.selectbox(
        "Event to explain (from current view)",
        range(len(view)),
        format_func=lambda i: (
            s := view.iloc[i],
            f"{s['datetime']} · machine {s['Machine_ID']} · {s['Operation_Mode']} · "
            f"actual {s['y_true']} · predicted {s['y_pred']}",
        )[1],
    )
    show_actual = e2.toggle("Show actual label context", True)

    ev = view.iloc[sample_pos]
    # narrow to the same machine (timestamps are not globally unique)
    raw_row = raw[(raw["datetime"] == ev["datetime"])
                  & (raw["Machine_ID"] == ev["Machine_ID"])]
    if raw_row.empty:
        raw_row = raw[(raw["Date"] == ev["Date"]) & (raw["Timestamp"] == ev["Time"])
                      & (raw["Machine_ID"] == ev["Machine_ID"])]
    hist = raw[raw["Machine_ID"] == ev["Machine_ID"]].sort_values("datetime")

    if not raw_row.empty:
        rr = raw_row.iloc[0]
        input_row = {
            "datetime": rr["datetime"],
            "Machine_ID": int(rr["Machine_ID"]),
            "Operation_Mode": rr["Operation_Mode"],
            **{c: float(rr[c]) for c in ml.METRIC_META},
        }
        res2 = ml.predict_single(input_row, hist, bundle)
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Predicted", res2["label"])
        cc2.metric("Confidence", f"{res2['confidence']:.1%}")
        if show_actual:
            cc3.metric("Actual (ground truth)", ev["y_true"],
                       delta=("match" if res2["label"] == ev["y_true"] else "mismatch"),
                       delta_color="normal")
        else:
            cc3.caption("Ground-truth label hidden by toggle.")
        exp_df = res2["contributions"].head(12).iloc[::-1].copy()
        exp_df["direction"] = np.where(exp_df["contribution"] >= 0,
                                       "Supports", "Opposes")
        st.plotly_chart(
            px.bar(exp_df,
                   x="contribution", y="feature", orientation="h",
                   color="direction",
                   color_discrete_map={"Supports": "#4c9f70",
                                       "Opposes": "#d9534f"},
                   labels={"contribution": "SHAP value", "feature": "",
                           "color": "Direction"}
                   ).update_layout(height=380, showlegend=False),
            use_container_width=True,
        )
        st.markdown(ml.explain_text(res2["contributions"], res2["label"], top_n=5))

    st.divider()
    st.markdown("#### 📊 SHAP summary — global driver behaviour")
    if shap_sample:
        cls_pick = st.selectbox("Explain the probability of class", ORDER,
                                index=ORDER.index("Low"))
        k = shap_sample["classes"].index(cls_pick)
        sv = shap_sample["shap_values"][:, :, k]
        Xs = pd.DataFrame(shap_sample["X"], columns=shap_sample["features"])
        mean_abs = np.abs(sv).mean(axis=0)
        top_feats = pd.Series(mean_abs, index=Xs.columns).sort_values(
            ascending=False).head(10).index.tolist()

        beeswarm = []
        for f in top_feats:
            x = Xs[f].to_numpy()
            xr = np.nanpercentile(x, [1, 99])
            xn = np.clip(x, xr[0], xr[1]) if xr[0] < xr[1] else x
            beeswarm.append(pd.DataFrame({
                "feature": f, "shap": sv[:, list(Xs.columns).index(f)],
                "value": xn,
            }))
        bs = pd.concat(beeswarm, ignore_index=True)
        st.plotly_chart(
            px.scatter(bs, x="shap", y="feature", color="value",
                       color_continuous_scale="RdBu_r",
                       orientation="h",
                       labels={"shap": f"SHAP contribution to P({cls_pick})",
                               "value": "feature value", "feature": ""},
                       category_orders={"feature": top_feats[::-1]},
                       ).update_traces(marker=dict(size=2.5, opacity=0.45)),
            use_container_width=True,
        )
        st.caption("Each dot is one event. Colour = feature value (red high). "
                   "Right of zero increases P(%s); left decreases it." % cls_pick)
    else:
        st.info("SHAP sample artefact not found — re-run scripts/04_train_models.py.")

# =========================================================================== #
# TAB 4 — Operational Monitoring View
# =========================================================================== #
with tabs[3]:
    st.subheader("Operational monitoring — operation modes, network vs sensors")

    st.markdown("#### Efficiency by operation mode")
    om = (flt.groupby("Operation_Mode")["y_pred"].value_counts(normalize=True)
          .unstack().reindex(columns=ORDER).fillna(0).reset_index()
          .melt("Operation_Mode", var_name="Efficiency", value_name="Share"))
    om_n = flt["Operation_Mode"].value_counts()
    fig = px.bar(om, x="Operation_Mode", y="Share", color="Efficiency",
                 color_discrete_map=PALETTE, barmode="stack", text="Share",
                 category_orders={"Efficiency": ORDER,
                                  "Operation_Mode": ALL_MODES},
                 labels={"Operation_Mode": ""})
    fig.update_traces(texttemplate="%{text:.1%}", textposition="inside")
    fig.update_layout(height=380, yaxis_tickformat=".0%",
                      legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    for colp, mode in zip((m1, m2, m3, m4)[:len(ALL_MODES)], ALL_MODES):
        sub = flt[flt["Operation_Mode"] == mode]
        if len(sub):
            colp.metric(f"{mode}", f"{(sub['y_pred'] == 'High').mean():.1%} High",
                        delta=f"{sub['confidence'].mean():.2f} conf.",
                        delta_color="off")

    st.divider()
    st.markdown("#### Network vs sensor impact comparison")

    # (a) grouped importance
    imp_plot = importance.reset_index().rename(columns={"index": "feature"})
    imp_plot["group"] = imp_plot["feature"].map(
        lambda f: ml.FEATURE_GROUPS.get(f, "Other"))
    grp_method = "shap" if "shap" in imp_plot.columns else (
        "permutation" if "permutation" in imp_plot.columns else imp_plot.columns[1])
    grp = (imp_plot.groupby("group")[grp_method].sum().sort_values(ascending=False)
           .reset_index())
    ga, gb = st.columns(2)
    with ga:
        st.plotly_chart(
            px.bar(grp, x=grp_method, y="group", orientation="h",
                   color="group", text=grp[grp_method].map(lambda v: f"{v:,.3f}"),
                   labels={grp_method: f"Total {grp_method}", "group": ""}
                   ).update_layout(height=360, showlegend=False,
                                   colorway=px.colors.qualitative.Set2),
            use_container_width=True,
        )
    with gb:
        st.markdown("##### Predicted class by network quality")
        nq = (flt.groupby("Network_Quality")["y_pred"].value_counts(normalize=True)
              .unstack().reindex(columns=ORDER).fillna(0).reset_index()
              .melt("Network_Quality", var_name="Efficiency", value_name="Share"))
        st.plotly_chart(
            px.bar(nq, x="Network_Quality", y="Share", color="Efficiency",
                   color_discrete_map=PALETTE, barmode="stack",
                   category_orders={"Efficiency": ORDER,
                                    "Network_Quality": NETQ},
                   labels={"Network_Quality": ""},
                   ).update_layout(height=360, yaxis_tickformat=".0%",
                                    legend_title_text=""),
            use_container_width=True,
        )

    st.markdown("##### Network degradation vs model confidence")
    st.plotly_chart(
        px.box(flt.sample(min(len(flt), 20000), random_state=1),
               x="Network_Quality", y="confidence", color="y_pred",
               color_discrete_map=PALETTE,
               category_orders={"y_pred": ORDER, "Network_Quality": NETQ},
               labels={"confidence": "Prediction confidence",
                       "Network_Quality": "6G link quality"},
               ).update_layout(height=380, showlegend=True),
        use_container_width=True,
    )

    st.divider()
    st.markdown("#### Network quality × operation mode — Low-efficiency rate")
    cross = (flt.pivot_table(index="Operation_Mode", columns="Network_Quality",
                             values="y_pred", aggfunc=lambda s: (s == "Low").mean())
             .reindex(index=ALL_MODES, columns=NETQ))
    st.plotly_chart(
        px.imshow(cross, text_auto=".1%", color_continuous_scale="RdYlGn_r",
                  zmin=0, zmax=max(0.01, np.nanmax(cross.to_numpy())),
                  labels=dict(x="6G network quality", y="Operation mode",
                              color="% Low"),
                  aspect="auto").update_layout(height=300),
        use_container_width=True,
    )

    st.markdown("#### Hourly operational pattern — mean confidence & Low rate")
    h = (flt.assign(hour=flt["datetime"].dt.hour)
         .groupby("hour").agg(conf=("confidence", "mean"),
                              low=("y_pred", lambda s: (s == "Low").mean()),
                              n=("y_pred", "size")).reset_index())
    fig = go.Figure()
    fig.add_bar(x=h["hour"], y=h["conf"], name="Mean confidence",
                marker_color="#2b7bba")
    fig.add_scatter(x=h["hour"], y=h["low"], name="Low rate",
                    yaxis="y2", line=dict(color="#d9534f", width=2.5))
    fig.update_layout(
        height=360, barmode="overlay",
        xaxis=dict(title="Hour of day", dtick=2),
        yaxis=dict(title="Mean confidence", range=[0, 1]),
        yaxis2=dict(title="Low rate", overlaying="y", side="right",
                    range=[0, 1], showgrid=False),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption("Note: streamlit run with `--server.headless true`. All metrics "
               "recompute from the filtered view — combine the sidebar filters "
               "for site-specific monitoring.")

st.divider()
st.caption(
    f"Model: **{MODEL_NAME}** · {metrics.get('n_train', 80000):,} train / "
    f"{metrics.get('n_test', 20000):,} time-ordered test records · "
    f"project root: `{ROOT}`"
)
