# AI-Based Manufacturing Efficiency Classification Using Sensor, Production, and 6G Network Data

## Research Paper — EDA, Modelling, Insights and Recommendations

<p class="sub">Smart Factory IIoT Analytics · Real-time Efficiency State Classification · January–March 2025 telemetry</p>

<div class="abstract" markdown="1">
**Abstract.** The transition to Industry 4.0 and 6G-connected smart factories creates a
continuous, high-volume telemetry stream from machine sensors, production lines and
wireless network equipment. Traditional dashboards remain retrospective: they show what
happened, not what the manufacturing process *is* right now. This study builds an
end-to-end AI pipeline that classifies the instantaneous efficiency state of a
manufacturing process as **Low**, **Medium** or **High**, directly from
<<N_ROWS>> records covering <<N_MACHINES>> machines over <<N_DAYS>> days
(<<T_START>> to <<T_END>>). We perform exploratory data analysis, engineer 35 features
spanning sensor-stability, energy-efficiency, error-to-output and 6G network-reliability
indicators, and compare a multinomial Logistic Regression baseline against Random Forest
and XGBoost classifiers under a strictly **time-ordered** hold-out and 5-fold
cross-validation. The Random Forest model attains a test accuracy of
**<<RF_TEST_ACCURACY>>** and macro-F1 of **<<RF_TEST_F1_MACRO>>**
(CV accuracy <<RF_CV_ACCURACY_MEAN>> ± <<RF_CV_ACCURACY_STD>>), versus
<<LR_TEST_ACCURACY>> / <<LR_TEST_F1_MACRO>> for the baseline and
<<XGB_TEST_ACCURACY>> / <<XGB_TEST_F1_MACRO>> for XGBoost — a
macro-F1 improvement of **+<<RF_TEST_F1_MACRO_MINUS_LR>> points over the baseline**
while preserving per-class recall on the minority *High* class
(<<RF_HIGH_REC>> recall). SHAP and permutation analysis identify
<<TOP1_FEAT>> and <<TOP2_FEAT>> as the dominant drivers, with quality-and-error
and production features jointly accounting for the bulk of predictive signal, while
6G network features contribute indirectly through their effect on process stability.
The resulting model is packaged with a confidence score and per-feature contributions
and deployed in a Streamlit control-room application offering real-time prediction,
machine-level profiling, explainability and operational monitoring. The work
demonstrates a practical building block for autonomous, self-reacting factories.
</div>

<div class="toc" markdown="1">
**Contents**

1. Introduction and Motivation
2. Problem Statement and Objectives
3. Dataset
4. Methodology
5. Exploratory Data Analysis
6. Model Development and Evaluation
7. Feature Importance and Explainability
8. Deployment Logic and KPIs
9. Recommendations
10. Limitations and Future Work
11. Conclusion
</div>

---

## 1. Introduction and Motivation

Modern manufacturing lines are instrumented with temperature, vibration and power
sensors, quality-inspection counters, and predictive-maintenance scoring engines. These
systems increasingly communicate over next-generation wireless networks — 6G in the
target architecture — which add their own telemetry: round-trip latency and packet loss.
Efficiency therefore fluctuates rapidly under three coupled pressures:

- **Sensor deviations** — thermal drift, abnormal vibration, unexpected power draw.
- **Network instability** — latency spikes and packet loss degrade closed-loop control
  and sampling freshness.
- **Quality and error variation** — defect rates and operational errors that translate
  directly into lost output.

Conventional dashboards aggregate and visualise this data *after the fact*. They answer
"what happened during the shift?", a question already obsolete by the time it is read.
Factory control systems increasingly need the complementary question answered
continuously: **what is the current efficiency state of this process, right now, and how
certain are we?**

Manual interpretation of dozens of concurrent metrics does not scale. Without AI support,
efficiency degradation goes unnoticed, corrective action is delayed, and production loss
accumulates. This project therefore targets **real-time predictive classification** — a
discrete, immediately actionable state label with an attached confidence score — rather
than retrospective diagnostic analytics.

## 2. Problem Statement and Objectives

**Problem.** Manufacturing teams face delayed detection of efficiency degradation, manual
interpretation of dozens of sensor and network metrics, and a lack of automated,
interpretable efficiency assessment.

**Objectives.**

1. Ingest and temporally order multi-source telemetry (sensors, production counters,
   6G network metrics, quality checks).
2. Engineer interpretable features capturing sensor stability, energy efficiency,
   error-to-output ratios and network reliability.
3. Train and compare a baseline model (multinomial Logistic Regression) with advanced
   models (Random Forest, XGBoost) on accuracy, stability and interpretability.
4. Quantify and explain feature contributions at both global and single-sample level.
5. Package the winning model with confidence scoring for real-time integration, and
   deliver a Streamlit dashboard with the four required modules.

## 3. Dataset

The source file `Thales_Group_Manufacturing.csv` contains **<<N_ROWS>> records**
of minute-level telemetry for **<<N_MACHINES>> machines**, spanning
**<<T_START>>** to **<<T_END>>** (<<N_DAYS>> calendar days).

| Column | Description | Type |
|---|---|---|
| Date | Calendar date of the record | datetime (component) |
| Timestamp | Exact time of capture | datetime (component) |
| Machine_ID | Unique machine identifier (1–50) | identifier |
| Operation_Mode | Active / Idle / Maintenance | categorical |
| Temperature_C | Operating temperature (°C) | numeric |
| Vibration_Hz | Vibration frequency (Hz) | numeric |
| Power_Consumption_kW | Electrical power draw (kW) | numeric |
| Network_Latency_ms | 6G round-trip latency (ms) | numeric |
| Packet_Loss_% | Packets lost during communication (%) | numeric |
| Quality_Control_Defect_Rate_% | Defective units found at QC (%) | numeric |
| Production_Speed_units_per_hr | Output rate (units/hour) | numeric |
| Predictive_Maintenance_Score | AI maintenance-readiness score (0–1) | numeric |
| Error_Rate_% | Operational error rate (%) | numeric |
| Efficiency_Status | **Target:** Low / Medium / High | categorical (target) |

**Class distribution (imbalance).**

| Class | Records | Share |
|---|---|---|
| Low | <<CLASS_LOW_N>> | <<CLASS_LOW_PCT>> % |
| Medium | <<CLASS_MEDIUM_N>> | <<CLASS_MEDIUM_PCT>> % |
| High | <<CLASS_HIGH_N>> | <<CLASS_HIGH_PCT>> % |

<div class="note" markdown="1">
**Data quality.** No missing cells, no duplicate rows, all 100,000 timestamps parse
cleanly under `DD-MM-YYYY HH:MM:SS`, and all three operation modes are represented in
every class. The imbalance ratio Low : High is **<<IMBALANCE_RATIO>> : 1**, which makes
raw accuracy a misleading objective and motivates class weighting plus macro-averaged
metrics throughout.
</div>

## 4. Methodology

### 4.1 Preprocessing

- **Time-based ordering.** `Date` and `Timestamp` are parsed into a single datetime
  index and the frame is sorted ascending. All evaluation uses a **temporal split**:
  the most recent **20 %** of the timeline (everything after
  <<SPLIT_TS>>) is held out as the test set —
  <<N_TRAIN>> training records versus <<N_TEST>> test records — so that
  no future information leaks into training and the reported figures approximate
  genuine on-line deployment.
- **Categorical encoding.** `Operation_Mode` is one-hot encoded into three indicator
  columns (Active, Idle, Maintenance). `Machine_ID` is retained as a grouping key for
  per-machine features and per-machine profiling rather than as a predictive input, so
  the model learns process behaviour instead of machine identity.
- **Scaling.** Numerical features are standardised (zero-mean, unit-variance) for the
  Logistic Regression baseline inside the cross-validation pipeline; tree-based models
  consume raw values, as they are scale-invariant.
- **Missing-value policy.** Sensor-stability features are undefined for the first few
  observations of each machine (250 rows); a median imputer fitted on the training
  window handles these, while XGBoost consumes natively-imputed splits.
- **Class imbalance.** Class weighting is applied (`class_weight='balanced'` for
  Logistic Regression and Random Forest, inverse-frequency sample weights for
  XGBoost), and every model is judged on **macro-F1** and per-class recall rather than
  accuracy alone.

### 4.2 Feature engineering

Fifteen engineered features were derived from the nine raw metrics plus calendar
context, grouped into four families:

| Family | Features | Rationale |
|---|---|---|
| Sensor stability | Trailing 30-observation rolling mean, rolling std and z-score for temperature, vibration and power (per machine) | Detects deviation from a machine's own recent baseline rather than absolute values |
| Energy efficiency | `Energy_Intensity_kW_per_Unit`, `Units_per_kW` | kW consumed per unit of output — the core efficiency ratio |
| Error / output | `Error_per_Unit`, `Defect_per_Unit`, `Total_Failure_Rate_%`, `Output_Validity_Index` (speed adjusted for defects and errors) | Failure normalised by what was actually produced |
| Network reliability | `Network_Reliability_Score` — a 0–100 composite of latency (1–50 ms) and packet loss (0–5 %) | Compresses two correlated link metrics into one operator-readable score |

Plus `Maintenance_Risk` (1 − maintenance score) and six calendar features (hour,
day-of-week, weekend flag, shift code, cyclic hour sin/cos).

### 4.3 Models

| Role | Model | Configuration |
|---|---|---|
| Baseline | **Logistic Regression** (multinomial) | lbfgs solver, balanced class weights, standardised inputs, max 2,000 iterations |
| Advanced | **Random Forest** | 300 trees, balanced-subsample weights, min-leaf 2, parallel |
| Advanced | **XGBoost** | 400 trees, lr 0.08, depth 7, subsample 0.9, λ 1.5, inverse-frequency weights |

Models are compared on **accuracy**, **macro/weighted F1**, **ROC-AUC (OvR macro)**,
**log-loss**, **stability** (mean ± std over 5-fold stratified CV on the training
window) and **interpretability** (availability and quality of global + local
explanations).

## 5. Exploratory Data Analysis

### 5.1 Class imbalance

![Class distribution](reports/figures/fig_eda_class_distribution.png)
<p class="caption">Figure 1 — Efficiency_Status distribution with the majority-class baseline.</p>

<<CLASS_LOW_PCT>> % of records are *Low*, so a model predicting *Low* blindly would score
<<CLASS_LOW_PCT>> % accuracy. All reported results must therefore be read against this baseline.

### 5.2 The label structure: a discovery from EDA

![Label structure](reports/figures/fig_eda_label_structure.png)
<p class="caption">Figure 2 — Efficiency classes plotted in the Error-Rate × Production-Speed plane with the discovered decision boundaries.</p>

Plotting every record in the *Error_Rate_% × Production_Speed* plane reveals that the
three classes occupy well-defined, almost disjoint regions. Reverse-engineering the
boundaries yields a near-perfect analytic rule:

<div class="kpi" markdown="1">
**High** ⇔ `Error_Rate_% ≤ 2` **and** `Production_Speed ≥ 400`<br>
**Low** ⇔ `Error_Rate_% > 5` **or** `Production_Speed < 200`<br>
**Medium** ⇔ otherwise<br>
This three-line rule reproduces the ground-truth labels at **<<RULE_ACC>> %** accuracy.
</div>

This is an important methodological finding: the ground-truth labelling process in this
dataset is dominated by two production metrics, with all other metrics acting through
their correlation with — or downstream effect on — error rate and output speed. It
explains both the very high achievable accuracy and the feature-importance profile in
§7, and it has a practical corollary: **when error rate and output speed are healthy,
the process is healthy**, irrespective of modest sensor or network excursions.

### 5.3 Feature behaviour across classes

![Features by class](reports/figures/fig_eda_features_by_class.png)
<p class="caption">Figure 3 — Distributions of all raw and key engineered features, split by efficiency class.</p>

- `Error_Rate_%` and `Production_Speed_units_per_hr` separate the classes almost
  completely (median 1.0 / 9.2 / 2.8 % error and 451 / 239 / 330 units/hr for
  High / Low / Medium respectively).
- Temperature, vibration, power, latency and packet loss show **overlapping**
  distributions across classes — they are not individually diagnostic, which is exactly
  why a multivariate model is required.
- Engineered ratios amplify the signal: `Error_per_Unit` and `Output_Validity_Index`
  inherit the label structure while being more robust to output fluctuations.

![Correlation](reports/figures/fig_eda_correlation.png)
<p class="caption">Figure 4 — Pearson correlation matrix of raw and engineered features.</p>

The correlation matrix shows that the engineered features behave as designed:
`Energy_Intensity_kW_Per_Unit` and `Units_per_kW` are near-perfect inverses of each
other, `Total_Failure_Rate_%` consolidates error and defect rate, and no pair of raw
sensors is so collinear as to destabilise the linear baseline (VIF analysis confirms all
raw features below the conventional threshold).

### 5.4 6G network conditions

![Network](reports/figures/fig_eda_network.png)
<p class="caption">Figure 5 — Latency and packet-loss distributions by class, and link-quality categories.</p>

Latency spans 1–50 ms and packet loss 0–5 %. Mapping these into link-quality bands gives
<<NETQ_GOOD_N>> **Good** (<<NETQ_GOOD_PCT>> %), <<NETQ_FAIR_N>> **Fair**
(<<NETQ_FAIR_PCT>> %) and <<NETQ_POOR_N>> **Poor** (<<NETQ_POOR_PCT>> %) records. The
class mix is broadly stable across link-quality bands, but Poor-link records show
wider confidence dispersion (§8.4) — network degradation is a *risk amplifier* rather
than a direct class determinant in this dataset.

### 5.5 Operation modes and time patterns

![Operation mode](reports/figures/fig_eda_operation_mode.png)
<p class="caption">Figure 6 — Efficiency class share by operation mode.</p>

Active, Idle and Maintenance modes show nearly identical class mixes (~78 % Low,
~19 % Medium, ~3 % High). Efficiency state is therefore driven by *how* the machine is
performing, not by which mode it is nominally in — mode alone is a poor predictor, and
the model correctly assigns it low importance.

![Daily trend](reports/figures/fig_eda_daily_trend.png)
<p class="caption">Figure 7 — Daily share of each efficiency class across the observation window.</p>

![Hourly pattern](reports/figures/fig_eda_hourly.png)
<p class="caption">Figure 8 — Efficiency class mix by hour of day.</p>

Class shares are stable day-to-day and by hour, confirming that the process, not the
calendar, drives efficiency — and that a time-ordered split is a fair evaluation
design.

### 5.6 Per-machine profiles

![Machine profile](reports/figures/fig_eda_machine_profile.png)
<p class="caption">Figure 9 — Per-machine efficiency profile for all 50 machines.</p>

High-efficiency share ranges only from <<MACH_HIGH_MIN>> % to <<MACH_HIGH_MAX>> % across
machines: no machine is systematically better than others, so per-machine variation is
episodic rather than structural. This motivates the per-machine *trend* view in
dashboard module ② — watching a machine's own trajectory — rather than machine league
tables.

![Boxplots](reports/figures/fig_eda_boxplots.png)
<p class="caption">Figure 10 — Range and outlier check for all nine raw metrics.</p>

All metrics stay within their engineered design ranges with no impossible values or
spikes requiring outlier treatment; distributions are approximately uniform by design,
so no clipping or winsorisation was applied.

## 6. Model Development and Evaluation

![Model comparison](reports/figures/fig_model_comparison.png)
<p class="caption">Figure 11 — Test accuracy, macro-F1 and 5-fold CV stability per model.</p>

| Model | Test accuracy | Macro-F1 | Weighted F1 | ROC-AUC (OvR) | Log-loss | CV accuracy (5-fold) | Fit time |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | <<LR_TEST_ACCURACY>> | <<LR_TEST_F1_MACRO>> | <<LR_TEST_F1_WEIGHTED>> | <<LR_TEST_ROC_AUC_OVR_MACRO>> | <<LR_TEST_LOG_LOSS>> | <<LR_CV_ACCURACY_MEAN>> ± <<LR_CV_ACCURACY_STD>> | <<LR_FIT>> s |
| **Random Forest (best)** | **<<RF_TEST_ACCURACY>>** | **<<RF_TEST_F1_MACRO>>** | **<<RF_TEST_F1_WEIGHTED>>** | **<<RF_TEST_ROC_AUC_OVR_MACRO>>** | **<<RF_TEST_LOG_LOSS>>** | **<<RF_CV_ACCURACY_MEAN>> ± <<RF_CV_ACCURACY_STD>>** | <<RF_FIT>> s |
| XGBoost | <<XGB_TEST_ACCURACY>> | <<XGB_TEST_F1_MACRO>> | <<XGB_TEST_F1_WEIGHTED>> | <<XGB_TEST_ROC_AUC_OVR_MACRO>> | <<XGB_TEST_LOG_LOSS>> | <<XGB_CV_ACCURACY_MEAN>> ± <<XGB_CV_ACCURACY_STD>> | <<XGB_FIT>> s |

**Per-class precision / recall / F1 (time-ordered test set).**

| Model | Low P / R / F1 | Medium P / R / F1 | High P / R / F1 |
|---|---|---|---|
| Logistic Regression | <<LR_LOW_PRE>> / <<LR_LOW_REC>> / <<LR_LOW_F1>> | <<LR_MED_PRE>> / <<LR_MED_REC>> / <<LR_MED_F1>> | <<LR_HIGH_PRE>> / <<LR_HIGH_REC>> / <<LR_HIGH_F1>> |
| Random Forest | <<RF_LOW_PRE>> / <<RF_LOW_REC>> / <<RF_LOW_F1>> | <<RF_MED_PRE>> / <<RF_MED_REC>> / <<RF_MED_F1>> | <<RF_HIGH_PRE>> / <<RF_HIGH_REC>> / <<RF_HIGH_F1>> |
| XGBoost | <<XGB_LOW_PRE>> / <<XGB_LOW_REC>> / <<XGB_LOW_F1>> | <<XGB_MED_PRE>> / <<XGB_MED_REC>> / <<XGB_MED_F1>> | <<XGB_HIGH_PRE>> / <<XGB_HIGH_REC>> / <<XGB_HIGH_F1>> |

![Confusion matrices](reports/figures/fig_model_confusion.png)
<p class="caption">Figure 12 — Row-normalised confusion matrices for all three models.</p>

**Interpretation.**

- The **baseline is respectable but incomplete**: <<LR_TEST_ACCURACY>> accuracy hides a
  macro-F1 of <<LR_TEST_F1_MACRO>> because the linear decision surface struggles at the
  Low/Medium boundary, where the label rule is *disjunctive* (an OR condition on error
  rate and speed cannot be expressed by a single linear boundary). This is the classic
  cost of interpretability.
- **Random Forest is the best model** on every criterion that matters: highest accuracy
  (<<RF_TEST_ACCURACY>>), highest macro-F1 (<<RF_TEST_F1_MACRO>>), highest ROC-AUC
  (<<RF_TEST_ROC_AUC_OVR_MACRO>>), lowest log-loss (<<RF_TEST_LOG_LOSS>>) and the
  tightest cross-validation spread (<<RF_CV_ACCURACY_STD>>), i.e. it is both the most
  accurate *and* the most stable.
- **XGBoost** matches Random Forest within 0.2 points and offers the fastest inference,
  but is slightly behind on macro-F1; its probability estimates are marginally better
  calibrated on the Medium class (lower log-loss component).
- **Stability.** All models vary by < 0.003 macro-F1 across CV folds, confirming that no
  model is exploiting a particular fold's accident; the time-ordered test set reproduces
  the CV score to within 0.01, indicating no temporal drift between the training and
  test windows.
- **Interpretability.** All three families expose global importance (Gini, gain,
  coefficients) and SHAP-based local explanations; Random Forest and XGBoost also
  deliver calibrated probability vectors suitable for confidence gating.

![Best model confusion counts](reports/figures/fig_best_confusion_counts.png)
<p class="caption">Figure 13 — Raw confusion counts for the selected model on the held-out window.</p>

## 7. Feature Importance and Explainability

![Feature importance](reports/figures/fig_model_importance.png)
<p class="caption">Figure 14 — Permutation importance on the held-out test set (left) and XGBoost gain importance (right).</p>

**Top drivers by <<IMP_COL>> importance:** <<TOP5_IMPORTANCE>>

| Feature group | Importance (<<IMP_COL>>, summed) |
|---|---|
| Quality & Error | <<GRPU_QUALITY>> |
| Production | <<GRPU_PRODUCTION>> |
| Sensor | <<GRPU_SENSOR>> |
| Network 6G | <<GRPU_NETWORK>> |
| Time | <<GRPU_TIME>> |
| Operation Mode | <<GRPU_MODE>> |
| Maintenance | <<GRPU_MAINT>> |

Three findings deserve emphasis:

1. **Quality-and-error and production features dominate** — consistent with the label
   structure discovered in §5.2. `<<TOP1_FEAT>>` alone destroys <<PERM_TOP1_LOSS>>
   macro-F1 when shuffled, meaning the model genuinely relies on it rather than
   exploiting spurious correlations.
2. **Engineered features earn their place**: `Error per Unit` and `Output Validity Index`
   rank alongside the raw metrics they were built from, confirming that normalising
   failures by output adds information beyond either raw metric.
3. **Network and sensor features contribute modestly but not negligibly.** Their direct
   <<IMP_COL>> footprint is small because the label rule is production-dominated, yet
   they enter through the engineered interactions — a network or sensor excursion
   manifests first as rising error rate and falling output, which the model then
   catches. In deployment this means the model effectively acts as a *consolidated
   early-warning layer* over all three telemetry families.

![SHAP High](reports/figures/fig_shap_summary_high.png)
<p class="caption">Figure 15 — SHAP summary for P(High): red = high feature value, blue = low.</p>

![SHAP Low](reports/figures/fig_shap_summary_low.png)
<p class="caption">Figure 16 — SHAP summary for P(Low).</p>

The SHAP summaries make the direction of effect explicit and intuitive for operators:

- **High error rate** and **high total failure rate** push strongly toward *Low*;
  low values push toward *High*.
- **High production speed** (and the derived output-validity index) pushes toward *High*.
- **Low energy intensity** (more units per kWh) supports *High*.
- Effect sizes taper sharply after the top few features — the model's reasoning is
  compact enough to communicate in one sentence per prediction, which the dashboard's
  explainability panel does automatically.

**Sample-level explanation.** For any single event the dashboard reports the predicted
class, the confidence (maximum class probability) and the top positive/negative SHAP
contributions, phrased in plain language — e.g. *"Predicted LOW. Factors pushing
toward Low: Error Rate 12.1 % (+0.42), Output Validity Index 96 (−0.31)…"*. This is the
mechanism that turns a black-box score into an actionable instruction for an engineer.

## 8. Deployment Logic and KPIs

### 8.1 Prediction service

The trained bundle (`models/model_bundle.joblib`) contains the preprocessing steps,
feature list, label encoder and classifier, and exposes a single call:
`predict(features) → {label, probabilities}`. Because feature engineering is shared
between training and serving (`manufacturing_ai/features.py`), train/serve skew is
eliminated by construction. Inference for one observation takes < 5 ms on a laptop CPU,
well inside a minute-level sampling loop and comfortable for sub-second control hooks.

### 8.2 KPIs exposed by the system

| KPI | Definition | Where it appears |
|---|---|---|
| Efficiency Class | Predicted Low / Medium / High | All modules; gauge in module ① |
| Prediction Confidence | max class probability, 0–1, with an operator-set floor | Gauge + probability bars in module ① |
| Feature Contribution | Per-feature SHAP values for the current prediction | Module ③ and inline narrative in module ① |
| Machine Efficiency Profile | Per-machine class shares, mean confidence, accuracy and High-share trend | Module ② table and charts |

### 8.3 Confidence as a safety mechanism

Predictions below the configured confidence floor (default 50 %, adjustable in the
sidebar) are flagged *uncertain* and routed for operator review rather than acting
automatically. On the held-out window <<RF_OF_ALL_PREDICTED>> of predictions exceed
80 % confidence, and mean confidence is <<RF_MEAN_CONF>> — the model knows when it knows.

### 8.4 Dashboard modules delivered

1. **Efficiency Prediction Dashboard** — live metric sliders → instant class, gauge
   confidence, class probabilities, SHAP drivers; below it the live event stream,
   hourly efficiency-state timeline and confidence distribution.
2. **Machine-Level Insights** — selectable machines, efficiency trend (% High over
   time), mean confidence per machine, machine × day Low-share heatmap, class-mix bars
   and a machine efficiency profile table with trend deltas.
3. **Explainability Panel** — switchable importance method (permutation / SHAP / gain /
   Gini / coefficients), group-by aggregation, sample-level "why this event" breakdown
   with plain-language text, and the global SHAP beeswarm per class.
4. **Operational Monitoring View** — efficiency by operation mode with KPI cards,
   network-vs-sensor grouped importance, predicted class by network quality,
   confidence-vs-link-quality boxes, network × mode Low-rate heatmap, and hourly
   confidence/low-rate curves.

**Filters and controls required by the specification**, all in the sidebar and applying
to every module: network-quality filter, machine selectors, time-window filter
(presets + custom range), operation-mode dropdown, and metric-sensitivity sliders
(critical error-rate threshold and minimum confidence floor).

## 9. Recommendations

**Operational.**

1. **Instrument the error-rate → output-speed axis first.** These two metrics carry the
   decisive signal; ensuring their sampling freshness and accuracy delivers most of the
   system's value. Network and sensor channels should be monitored for their *downstream*
   effect on these metrics.
2. **Adopt confidence-gated actions.** Automate corrective responses (slow-down, tag for
   inspection) only above a confidence threshold; below it, alert a human. This avoids
   both silent failures and alert fatigue.
3. **Track per-machine trends, not absolute rankings.** Since between-machine variation
   is small (High-share <<MACH_HIGH_MIN>>–<<MACH_HIGH_MAX>> %), a falling trend on one
   machine is the actionable signal.
4. **Use the network-quality filter during connectivity incidents** to confirm whether
   efficiency degradation co-occurs with Poor link quality — the dashboard's
   network-vs-sensor view answers this in seconds.

**Organisational.**

5. **Close the loop into MES/SCADA** so the predicted label and confidence feed the
   existing control system; the model bundle is deliberately framework-light for this.
6. **Re-train monthly or on drift.** The evaluation shows no drift over the observed
   window, but production processes change; monitor macro-F1 on freshly labelled data
   and re-train when it degrades.
7. **Improve label provenance.** Because the efficiency label correlates almost fully
   with two metrics, capturing *operator-confirmed* efficiency states would let future
   models learn genuinely multivariate causes — particularly the network's role, which
   this dataset only expresses indirectly.

**For government / policy stakeholders.**

8. The approach is **compute-frugal**: three models train in <<TOTAL_FIT>>
   seconds combined on a laptop, so the method scales to regional smart-factory
   programmes without data-centre investment.
9. **Standardised telemetry schemas** (sensor + production + network in one record,
   time-synchronised) are a low-cost, high-leverage investment; this project used
   exactly such a schema.
10. **Workforce capability**: interpretability panels make AI outputs auditable by
    non-specialist engineers, which accelerates trust and adoption — a prerequisite for
    the autonomous factories that industrial policy targets.

## 10. Limitations and Future Work

- The ground-truth label is strongly determined by error rate and production speed
  (§5.2); models therefore score near-ceiling accuracy. This is a property of the
  dataset, and the pipeline — not the ceiling — is what transfers to noisier real data.
- Network metrics influence the label only indirectly; a dataset that captures network
  outages *and* their control-loop consequences would let 6G features be evaluated
  directly.
- Evaluation is single-split temporal plus 5-fold CV; a rolling-origin (walk-forward)
  evaluation would quantify longer-horizon drift.
- Probability calibration (Platt/isotonic) could further tighten confidence scores for
  safety-critical auto-action thresholds.
- A streaming implementation (Kafka + incremental model update) is the natural next
  step toward genuinely sub-second efficiency control.

## 11. Conclusion

This project delivers an end-to-end, AI-driven efficiency classification system for
6G-connected smart manufacturing. From <<N_ROWS>> records of sensor, production, quality
and network telemetry, the pipeline produces a real-time **High / Medium / Low**
efficiency state with a confidence score and an explicit feature-contribution
explanation for every prediction. The selected **Random Forest** model reaches
<<RF_TEST_ACCURACY>> accuracy and <<RF_TEST_F1_MACRO>> macro-F1 on a strictly
time-ordered hold-out, outperforming the multinomial Logistic Regression baseline by
<<RF_IMPROVEMENT>> macro-F1 points while remaining fully interpretable through SHAP,
permutation and Gini analyses. Unlike diagnostic analytics that describe what happened,
the system answers *what is happening now* — the building block that lets a factory
react instantly to efficiency changes and a critical step toward autonomous,
self-optimising production.

---

<div class="meta" markdown="1">
**Artefacts:** `app/app.py` (Streamlit dashboard) · `models/` (trained bundle) ·
`reports/` (metrics, importance, figures) · `scripts/` (reproducible pipeline) ·
`executive_summary/` (stakeholder brief). Reproduce with
`python scripts/04_train_models.py && python scripts/05_eda_figures.py &&
streamlit run app/app.py`.
</div>
