# AI-Based Manufacturing Efficiency Classification Using Sensor, Production, and 6G Network Data

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-manufacturing-efficiency-jcsct2p85vskbht4jzzteg.streamlit.app/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Research%20Paper-blue)](https://skm-edu4.github.io/ai-manufacturing-efficiency/paper/research_paper.html)
[![Executive Summary](https://img.shields.io/badge/GitHub%20Pages-Executive%20Summary-green)](https://skm-edu4.github.io/ai-manufacturing-efficiency/executive_summary/executive_summary.html)

**Case organisation:** Thales Group (smart-factory IIoT dataset)
**Dataset:** `Thales_Group_Manufacturing.csv` — 100,000 records × 15 source fields (50 machines, 69 days, 3 operation modes, 6G link-quality telemetry)
**Stack:** Python (pandas · NumPy · scikit-learn · XGBoost · SHAP · Plotly · matplotlib · seaborn) · Streamlit · joblib

This repository contains the complete internship project: a leakage-free ML pipeline (baseline → advanced models), SHAP explainability, a live Streamlit control-room dashboard, a 22-page research paper and a 3-page executive summary.

---

## 📦 Deliverables checklist

| # | Required deliverable | Status | Location |
|---|---|---|---|
| 1 | Data profiling, label-structure discovery & purity checks | ✅ | `scripts/01…03_*.py` → `reports/eda_stats.json` |
| 2 | Feature engineering (35 features, 4 families) | ✅ | `manufacturing_ai/features.py` |
| 3 | Baseline + advanced model training & comparison | ✅ | `scripts/04_train_models.py` → `models/`, `reports/model_comparison.csv` |
| 4 | Evaluation: accuracy, macro-F1, CV stability, ROC-AUC, log-loss | ✅ | `reports/metrics.json` |
| 5 | Explainability: SHAP · permutation · Gini/gain · coefficients | ✅ | `reports/feature_importance.csv`, `reports/importance_by_group.csv`, `data/shap_sample.npz` |
| 6 | EDA figures + statistics for the paper | ✅ | `scripts/05_eda_figures.py` → `reports/figures/*.png` (16 figures) |
| 7 | Research paper (22 pages, MD → HTML → PDF) | ✅ | `paper/research_paper.md` + `.html` + **`.pdf`** |
| 8 | Executive summary for government stakeholders (3 pages) | ✅ | `executive_summary/executive_summary.md` + `.html` + **`.pdf`** |
| 9 | Streamlit dashboard — 4 modules + 5 filters + 4 KPIs | ✅ | `app/app.py` · **live:** https://ai-manufacturing-efficiency-jcsct2p85vskbht4jzzteg.streamlit.app/ |
| 10 | Reproducible pipeline & smoke tests (`00`…`08`) | ✅ | `scripts/`, `scripts/06_smoke_app.py`, `scripts/08_apptest.py` |
| 11 | This README + exactly-pinned requirements | ✅ | `README.md`, `requirements.txt` |

---

## 🔗 Submission links

| Field | URL |
|---|---|
| Github repository | https://github.com/skm-edu4/ai-manufacturing-efficiency |
| Research paper | https://skm-edu4.github.io/ai-manufacturing-efficiency/paper/research_paper.html |
| Research paper (PDF download) | https://skm-edu4.github.io/ai-manufacturing-efficiency/paper/research_paper.pdf |
| **Deployed project (Streamlit)** | https://ai-manufacturing-efficiency-jcsct2p85vskbht4jzzteg.streamlit.app/ |
| **Project explanation video** | https://youtu.be/7MJKQ5MGg3g |
| **Internship experience & feedback video** | https://youtube.com/shorts/2CYnXpKRbak?feature=share |
| Executive summary (HTML) | https://skm-edu4.github.io/ai-manufacturing-efficiency/executive_summary/executive_summary.html |
| Executive summary (PDF download) | https://skm-edu4.github.io/ai-manufacturing-efficiency/executive_summary/executive_summary.pdf |
| Project site (landing page) | https://skm-edu4.github.io/ai-manufacturing-efficiency/ |

### Deploying the dashboard (Streamlit Community Cloud)

The repository is zero-config: the root `app.py` shim is a valid default main-file
path, `requirements.txt` pins the exact training environment (scikit-learn
pickles are **not** compatible across minor versions), and the 8.9 MB dataset +
trained model bundles ship in-repo so a fresh clone runs without retraining.

1. Open **https://share.streamlit.io** → **Sign in with GitHub**
2. **Deploy an app** → Repository: `skm-edu4/ai-manufacturing-efficiency`
3. Branch: `main` · Main file path: `app/app.py` (or the root `app.py` shim — both work) · **Deploy**
4. First build takes ~2–4 minutes (dependency install)

**This project's live deployment:** https://ai-manufacturing-efficiency-jcsct2p85vskbht4jzzteg.streamlit.app/

> If a deployment ever lands private, set it public from the app's
> **Share → "Make this app public"**, or App settings → **Sharing** → *"This app
> is public and searchable"*, so reviewers can open the submitted link without
> logging in.

---

## 🚀 Quick start

```bash
git clone https://github.com/skm-edu4/ai-manufacturing-efficiency.git
cd ai-manufacturing-efficiency

# 1. create environment + install the exactly-pinned dependencies
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

# 2. launch the dashboard  ->  http://localhost:8501
#    (dataset, trained models and SHAP artefacts are all committed — no retraining needed)
./venv/bin/streamlit run app/app.py

# 3. (optional) retrain everything — models, metrics, SHAP, figures
./venv/bin/python scripts/04_train_models.py

# 4. (optional) rebuild the EDA figures + paper + executive summary
./venv/bin/python scripts/05_eda_figures.py
./venv/bin/python scripts/07_build_docs.py

# 5. run the smoke tests
./venv/bin/python scripts/06_smoke_app.py     # feature engineering + bundle + prediction path
./venv/bin/python scripts/08_apptest.py       # Streamlit AppTest: 4 modules, 0 errors
```

> **Data:** the pipeline reads `data/Thales_Group_Manufacturing.csv` (8.9 MB,
> committed). If you keep the raw file elsewhere, edit `RAW_PATH` at the top of
> `app/ml.py` and `scripts/04_train_models.py`. On macOS, XGBoost additionally
> needs the OpenMP runtime: `brew install libomp`.

---

## 🗂️ Project structure

```
ai-manufacturing-efficiency/
├── README.md                      ← this file
├── requirements.txt               ← EXACT pins (pickle-critical: scikit-learn==1.9.1)
├── app.py                         ← Streamlit Cloud entry point (shim → app/app.py)
├── .streamlit/config.toml         ← headless / no-telemetry config
├── app/
│   ├── app.py                     ← Streamlit dashboard (4 modules, global filters)
│   └── ml.py                      ← load / predict / explain helpers (shared logic)
├── manufacturing_ai/
│   └── features.py                ← single source of truth: parsing, encoding,
│                                     feature engineering, stability indicators
├── scripts/
│   ├── 00_smoke_features.py       ← feature-family smoke test
│   ├── 01_profile_data.py         ← raw data profiling
│   ├── 02_probe_label.py          ← label-structure discovery
│   ├── 03_label_purity.py         ← rule verification
│   ├── 04_train_models.py         ← training + evaluation + SHAP + figures
│   ├── 05_eda_figures.py          ← EDA figures + eda_stats.json
│   ├── 06_smoke_app.py            ← end-to-end smoke test
│   ├── 07_build_docs.py           ← Markdown → HTML → PDF (paper, exec summary)
│   └── 08_apptest.py              ← Streamlit AppTest suite
├── models/                        ← trained bundles (joblib) — committed
├── data/
│   ├── Thales_Group_Manufacturing.csv ← 100,000 × 15 source dataset — committed
│   ├── predictions_full.csv       ← every row: predicted class + confidence
│   └── shap_sample.npz            ← SHAP matrix for the explainability panel
├── reports/
│   ├── figures/*.png              ← 16 publication figures
│   ├── metrics.json               ← accuracy / macro-F1 / CV stability per model
│   ├── model_comparison.csv       ← side-by-side model scores
│   ├── feature_importance.csv     ← gini | gain | permutation | |coef| | shap
│   ├── importance_by_group.csv    ← grouped (Quality/Production/Sensor/6G/…) shares
│   └── eda_stats.json             ← class shares, label rule, network/mode splits
├── paper/                         ← research paper (md → html → pdf, 22 pages)
├── executive_summary/             ← stakeholder brief (md → html → pdf, 3 pages)
├── index.html                     ← GitHub Pages landing page
└── requirements.txt
```

---

## 📐 Analytical methodology

### 1. Leakage-free evaluation design

| Rule | Value |
|---|---|
| Split | **Time-ordered 80/20** — train on the past, test on the future |
| Split timestamp | `2025-02-25 13:19:12` (80,000 train / 20,000 test) |
| Primary metric | **macro-F1** (all three classes weighted equally) |
| Class imbalance | Low 77.82% · Medium 19.19% · High 2.99% → **class weights** |
| Baseline | Multinomial Logistic Regression (standardised features) |

### 2. Feature engineering — 35 features in 4 families

| Family | Examples |
|---|---|
| **Sensor stability** | trailing-30 rolling mean / std / z-score per machine, median-imputed at first observation |
| **Energy-efficiency ratios** | units per kW, kW per unit produced |
| **Error-to-output ratios** | errors per unit, total failure rate, output-validity index |
| **Network reliability score** | 0–100 composite of 6G latency + packet loss |
| + supporting | maintenance risk, calendar/shift features, one-hot operation mode |

### 3. Models compared (identical split, identical features)

| Model | Accuracy | Macro-F1 | 5-fold CV accuracy | ROC-AUC (OvR) | Log-loss |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 93.74% | 87.19% | 93.68% ± 0.23% | 0.99136 | 0.1440 |
| XGBoost | 99.75% | 99.68% | 99.85% ± 0.05% | 0.99999 | 0.0053 |
| **Random Forest ← selected** | **99.98%** | **99.90%** | **99.974% ± 0.024%** | **1.00000** | 0.0081 |

Random Forest made **4 errors in 20,000 test rows** (1 Medium→Low, 3 High→Medium),
missed zero Low-efficiency events, and is the most stable under cross-validation
while staying interpretable for operators.

### 4. Explainability

Permutation importance (model-agnostic, test set) · Gini/gain importance ·
logistic coefficients · **SHAP** (`data/shap_sample.npz`) feeding both the paper
and the dashboard's explainability panel.

---

## 🔑 Headline findings

**SHAP feature-group importance:**

| Group | SHAP share | Permutation share |
|---|---|---|
| **Quality & Error** | **33.60%** | **78.79%** |
| **Production** | **17.82%** | **34.15%** |
| Sensor | 0.68% | 0.00% |
| Network 6G | 0.10% | 0.00% |
| Time / Maintenance / Operation Mode | 0.16% | 0.00% |

- **Efficiency is governed by quality and output, not connectivity:** error-side
  and production features carry virtually all predictive power; 6G metrics alone
  are near-zero contributors to the *classification* — but they anchor the
  dashboard's network-quality filters and monitoring view.
- **The labels are (almost) a deterministic rule** — discovered and verified by
  `scripts/02/03`: `High ⇔ Error_Rate_% ≤ 2 AND Production_Speed ≥ 400`,
  `Low ⇔ Error_Rate_% > 5 OR Production_Speed < 200`, else `Medium`
  (reproduces ground truth for **99.998%** of rows; 2 disagreements).
  This explains the near-perfect scores and is stated honestly as a validity
  limitation in §6 of the paper.
- **Machine-to-machine variance is real but modest:** High-efficiency share
  ranges 2.32% – 3.68% across the 50 machines.
- **Network quality is mostly Poor (68.2%)** in this extract (Fair 23.9%,
  Good 7.9%) — a realistic 6G-coverage story for the monitoring module.

---

## 📊 Streamlit dashboard modules

| Tab | Contents |
|---|---|
| ① **Efficiency Prediction Dashboard** | live metric sliders → class + confidence gauge + probabilities + SHAP drivers; live event stream, hourly state timeline, confidence distribution |
| ② **Machine-Level Insights** | machine selectors, % High trend, mean confidence per machine, machine × day heatmap, class-mix bars, profile table with trend deltas |
| ③ **Explainability Panel** | switchable importance method, group-by aggregation, sample-level "why this event" with plain-language text, global SHAP beeswarm per class |
| ④ **Operational Monitoring View** | efficiency by operation mode, network-vs-sensor impact, class share by link quality, network × mode heatmap, hourly confidence/low-rate curves |

**Sidebar controls (all required user capabilities):** network-quality filter ·
machine selectors · time-window filter (presets + custom range) · operation-mode
dropdown · metric-sensitivity sliders (critical error-rate threshold, minimum
confidence floor).

**KPIs exposed:** **Efficiency Class** (High/Medium/Low) · **Prediction
Confidence** (max class probability with operator-set floor) · **Feature
Contribution** (per-prediction SHAP values + plain-language reason) ·
**Machine Efficiency Profile** (per-machine shares, confidence, accuracy, trend).

---

## ✅ Verification

```bash
./venv/bin/python scripts/06_smoke_app.py
./venv/bin/python scripts/08_apptest.py
```

```
ALL SMOKE TESTS PASSED

initial run OK | titles: [...]
  metrics rendered: 15
  tabs: ['① Efficiency Prediction Dashboard', '② Machine-Level Insights',
         '③ Explainability Panel', '④ Operational Monitoring View']
  plotly charts: 15
  errors:   []
filter change OK | metrics: 15
Classify-now OK
APPTEST PASSED
```

Both suites run green in a **clean venv built only from `requirements.txt`** —
the exact environment Streamlit Cloud installs.

---

## ⚠️ Limitations

1. **Rule-derived labels** — a deterministic threshold rule reproduces 99.998%
   of ground truth, so near-perfect model scores measure rule recovery, not
   forecasting of genuinely uncertain outcomes. Operator-confirmed labels are
   the required next step.
2. **Single-site, 69-day extract** — 50 machines, one factory; external
   validity needs multi-site data.
3. **3.0% minority class** — High efficiency is rare; macro-F1 is used as the
   primary metric and class weights are applied, but recall on High (99.5% for
   RF) still leaves ~3 missed events per 610.
4. **Static batch model** — no online learning, probability calibration or
   drift-triggered retraining loop yet (walk-forward evaluation and Kafka
   streaming listed as future work in the paper).
5. **Associational, not causal** — SHAP attributions describe the model, not
   interventions on the factory floor.

---

*Best model: Random Forest — 99.98% accuracy · 99.90% macro-F1 · 99.974% ± 0.024% 5-fold CV · 4 errors in 20,000 time-ordered test rows — across 100,000 records from 50 machines over 69 days.*
