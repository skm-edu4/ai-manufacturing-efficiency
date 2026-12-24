# AI-Based Manufacturing Efficiency Classification
### Using Sensor, Production, and 6G Network Data

Real-time classification of manufacturing efficiency state (**High / Medium / Low**)
from IIoT sensor telemetry, production counters, quality checks and 6G network
metrics — with confidence scoring and SHAP explainability, delivered as a Streamlit
control-room dashboard.

---

## Quick start

```bash
cd ai-manufacturing-efficiency
source venv/bin/activate          # virtualenv with all dependencies

# 1. (Re)train everything — models, metrics, SHAP, figures
python scripts/04_train_models.py

# 2. (Re)generate EDA figures + statistics for the paper
python scripts/05_eda_figures.py

# 3. Build the paper + executive summary (MD → HTML → PDF)
python scripts/07_build_docs.py

# 4. Launch the dashboard
streamlit run app/app.py
```

The dashboard opens at **http://localhost:8501**.

> **Data:** the pipeline reads `/Users/skm/Downloads/Thales_Group_Manufacturing.csv`
> (100,000 rows). Change `DATA` in `scripts/04_train_models.py` and
> `RAW_PATH` in `app/ml.py` if the file moves.

---

## Deliverables & submission checklist

| # | Deliverable | Location | Status |
|---|---|---|---|
| 1 | **Research paper** (EDA, insights, recommendations) | `paper/research_paper.md` → `.html` → **`.pdf`** | ✅ |
| 2 | **Streamlit dashboard** (live analytics, 4 modules) | `app/app.py` — `streamlit run app/app.py` | ✅ |
| 3 | **Executive summary** for government stakeholders (1–2 pages) | `executive_summary/executive_summary.md` → **`.pdf`** | ✅ |
| 4 | Trained models (baseline + advanced) | `models/model_{logistic,random,xgboost}.joblib`, `models/model_bundle.joblib` | ✅ |
| 5 | Evaluation metrics & comparison | `reports/metrics.json`, `reports/model_comparison.csv` | ✅ |
| 6 | Feature importance & explainability artefacts | `reports/feature_importance.csv`, `reports/importance_by_group.csv`, `data/shap_sample.npz` | ✅ |
| 7 | EDA + model figures (paper exhibits) | `reports/figures/*.png` | ✅ |
| 8 | Reproducible pipeline scripts (train, EDA, smoke tests, docs) | `scripts/00…08_*.py` | ✅ |
| 9 | This README + requirements | `README.md`, `requirements.txt` | ✅ |

---

## Repository layout

```
ai-manufacturing-efficiency/
├── app/
│   ├── app.py                  # Streamlit dashboard (4 modules, global filters)
│   └── ml.py                   # load / predict / explain helpers (shared logic)
├── manufacturing_ai/
│   └── features.py             # single source of truth: parsing, encoding,
│                               #   feature engineering, stability indicators
├── scripts/
│   ├── 01_profile_data.py      # raw data profiling
│   ├── 02_probe_label.py       # label-structure discovery
│   ├── 03_label_purity.py      # rule verification
│   ├── 04_train_models.py      # full training + evaluation + SHAP + figures
│   ├── 05_eda_figures.py       # EDA figures + eda_stats.json
│   └── 07_build_docs.py        # Markdown → HTML → PDF (paper, exec summary)
├── models/                     # trained bundles (joblib)
├── reports/
│   ├── figures/                # all paper/dashboard exhibits
│   ├── metrics.json            # accuracy / macro-F1 / CV stability per model
│   ├── model_comparison.csv
│   ├── feature_importance.csv  # gini | gain | permutation | |coef| | shap
│   ├── importance_by_group.csv
│   └── eda_stats.json
├── data/
│   ├── predictions_full.csv    # every row: predicted class + confidence
│   └── shap_sample.npz         # SHAP matrix for the explainability panel
├── paper/                      # research paper (md → html → pdf)
├── executive_summary/          # stakeholder brief (md → html → pdf)
└── requirements.txt
```

---

## Methodology (summary)

**Preprocessing** — `Date`+`Timestamp` parsed and sorted (time-ordered 80/20 split);
`Operation_Mode` one-hot encoded; standardisation for the linear
baseline; median imputation for first-observation stability features; class weighting
for the Low/Medium/High imbalance (77.8 / 19.2 / 3.0 %).

**Feature engineering (35 features)** —
sensor stability (trailing-30 rolling mean/std/z-score per machine) ·
energy-efficiency ratios (units per kW, kW per unit) ·
error-to-output ratios (error per unit, total failure rate, output-validity index) ·
network reliability score (0–100 composite of 6G latency + packet loss) ·
maintenance risk · calendar/shift features · one-hot operation mode.

**Models compared** — Logistic Regression (multinomial baseline) ·
Random Forest · XGBoost — on accuracy, macro-F1, 5-fold CV stability,
ROC-AUC, log-loss and interpretability. **Random Forest selected**
(see `reports/model_comparison.csv` for exact scores).

**Explainability** — permutation importance (model-agnostic, test-set),
Gini/gain importance, logistic coefficients, and SHAP
(`data/shap_sample.npz`) feeding both the paper and the dashboard's
explainability panel.

---

## Dashboard modules

| Module | Contents |
|---|---|
| ① Efficiency Prediction Dashboard | live metric sliders → class + confidence gauge + probabilities + SHAP drivers; live event stream, hourly state timeline, confidence distribution |
| ② Machine-Level Insights | machine selectors, % High trend, mean confidence per machine, machine × day heatmap, class-mix bars, profile table with trend deltas |
| ③ Explainability Panel | switchable importance method, group-by aggregation, sample-level "why this event" with plain-language text, global SHAP beeswarm per class |
| ④ Operational Monitoring View | efficiency by operation mode, network-vs-sensor impact, class share by link quality, network × mode heatmap, hourly confidence/low-rate curves |

**Sidebar controls (all required user capabilities):** network-quality filter ·
machine selectors · time-window filter (presets + custom range) · operation-mode
dropdown · metric-sensitivity sliders (critical error-rate threshold, minimum
confidence floor).

---

## KPIs exposed

- **Efficiency Class** — High / Medium / Low
- **Prediction Confidence** — max class probability with operator-set floor
- **Feature Contribution** — per-prediction SHAP values + plain-language reason
- **Machine Efficiency Profile** — per-machine shares, confidence, accuracy, trend

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `XGBoost Library could not be loaded` | `brew install libomp` (done in this environment) |
| Blank charts / `SHAP sample artefact not found` | re-run `python scripts/04_train_models.py` |
| `No records match the current filters` | widen the time window or clear machine/mode selections |
| Port already in use | `streamlit run app/app.py --server.port 8502` |
| Paper PDF missing figures | `python scripts/07_build_docs.py` (requires LibreOffice for PDF step; HTML always builds) |
