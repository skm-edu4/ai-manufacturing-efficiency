# Executive Summary — AI-Based Manufacturing Efficiency Classification

## Real-time efficiency intelligence for 6G-connected smart factories

<p class="sub">Prepared for government and institutional stakeholders · Technical project deliverable</p>

<div class="kpi" markdown="1">
**At a glance** — A working AI system that reads live factory telemetry
(<<N_ROWS>> records, <<N_MACHINES>> machines, <<N_DAYS>> days of production)
and instantly reports whether each manufacturing process is running at
**High**, **Medium** or **Low** efficiency — with a confidence score and a plain-language
reason for every answer. Best model accuracy: **<<BEST_ACC>>**
(macro-F1 **<<BEST_MACRO_F1>>**), delivered as a live Streamlit dashboard that runs on
a laptop with no data-centre investment.
</div>

### The problem we were asked to solve

Factories already collect vast amounts of data — temperature, vibration, power,
production speed, defect and error rates, plus 6G network latency and packet loss. But
conventional dashboards only show what *happened*. Three consequences follow:
efficiency degradation is detected late, engineers must interpret dozens of metrics by
hand, and corrective action arrives after output has already been lost. In fast-moving
production lines, delay directly converts into waste.

### What we built

A complete, end-to-end AI pipeline that converts raw telemetry into an immediate,
auditable efficiency judgement:

1. **Data pipeline** — time-ordered ingestion of <<N_ROWS>> records with automatic
   handling of categoricals, scaling and a strict *time-based* train/test split, so the
   reported performance reflects how the system would behave in production.
2. **Feature engineering** — 35 features across four families: sensor-stability
   indicators (rolling deviation from each machine's own baseline), energy-efficiency
   ratios (units produced per kW), error-to-output ratios, and a 0–100 6G network
   reliability score.
3. **Three compared models** — a transparent Logistic Regression baseline, Random Forest
   and XGBoost, evaluated on accuracy, macro-F1, cross-validation stability and
   interpretability.

### Key results

| Model | Test accuracy | Macro-F1 | 5-fold CV stability |
|---|---|---|---|
| Logistic Regression (baseline) | <<LR_TEST_ACCURACY>> | <<LR_TEST_F1_MACRO>> | <<LR_CV_ACCURACY_MEAN>> ± <<LR_CV_ACCURACY_STD>> |
| **Random Forest (selected)** | **<<RF_TEST_ACCURACY>>** | **<<RF_TEST_F1_MACRO>>** | **<<RF_CV_ACCURACY_MEAN>> ± <<RF_CV_ACCURACY_STD>>** |
| XGBoost | <<XGB_TEST_ACCURACY>> | <<XGB_TEST_F1_MACRO>> | <<XGB_CV_ACCURACY_MEAN>> ± <<XGB_CV_ACCURACY_STD>> |

- The selected model correctly classifies the current efficiency state in
  **<<RF_TEST_ACCURACY>> of held-out cases**, evaluated on the most recent 20 % of the
  timeline — never having seen that period during training.
- Performance is **stable**: variation across five cross-validation folds is only
  ±<<RF_CV_ACCURACY_STD>> macro-F1, and the rare *High-efficiency* class is detected with
  <<RF_HIGH_REC>> recall despite representing only <<CLASS_HIGH_PCT>> % of records.
- The model **beats the transparent baseline by <<RF_IMPROVEMENT>> macro-F1** while
  remaining fully explainable — accuracy was not bought at the cost of trust.
- **What drives efficiency:** error rate and production speed dominate — removing
  <<TOP1_FEAT>> alone drops macro-F1 by <<TOP1_PERM>> points under permutation testing —
  with quality-and-error features contributing <<GRPU_QUALITY>> and production features
  <<GRPU_PRODUCTION>> of total importance; sensor, network, mode and time features add
  the supporting context that makes each individual prediction reliable.

### What stakeholders get

**A live dashboard** (`streamlit run app/app.py`) with four modules:

- **Efficiency Prediction Dashboard** — real-time classification with a confidence gauge,
  class probabilities and the feature contributions behind the call.
- **Machine-Level Insights** — per-machine efficiency trends and historical
  classification patterns across all 50 machines.
- **Operational Monitoring** — efficiency by operation mode and a network-versus-sensor
  impact comparison for connectivity incidents.

Global filters (network quality, machine, time window, operation mode) and
metric-sensitivity sliders let non-specialist staff explore "what-if" scenarios without
touching code.

### Why this matters for policy and industry

- **Economic:** earlier detection of efficiency loss means less scrap, less unplanned
  downtime and better asset utilisation — the core metrics of industrial competitiveness.
- **Fiscal:** the entire system trains in **<<TOTAL_FIT>> seconds** on a laptop CPU. No
  GPU, no cloud spend, no data-centre procurement — deployable by SMEs and regional
  programmes alike.
- **Auditability:** every prediction carries its own explanation. AI decisions in
  production environments can be inspected and challenged by engineers and regulators,
  not taken on faith — a prerequisite for trustworthy automation.
- **Capability building:** a standardised telemetry schema (sensors + production +
  network in one time-synchronised record) proved sufficient; adopting that schema is a
  low-cost, high-leverage infrastructure decision for industrial digitalisation programmes.
- **Foundation for autonomy:** classification with confidence is the enabling layer for
  self-reacting factories — a control system can act on High-confidence Low-efficiency
  alerts immediately and escalate uncertain ones to a human.

### Recommendations

1. **Act now on the two decisive metrics** — error rate and output speed carry the
   dominant signal; guarantee their sampling freshness first.
2. **Gate automated actions on confidence** — act automatically above the confidence
   threshold, escalate to an operator below it.
3. **Re-train monthly** and monitor macro-F1 on newly labelled data to guard against
   process drift.
4. **Standardise time-synchronised telemetry** across sensor, production and network
   systems as part of smart-factory funding conditions.
5. **Fund the next phase**: streaming integration (live data feed), operator-confirmed
   labels to widen the model's causal learning, and probability calibration for
   safety-critical thresholds.

<div class="note" markdown="1">
**Bottom line.** The project demonstrates that real-time, interpretable efficiency
classification is achievable today with modest compute. The delivered system answers the
question factory teams actually need answered — *what is the efficiency state of this
process right now?* — instantly, with a confidence level and a reason attached,
turning retrospective dashboards into forward-looking operational control.
</div>

<div class="meta" markdown="1">
Full technical detail: `paper/research_paper.md` · Live application: `app/app.py` ·
Model and metrics: `models/`, `reports/` · Reproducible pipeline: `scripts/`
</div>
