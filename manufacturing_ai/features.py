"""
Feature engineering and data loading for the Manufacturing Efficiency project.

All feature construction lives here so that the training pipeline
(`scripts/04_train_models.py`) and the Streamlit app (`app/app.py`)
share exactly the same transformations — no train/serve skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
DATE_COL = "Date"
TIME_COL = "Timestamp"          # dataset header uses "Timestamp" (doc calls it Time)
DT_COL = "datetime"
TARGET = "Efficiency_Status"
CLASS_ORDER = ["Low", "Medium", "High"]

RAW_NUMERIC = [
    "Temperature_C",
    "Vibration_Hz",
    "Power_Consumption_kW",
    "Network_Latency_ms",
    "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%",
    "Production_Speed_units_per_hr",
    "Predictive_Maintenance_Score",
    "Error_Rate_%",
]

CATEGORICAL = ["Operation_Mode"]
OPERATION_MODES = ["Active", "Idle", "Maintenance"]
OP_MODE_COLS = [f"Operation_Mode_{m}" for m in OPERATION_MODES]

# --------------------------------------------------------------------------- #
# Load + time handling
# --------------------------------------------------------------------------- #
def load_dataset(path: str) -> pd.DataFrame:
    """Read the CSV, parse the Date/Time columns and enforce time ordering."""
    df = pd.read_csv(path)
    df[DT_COL] = pd.to_datetime(
        df[DATE_COL].astype(str) + " " + df[TIME_COL].astype(str),
        format="%d-%m-%Y %H:%M:%S",
    )
    df = df.sort_values([DT_COL, "Machine_ID"], kind="mergesort").reset_index(drop=True)
    df["Machine_ID"] = df["Machine_ID"].astype(int)
    return df


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features derived from the timestamp."""
    out = df.copy()
    dt = out[DT_COL]
    out["Hour"] = dt.dt.hour.astype("float32")
    out["Minute"] = dt.dt.minute.astype("float32")
    out["Day_of_Week"] = dt.dt.dayofweek.astype("float32")
    out["Is_Weekend"] = (out["Day_of_Week"] >= 5).astype("float32")
    # 0-6 night, 6-14 day shift, 14-22 evening shift
    out["Shift_Code"] = pd.cut(
        out["Hour"], bins=[-1, 6, 14, 22, 24],
        labels=[0, 1, 2, 3], right=False,
    ).astype("float32")
    out["Hour_Sin"] = np.sin(2 * np.pi * out["Hour"] / 24).astype("float32")
    out["Hour_Cos"] = np.cos(2 * np.pi * out["Hour"] / 24).astype("float32")
    return out


def network_reliability_score(latency_ms: pd.Series, packet_loss_pct: pd.Series) -> pd.Series:
    """0-100 composite 6G network quality score (100 = perfect link).

    Latency contributes up to 50 points across the observed 1-50 ms range,
    packet loss up to 50 points across the observed 0-5 % range.
    """
    lat_quality = (1.0 - (latency_ms.clip(1, 50) - 1) / 49) * 50
    loss_quality = (1.0 - packet_loss_pct.clip(0, 5) / 5) * 50
    return (lat_quality + loss_quality).astype("float32")


def network_quality_label(latency_ms: pd.Series, packet_loss_pct: pd.Series) -> pd.Series:
    """Categorical link quality used by the dashboard's network filter."""
    score = network_reliability_score(latency_ms, packet_loss_pct)
    return pd.cut(
        score, bins=[-np.inf, 60, 80, np.inf],
        labels=["Poor", "Fair", "Good"],
    )


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sensor stability, energy, error-to-output and network features."""
    out = df.copy()

    # ---- Energy efficiency ratios ---------------------------------------- #
    out["Energy_Intensity_kW_per_Unit"] = (
        out["Power_Consumption_kW"] / (out["Production_Speed_units_per_hr"] + 1.0)
    ).astype("float32")
    out["Units_per_kW"] = (
        out["Production_Speed_units_per_hr"] / (out["Power_Consumption_kW"] + 1e-3)
    ).astype("float32")

    # ---- Error / defect to output ratios ---------------------------------- #
    out["Error_per_Unit"] = (
        out["Error_Rate_%"] / (out["Production_Speed_units_per_hr"] + 1.0) * 100
    ).astype("float32")
    out["Defect_per_Unit"] = (
        out["Quality_Control_Defect_Rate_%"] / (out["Production_Speed_units_per_hr"] + 1.0) * 100
    ).astype("float32")
    out["Total_Failure_Rate_%"] = (
        out["Error_Rate_%"] + out["Quality_Control_Defect_Rate_%"]
    ).astype("float32")
    out["Output_Validity_Index"] = (
        out["Production_Speed_units_per_hr"]
        * (1 - out["Quality_Control_Defect_Rate_%"] / 100)
        * (1 - out["Error_Rate_%"] / 100)
    ).astype("float32")

    # ---- Network reliability --------------------------------------------- #
    out["Network_Reliability_Score"] = network_reliability_score(
        out["Network_Latency_ms"], out["Packet_Loss_%"]
    )
    out["Network_Quality"] = network_quality_label(
        out["Network_Latency_ms"], out["Packet_Loss_%"]
    )

    # ---- Maintenance risk ------------------------------------------------- #
    out["Maintenance_Risk"] = (1 - out["Predictive_Maintenance_Score"]).astype("float32")

    # ---- Sensor stability indicators (trailing 30 observations / machine) -- #
    # shift(1) ensures a row never sees its own value -> safe for time split
    g = out.groupby("Machine_ID", sort=False)
    for col, tag in [("Temperature_C", "Temp"), ("Vibration_Hz", "Vib"),
                     ("Power_Consumption_kW", "Power")]:
        shifted = g[col].shift(1)
        rmean = (
            shifted.groupby(out["Machine_ID"], sort=False)
            .rolling(30, min_periods=5).mean()
            .reset_index(level=0, drop=True)
        )
        rstd = (
            shifted.groupby(out["Machine_ID"], sort=False)
            .rolling(30, min_periods=5).std()
            .reset_index(level=0, drop=True)
        )
        rmean, rstd = rmean.reindex(out.index), rstd.reindex(out.index)
        out[f"{tag}_RollMean_30"] = rmean.astype("float32")
        out[f"{tag}_RollStd_30"] = rstd.astype("float32")
        # deviation of the current reading from its recent baseline (z-score)
        out[f"{tag}_Zscore_30"] = (
            (out[col] - rmean) / (rstd + 1e-6)
        ).astype("float32")
    return out


# --------------------------------------------------------------------------- #
# Final feature matrix
# --------------------------------------------------------------------------- #
BASE_FEATURES = [
    *RAW_NUMERIC,
    # engineered
    "Energy_Intensity_kW_per_Unit",
    "Units_per_kW",
    "Error_per_Unit",
    "Defect_per_Unit",
    "Total_Failure_Rate_%",
    "Output_Validity_Index",
    "Network_Reliability_Score",
    "Maintenance_Risk",
    # sensor stability
    "Temp_RollMean_30", "Temp_RollStd_30", "Temp_Zscore_30",
    "Vib_RollMean_30", "Vib_RollStd_30", "Vib_Zscore_30",
    "Power_RollMean_30", "Power_RollStd_30", "Power_Zscore_30",
    # time
    "Hour", "Day_of_Week", "Is_Weekend", "Shift_Code", "Hour_Sin", "Hour_Cos",
    # categorical (one-hot)
    *OP_MODE_COLS,
]

FEATURE_GROUPS = {
    **{c: "Sensor" for c in ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW",
                             "Temp_RollMean_30", "Temp_RollStd_30", "Temp_Zscore_30",
                             "Vib_RollMean_30", "Vib_RollStd_30", "Vib_Zscore_30",
                             "Power_RollMean_30", "Power_RollStd_30", "Power_Zscore_30"]},
    **{c: "Network 6G" for c in ["Network_Latency_ms", "Packet_Loss_%",
                                 "Network_Reliability_Score"]},
    **{c: "Production" for c in ["Production_Speed_units_per_hr", "Energy_Intensity_kW_per_Unit",
                                 "Units_per_kW", "Output_Validity_Index"]},
    **{c: "Quality & Error" for c in ["Quality_Control_Defect_Rate_%", "Error_Rate_%",
                                      "Error_per_Unit", "Defect_per_Unit",
                                      "Total_Failure_Rate_%"]},
    **{c: "Maintenance" for c in ["Predictive_Maintenance_Score", "Maintenance_Risk"]},
    **{c: "Time" for c in ["Hour", "Day_of_Week", "Is_Weekend", "Shift_Code",
                           "Hour_Sin", "Hour_Cos"]},
    **{c: "Operation Mode" for c in OP_MODE_COLS},
}


def build_matrix(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Return the float model matrix (one-hot already produced by add_engineered+here)."""
    features = features or BASE_FEATURES
    out = df.copy()
    for col in OP_MODE_COLS:
        if col not in out.columns:
            mode = col.replace("Operation_Mode_", "")
            out[col] = (out["Operation_Mode"] == mode).astype("float32")
    missing = [f for f in features if f not in out.columns]
    if missing:
        raise KeyError(f"Features missing from frame: {missing}")
    return out[features].astype("float32")


def prepare(df_raw: pd.DataFrame, features: list[str] | None = None):
    """Raw CSV frame -> (engineered frame, model matrix)."""
    df = add_engineered_features(add_time_features(df_raw))
    return df, build_matrix(df, features)


def engineer_single(raw: dict, history: pd.DataFrame) -> pd.DataFrame:
    """Engineer one live observation.

    `history` = previous rows of the SAME machine (from the loaded dataset),
    used to compute the trailing-30 sensor stability indicators.
    """
    row = pd.DataFrame([raw])
    row[DT_COL] = pd.to_datetime(row[DT_COL])
    row = add_time_features(row)
    # add_engineered_features computes rolling stats on this single row -> NaN;
    # overwrite them afterwards with values derived from the machine's history.
    row = add_engineered_features(row)
    if history is not None and len(history) >= 5:
        hist = history.tail(30)
        for col, tag in [("Temperature_C", "Temp"), ("Vibration_Hz", "Vib"),
                         ("Power_Consumption_kW", "Power")]:
            vals = hist[col].astype(float)
            mu, sd = float(vals.mean()), float(vals.std(ddof=0))
            row[f"{tag}_RollMean_30"] = mu
            row[f"{tag}_RollStd_30"] = sd
            row[f"{tag}_Zscore_30"] = (float(row[col].iloc[0]) - mu) / (sd + 1e-6)
    return row
