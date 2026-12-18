"""JSON export adapters for the authoritative Eternal Phase 1 and Phase 2 scripts.

This module does not recalculate indicators or alter model outputs. It serializes
objects already produced by the analysis scripts into the dashboard contract.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _clean(value: Any):
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        return [_clean(v) for v in list(value)]
    return value


def _series(frame: pd.DataFrame, column: str):
    if column not in frame:
        return [None] * len(frame)
    return [_clean(v) for v in frame[column].tolist()]


def build_phase1_payload(ns: dict, symbol: str = "ETERNAL.NS") -> dict:
    """Serialize the Phase 1 namespace after its script has completed."""
    df = ns["df"].copy()
    dates = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d").tolist()
    yearly = ns["yearly_performance"].copy()
    yearly_rows = []
    for year, row in yearly.iterrows():
        yearly_rows.append({"year": int(year), "firstClose": _clean(row["first"]), "lastClose": _clean(row["last"]), "return": _clean(row["Yearly Return (%)"])})

    monthly_df = ns["monthly_returns_df"].copy()
    heat = ns["monthly_heatmap"].copy()
    heat = heat.reindex(columns=MONTHS)
    avg = ns["monthly_avg_return"].reindex(MONTHS)

    total_return = float((df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100)
    valid_returns = df["Daily Return"].dropna()
    latest = df.iloc[-1]
    latest_atr = latest.get("ATR_14")
    latest_atr_pct = latest.get("ATR_Percent")

    return {
        "meta": {
            "symbol": symbol,
            "company": "Eternal Limited",
            "currency": "INR",
            "latestDate": dates[-1],
            "observations": len(df),
            "startDate": dates[0],
            "endDate": dates[-1],
            "isDemo": False,
            "generatedAt": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        },
        "summary": {
            "latestClose": _clean(latest["Close"]),
            "totalReturn": total_return,
            "dailyVolatility": _clean(valid_returns.std() * 100),
            "dailyReturnMean": _clean(valid_returns.mean() * 100),
            "dailyReturnMax": _clean(valid_returns.max() * 100),
            "dailyReturnMin": _clean(valid_returns.min() * 100),
            "volatility20d": _clean(latest.get("Volatility_20D")),
            "volatility60d": _clean(latest.get("Volatility_60D")),
            "ma20": _clean(latest.get("20_MA")),
            "ma50": _clean(latest.get("50_MA")),
            "ma200": _clean(latest.get("200_MA")),
            "ma20Slope": _clean(latest.get("20_MA_Slope")),
            "ma50Slope": _clean(latest.get("50_MA_Slope")),
            "priceVs20": _clean(latest.get("Price_vs_20_MA")),
            "priceVs50": _clean(latest.get("Price_vs_50_MA")),
            "atr14": _clean(latest_atr),
            "atrPercent": _clean(latest_atr_pct),
            "bestYear": int(yearly["Yearly Return (%)"].idxmax()),
            "bestYearReturn": _clean(yearly["Yearly Return (%)"].max()),
            "worstYear": int(yearly["Yearly Return (%)"].idxmin()),
            "worstYearReturn": _clean(yearly["Yearly Return (%)"].min()),
        },
        "history": {
            "dates": dates,
            "close": _series(df, "Close"),
            "dailyReturns": [None if pd.isna(v) else float(v * 100) for v in df["Daily Return"]],
            "vol20": _series(df, "Volatility_20D"),
            "vol60": _series(df, "Volatility_60D"),
            "ma20": _series(df, "20_MA"),
            "ma50": _series(df, "50_MA"),
            "ma200": _series(df, "200_MA"),
            "ma20Slope": _series(df, "20_MA_Slope"),
            "ma50Slope": _series(df, "50_MA_Slope"),
            "priceVs20": _series(df, "Price_vs_20_MA"),
            "priceVs50": _series(df, "Price_vs_50_MA"),
        },
        "monthly": {
            "years": [int(y) for y in heat.index.tolist()],
            "months": MONTHS,
            "returns": [[_clean(v) for v in row] for row in heat.to_numpy().tolist()],
            "averageDailyReturn": [_clean(avg.get(m)) for m in MONTHS],
            "monthlyStats": _clean(monthly_df["Monthly Return"].describe().to_dict()),
        },
        "yearly": yearly_rows,
        "descriptive": _clean(ns["summary_stats"].to_dict()),
    }


def build_phase2_payload(df: pd.DataFrame, backtest: pd.DataFrame, summary: dict,
                         reliability: str, mc_paths: np.ndarray, signal: str,
                         forecast_horizon: int = 30) -> dict:
    """Serialize Phase 2 results captured from the authoritative main() run."""
    df = df.copy()
    paths = np.asarray(mc_paths, dtype=float)
    last_close = float(df["Close"].iloc[-1])
    last_date = pd.Timestamp(df["Date"].iloc[-1])
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=forecast_horizon)
    mean = paths.mean(axis=0)
    median = np.median(paths, axis=0)
    p10_all = np.percentile(paths, 10, axis=0)
    p90_all = np.percentile(paths, 90, axis=0)
    day = paths[:, forecast_horizon - 1]
    mean_day30, median_day30 = float(mean[-1]), float(median[-1])
    p10, p90 = float(np.percentile(day, 10)), float(np.percentile(day, 90))
    expected_return = (mean_day30 / last_close - 1) * 100
    median_return = (median_day30 / last_close - 1) * 100
    positive = float(np.mean(day > last_close) * 100)
    negative = float(np.mean(day < last_close) * 100)

    backtest_rows = []
    calibration_rows = []
    for horizon in sorted(summary):
        m = summary[horizon]
        subset = backtest[backtest["horizon"] == horizon].copy()
        naive_mae = float(np.mean(np.abs(subset["actual_price"].to_numpy(float) - subset["last_close"].to_numpy(float))))
        cm = np.asarray(m["confusion_matrix"]).reshape(2, 2)
        backtest_rows.append({
            "horizon": int(horizon), "observations": int(m["count"]),
            "mae": _clean(m["mae"]), "rmse": _clean(m["rmse"]),
            "directionalAccuracy": _clean(m["directional_accuracy"]),
            "brier": _clean(m["brier_score"]), "baselineBrier": _clean(m["baseline_brier"]),
            "brierSkill": _clean(m["brier_skill"]), "naiveMae": naive_mae,
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        })
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000000001]
        labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
        subset["_bin"] = pd.cut(subset["probability_positive"], bins=bins, labels=labels, include_lowest=True)
        for label in labels:
            group = subset[subset["_bin"] == label]
            if len(group):
                calibration_rows.append({"horizon": int(horizon), "bin": label, "count": int(len(group)),
                                         "predicted": _clean(group["probability_positive"].mean()),
                                         "observed": _clean(group["actual_positive"].mean())})

    return {
        "forecast": {
            "dates": [d.strftime("%Y-%m-%d") for d in future_dates],
            "mean": [_clean(v) for v in mean], "median": [_clean(v) for v in median],
            "p10": [_clean(v) for v in p10_all], "p90": [_clean(v) for v in p90_all],
            "lastClose": last_close, "meanDay30": mean_day30, "medianDay30": median_day30,
            "expectedReturn": expected_return, "medianReturn": median_return,
            "p10Price": p10, "p90Price": p90,
            "p10Return": (p10 / last_close - 1) * 100, "p90Return": (p90 / last_close - 1) * 100,
            "positiveFrequency": positive, "negativeFrequency": negative,
            "unchangedFrequency": 100 - positive - negative,
            "status": reliability, "signal": signal,
            "distributionNote": "Monte Carlo dropout empirical model-output percentiles; not guaranteed confidence intervals or calibrated real-world probabilities.",
        },
        "backtest": backtest_rows,
        "calibration": calibration_rows,
        "backtestRows": _clean(backtest.to_dict(orient="records")),
    }


def write_dashboard_json(payload: dict, destination: str | Path):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8")
    return destination
