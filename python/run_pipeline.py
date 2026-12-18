"""Run the supplied authoritative Phase 1 and Phase 2 scripts and export dashboard JSON.

Place the exact Phase 1 code in python/phase1_analysis.py and the exact Phase 2
code in python/phase2_forecasting.py. No model or indicator logic is rewritten.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dashboard_export import build_phase1_payload, build_phase2_payload, write_dashboard_json

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = Path(__file__).resolve().parent
PHASE1 = PY_DIR / "phase1_analysis.py"
PHASE2 = PY_DIR / "phase2_forecasting.py"
DATA_DIR = ROOT / "data"
CSV_PATH = Path(os.environ.get("ETERNAL_CSV_PATH", r"C:\Users\Jayartha\Downloads\eternal-research-project\data\ETERNAL.NS_5year_history.csv"))
OUTPUT = DATA_DIR / "dashboard.json"


def require_sources():
    missing = [str(p) for p in (PHASE1, PHASE2) if not p.exists()]
    if missing:
        raise FileNotFoundError("Add your exact source scripts first:\n" + "\n".join(missing))
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Historical CSV not found: {CSV_PATH}\nSet ETERNAL_CSV_PATH to its location.")


def load_phase1_namespace():
    """Execute Phase 1 unchanged except for its local CSV path and noninteractive plots."""
    source = PHASE1.read_text(encoding="utf-8")
    # The authoritative Phase 1 script has a single FILE_PATH assignment.
    import re

    source, count = re.subn(
        r'^FILE_PATH\s*=.*$',
        lambda _: f'FILE_PATH = {str(CSV_PATH)!r}',
        source,
        count=1,
        flags=re.MULTILINE
    )
    
    if count != 1:
        raise RuntimeError("Could not locate Phase 1 FILE_PATH configuration; inspect the source before running.")
    namespace = {"__name__": "__phase1_dashboard__", "__file__": str(PHASE1)}
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        exec(compile(source, str(PHASE1), "exec"), namespace)
    finally:
        plt.show = original_show
    return namespace


def load_phase2_module():
    spec = importlib.util.spec_from_file_location("phase2_forecasting", PHASE2)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load Phase 2 source script.")
    module = importlib.util.module_from_spec(spec)
    old_argv = sys.argv[:]
    sys.argv = [str(PHASE2), str(CSV_PATH)]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = old_argv
    return module


def run_phase2_and_capture():
    module = load_phase2_module()
    captured = {}

    # Wrap existing functions to capture their return values without changing calculations.
    original_add_returns = module.add_returns
    def add_returns_capture(frame):
        result = original_add_returns(frame)
        captured["phase2_df"] = result.copy()
        return result
    module.add_returns = add_returns_capture

    original_backtest = module.walk_forward_backtest
    def backtest_capture(*args, **kwargs):
        result = original_backtest(*args, **kwargs)
        captured["backtest"] = result.copy()
        return result
    module.walk_forward_backtest = backtest_capture

    original_metrics = module.calculate_horizon_metrics
    def metrics_capture(*args, **kwargs):
        result = original_metrics(*args, **kwargs)
        captured["summary"] = result
        return result
    module.calculate_horizon_metrics = metrics_capture

    original_reliability = module.assess_reliability
    def reliability_capture(*args, **kwargs):
        result = original_reliability(*args, **kwargs)
        captured["reliability"] = result
        return result
    module.assess_reliability = reliability_capture

    original_forecast = module.recursive_forecast_mc
    def forecast_capture(*args, **kwargs):
        paths, returns = original_forecast(*args, **kwargs)
        horizon = kwargs.get("horizon", args[5] if len(args) > 5 else None)
        passes = kwargs.get("mc_passes", args[6] if len(args) > 6 else None)
        if horizon == module.FORECAST_HORIZON and passes == module.MC_PASSES:
            captured["mc_paths"] = paths.copy()
        return paths, returns
    module.recursive_forecast_mc = forecast_capture

    original_signal = module.generate_signal
    def signal_capture(*args, **kwargs):
        result = original_signal(*args, **kwargs)
        captured["signal"] = result
        return result
    module.generate_signal = signal_capture

    original_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        module.main()
    finally:
        plt.show = original_show

    required = {"phase2_df", "backtest", "summary", "reliability", "mc_paths", "signal"}
    absent = required - captured.keys()
    if absent:
        raise RuntimeError(f"Phase 2 completed without expected outputs: {sorted(absent)}")
    return captured


def main():
    require_sources()
    print("[1/3] Running Phase 1 analysis...")
    p1 = load_phase1_namespace()
    payload = build_phase1_payload(p1)

    print("[2/3] Running Phase 2 forecasting and walk-forward evaluation...")
    p2 = run_phase2_and_capture()
    payload.update(build_phase2_payload(
        df=p2["phase2_df"], backtest=p2["backtest"], summary=p2["summary"],
        reliability=p2["reliability"], mc_paths=p2["mc_paths"], signal=p2["signal"],
        forecast_horizon=30,
    ))

    print("[3/3] Writing dashboard JSON...")
    path = write_dashboard_json(payload, OUTPUT)
    print(f"Dashboard data written: {path}")
    print("The dashboard now uses actual outputs from the supplied scripts.")


if __name__ == "__main__":
    main()
