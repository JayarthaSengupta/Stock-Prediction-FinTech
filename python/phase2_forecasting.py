"""
Eternal STOCK RETURN FORECASTER — PHASE 2
========================================

Pipeline:
    1. Load historical closing prices.
    2. Calculate daily percentage returns.
    3. Train a compact LSTM using chronological validation.
    4. Perform expanding-window, multi-horizon walk-forward backtesting.
    5. Evaluate forecasts at 5, 10, 20, 30 and 60 trading days.
    6. Compare price forecasts against a naive baseline.
    7. Generate confusion matrices for positive/negative outcomes.
    8. Evaluate probability forecasts using Brier scores.
    9. Examine probability calibration.
   10. Train the final model using all available historical data.
   11. Generate a 30-trading-day recursive Monte Carlo forecast.
   12. Produce a forecast plot and model assessment.

IMPORTANT:
    This is an experimental price-forecasting model, not a
    standalone trading system or financial recommendation.

    Monte Carlo dropout produces a distribution of model outputs.
    Its positive-outcome frequency is NOT automatically a calibrated
    real-world probability.

    Historical backtest results do not guarantee future performance.
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential


# ===============================================================
# 1. CONFIGURATION
# ===============================================================

# Put the five-year Eternal CSV in the same folder as this script,
# or provide its full path as a command-line argument.
CSV_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "C:\\Users\\Jayartha\\Downloads\\eternal-research-project\\data\\ETERNAL.NS_5year_history.csv"
)

# ---------------------------------------------------------------
# Historical data and LSTM configuration
# ---------------------------------------------------------------

DATA_YEARS = 5

LOOKBACK = 60

# Main forecast displayed to the user.
FORECAST_HORIZON = 30

# Historical evaluation horizons.
EVALUATION_HORIZONS = [5, 10, 20, 30, 60]

# ---------------------------------------------------------------
# Walk-forward backtesting
# ---------------------------------------------------------------

# Approximate historical period over which forecast origins
# are selected. This is not the total training history.
TEST_DAYS = 200

# Generate one forecast origin every 10 trading observations.
BACKTEST_STEP = 10

# Number of stochastic paths per historical forecast origin.
MC_BACKTEST_PASSES = 50

# ---------------------------------------------------------------
# Model training
# ---------------------------------------------------------------

EPOCHS = 80

WF_EPOCHS = 40

BATCH_SIZE = 32

VALIDATION_FRACTION = 0.10

EARLY_STOPPING_PATIENCE = 8

# ---------------------------------------------------------------
# Monte Carlo forecasting
# ---------------------------------------------------------------

MC_PASSES = 200

# Numerical guardrails for extreme predicted daily returns.
MIN_DAILY_RETURN = -0.99
MAX_DAILY_RETURN = 1.00

# ---------------------------------------------------------------
# Signal thresholds
# ---------------------------------------------------------------

BUY_THRESHOLD = 5.0

MIN_PROBABILITY_POSITIVE = 65.0

# A negative expected return of this magnitude, combined with
# sufficiently low positive-outcome probability, produces AVOID.
AVOID_THRESHOLD = -5.0

# Minimum historical forecast origins before qualification.
MIN_BACKTEST_ORIGINS = 15

# ---------------------------------------------------------------
# Output
# ---------------------------------------------------------------

OUTPUT_PLOT = "lstm_forecast.png"

SEED = 42


# ===============================================================
# 2. REPRODUCIBILITY
# ===============================================================

np.random.seed(SEED)
tf.random.set_seed(SEED)

warnings.filterwarnings("ignore", category=FutureWarning)


# ===============================================================
# 3. LOAD AND CLEAN DATA
# ===============================================================


def load_close_series(path):
    """
    Load Date and Close columns from the historical CSV.

    Required columns:
        Date
        Close
    """

    df = pd.read_csv(path)

    required_columns = {"Date", "Close"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {sorted(missing)}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df = (
        df[["Date", "Close"]]
        .dropna()
        .sort_values("Date")
        .drop_duplicates(subset="Date")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("No valid Date/Close observations found.")

    if (df["Close"] <= 0).any():
        raise ValueError("Closing prices must be positive.")

    return df


# ===============================================================
# 4. CALCULATE DAILY RETURNS
# ===============================================================


def add_returns(df):
    """
    Calculate daily percentage returns.

    Return[t] = Close[t] / Close[t-1] - 1
    """

    df = df.copy()

    df["Return"] = df["Close"].pct_change()

    df = (
        df.dropna(subset=["Return"])
        .reset_index(drop=True)
    )

    if df["Return"].isna().any():
        raise ValueError("Return calculation produced missing values.")

    return df


# ===============================================================
# 5. BUILD LSTM SEQUENCES
# ===============================================================


def make_sequences(values, lookback):
    """
    Convert a one-dimensional return series into LSTM sequences.

    Example:

        Previous 60 returns -> predict the next return.

    Output:
        X: (samples, lookback, 1)
        y: (samples,)
    """

    values = np.asarray(values, dtype=np.float32).reshape(-1, 1)

    X = []
    y = []

    for i in range(lookback, len(values)):

        X.append(
            values[i - lookback:i, 0]
        )

        y.append(
            values[i, 0]
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    if len(X) == 0:
        raise ValueError(
            f"Insufficient observations for LOOKBACK={lookback}."
        )

    X = X.reshape(-1, lookback, 1)

    return X, y


# ===============================================================
# 6. BUILD THE LSTM MODEL
# ===============================================================


def build_model(lookback):
    """
    Build a relatively compact LSTM architecture.

    A smaller architecture is a sensible starting point for
    approximately 1,250 daily observations.
    """

    model = Sequential(
        [
            Input(shape=(lookback, 1)),

            LSTM(
                32,
                return_sequences=True
            ),

            Dropout(0.20),

            LSTM(
                16,
                return_sequences=False
            ),

            Dropout(0.20),

            Dense(
                8,
                activation="relu"
            ),

            Dense(1),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


# ===============================================================
# 7. TRAIN MODEL WITH CHRONOLOGICAL VALIDATION
# ===============================================================


def train_model(
    returns,
    lookback,
    epochs,
    batch_size,
    verbose=0
):
    """
    Train an LSTM using chronological validation.

    IMPORTANT:
        The scaler is fitted ONLY on the training portion.

        Validation observations are transformed using that scaler.
        They are not used to fit it.

    The model is trained on the first 90% of sequences.
    The final 10% are used for validation and early stopping.

    Returns:
        model
        scaler
        best_epochs
    """

    returns = np.asarray(
        returns,
        dtype=float
    )

    if len(returns) <= lookback + 30:
        raise ValueError(
            "Not enough historical returns to train the model."
        )

    sequence_count = len(returns) - lookback

    split = int(
        sequence_count * (1.0 - VALIDATION_FRACTION)
    )

    if split <= 0 or split >= sequence_count:
        raise ValueError(
            "Unable to create chronological validation split."
        )

    # The final target observation in the training sequences
    # determines the end of the scaler's fitting data.
    last_training_target_index = lookback + split - 1

    training_returns = returns[
        :last_training_target_index + 1
    ]

    scaler = MinMaxScaler(
        feature_range=(0, 1)
    )

    scaler.fit(
        training_returns.reshape(-1, 1)
    )

    # Transform all supplied observations using the
    # training-only scaler.
    scaled_returns = scaler.transform(
        returns.reshape(-1, 1)
    )

    X, y = make_sequences(
        scaled_returns,
        lookback
    )

    X_train = X[:split]
    X_val = X[split:]

    y_train = y[:split]
    y_val = y[split:]

    model = build_model(lookback)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        shuffle=False,
        verbose=verbose
    )

    best_epochs = (
        int(np.argmin(history.history["val_loss"])) + 1
    )

    return model, scaler, best_epochs


# ===============================================================
# 8. PREDICT THE NEXT DAILY RETURN
# ===============================================================


def predict_next_return(
    model,
    scaler,
    historical_returns,
    lookback
):
    """
    Predict the next daily return using the latest historical
    lookback window.
    """

    historical_returns = np.asarray(
        historical_returns,
        dtype=float
    )

    window = historical_returns[-lookback:]

    scaled_window = scaler.transform(
        window.reshape(-1, 1)
    )

    X = scaled_window.reshape(
        1,
        lookback,
        1
    )

    prediction_scaled = model.predict(
        X,
        verbose=0
    )[0, 0]

    prediction_return = scaler.inverse_transform(
        np.array([[prediction_scaled]])
    )[0, 0]

    prediction_return = np.clip(
        prediction_return,
        MIN_DAILY_RETURN,
        MAX_DAILY_RETURN
    )

    return float(prediction_return)


# ===============================================================
# 9. RECURSIVE MONTE CARLO FORECAST
# ===============================================================


def recursive_forecast_mc(
    model,
    scaler,
    historical_returns,
    last_close,
    lookback,
    horizon,
    mc_passes
):
    """
    Generate multiple recursive forecast paths.

    Each path:

        Predict next return
              |
              v
        Calculate next price
              |
              v
        Append predicted return
              |
              v
        Predict following return
              |
              v
        Repeat

    Dropout remains active during prediction.

    Returns:
        forecast_prices: (mc_passes, horizon)
        forecast_returns: (mc_passes, horizon)

    IMPORTANT:
        MC dropout percentiles are empirical model-output
        percentiles, not guaranteed statistical intervals.
    """

    historical_returns = np.asarray(
        historical_returns,
        dtype=float
    )

    scaled_seed = scaler.transform(
        historical_returns[-lookback:].reshape(-1, 1)
    ).flatten()

    windows = np.tile(
        scaled_seed,
        (mc_passes, 1)
    )

    current_prices = np.full(
        mc_passes,
        last_close,
        dtype=float
    )

    forecast_prices = np.zeros(
        (mc_passes, horizon),
        dtype=float
    )

    forecast_returns = np.zeros(
        (mc_passes, horizon),
        dtype=float
    )

    for day in range(horizon):

        X = windows[
            :,
            -lookback:
        ].reshape(
            mc_passes,
            lookback,
            1
        )

        # training=True activates dropout for stochastic paths.
        predicted_scaled = (
            model(X, training=True)
            .numpy()
            .flatten()
        )

        predicted_returns = scaler.inverse_transform(
            predicted_scaled.reshape(-1, 1)
        ).flatten()

        predicted_returns = np.clip(
            predicted_returns,
            MIN_DAILY_RETURN,
            MAX_DAILY_RETURN
        )

        new_prices = current_prices * (
            1.0 + predicted_returns
        )

        forecast_returns[:, day] = predicted_returns

        forecast_prices[:, day] = new_prices

        current_prices = new_prices

        # Feed the clipped return back into the model's
        # scaled input space.
        new_scaled_returns = scaler.transform(
            predicted_returns.reshape(-1, 1)
        ).flatten()

        windows = np.concatenate(
            [
                windows,
                new_scaled_returns.reshape(-1, 1)
            ],
            axis=1
        )

    return forecast_prices, forecast_returns


# ===============================================================
# 10. HISTORICAL POSITIVE-OUTCOME BASELINE
# ===============================================================


def historical_horizon_positive_rate(
    historical_returns,
    horizon
):
    """
    Calculate the historical frequency of positive outcomes
    over the specified horizon.

    This is used as a simple probability benchmark for Brier
    score comparison.

    Only observations available before the forecast origin
    are used.
    """

    values = np.asarray(
        historical_returns,
        dtype=float
    )

    if len(values) < horizon:
        return 0.5

    positive_count = 0
    total_count = 0

    for start in range(
        0,
        len(values) - horizon + 1
    ):

        window = values[
            start:start + horizon
        ]

        cumulative_return = np.prod(
            1.0 + window
        ) - 1.0

        if cumulative_return > 0:
            positive_count += 1

        total_count += 1

    if total_count == 0:
        return 0.5

    return positive_count / total_count


# ===============================================================
# 11. MULTI-HORIZON WALK-FORWARD BACKTEST
# ===============================================================


def walk_forward_backtest(
    df,
    lookback,
    test_days,
    evaluation_horizons,
    backtest_step
):
    """
    Expanding-window, multi-horizon walk-forward backtest.

    At every forecast origin:

        1. Use only historical observations available at that time.
        2. Fit a new scaler on the training portion.
        3. Train the LSTM.
        4. Generate recursive Monte Carlo paths.
        5. Evaluate outcomes at 5, 10, 20, 30 and 60 days.
        6. Move to the next historical forecast origin.

    The model is retrained at every origin.

    Forecast windows overlap, so their outcomes are not
    statistically independent.
    """

    closes = df["Close"].to_numpy(dtype=float)

    returns = df["Return"].to_numpy(dtype=float)

    n = len(df)

    max_horizon = max(
        evaluation_horizons
    )

    test_start = max(
        lookback + 30,
        n - test_days - max_horizon
    )

    last_valid_origin = n - max_horizon

    origins = list(
        range(
            test_start,
            last_valid_origin + 1,
            backtest_step
        )
    )

    if len(origins) < 5:
        raise ValueError(
            "Too few walk-forward origins. "
            "Use more historical data or reduce TEST_DAYS."
        )

    results = []

    print("\n" + "=" * 70)
    print("MULTI-HORIZON WALK-FORWARD BACKTEST")
    print("=" * 70)

    print(
        f"Forecast origins: {len(origins)}"
    )

    print(
        f"Evaluation horizons: {evaluation_horizons}"
    )

    print(
        f"Training history at first origin: "
        f"{origins[0]} return observations"
    )

    for origin_number, origin in enumerate(
        origins,
        start=1
    ):

        historical_returns = returns[:origin]

        last_close = closes[origin - 1]

        origin_date = df["Date"].iloc[origin - 1]

        print(
            f"\nOrigin {origin_number}/{len(origins)} "
            f"| {origin_date.date()}"
        )

        # Train only on information available at this origin.
        model, scaler, best_epochs = train_model(
            historical_returns,
            lookback,
            WF_EPOCHS,
            BATCH_SIZE,
            verbose=0
        )

        print(
            f"Training completed. "
            f"Selected epochs: {best_epochs}"
        )

        # Generate paths up to the longest evaluation horizon.
        mc_paths, _ = recursive_forecast_mc(
            model=model,
            scaler=scaler,
            historical_returns=historical_returns,
            last_close=last_close,
            lookback=lookback,
            horizon=max_horizon,
            mc_passes=MC_BACKTEST_PASSES
        )

        # Evaluate each requested horizon.
        for horizon in evaluation_horizons:

            actual_index = origin + horizon - 1

            actual_price = closes[actual_index]

            actual_return = (
                actual_price / last_close
            ) - 1.0

            predicted_paths = mc_paths[
                :,
                horizon - 1
            ]

            predicted_mean_price = np.mean(
                predicted_paths
            )

            predicted_positive_probability = np.mean(
                predicted_paths > last_close
            )

            actual_positive = int(
                actual_price > last_close
            )

            predicted_positive = int(
                predicted_positive_probability >= 0.50
            )

            baseline_probability = historical_horizon_positive_rate(
                historical_returns,
                horizon
            )

            results.append(
                {
                    "origin_date": origin_date,
                    "actual_date": df["Date"].iloc[actual_index],
                    "horizon": horizon,
                    "last_close": last_close,
                    "actual_price": actual_price,
                    "predicted_price": predicted_mean_price,
                    "actual_return": actual_return,
                    "probability_positive": predicted_positive_probability,
                    "actual_positive": actual_positive,
                    "predicted_positive": predicted_positive,
                    "baseline_probability": baseline_probability,
                }
            )

    results_df = pd.DataFrame(results)

    return results_df


# ===============================================================
# 12. BACKTEST METRICS
# ===============================================================


def calculate_horizon_metrics(results_df):
    """
    Calculate forecast metrics separately for every horizon.

    Metrics:
        MAE
        RMSE
        Directional accuracy
        Brier score
        Baseline Brier score
        Brier skill score
        Confusion matrix
    """

    summary = {}

    print("\n" + "=" * 70)
    print("MULTI-HORIZON PERFORMANCE")
    print("=" * 70)

    for horizon in EVALUATION_HORIZONS:

        subset = results_df[
            results_df["horizon"] == horizon
        ].copy()

        actual = subset["actual_price"].to_numpy()

        predicted = subset["predicted_price"].to_numpy()

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        actual_binary = subset[
            "actual_positive"
        ].to_numpy(dtype=int)

        predicted_binary = subset[
            "predicted_positive"
        ].to_numpy(dtype=int)

        directional_accuracy = np.mean(
            actual_binary == predicted_binary
        ) * 100

        probabilities = subset[
            "probability_positive"
        ].to_numpy(dtype=float)

        baseline_probabilities = subset[
            "baseline_probability"
        ].to_numpy(dtype=float)

        brier_score = np.mean(
            (
                probabilities - actual_binary
            ) ** 2
        )

        baseline_brier = np.mean(
            (
                baseline_probabilities - actual_binary
            ) ** 2
        )

        if baseline_brier > 0:
            brier_skill = (
                1.0 - brier_score / baseline_brier
            )
        else:
            brier_skill = np.nan

        cm = confusion_matrix(
            actual_binary,
            predicted_binary,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        summary[horizon] = {
            "count": len(subset),
            "mae": mae,
            "rmse": rmse,
            "directional_accuracy": directional_accuracy,
            "brier_score": brier_score,
            "baseline_brier": baseline_brier,
            "brier_skill": brier_skill,
            "confusion_matrix": cm,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

        print(
            f"\n--- {horizon}-TRADING-DAY HORIZON ---"
        )

        print(
            f"Forecast observations: {len(subset)}"
        )

        print(
            f"MAE:                  {mae:.4f}"
        )

        print(
            f"RMSE:                 {rmse:.4f}"
        )

        print(
            f"Directional accuracy: {directional_accuracy:.2f}%"
        )

        print(
            f"Brier score:          {brier_score:.4f}"
        )

        print(
            f"Baseline Brier:       {baseline_brier:.4f}"
        )

        print(
            f"Brier skill score:    {brier_skill:.4f}"
        )

        print("\nConfusion matrix:")

        print(
            "                  Predicted"
        )

        print(
            "                  Negative  Positive"
        )

        print(
            f"Actual Negative      {tn:5d}     {fp:5d}"
        )

        print(
            f"Actual Positive      {fn:5d}     {tp:5d}"
        )

    return summary


# ===============================================================
# 13. PROBABILITY CALIBRATION
# ===============================================================


def probability_calibration(results_df):
    """
    Compare predicted positive-outcome probabilities against
    actual historical positive-outcome frequencies.

    Five probability groups are used.

    Example:
        Predictions in the 60-80% range should ideally produce
        positive outcomes approximately 60-80% of the time.

    Small sample sizes make calibration estimates unstable.
    """

    print("\n" + "=" * 70)
    print("PROBABILITY CALIBRATION")
    print("=" * 70)

    for horizon in EVALUATION_HORIZONS:

        subset = results_df[
            results_df["horizon"] == horizon
        ].copy()

        if subset.empty:
            continue

        print(
            f"\n--- {horizon}-DAY CALIBRATION ---"
        )

        bins = [
            0.0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0
        ]

        labels = [
            "0-20%",
            "20-40%",
            "40-60%",
            "60-80%",
            "80-100%"
        ]

        subset["probability_group"] = pd.cut(
            subset["probability_positive"],
            bins=bins,
            labels=labels,
            include_lowest=True
        )

        calibration_rows = []

        for label in labels:

            group = subset[
                subset["probability_group"] == label
            ]

            if len(group) == 0:
                continue

            mean_predicted = group[
                "probability_positive"
            ].mean()

            actual_frequency = group[
                "actual_positive"
            ].mean()

            calibration_rows.append(
                {
                    "Probability range": label,
                    "Observations": len(group),
                    "Mean predicted": mean_predicted,
                    "Actual positive frequency": actual_frequency,
                }
            )

        calibration_df = pd.DataFrame(
            calibration_rows
        )

        if calibration_df.empty:
            print("No calibration groups available.")
        else:
            print(
                calibration_df.to_string(
                    index=False,
                    formatters={
                        "Mean predicted": lambda x: f"{x:.1%}",
                        "Actual positive frequency": lambda x: f"{x:.1%}",
                    }
                )
            )

        print(
            "\nInterpretation: predicted probabilities should "
            "roughly match observed frequencies."
        )

        print(
            "Sparse groups are not reliable calibration evidence."
        )


# ===============================================================
# 14. FINAL MODEL TRAINING
# ===============================================================


def train_final_model(df, lookback):
    """
    Train the final model using all available historical returns.

    Procedure:
        1. Train a temporary model with chronological validation.
        2. Determine a reasonable epoch count using early stopping.
        3. Fit a fresh scaler on all available historical returns.
        4. Train a fresh model on all available sequences.

    The final model therefore uses all available observations.
    """

    returns = df["Return"].to_numpy(dtype=float)

    print("\n" + "=" * 70)
    print("FINAL MODEL TRAINING")
    print("=" * 70)

    print(
        "Determining training duration through chronological validation..."
    )

    _, _, best_epochs = train_model(
        returns,
        lookback,
        EPOCHS,
        BATCH_SIZE,
        verbose=0
    )

    print(
        f"Selected training epochs: {best_epochs}"
    )

    # The final model is forecasting beyond the end of the
    # available dataset. All existing observations are historical.
    scaler = MinMaxScaler(
        feature_range=(0, 1)
    )

    scaled_returns = scaler.fit_transform(
        returns.reshape(-1, 1)
    )

    X, y = make_sequences(
        scaled_returns,
        lookback
    )

    model = build_model(lookback)

    model.fit(
        X,
        y,
        epochs=best_epochs,
        batch_size=BATCH_SIZE,
        shuffle=False,
        verbose=1
    )

    print(
        "\nFinal model trained using all available historical sequences."
    )

    return model, scaler


# ===============================================================
# 15. MODEL QUALIFICATION
# ===============================================================


def assess_reliability(results_df, summary):
    """
    Determine whether the 30-day model has demonstrated
    sufficient historical performance to be considered qualified.

    Qualification requires:
        1. At least MIN_BACKTEST_ORIGINS historical forecasts.
        2. Lower 30-day MAE than the naive price baseline.
        3. Better Brier score than the historical-frequency
           probability benchmark.

    This is a deliberately limited qualification test.
    It does not establish profitability.
    """

    horizon = 30

    subset = results_df[
        results_df["horizon"] == horizon
    ].copy()

    if horizon not in summary:
        return "NOT QUALIFIED"

    metrics = summary[horizon]

    if len(subset) < MIN_BACKTEST_ORIGINS:
        return "INSUFFICIENT EVIDENCE"

    naive_predictions = subset[
        "last_close"
    ].to_numpy(dtype=float)

    actual_prices = subset[
        "actual_price"
    ].to_numpy(dtype=float)

    naive_mae = mean_absolute_error(
        actual_prices,
        naive_predictions
    )

    model_beats_naive = (
        metrics["mae"] < naive_mae
    )

    model_beats_probability_baseline = (
        metrics["brier_score"] < metrics["baseline_brier"]
    )

    print("\n" + "=" * 70)
    print("MODEL QUALIFICATION")
    print("=" * 70)

    print(
        f"30-day forecast origins: {len(subset)}"
    )

    print(
        f"LSTM MAE:              {metrics['mae']:.4f}"
    )

    print(
        f"Naive MAE:             {naive_mae:.4f}"
    )

    print(
        f"LSTM Brier score:      {metrics['brier_score']:.4f}"
    )

    print(
        f"Baseline Brier score:  {metrics['baseline_brier']:.4f}"
    )

    print(
        f"LSTM beats naive MAE:  {model_beats_naive}"
    )

    print(
        f"LSTM beats probability baseline: "
        f"{model_beats_probability_baseline}"
    )

    if (
        model_beats_naive
        and model_beats_probability_baseline
    ):
        return "QUALIFIED"

    return "NOT QUALIFIED"


# ===============================================================
# 16. MODEL INDICATION
# ===============================================================


def generate_signal(
    expected_return,
    probability_positive,
    reliability
):
    """
    Produce a model indication only when historical qualification
    requirements are satisfied.

    These labels are heuristic outputs, not investment advice.
    """

    if reliability != "QUALIFIED":
        return "UNQUALIFIED — NO SIGNAL"

    if (
        expected_return >= BUY_THRESHOLD
        and probability_positive >= MIN_PROBABILITY_POSITIVE
    ):
        return "BUY"

    if (
        expected_return <= AVOID_THRESHOLD
        and probability_positive <= (
            100 - MIN_PROBABILITY_POSITIVE
        )
    ):
        return "AVOID"

    return "HOLD"


# ===============================================================
# 17. FORECAST PLOT
# ===============================================================


def plot_forecast(
    df,
    mc_paths,
    horizon
):
    """
    Plot historical closing prices and the recursive forecast.

    Future dates use business weekdays. They are approximate
    and do not account for NSE holidays.
    """

    historical_window = min(
        120,
        len(df)
    )

    historical_dates = df[
        "Date"
    ].iloc[-historical_window:]

    historical_prices = df[
        "Close"
    ].iloc[-historical_window:]

    last_date = df["Date"].iloc[-1]

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon
    )

    mean_path = mc_paths.mean(
        axis=0
    )

    lower = np.percentile(
        mc_paths,
        10,
        axis=0
    )

    upper = np.percentile(
        mc_paths,
        90,
        axis=0
    )

    plt.figure(
        figsize=(14, 6)
    )

    plt.plot(
        historical_dates,
        historical_prices,
        label="Historical Close"
    )

    plt.plot(
        future_dates,
        mean_path,
        label="Forecast Mean"
    )

    plt.fill_between(
        future_dates,
        lower,
        upper,
        alpha=0.20,
        label="MC Dropout P10-P90"
    )

    plt.axvline(
        last_date,
        linestyle="--",
        alpha=0.6,
        label="Forecast Start"
    )

    plt.title(
        f"Eternal LSTM {horizon}-Trading-Day Recursive Forecast"
    )

    plt.xlabel("Date")

    plt.ylabel("Close Price (INR)")

    plt.legend()

    plt.grid(
        True,
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PLOT,
        dpi=150
    )

    plt.show()


# ===============================================================
# 18. MAIN
# ===============================================================


def main():

    print("=" * 70)
    print("Eternal STOCK RETURN FORECASTER")
    print("=" * 70)

    print(
        f"Training history target: {DATA_YEARS} years"
    )

    print(
        f"LSTM lookback: {LOOKBACK} trading days"
    )

    print(
        f"Primary forecast: {FORECAST_HORIZON} trading days"
    )

    print(
        f"Evaluation horizons: {EVALUATION_HORIZONS}"
    )

    # -----------------------------------------------------------
    # Load data
    # -----------------------------------------------------------

    df = load_close_series(
        CSV_PATH
    )

    print(
        f"\nLoaded {len(df)} price observations."
    )

    print(
        f"Date range: "
        f"{df['Date'].iloc[0].date()} "
        f"to "
        f"{df['Date'].iloc[-1].date()}"
    )

    # -----------------------------------------------------------
    # Calculate returns
    # -----------------------------------------------------------

    df = add_returns(df)

    print(
        f"Available daily return observations: {len(df)}"
    )

    minimum_required = (
        LOOKBACK
        + TEST_DAYS
        + max(EVALUATION_HORIZONS)
        + 30
    )

    if len(df) < minimum_required:
        raise ValueError(
            f"Insufficient historical data.\n"
            f"Available return observations: {len(df)}\n"
            f"Recommended minimum: {minimum_required}"
        )

    # -----------------------------------------------------------
    # Multi-horizon walk-forward backtest
    # -----------------------------------------------------------

    backtest_results = walk_forward_backtest(
        df=df,
        lookback=LOOKBACK,
        test_days=TEST_DAYS,
        evaluation_horizons=EVALUATION_HORIZONS,
        backtest_step=BACKTEST_STEP
    )

    # -----------------------------------------------------------
    # Calculate metrics
    # -----------------------------------------------------------

    summary = calculate_horizon_metrics(
        backtest_results
    )

    # -----------------------------------------------------------
    # Probability calibration
    # -----------------------------------------------------------

    probability_calibration(
        backtest_results
    )

    # -----------------------------------------------------------
    # Assess model qualification
    # -----------------------------------------------------------

    reliability = assess_reliability(
        backtest_results,
        summary
    )

    print(
        f"\nMODEL STATUS: {reliability}"
    )

    # -----------------------------------------------------------
    # Train final model on all historical data
    # -----------------------------------------------------------

    model, scaler = train_final_model(
        df,
        LOOKBACK
    )

    # -----------------------------------------------------------
    # Generate primary 30-day forecast
    # -----------------------------------------------------------

    historical_returns = df[
        "Return"
    ].to_numpy(dtype=float)

    last_actual = float(
        df["Close"].iloc[-1]
    )

    mc_paths, mc_returns = recursive_forecast_mc(
        model=model,
        scaler=scaler,
        historical_returns=historical_returns,
        last_close=last_actual,
        lookback=LOOKBACK,
        horizon=FORECAST_HORIZON,
        mc_passes=MC_PASSES
    )

    # -----------------------------------------------------------
    # Day-30 statistics
    # -----------------------------------------------------------

    day30 = mc_paths[
        :,
        FORECAST_HORIZON - 1
    ]

    mean_day30 = float(
        np.mean(day30)
    )

    median_day30 = float(
        np.median(day30)
    )

    p10 = float(
        np.percentile(day30, 10)
    )

    p90 = float(
        np.percentile(day30, 90)
    )

    expected_return = (
        (mean_day30 - last_actual) / last_actual
    ) * 100

    median_return = (
        (median_day30 - last_actual) / last_actual
    ) * 100

    p10_return = (
        (p10 - last_actual) / last_actual
    ) * 100

    p90_return = (
        (p90 - last_actual) / last_actual
    ) * 100

    probability_positive = (
        np.mean(day30 > last_actual) * 100
    )

    probability_negative = (
        np.mean(day30 < last_actual) * 100
    )

    probability_unchanged = (
        100
        - probability_positive
        - probability_negative
    )

    # -----------------------------------------------------------
    # Model indication
    # -----------------------------------------------------------

    signal = generate_signal(
        expected_return,
        probability_positive,
        reliability
    )

    # -----------------------------------------------------------
    # Final forecast report
    # -----------------------------------------------------------

    print("\n" + "=" * 70)
    print("30-TRADING-DAY FORECAST")
    print("=" * 70)

    print(
        f"Last actual close:              "
        f"₹{last_actual:.2f}"
    )

    print(
        f"Mean Day-30 forecast:           "
        f"₹{mean_day30:.2f}"
    )

    print(
        f"Median Day-30 forecast:         "
        f"₹{median_day30:.2f}"
    )

    print(
        f"Expected 30-day return:         "
        f"{expected_return:+.2f}%"
    )

    print(
        f"Median 30-day return:           "
        f"{median_return:+.2f}%"
    )

    print(
        f"MC P10 forecast:                "
        f"₹{p10:.2f}"
    )

    print(
        f"MC P10 return:                  "
        f"{p10_return:+.2f}%"
    )

    print(
        f"MC P90 forecast:                "
        f"₹{p90:.2f}"
    )

    print(
        f"MC P90 return:                  "
        f"{p90_return:+.2f}%"
    )

    print(
        f"Positive-outcome frequency:     "
        f"{probability_positive:.1f}%"
    )

    print(
        f"Negative-outcome frequency:     "
        f"{probability_negative:.1f}%"
    )

    print(
        f"Unchanged-outcome frequency:    "
        f"{probability_unchanged:.1f}%"
    )

    print(
        "\nIMPORTANT: These outcome frequencies are based on "
        "Monte Carlo dropout paths. Their real-world probability "
        "interpretation must be assessed through historical "
        "calibration and Brier scores."
    )

    # -----------------------------------------------------------
    # Signal report
    # -----------------------------------------------------------

    print("\n" + "=" * 70)
    print("MODEL INDICATION")
    print("=" * 70)

    print(
        f"Expected return threshold:       "
        f"+{BUY_THRESHOLD:.1f}%"
    )

    print(
        f"Positive probability threshold:  "
        f"{MIN_PROBABILITY_POSITIVE:.1f}%"
    )

    print(
        f"Historical model status:         "
        f"{reliability}"
    )

    print(
        f"Model indication:                "
        f"{signal}"
    )

    # -----------------------------------------------------------
    # Interpretation
    # -----------------------------------------------------------

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if reliability == "QUALIFIED":

        print(
            "The model passed the project's limited "
            "30-day historical qualification checks."
        )

    elif reliability == "INSUFFICIENT EVIDENCE":

        print(
            "There are not enough historical forecast origins "
            "to assess the model adequately."
        )

    else:

        print(
            "The model did not pass the project's "
            "30-day historical qualification checks."
        )

    print(
        "\nA qualified model is not necessarily profitable."
    )

    print(
        "A positive expected return does not guarantee "
        "a positive realised return."
    )

    print(
        "An unqualified model is not a bearish market signal."
    )

    print(
        "Overlapping backtest horizons are correlated, "
        "so the number of forecast origins should not be "
        "interpreted as an equal number of independent trials."
    )

    # -----------------------------------------------------------
    # Forecast plot
    # -----------------------------------------------------------

    plot_forecast(
        df,
        mc_paths,
        FORECAST_HORIZON
    )

    print(
        f"\nForecast plot saved to: {OUTPUT_PLOT}"
    )


# ===============================================================
# 19. ENTRY POINT
# ===============================================================


if __name__ == "__main__":

    main()