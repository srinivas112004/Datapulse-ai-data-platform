"""Tests for Machine Learning Sales Forecasting Engine."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.forecasting.forecaster import ForecastInsufficientDataError, SalesForecaster


def _synthetic_daily_sales(num_days: int = 120) -> pd.DataFrame:
    start = date(2011, 1, 1)
    rows = []
    for i in range(num_days):
        d = start + timedelta(days=i)
        # Weekly seasonality + gentle upward trend
        rev = 1000.0 + (i * 5.0) + (250.0 if d.weekday() < 5 else -400.0)
        rows.append({"sales_date": d, "daily_revenue": max(100.0, rev)})
    return pd.DataFrame(rows)


def test_forecasting_chronological_evaluation_and_prediction():
    df = _synthetic_daily_sales(120)
    forecaster = SalesForecaster(db_manager=None)  # type: ignore[arg-type]

    result = forecaster.train_and_forecast(
        horizon_days=30, daily_df=df, save_to_db=False
    )
    assert result.horizon_days == 30
    assert len(result.forecast_df) == 30
    assert len(result.test_evaluation_df) >= 7
    assert result.mae >= 0.0
    assert result.rmse >= 0.0
    assert result.baseline_mae >= 0.0
    assert result.saved_to_db is False
    # Ensure forecast dates strictly follow last historical date
    assert pd.Timestamp(result.forecast_df["forecast_date"].min()) > result.historical_df["sales_date"].max()
    # Ensure non-negative bounds and lower <= predicted <= upper
    assert (result.forecast_df["lower_bound"] <= result.forecast_df["predicted_revenue"]).all()
    assert (result.forecast_df["predicted_revenue"] <= result.forecast_df["upper_bound"]).all()


def test_forecasting_raises_on_insufficient_data():
    df = _synthetic_daily_sales(15)
    forecaster = SalesForecaster(db_manager=None)  # type: ignore[arg-type]

    with pytest.raises(ForecastInsufficientDataError, match="Insufficient historical data"):
        forecaster.train_and_forecast(horizon_days=30, daily_df=df, save_to_db=False)


def test_forecasting_rejects_unsupported_horizon():
    df = _synthetic_daily_sales(100)
    forecaster = SalesForecaster(db_manager=None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="horizon_days"):
        forecaster.train_and_forecast(horizon_days=14, daily_df=df, save_to_db=False)
