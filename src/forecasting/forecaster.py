"""Machine Learning Sales Revenue Forecasting Engine.

Uses Scikit-learn (RandomForestRegressor) with calendar and lag features,
evaluated using chronological train/test splitting (no data leakage) and
compared against a 7-day seasonal naive baseline.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import DatabaseManager, get_db_manager

FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "time_index",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]


class ForecastInsufficientDataError(Exception):
    """Raised when historical data is too short for reliable forecasting."""


@dataclass
class ForecastResult:
    """Complete output of an ML sales forecasting run."""

    forecast_batch_id: str
    model_name: str
    horizon_days: int
    training_rows: int
    mae: float
    rmse: float
    baseline_mae: float
    baseline_rmse: float
    historical_df: pd.DataFrame
    test_evaluation_df: pd.DataFrame
    forecast_df: pd.DataFrame
    limitations: list[str] = field(default_factory=list)
    saved_to_db: bool = False


class SalesForecaster:
    """Trains and evaluates daily sales revenue forecasting models."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self.db = db_manager or get_db_manager()
        self.analytics = RetailAnalyticsEngine(self.db)

    @staticmethod
    def prepare_daily_series(raw_daily_df: pd.DataFrame) -> pd.DataFrame:
        """Build a continuous daily time series sorted chronologically."""
        if raw_daily_df.empty:
            return pd.DataFrame(columns=["sales_date", "daily_revenue"])

        df = raw_daily_df.copy()
        df["sales_date"] = pd.to_datetime(df["sales_date"])
        df["daily_revenue"] = pd.to_numeric(df["daily_revenue"], errors="coerce").fillna(0.0)
        df = df.groupby("sales_date", as_index=False)["daily_revenue"].sum()

        full_range = pd.date_range(
            start=df["sales_date"].min(),
            end=df["sales_date"].max(),
            freq="D",
        )
        continuous = (
            df.set_index("sales_date")
            .reindex(full_range, fill_value=0.0)
            .rename_axis("sales_date")
            .reset_index()
        )
        return continuous.sort_values("sales_date").reset_index(drop=True)

    @staticmethod
    def _build_training_features(series_df: pd.DataFrame) -> pd.DataFrame:
        """Create supervised calendar and lag features using ONLY past values."""
        df = series_df.copy()
        df["day_of_week"] = df["sales_date"].dt.day_of_week
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["day_of_month"] = df["sales_date"].dt.day
        df["month"] = df["sales_date"].dt.month
        df["time_index"] = np.arange(len(df))

        # Shift by >= 1 day so current-day revenue is never leaked into features
        df["lag_1"] = df["daily_revenue"].shift(1)
        df["lag_7"] = df["daily_revenue"].shift(7)
        df["lag_14"] = df["daily_revenue"].shift(14)
        df["rolling_mean_7"] = df["daily_revenue"].shift(1).rolling(window=7).mean()
        df["rolling_mean_14"] = df["daily_revenue"].shift(1).rolling(window=14).mean()

        return df.dropna().reset_index(drop=True)

    @staticmethod
    def _build_single_step_features(
        history_values: list[float],
        target_date: pd.Timestamp,
        time_index: int,
    ) -> pd.DataFrame:
        """Construct one feature row recursively using only previously observed/predicted values."""
        lag_1 = history_values[-1]
        lag_7 = history_values[-7] if len(history_values) >= 7 else history_values[0]
        lag_14 = history_values[-14] if len(history_values) >= 14 else history_values[0]
        roll_7 = float(np.mean(history_values[-7:]))
        roll_14 = float(np.mean(history_values[-14:]))

        return pd.DataFrame(
            [
                {
                    "day_of_week": int(target_date.day_of_week),
                    "is_weekend": int(target_date.day_of_week >= 5),
                    "day_of_month": int(target_date.day),
                    "month": int(target_date.month),
                    "time_index": int(time_index),
                    "lag_1": float(lag_1),
                    "lag_7": float(lag_7),
                    "lag_14": float(lag_14),
                    "rolling_mean_7": roll_7,
                    "rolling_mean_14": roll_14,
                }
            ]
        )

    @staticmethod
    def _validate_horizon_support(num_days: int, horizon_days: int) -> list[str]:
        """Validate minimum history requirements and collect honest limitation notes."""
        min_required = {7: 28, 30: 45, 90: 90}.get(horizon_days, 28)
        if num_days < min_required:
            raise ForecastInsufficientDataError(
                f"Insufficient historical data for a {horizon_days}-day forecast: "
                f"found {num_days} calendar days, but at least {min_required} days are required."
            )

        limitations: list[str] = [
            "Forecasts are statistical estimates generated from historical patterns, not guaranteed outcomes."
        ]
        if num_days < 180:
            limitations.append(
                f"Dataset spans {num_days} days (< 6 months); long-term annual seasonality cannot be reliably learned."
            )
        if horizon_days >= 30 and num_days < horizon_days * 2:
            limitations.append(
                f"Forecast horizon ({horizon_days} days) is large relative to available history ({num_days} days); uncertainty widens further out."
            )
        return limitations

    def train_and_forecast(
        self,
        horizon_days: int = 30,
        daily_df: pd.DataFrame | None = None,
        save_to_db: bool = True,
    ) -> ForecastResult:
        """Train RandomForestRegressor chronologically, evaluate vs baseline, and predict ahead."""
        if horizon_days not in {7, 30, 90}:
            raise ValueError("horizon_days must be one of 7, 30, or 90.")

        raw_daily = (
            daily_df if daily_df is not None else self.analytics.get_daily_sales_series()
        )
        series_df = self.prepare_daily_series(raw_daily)
        num_days = len(series_df)
        limitations = self._validate_horizon_support(num_days, horizon_days)

        # Chronological train/test split (80% train, 20% test, at least 7 test days)
        test_size = max(7, min(30, int(round(num_days * 0.2))))
        split_idx = num_days - test_size
        train_series = series_df.iloc[:split_idx].copy()
        test_series = series_df.iloc[split_idx:].copy()

        train_features = self._build_training_features(train_series)
        if len(train_features) < 7:
            raise ForecastInsufficientDataError(
                "Not enough training rows remain after constructing 14-day lag features."
            )

        model = RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(train_features[FEATURE_COLUMNS], train_features["daily_revenue"])

        # Recursive multi-step evaluation on holdout test window (zero leakage)
        rolling_history = train_series["daily_revenue"].tolist()
        test_preds: list[float] = []
        baseline_preds: list[float] = []
        last_7_pattern = train_series["daily_revenue"].iloc[-7:].tolist()

        for offset, (_, row) in enumerate(test_series.iterrows()):
            t_idx = split_idx + offset
            X_step = self._build_single_step_features(
                rolling_history, pd.Timestamp(row["sales_date"]), t_idx
            )
            pred = max(0.0, float(model.predict(X_step)[0]))
            test_preds.append(pred)
            rolling_history.append(pred)

            # 7-day seasonal naive baseline using ONLY training tail
            baseline_preds.append(float(last_7_pattern[offset % len(last_7_pattern)]))

        y_true = test_series["daily_revenue"].to_numpy()
        y_pred = np.array(test_preds)
        y_base = np.array(baseline_preds)

        mae = round(float(mean_absolute_error(y_true, y_pred)), 2)
        rmse = round(float(root_mean_squared_error(y_true, y_pred)), 2)
        baseline_mae = round(float(mean_absolute_error(y_true, y_base)), 2)
        baseline_rmse = round(float(root_mean_squared_error(y_true, y_base)), 2)

        residual_std = float(np.std(y_true - y_pred)) if len(y_true) > 1 else mae

        test_evaluation_df = pd.DataFrame(
            {
                "sales_date": test_series["sales_date"].dt.date,
                "actual_revenue": np.round(y_true, 2),
                "predicted_revenue": np.round(y_pred, 2),
                "baseline_revenue": np.round(y_base, 2),
            }
        )

        # Retrain final model on ALL available history to forecast future days
        full_features = self._build_training_features(series_df)
        final_model = RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        final_model.fit(full_features[FEATURE_COLUMNS], full_features["daily_revenue"])

        future_history = series_df["daily_revenue"].tolist()
        last_date = pd.Timestamp(series_df["sales_date"].max())
        forecast_rows = []
        batch_id = uuid.uuid4().hex[:12]

        for step in range(1, horizon_days + 1):
            next_date = last_date + timedelta(days=step)
            t_idx = num_days + step - 1
            X_next = self._build_single_step_features(future_history, next_date, t_idx)
            pred_val = max(0.0, float(final_model.predict(X_next)[0]))
            future_history.append(pred_val)

            # Widening uncertainty band across horizon
            band = 1.28 * residual_std * np.sqrt(1 + (step / max(horizon_days, 1)))
            forecast_rows.append(
                {
                    "forecast_date": next_date.date(),
                    "predicted_revenue": round(pred_val, 2),
                    "lower_bound": round(max(0.0, pred_val - band), 2),
                    "upper_bound": round(pred_val + band, 2),
                }
            )

        forecast_df = pd.DataFrame(forecast_rows)
        model_name = "RandomForestRegressor (Lag + Calendar)"

        saved = False
        if save_to_db:
            db_payload = forecast_df.copy()
            db_payload["forecast_batch_id"] = batch_id
            db_payload["model_name"] = model_name
            db_payload["horizon_days"] = horizon_days
            db_payload["frequency"] = "D"
            db_payload["mae"] = mae
            db_payload["rmse"] = rmse
            db_payload["baseline_mae"] = baseline_mae
            db_payload["baseline_rmse"] = baseline_rmse
            db_payload["training_rows"] = int(len(full_features))
            db_payload["is_estimate"] = True
            db_payload["notes"] = "; ".join(limitations)

            ordered_cols = [
                "forecast_batch_id",
                "model_name",
                "horizon_days",
                "frequency",
                "forecast_date",
                "predicted_revenue",
                "lower_bound",
                "upper_bound",
                "mae",
                "rmse",
                "baseline_mae",
                "baseline_rmse",
                "training_rows",
                "is_estimate",
                "notes",
            ]
            self.db.bulk_insert_dataframe(db_payload[ordered_cols], "sales_forecasts")
            saved = True

        return ForecastResult(
            forecast_batch_id=batch_id,
            model_name=model_name,
            horizon_days=horizon_days,
            training_rows=int(len(full_features)),
            mae=mae,
            rmse=rmse,
            baseline_mae=baseline_mae,
            baseline_rmse=baseline_rmse,
            historical_df=series_df,
            test_evaluation_df=test_evaluation_df,
            forecast_df=forecast_df,
            limitations=limitations,
            saved_to_db=saved,
        )

    def get_saved_forecasts(self, limit: int = 100) -> pd.DataFrame:
        """Fetch latest saved forecast batch from PostgreSQL."""
        return self.db.fetch_dataframe(
            """
            SELECT
                forecast_batch_id,
                model_name,
                horizon_days,
                forecast_date,
                predicted_revenue,
                lower_bound,
                upper_bound,
                mae,
                rmse,
                baseline_mae,
                baseline_rmse,
                is_estimate,
                created_at
            FROM sales_forecasts
            WHERE forecast_batch_id = (
                SELECT forecast_batch_id
                FROM sales_forecasts
                ORDER BY created_at DESC
                LIMIT 1
            )
            ORDER BY forecast_date ASC
            LIMIT :limit
            """,
            params={"limit": int(limit)},
            readonly=True,
        )
