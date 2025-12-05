"""
High-level helpers to train SOTA time-series architectures (N-BEATS, N-HiTS,
Temporal Fusion Transformer, Autoformer, TimesNet) using the `neuralforecast`
library. These functions expect the dataset to contain a timestamp column and
will internally convert it into the format required by NeuralForecast.

Usage example (inside a notebook):

```python
from sota_transformers import (
    prepare_neuralforecast_frame,
    build_sota_models,
    run_sota_experiments,
)

df_raw = pd.read_csv('/root/wind/dataset/final_la_haute_R0711.csv')
df_month = df_raw[df_raw['Month'] == 2].reset_index(drop=True)

nf_df, future_df, covariates = prepare_neuralforecast_frame(
    df_month,
    target_col='P_avg',
    date_col='Date_time',
    freq='10min',  # adjust to your sampling rate
    covariate_cols=['hour', 'dow', 'month'],  # optional
)

models = build_sota_models(
    input_size=6,
    horizon=1,
    freq='10min',
    covariates=covariates,
)

results = run_sota_experiments(
    nf_df,
    models=models,
    freq='10min',
    cap=float(df_month['P_avg'].max()),
    metrics_cap=True,
)
print(results)
```
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import Autoformer, NBEATS, NHITS, TimesNet, TFT
except ImportError as exc:  # pragma: no cover - informative error
    raise ImportError(
        "neuralforecast library is required. Install via `pip install neuralforecast pytorch-lightning`"
    ) from exc


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def prepare_neuralforecast_frame(
    df: pd.DataFrame,
    target_col: str,
    date_col: str,
    freq: str,
    unique_id: str = "wind",
    covariate_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], Optional[pd.DataFrame]]:
    """Convert dataframe into NeuralForecast format."""
    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError("date_col or target_col missing in dataframe.")

    nf_df = df.copy()
    nf_df[date_col] = pd.to_datetime(nf_df[date_col])
    nf_df = nf_df.sort_values(date_col)

    nf_df["unique_id"] = unique_id
    nf_df = nf_df.rename(columns={date_col: "ds", target_col: "y"})

    covariates = covariate_cols or []
    if covariates:
        missing = [col for col in covariates if col not in nf_df.columns]
        if missing:
            raise ValueError(f"covariate columns missing: {missing}")

    nf_base = nf_df[["unique_id", "ds", "y"] + covariates].reset_index(drop=True)

    future_df = None
    if covariates:
        last_row = nf_base.iloc[[-1]].copy()
        last_row["ds"] = last_row["ds"] + pd.tseries.frequencies.to_offset(freq)
        future_df = last_row[["unique_id", "ds"] + covariates]

    return nf_base, None, covariates, future_df


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------


@dataclass
class SOTAModelConfig:
    horizon: int = 1
    input_size: int = 6
    max_steps: int = 200
    batch_size: int = 128
    scaler_type: str = "standard"


def build_sota_models(
    config: SOTAModelConfig,
    freq: str,
    covariates: Optional[List[str]] = None,
) -> List:
    """Create a list of NeuralForecast models with default hyperparameters."""
    hist_exog = covariates or []
    fut_exog = covariates or []

    models = [
        NBEATS(
            h=config.horizon,
            input_size=config.input_size,
            max_steps=config.max_steps,
            scaler_type=config.scaler_type,
            batch_size=config.batch_size,
            stack_types=("identity", "identity"),
            loss=MSE(),
        ),
        NHITS(
            h=config.horizon,
            input_size=config.input_size,
            max_steps=config.max_steps,
            scaler_type=config.scaler_type,
            batch_size=config.batch_size,
            loss=MSE(),
        ),
        TimesNet(
            h=config.horizon,
            input_size=config.input_size,
            max_steps=config.max_steps,
            scaler_type=config.scaler_type,
            batch_size=config.batch_size,
            hist_exog_list=[],
            futr_exog_list=[],
            top_k=min(3, config.input_size),
            loss=MSE(),
        ),
        Autoformer(
            h=config.horizon,
            input_size=config.input_size,
            max_steps=config.max_steps,
            scaler_type=config.scaler_type,
            batch_size=config.batch_size,
            hist_exog_list=[],
            futr_exog_list=fut_exog,
            loss=MSE(),
        ),
        TFT(
            h=config.horizon,
            input_size=config.input_size,
            max_steps=config.max_steps,
            scaler_type=config.scaler_type,
            batch_size=config.batch_size,
            hist_exog_list=hist_exog,
            futr_exog_list=fut_exog,
            loss=MSE(),
        ),
    ]
    return models


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def _compute_metrics_from_nf(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cap: float,
) -> Dict[str, float]:
    """Compute metrics compatible with paper (MAPE uses cap)."""
    mape = np.mean(np.abs(y_true - y_pred) / max(cap, 1e-6)) * 100
    rmse = math.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return {"MAPE": mape, "RMSE": rmse, "MAE": mae}


def run_sota_experiments(
    train_df: pd.DataFrame,
    models: List,
    freq: str,
    cap: float,
    metrics_cap: bool = True,
    future_df: Optional[pd.DataFrame] = None,
    eval_df: Optional[pd.DataFrame] = None,
    return_forecasts: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    Fit and evaluate multiple NeuralForecast models on the given dataframe.

    Parameters
    ----------
    train_df : pd.DataFrame
        DataFrame from prepare_neuralforecast_frame used for fitting.
    models : List
        List of NeuralForecast model instances.
    freq : str
        Frequency string (e.g., '10min', 'H').
    cap : float
        Installed capacity for cap-based MAPE calculation.
    metrics_cap : bool
        Whether to use cap-based MAPE. If False, uses standard MAPE.
    future_df : pd.DataFrame, optional
        Futuristic exogenous dataframe passed to nf.predict.
    eval_df : pd.DataFrame, optional
        Dataframe containing ground-truth targets aligned with `future_df`.
        Defaults to `train_df`.
    """
    nf = NeuralForecast(models=models, freq=freq)
    nf.fit(df=train_df)

    futr_df = future_df
    if futr_df is None and any(getattr(model, "futr_exog_list", None) for model in models):
        last_row = train_df.tail(1).copy()
        last_row["ds"] = last_row["ds"] + pd.tseries.frequencies.to_offset(freq)
        cols = ["unique_id", "ds"]
        exog_cols = sorted({exog for m in models for exog in (getattr(m, "futr_exog_list", []) or [])})
        missing = [col for col in exog_cols if col not in last_row.columns]
        if missing:
            raise ValueError(f"Future exogenous columns missing: {missing}")
        cols.extend(exog_cols)
        futr_df = last_row[cols]

    forecasts = nf.predict(futr_df=futr_df).dropna()
    if forecasts.empty:
        raise ValueError(
            "NeuralForecast returned no predictions. "
            "Ensure the dataframe covers at least `input_size + horizon` rows and futr_exog is provided."
        )

    truth_df = eval_df if eval_df is not None else train_df
    if "y" not in forecasts.columns:
        forecasts = forecasts.merge(
            truth_df[["unique_id", "ds", "y"]],
            on=["unique_id", "ds"],
            how="left",
        )

    forecasts = forecasts.dropna(subset=["y"])
    if forecasts.empty:
        raise ValueError(
            "No overlapping timestamps between predictions and ground truth. "
            "Provide `eval_df` containing the holdout targets corresponding to `future_df`."
        )

    y_true = forecasts["y"].values
    results: Dict[str, Dict[str, float]] = {}
    model_columns: List[Tuple[str, str]] = []
    for model in models:
        model_name = model.__class__.__name__
        col = f"{model_name}-median" if f"{model_name}-median" in forecasts.columns else model_name
        if col not in forecasts.columns:
            continue
        y_pred = forecasts[col].values
        model_columns.append((model_name, col))
        if metrics_cap:
            metrics = _compute_metrics_from_nf(y_true, y_pred, cap)
        else:
            if len(y_true) == 0:
                metrics = {"MAPE": float("nan"), "RMSE": float("nan"), "MAE": float("nan")}
            else:
                denom = np.clip(np.abs(y_true), 1e-6, None)
                metrics = {
                    "MAPE": np.mean(np.abs((y_true - y_pred) / denom)) * 100,
                    "RMSE": math.sqrt(np.mean((y_true - y_pred) ** 2)),
                    "MAE": np.mean(np.abs(y_true - y_pred)),
                }
        results[model_name] = metrics
    if not return_forecasts:
        return results

    cols = ["unique_id", "ds", "y"] + [col for _, col in model_columns]
    forecasts_out = forecasts[cols].copy()
    rename_map = {col: name for name, col in model_columns if col != name}
    if rename_map:
        forecasts_out = forecasts_out.rename(columns=rename_map)
    return results, forecasts_out

