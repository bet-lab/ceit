"""Evaluation metrics for sensor prediction."""

import numpy as np
import pandas as pd
import torch

from .data import SensorType


def compute_loss_by_type(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    sensor_types: torch.Tensor,
    loss_fn: torch.nn.Module | None = None,
    reduction: str = "mean",
) -> dict[str, torch.Tensor]:
    """Compute per-sensor-type loss.

    Parameters
    ----------
    predictions, targets : ``(B, N, T)``
    sensor_types : ``(B, N)``
    loss_fn : optional; defaults to MSELoss
    reduction : ``"mean"`` | ``"sum"`` | ``"none"``
    """
    saved_reduction = None
    if loss_fn is None:
        loss_fn = torch.nn.MSELoss(reduction="none")
    else:
        saved_reduction = getattr(loss_fn, "reduction", "mean")
        loss_fn.reduction = "none"

    valid = (sensor_types != 0).unsqueeze(-1)
    elem = loss_fn(predictions, targets) * valid

    losses: dict[str, torch.Tensor] = {}
    if reduction == "mean":
        losses["total"] = elem.sum() / valid.sum()
    elif reduction == "sum":
        losses["total"] = elem.sum()
    else:
        losses["total"] = elem

    for st in SensorType:
        mask = (sensor_types == st.value).unsqueeze(-1)
        if mask.any():
            tl = elem * mask
            losses[st.name] = (
                tl.sum() / mask.sum()
                if reduction == "mean"
                else (tl.sum() if reduction == "sum" else tl)
            )
        else:
            losses[st.name] = torch.tensor(0.0, device=predictions.device)

    if saved_reduction is not None and hasattr(loss_fn, "reduction"):
        loss_fn.reduction = saved_reduction
    return losses


def compare_prediction_with_ground_truth(
    prediction_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    value_col_pred: str = "predicted_value",
    value_col_gt: str = "ground_truth_value",
) -> pd.DataFrame:
    """Merge prediction and ground-truth DataFrames with error columns."""
    merge_cols = ["timestamp", "sensor_type", "x", "y", "z"]
    for col in merge_cols:
        if col not in prediction_df.columns:
            raise ValueError(f"Missing column '{col}' in prediction DataFrame.")
        if col not in ground_truth_df.columns:
            raise ValueError(f"Missing column '{col}' in ground-truth DataFrame.")

    pred_cols = [*merge_cols, value_col_pred]
    gt_cols = [*merge_cols, value_col_gt]
    if "query_index" in prediction_df.columns:
        pred_cols.append("query_index")
    if "sensor_id" in ground_truth_df.columns:
        gt_cols.append("sensor_id")

    merged = pd.merge(
        prediction_df[pred_cols], ground_truth_df[gt_cols], on=merge_cols, how="inner"
    )
    if len(merged) == 0:
        raise ValueError("No matching rows between prediction and ground-truth.")

    merged["absolute_error"] = (merged[value_col_pred] - merged[value_col_gt]).abs()
    merged["relative_error"] = (merged["absolute_error"] / merged[value_col_gt].abs()).replace(
        [np.inf, -np.inf], np.nan
    )
    merged["squared_error"] = (merged[value_col_pred] - merged[value_col_gt]) ** 2
    return merged


def calculate_metrics(
    comparison_df: pd.DataFrame,
    value_col_pred: str = "predicted_value",
    value_col_gt: str = "ground_truth_value",
) -> dict[str, float]:
    """Calculate MAE, MSE, RMSE, MAPE, R-squared, and correlation."""
    if len(comparison_df) == 0:
        raise ValueError("Empty comparison DataFrame.")
    pred = comparison_df[value_col_pred].values
    gt = comparison_df[value_col_gt].values
    mae = np.mean(np.abs(pred - gt))
    mse = np.mean((pred - gt) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((gt - pred) / gt)) * 100
    ss_res = np.sum((gt - pred) ** 2)
    ss_tot = np.sum((gt - gt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    corr = np.corrcoef(pred, gt)[0, 1]
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "correlation": corr,
        "num_samples": len(comparison_df),
    }


def calculate_metrics_by_sensor_type(
    comparison_df: pd.DataFrame,
    value_col_pred: str = "predicted_value",
    value_col_gt: str = "ground_truth_value",
) -> pd.DataFrame:
    """Calculate metrics grouped by ``sensor_type`` column."""
    if "sensor_type" not in comparison_df.columns:
        raise ValueError("Missing 'sensor_type' column.")
    rows = []
    for st in comparison_df["sensor_type"].unique():
        sub = comparison_df[comparison_df["sensor_type"] == st]
        if len(sub) > 0:
            m = calculate_metrics(sub, value_col_pred, value_col_gt)
            m["sensor_type"] = st
            rows.append(m)
    return pd.DataFrame(rows)
