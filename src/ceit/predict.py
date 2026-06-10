"""Prediction classes for CEiT and IDW baseline."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch

from .data import DataFeeder, QuantileNormalizer, SensorType


def inverse_transform_tensor(
    values: torch.Tensor,
    sensor_types: torch.Tensor,
    normalizer: QuantileNormalizer,
) -> torch.Tensor:
    """Denormalize tensor values per sensor type using learned quantile bounds.

    Parameters
    ----------
    values : Tensor, shape ``(B, N, T)`` or ``(N, T)``
    sensor_types : Tensor, shape ``(B, N)`` or ``(N,)``
    normalizer : fitted :class:`QuantileNormalizer`
    """
    if not normalizer._is_fitted:
        raise RuntimeError("QuantileNormalizer is not fitted.")

    original_shape = values.shape
    if values.dim() == 2:
        values = values.unsqueeze(0)
        sensor_types = sensor_types.unsqueeze(0)

    denormalized = values.clone()

    for st in SensorType:
        if st in normalizer.quantiles_:
            lo, hi = normalizer.quantiles_[st]
            mask = sensor_types == st.value
            if mask.any():
                denormalized[mask] = values[mask] * (hi - lo) + lo

    padding_mask = sensor_types == 0
    if padding_mask.any():
        denormalized[padding_mask] = values[padding_mask]

    if len(original_shape) == 2:
        denormalized = denormalized.squeeze(0)
    return denormalized


def output_to_dataframes(
    predictions: torch.Tensor,
    sensor_types: torch.Tensor,
    sensor_positions: torch.Tensor | None = None,
    start_time: datetime | None = None,
    time_interval: timedelta = timedelta(minutes=30),
    sensor_id_prefix: str = "sensor",
    include_metadata: bool = True,
) -> list[pd.DataFrame]:
    """Convert model output tensors to a list of DataFrames (one per batch sample)."""
    batch_size, _max_sensors, time_steps = predictions.shape
    predictions_np = predictions.detach().cpu().numpy()
    sensor_types_np = sensor_types.detach().cpu().numpy()
    if sensor_positions is not None:
        sensor_positions_np = sensor_positions.detach().cpu().numpy()

    dataframes = []
    for b in range(batch_size):
        valid = sensor_types_np[b] != 0
        n_valid = valid.sum()
        if n_valid == 0:
            dataframes.append(pd.DataFrame())
            continue

        vals = predictions_np[b, valid, :]
        types = sensor_types_np[b, valid]

        if start_time is not None:
            idx = pd.date_range(start=start_time, periods=time_steps, freq=time_interval)
        else:
            idx = list(range(time_steps))

        data: dict[str, object] = {}
        for i in range(n_valid):
            st = SensorType(types[i])
            sid = f"{sensor_id_prefix}_{st.name}_{i}"
            data[sid] = vals[i]
            if include_metadata:
                data[f"{sid}_type"] = st.name
                if sensor_positions is not None:
                    vp = sensor_positions_np[b, valid, :]
                    data[f"{sid}_x"] = vp[i, 0]
                    data[f"{sid}_y"] = vp[i, 1]
                    data[f"{sid}_z"] = vp[i, 2]

        df = pd.DataFrame(data, index=idx)
        if include_metadata:
            data_cols = [
                c for c in df.columns if not any(c.endswith(s) for s in ("_type", "_x", "_y", "_z"))
            ]
            meta = {}
            for c in data_cols:
                meta[c] = {"type": df[f"{c}_type"].iloc[0] if f"{c}_type" in df else None}
                if sensor_positions is not None:
                    meta[c].update(
                        {
                            k: df[f"{c}_{k}"].iloc[0] if f"{c}_{k}" in df else None
                            for k in ("x", "y", "z")
                        }
                    )
            ts_df = df[data_cols]
            ts_df.attrs["metadata"] = meta
            dataframes.append(ts_df)
        else:
            dataframes.append(df)
    return dataframes


def create_sensor_summary(
    dataframes: list[pd.DataFrame],
    normalizer: QuantileNormalizer | None = None,
) -> pd.DataFrame:
    """Generate per-sensor summary statistics from prediction DataFrames."""
    rows = []
    for df_idx, df in enumerate(dataframes):
        if df.empty:
            continue
        metadata = df.attrs.get("metadata", {})
        for col in df.columns:
            if col in metadata:
                info: dict[str, object] = {
                    "batch_idx": df_idx,
                    "sensor_id": col,
                    "sensor_type": metadata[col].get("type", "Unknown"),
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                    "min": df[col].min(),
                    "max": df[col].max(),
                    "nan_count": df[col].isna().sum(),
                }
                for coord in ("x", "y", "z"):
                    info[f"position_{coord}"] = metadata[col].get(coord, np.nan)
                if normalizer is not None and metadata[col].get("type"):
                    try:
                        st = SensorType[metadata[col]["type"]]
                        if st in normalizer.quantiles_:
                            lo, hi = normalizer.quantiles_[st]
                            info["quantile_min"] = lo
                            info["quantile_max"] = hi
                    except (KeyError, ValueError):
                        pass
                rows.append(info)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Coordinate denormalization constants (building dimensions in mm)
# ---------------------------------------------------------------------------
_X_SCALE = 10200
_Y_SCALE = 4450
_Z_SCALE = 3530


class CEiTPredictor:
    """Run inference with a trained CEiT model.

    Wraps model forward pass, batching, and inverse normalization.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        normalizer: QuantileNormalizer,
        data_feeder: DataFeeder,
        device: torch.device = torch.device("cuda:0"),
    ):
        self.model = model.to(device)
        self.normalizer = normalizer
        self.data_feeder = data_feeder
        self.device = device
        self.window = model.window
        self.model.eval()

    # -- helpers --

    @staticmethod
    def _parse_time(time_str: str | datetime) -> datetime:
        if isinstance(time_str, str):
            return pd.to_datetime(time_str).to_pydatetime()
        return time_str

    def _get_sensor_positions_and_types(
        self,
        query_positions: list[tuple[float, float, float] | str],
        query_types: list[SensorType | str | int],
    ) -> tuple[np.ndarray, np.ndarray]:
        positions, types = [], []
        for pos, tv in zip(query_positions, query_types, strict=False):
            if isinstance(pos, str):
                if pos not in self.data_feeder.position_dict:
                    raise ValueError(f"Unknown sensor ID: {pos}")
                positions.append(self.data_feeder.position_dict[pos])
            else:
                if len(pos) != 3:
                    raise ValueError("Position must be a 3-tuple (x, y, z).")
                positions.append((pos[0] / _X_SCALE, pos[1] / _Y_SCALE, pos[2] / _Z_SCALE))

            if isinstance(tv, SensorType):
                types.append(tv.value)
            elif isinstance(tv, str):
                types.append(SensorType[tv].value)
            elif isinstance(tv, int):
                types.append(tv)
            else:
                raise ValueError(f"Unsupported type format: {tv}")
        return np.array(positions), np.array(types)

    def _create_model_input(
        self,
        input_sensors: list[str],
        query_positions: np.ndarray,
        query_types: np.ndarray,
        start_idx: int,
    ) -> dict[str, torch.Tensor]:
        vals, pos, typs = self.data_feeder.get_sensor_data(start_idx, self.window, input_sensors)
        ok = ~np.isnan(vals).any(axis=1)
        vals, pos, typs = vals[ok], pos[ok], typs[ok]
        if len(vals) == 0:
            raise ValueError(f"No valid sensor data at index {start_idx}.")
        d = self.device
        return {
            "input_values": torch.tensor(vals, dtype=torch.float32, device=d).unsqueeze(0),
            "input_positions": torch.tensor(pos, dtype=torch.float32, device=d).unsqueeze(0),
            "input_types": torch.tensor(typs, dtype=torch.long, device=d).unsqueeze(0),
            "input_mask": torch.ones(1, len(vals), dtype=torch.long, device=d),
            "query_positions": torch.tensor(
                query_positions, dtype=torch.float32, device=d
            ).unsqueeze(0),
            "query_types": torch.tensor(query_types, dtype=torch.long, device=d).unsqueeze(0),
            "query_mask": torch.ones(1, len(query_positions), dtype=torch.long, device=d),
        }

    # -- public API --

    def predict_single_window(
        self,
        input_sensors: list[str],
        query_positions: list[tuple[float, float, float] | str],
        query_types: list[SensorType | str | int],
        start_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Run a single forward pass over one input window.

        Parameters
        ----------
        input_sensors : list of str
            Sensor IDs whose history feeds the model.
        query_positions : list
            Either ``(x, y, z)`` tuples in millimeters or known sensor IDs.
        query_types : list
            Per-query sensor types as :class:`SensorType`, name string, or int.
        start_idx : int
            Starting row index into ``data_feeder.df`` for the window.

        Returns
        -------
        dict
            Keys ``predictions`` (denormalized), ``positions``, ``types``,
            and ``raw_output`` (model dict including any attention weights).
        """
        pos_arr, typ_arr = self._get_sensor_positions_and_types(query_positions, query_types)
        batch = self._create_model_input(input_sensors, pos_arr, typ_arr, start_idx)
        with torch.no_grad():
            output = self.model(batch)
        denorm = inverse_transform_tensor(
            output["query_values"], batch["query_types"], self.normalizer
        )
        return {
            "predictions": denorm,
            "positions": batch["query_positions"],
            "types": batch["query_types"],
            "raw_output": output,
        }

    def predict(
        self,
        input_sensors: list[str],
        query_positions: list[tuple[float, float, float] | str],
        query_types: list[SensorType | str | int],
        start_time: str | datetime,
        end_time: str | datetime,
        step_mode: str = "non_overlapping",
        step_size: int | None = None,
        return_format: str = "dataframe",
        return_attention: bool = False,
        overlap_strategy: str = "first",
    ) -> pd.DataFrame | dict:
        """Predict over a time range by sliding windows across the dataset.

        Parameters
        ----------
        input_sensors : list of str
            Sensor IDs whose history feeds the model.
        query_positions : list
            Either ``(x, y, z)`` tuples in millimeters or known sensor IDs.
        query_types : list
            Per-query sensor types as :class:`SensorType`, name string, or int.
        start_time, end_time : str or datetime
            Inclusive prediction range; strings are parsed via pandas.
        step_mode : {"non_overlapping", "overlapping"}
            Window stepping policy when ``step_size`` is ``None``.
        step_size : int, optional
            Explicit stride; defaults to ``1`` for overlapping or ``window``.
        return_format : {"dataframe", "dict"}
            Output container.
        return_attention : bool
            If True (and ``return_format="dict"``), include attention weights.
        overlap_strategy : {"first", "last", "mean", "median"}
            How to reconcile duplicates from overlapping windows.

        Returns
        -------
        pandas.DataFrame or dict
            Predictions in the requested format.
        """
        start_dt, end_dt = self._parse_time(start_time), self._parse_time(end_time)
        start_idx = self.data_feeder.df.index.get_indexer([start_dt], method="nearest")[0]
        end_idx = self.data_feeder.df.index.get_indexer([end_dt], method="nearest")[0]

        if step_size is None:
            step_size = 1 if step_mode == "overlapping" else self.window

        all_preds, all_ts, all_attn = [], [], [] if return_attention else None
        cur = start_idx
        while cur + self.window <= end_idx + 1:
            try:
                res = self.predict_single_window(input_sensors, query_positions, query_types, cur)
                all_preds.append(res["predictions"])
                if return_attention:
                    all_attn.append(res["raw_output"].get("attn_weights"))
                all_ts.append(
                    pd.date_range(
                        start=self.data_feeder.df.index[cur], periods=self.window, freq="30min"
                    )
                )
            except ValueError:
                pass
            cur += step_size

        if not all_preds:
            raise ValueError("No predictable data in the given range.")

        if return_format == "dataframe":
            return self._format_predictions_as_dataframe(
                all_preds, all_ts, query_positions, query_types, step_mode, overlap_strategy
            )
        result = self._format_predictions_as_dict(all_preds, all_ts, query_positions, query_types)
        if return_attention:
            result["attn_weights"] = all_attn
        return result

    # -- formatting helpers --

    def _format_predictions_as_dataframe(
        self,
        predictions,
        timestamps,
        query_positions,
        query_types,
        step_mode,
        overlap_strategy="first",
    ):
        rows = []
        for pred_batch, time_idx in zip(predictions, timestamps, strict=False):
            pred_np = pred_batch.squeeze(0).detach().cpu().numpy()
            for qi, (pos, qt) in enumerate(zip(query_positions, query_types, strict=False)):
                if isinstance(pos, str):
                    pi = self.data_feeder.position_dict.get(pos, (np.nan, np.nan, np.nan))
                    pi = (pi[0] * _X_SCALE, pi[1] * _Y_SCALE, pi[2] * _Z_SCALE)
                else:
                    pi = pos
                tn = (
                    qt.name
                    if isinstance(qt, SensorType)
                    else (qt if isinstance(qt, str) else SensorType(qt).name)
                )
                for ti, ts in enumerate(time_idx):
                    rows.append(
                        {
                            "timestamp": ts,
                            "sensor_type": tn,
                            "x": pi[0],
                            "y": pi[1],
                            "z": pi[2],
                            "predicted_value": pred_np[qi, ti],
                            "query_index": qi,
                        }
                    )
        df = pd.DataFrame(rows)
        if step_mode == "overlapping" and len(df) > 0:
            dup_cols = ["timestamp", "sensor_type", "x", "y", "z"]
            if overlap_strategy in ("first", "last"):
                df = df.drop_duplicates(subset=dup_cols, keep=overlap_strategy)
            elif overlap_strategy in ("mean", "median"):
                df = df.groupby(dup_cols, as_index=False).agg(
                    {"predicted_value": overlap_strategy, "query_index": "first"}
                )
            else:
                raise ValueError(f"Unknown overlap_strategy: {overlap_strategy}")
        if len(df) > 0:
            df = df.sort_values(["timestamp", "query_index"]).reset_index(drop=True)
        return df

    def _format_predictions_as_dict(self, predictions, timestamps, query_positions, query_types):
        return {
            "predictions": [p.detach().cpu().numpy() for p in predictions],
            "timestamps": [t.tolist() for t in timestamps],
            "query_info": {"positions": query_positions, "types": query_types},
        }


class IDWPredictor:
    """Inverse Distance Weighting baseline predictor.

    Same interface as :class:`CEiTPredictor` for fair comparison.
    """

    def __init__(self, data_feeder: DataFeeder, normalizer: QuantileNormalizer, window: int = 48):
        self.data_feeder = data_feeder
        self.normalizer = normalizer
        self.window = window

    @staticmethod
    def _parse_time(time_str: str | datetime) -> datetime:
        if isinstance(time_str, str):
            return pd.to_datetime(time_str).to_pydatetime()
        return time_str

    def _get_sensor_positions_and_types(self, query_positions, query_types):
        positions, types = [], []
        for pos in query_positions:
            if isinstance(pos, str):
                if pos not in self.data_feeder.position_dict:
                    raise ValueError(f"Unknown sensor ID: {pos}")
                np_ = self.data_feeder.position_dict[pos]
                positions.append((np_[0] * _X_SCALE, np_[1] * _Y_SCALE, np_[2] * _Z_SCALE))
            else:
                if len(pos) != 3:
                    raise ValueError("Position must be a 3-tuple (x, y, z).")
                positions.append(pos)
        for tv in query_types:
            if isinstance(tv, SensorType):
                types.append(tv.value)
            elif isinstance(tv, str):
                types.append(SensorType[tv].value)
            else:
                types.append(SensorType(tv).value)
        return np.array(positions), np.array(types)

    def _idw_single_window(self, input_sensors, query_positions, query_types, start_idx):
        vals, pos, typs = self.data_feeder.get_sensor_data(start_idx, self.window, input_sensors)
        pos_real = pos.copy()
        pos_real[:, 0] *= _X_SCALE
        pos_real[:, 1] *= _Y_SCALE
        pos_real[:, 2] *= _Z_SCALE
        ok = ~np.isnan(vals).any(axis=1)
        vals, pos_real, typs = vals[ok], pos_real[ok], typs[ok]
        if len(vals) == 0:
            raise ValueError(f"No valid sensor data at index {start_idx}.")

        preds = np.zeros((len(query_positions), self.window))
        for qi, (qp, qt) in enumerate(zip(query_positions, query_types, strict=False)):
            same = typs == qt
            idx_same = np.where(same)[0]
            if len(idx_same) == 0:
                continue
            if len(idx_same) == 1:
                preds[qi] = vals[idx_same[0]]
            else:
                dists = np.linalg.norm(pos_real[idx_same] - qp, axis=1)
                if np.any(dists < 1e-6):
                    preds[qi] = vals[idx_same[np.argmin(dists)]]
                else:
                    w = 1.0 / np.square(dists)
                    w /= w.sum()
                    preds[qi] = np.average(vals[idx_same], axis=0, weights=w)
        return preds

    def predict_single_window(self, input_sensors, query_positions, query_types, start_idx):
        """Run IDW interpolation for one window and return denormalized values.

        Parameters
        ----------
        input_sensors : list of str
            Sensor IDs whose history feeds the interpolation.
        query_positions : list
            Either ``(x, y, z)`` tuples in millimeters or known sensor IDs.
        query_types : list
            Per-query sensor types as :class:`SensorType`, name string, or int.
        start_idx : int
            Starting row index into ``data_feeder.df`` for the window.

        Returns
        -------
        dict
            Keys ``predictions`` (denormalized ndarray), ``positions``, ``types``.
        """
        pos_arr, typ_arr = self._get_sensor_positions_and_types(query_positions, query_types)
        preds = self._idw_single_window(input_sensors, pos_arr, typ_arr, start_idx)
        pt = torch.tensor(preds, dtype=torch.float32)
        tt = torch.tensor(typ_arr, dtype=torch.long)
        denorm = inverse_transform_tensor(pt, tt, self.normalizer).numpy()
        return {"predictions": denorm, "positions": pos_arr, "types": typ_arr}

    def predict(
        self,
        input_sensors,
        query_positions,
        query_types,
        start_time,
        end_time,
        step_mode="non_overlapping",
        step_size=None,
        return_format="dataframe",
    ):
        """Predict over a time range using IDW with sliding windows.

        Parameters
        ----------
        input_sensors : list of str
            Sensor IDs whose history feeds the interpolation.
        query_positions : list
            Either ``(x, y, z)`` tuples in millimeters or known sensor IDs.
        query_types : list
            Per-query sensor types as :class:`SensorType`, name string, or int.
        start_time, end_time : str or datetime
            Inclusive prediction range; strings are parsed via pandas.
        step_mode : {"non_overlapping", "overlapping"}
            Window stepping policy when ``step_size`` is ``None``.
        step_size : int, optional
            Explicit stride; defaults to ``1`` for overlapping or ``window``.
        return_format : {"dataframe", "dict"}
            Output container.

        Returns
        -------
        pandas.DataFrame or dict
            Predictions in the requested format.
        """
        start_dt, end_dt = self._parse_time(start_time), self._parse_time(end_time)
        start_idx = self.data_feeder.df.index.get_indexer([start_dt], method="nearest")[0]
        end_idx = self.data_feeder.df.index.get_indexer([end_dt], method="nearest")[0]
        if step_size is None:
            step_size = 1 if step_mode == "overlapping" else self.window

        all_preds, all_ts = [], []
        cur = start_idx
        while cur + self.window <= end_idx + 1:
            try:
                res = self.predict_single_window(input_sensors, query_positions, query_types, cur)
                all_preds.append(res["predictions"])
                all_ts.append(
                    pd.date_range(
                        start=self.data_feeder.df.index[cur], periods=self.window, freq="30min"
                    )
                )
            except ValueError:
                pass
            cur += step_size

        if not all_preds:
            raise ValueError("No predictable data in the given range.")
        if return_format == "dataframe":
            return self._format_as_dataframe(
                all_preds, all_ts, query_positions, query_types, step_mode
            )
        return {
            "predictions": all_preds,
            "timestamps": [t.tolist() for t in all_ts],
            "query_info": {"positions": query_positions, "types": query_types},
        }

    def _format_as_dataframe(
        self, predictions, timestamps, query_positions, query_types, step_mode
    ):
        rows = []
        for pred, ts in zip(predictions, timestamps, strict=False):
            for qi in range(pred.shape[0]):
                qp, qt = query_positions[qi], query_types[qi]
                if isinstance(qp, str):
                    np_ = self.data_feeder.position_dict.get(qp, (np.nan, np.nan, np.nan))
                    x, y, z = np_[0] * _X_SCALE, np_[1] * _Y_SCALE, np_[2] * _Z_SCALE
                else:
                    x, y, z = qp
                tn = (
                    qt.name
                    if isinstance(qt, SensorType)
                    else (qt if isinstance(qt, str) else SensorType(qt).name)
                )
                for ti, t in enumerate(ts):
                    rows.append(
                        {
                            "timestamp": t,
                            "predicted_value": pred[qi, ti],
                            "sensor_type": tn,
                            "x": x,
                            "y": y,
                            "z": z,
                            "query_index": qi,
                        }
                    )
        df = pd.DataFrame(rows)
        if step_mode == "overlapping":
            df = df.drop_duplicates(subset=["timestamp", "sensor_type", "x", "y", "z"], keep="last")
        return df.sort_values(["query_index", "timestamp"]).reset_index(drop=True)
