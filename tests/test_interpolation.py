"""Tests for the dense query grid and the field evaluation that uses it."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ceit.config import Config
from ceit.interpolation import create_prediction_grid, generate_interpolation_grid

ROOT = Path(__file__).resolve().parent.parent
ROOM = np.array([10200, 4450, 3530])


def _co2_positions() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "dataset/SmartFarmData/sensor_positions.csv")
    df = df[df["metrics_identifier"].str.startswith("FDS001C")]
    return df.set_index("metrics_identifier")[["x", "y", "z"]].astype(float)


def test_grid_spans_the_sensor_layout():
    grid = generate_interpolation_grid(_co2_positions().to_numpy(), n=15)

    assert grid.shape == (961, 3)
    assert len(np.unique(grid[:, :2], axis=0)) == 961
    np.testing.assert_allclose(grid.min(axis=0), [1700, 1000, 1800])
    np.testing.assert_allclose(grid.max(axis=0), [8500, 3450, 1900])


def test_grid_does_not_depend_on_point_order():
    points = _co2_positions().to_numpy()
    shuffled = points[np.random.default_rng(0).permutation(9)]

    np.testing.assert_array_equal(
        generate_interpolation_grid(points, n=2), generate_interpolation_grid(shuffled, n=2)
    )


def test_original_points_are_found_in_the_grid():
    points = _co2_positions().to_numpy()
    grid, indices = create_prediction_grid(points, n=2, return_indices=True)

    np.testing.assert_allclose(grid[indices], points)


def test_non_rectangular_layout_is_rejected():
    points = _co2_positions().to_numpy()
    points[0, 0] += 500

    with pytest.raises(ValueError, match="rectangular"):
        generate_interpolation_grid(points)


def test_eval_field_queries_in_millimetres(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)

    normalized = {k: tuple(v) for k, v in (_co2_positions() / ROOM).iterrows()}
    queries = []

    def predict(query_positions, **_):
        queries.append(np.array(query_positions))
        return pd.DataFrame()

    feeder = SimpleNamespace(position_dict=normalized, sensor_ids=list(normalized))
    monkeypatch.setattr(
        evaluate, "_init_predictors", lambda cfg: (SimpleNamespace(predict=predict), None, feeder)
    )
    cfg = Config()
    cfg.eval.output_dir = str(tmp_path)
    evaluate.eval_field(cfg)

    assert len(queries) == 3
    for q in queries:
        np.testing.assert_allclose(q.min(axis=0), [1700, 1000, 1800])
        np.testing.assert_allclose(q.max(axis=0), [8500, 3450, 1900])
