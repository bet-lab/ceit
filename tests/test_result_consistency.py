"""Verify RMSE results match paper Table 8 values.

Requires legacy checkpoints to be available (see test_checkpoint_compat.py).
This test runs actual inference on the test set — may take a few minutes on CPU.
"""

import os

import numpy as np
import pytest

from ceit.data import DataFeeder, QuantileNormalizer, SensorType, col_to_type, load_from_data_path
from ceit.model import CEiT
from ceit.optimization import get_sensors_by_type
from ceit.predict import CEiTPredictor, IDWPredictor

# Paths
_CKPT_ROOT = os.environ.get(
    "LEGACY_CHECKPOINT_DIR",
    "outputs/checkpoints",
)
FULL_MODEL = os.path.join(_CKPT_ROOT, "full_ceit", "best_swa_model.pth")
DATA_PATH = os.environ.get("CEIT_DATA_PATH", "dataset/SmartFarmData")

# Paper Table 8 expected RMSE values (same-type, CEiT full model)
EXPECTED_RMSE = {
    SensorType.INT_TEMP: 0.35,  # °C
    SensorType.INT_HUMID: 1.33,  # %RH
    SensorType.INT_CO2: 145.0,  # ppm
    SensorType.INT_AMMONIA: 0.12,  # ppm
}

# Tolerances (absolute)
TOLERANCE = {
    SensorType.INT_TEMP: 0.02,
    SensorType.INT_HUMID: 0.10,
    SensorType.INT_CO2: 3.0,
    SensorType.INT_AMMONIA: 0.02,
}

BROKEN_SENSORS = ["FDS001T03", "FDS001H03"]
TEST_START = "2023-04-21"
TEST_END = "2023-05-14"


def _skip_if_missing(path):
    if not os.path.exists(path):
        pytest.skip(f"Not found: {path}")


@pytest.fixture(scope="module")
def predictors():
    """Load model and create predictors (shared across tests)."""
    _skip_if_missing(FULL_MODEL)
    _skip_if_missing(DATA_PATH)

    df = load_from_data_path(DATA_PATH)
    normalizer = QuantileNormalizer()
    normalizer.fit(df, start_date="2023-01-01", end_date="2023-04-09")

    data_feeder = DataFeeder(data_path=DATA_PATH, normalizer=normalizer)
    model, _ = CEiT.load_model(FULL_MODEL, use_custom_encoder=True, device="cpu")

    predictor = CEiTPredictor(model, normalizer, data_feeder, device="cpu")
    naive = IDWPredictor(data_feeder, normalizer)
    return predictor, naive, data_feeder


def _compute_same_type_rmse(predictor, data_feeder, sensor_type):
    """Leave-one-out same-type RMSE for a sensor type."""
    sensors = get_sensors_by_type(sensor_type)
    rmses = []

    for target in sensors:
        # Same-type inputs + external
        inputs = [
            s
            for s in data_feeder.sensor_ids
            if s != target and s not in BROKEN_SENSORS and col_to_type(s) == sensor_type
        ]
        ext = [s for s in data_feeder.sensor_ids if col_to_type(s).name.startswith("EXT")]
        inputs = inputs + [s for s in ext if s not in inputs]

        pred_df = predictor.predict(
            input_sensors=inputs,
            query_positions=[target],
            query_types=[sensor_type],
            start_time=TEST_START,
            end_time=TEST_END,
            step_mode="non_overlapping",
        )
        gt_df = data_feeder.get_ground_truth(
            query_positions=[target],
            query_types=[sensor_type],
            start_time=TEST_START,
            end_time=TEST_END,
            step_mode="non_overlapping",
        )
        p = pred_df["predicted_value"].values
        g = gt_df["ground_truth_value"].values
        n = min(len(p), len(g))
        rmses.append(float(np.sqrt(np.mean((p[:n] - g[:n]) ** 2))))

    return np.mean(rmses)


@pytest.mark.parametrize(
    "sensor_type",
    [
        SensorType.INT_TEMP,
        SensorType.INT_HUMID,
        SensorType.INT_CO2,
        SensorType.INT_AMMONIA,
    ],
)
def test_same_type_rmse(predictors, sensor_type):
    """Verify same-type RMSE matches paper Table 8 within tolerance."""
    predictor, _, data_feeder = predictors
    rmse = _compute_same_type_rmse(predictor, data_feeder, sensor_type)
    expected = EXPECTED_RMSE[sensor_type]
    tol = TOLERANCE[sensor_type]

    print(f"\n{sensor_type.name}: RMSE={rmse:.4f}, expected={expected:.4f}, tol=±{tol}")
    assert abs(rmse - expected) < tol, (
        f"{sensor_type.name}: RMSE={rmse:.4f} differs from paper value {expected:.4f} "
        f"by {abs(rmse - expected):.4f} (tolerance ±{tol})"
    )
