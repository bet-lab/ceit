"""
센서 최적화 실험을 위한 모듈.

양돈농가 최종 실험 설계에 따른 센서 조합 생성, 예측, 평가 기능들을 제공합니다.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from .data import SensorType, col_to_type

if TYPE_CHECKING:
    from .data import DataFeeder
    from .predict import CEiTPredictor, IDWPredictor


@dataclass
class SensorPool:
    """센서 풀 정보를 담는 데이터클래스."""

    temperature: list[str]
    humidity: list[str]
    co2: list[str]
    ammonia: list[str]


def get_sensor_pools() -> SensorPool:
    """각 센서 타입별 사용 가능한 센서 풀을 반환합니다.

    고장난 센서(T03, H03)는 제외됩니다.

    Returns
    -------
        SensorPool: 센서 타입별 센서 ID 리스트
    """
    return SensorPool(
        temperature=[
            "FDS001T01",
            "FDS001T02",
            "FDS001T04",
            "FDS001T05",
            "FDS001T06",
            "FDS001T07",
            "FDS001T08",
            "FDS001T09",
        ],  # T03 제외 (8개)
        humidity=[
            "FDS001H01",
            "FDS001H02",
            "FDS001H04",
            "FDS001H05",
            "FDS001H06",
            "FDS001H07",
            "FDS001H08",
            "FDS001H09",
        ],  # H03 제외 (8개)
        co2=[
            "FDS001C01",
            "FDS001C02",
            "FDS001C03",
            "FDS001C04",
            "FDS001C05",
            "FDS001C06",
            "FDS001C07",
            "FDS001C08",
            "FDS001C09",
        ],  # 모두 정상 (9개)
        ammonia=[
            "FDS010N01",
            "FDS010N02",
            "FDS010N03",
            "FDS010N04",
            "FDS010N05",
            "FDS010N06",
        ],  # 모두 정상 (6개)
    )


def get_sensors_by_type(sensor_type: SensorType) -> list[str]:
    """
    센서 타입에 해당하는 센서 ID 리스트를 반환합니다.

    Args:
        sensor_type: SensorType enum

    Returns
    -------
        List[str]: 센서 ID 리스트
    """
    sensor_pools = get_sensor_pools()

    type_mapping = {
        SensorType.INT_TEMP: sensor_pools.temperature,
        SensorType.INT_HUMID: sensor_pools.humidity,
        SensorType.INT_CO2: sensor_pools.co2,
        SensorType.INT_AMMONIA: sensor_pools.ammonia,
    }

    if sensor_type not in type_mapping:
        raise ValueError(f"Unsupported sensor type: {sensor_type}")

    return type_mapping[sensor_type]


def generate_sensor_combinations(
    sensor_type: SensorType, n_actual: int
) -> list[tuple[list[str], list[str]]]:
    """주어진 센서 타입과 실제 센서 개수에 대해 가능한 조합을 생성합니다.

    모든 가능한 (실제 센서, 가상 센서) 조합을 생성합니다.

    Args:
        sensor_type: 센서 타입 (INT_TEMP, INT_HUMID, INT_CO2, INT_AMMONIA)
        n_actual: 실제 사용할 센서 개수

    Returns
    -------
        List of (actual_sensors, virtual_sensors) tuples
    """
    all_sensors = get_sensors_by_type(sensor_type)
    n_total = len(all_sensors)

    if n_actual >= n_total:
        raise ValueError(f"n_actual ({n_actual}) must be less than total sensors ({n_total})")

    combinations_list = []

    # n_actual개의 센서를 선택하는 모든 조합
    for actual_sensors in combinations(all_sensors, n_actual):
        actual_sensors = list(actual_sensors)
        virtual_sensors = [sensor for sensor in all_sensors if sensor not in actual_sensors]
        combinations_list.append((actual_sensors, virtual_sensors))

    return combinations_list


def get_combination_count(sensor_type: SensorType, n_actual: int) -> int:
    """
    주어진 조건에서 생성될 수 있는 조합의 개수를 반환합니다.

    Args:
        sensor_type: 센서 타입
        n_actual: 실제 사용할 센서 개수

    Returns
    -------
        int: 조합의 개수 (C(n_total, n_actual))
    """
    all_sensors = get_sensors_by_type(sensor_type)
    n_total = len(all_sensors)

    if n_actual >= n_total:
        return 0

    # C(n_total, n_actual) 계산
    from math import factorial

    return factorial(n_total) // (factorial(n_actual) * factorial(n_total - n_actual))


def print_sensor_pools():
    """센서 풀 정보를 출력합니다."""
    sensor_pools = get_sensor_pools()

    print("=== 센서 풀 정보 ===")
    print(f"온도 센서 (INT_TEMP): {len(sensor_pools.temperature)}개")
    print(f"  {sensor_pools.temperature}")
    print()

    print(f"습도 센서 (INT_HUMID): {len(sensor_pools.humidity)}개")
    print(f"  {sensor_pools.humidity}")
    print()

    print(f"CO2 센서 (INT_CO2): {len(sensor_pools.co2)}개")
    print(f"  {sensor_pools.co2}")
    print()

    print(f"암모니아 센서 (INT_AMMONIA): {len(sensor_pools.ammonia)}개")
    print(f"  {sensor_pools.ammonia}")
    print()


def denorm_position(pos: tuple[float, float, float]) -> tuple[float, float, float]:
    """정규화된 위치 좌표를 실제 좌표로 변환합니다.

    노트북의 denorm_position 함수와 동일한 로직입니다.

    Args:
        pos: 정규화된 (x, y, z) 좌표

    Returns
    -------
        실제 물리적 좌표 (x, y, z)
    """
    return (pos[0] * 10200, pos[1] * 4450, pos[2] * 3530)


def run_prediction_experiment(
    actual_sensors: list[str],
    virtual_sensors: list[str],
    start_date: str,
    end_date: str,
    predictor: "CEiTPredictor",
    naive_predictor: "IDWPredictor",
    data_feeder: "DataFeeder",
    exclude_sensor_types: list[SensorType] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    주어진 센서 조합에 대해 예측 실험을 수행합니다.

    Args:
        actual_sensors: 실제 사용할 센서 ID 리스트
        virtual_sensors: 예측할 가상 센서 ID 리스트
        start_date: 실험 시작 날짜 ('YYYY-MM-DD' 형식)
        end_date: 실험 종료 날짜 ('YYYY-MM-DD' 형식, exclusive - 해당 날짜는 포함되지 않음)
        predictor: 모델 예측기
        naive_predictor: 나이브 예측기
        data_feeder: 데이터 피더
        exclude_sensor_types: 입력에서 제외할 센서 타입들 (노트북의 주석 처리된 부분 참고)

    Returns
    -------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        (모델 예측 결과, 나이브 예측 결과, 실제 값)
    """
    # 1. virtual_sensors를 query_positions, query_types로 변환
    query_positions = []
    query_types = []

    for target_sensor in virtual_sensors:
        # data_feeder.position_dict에서 위치 정보 가져와서 변환
        target_position = denorm_position(data_feeder.position_dict[target_sensor])
        query_positions.append(target_position)
        query_types.append(col_to_type(target_sensor))

    # 2. input_sensors = 전체 센서 - virtual_sensors - 제외할 센서 타입들
    input_sensors = []
    for sensor in data_feeder.sensor_ids:
        # virtual_sensors에 포함된 센서는 제외
        if sensor in virtual_sensors:
            continue

        # 제외할 센서 타입에 해당하는 센서는 제외
        if exclude_sensor_types:
            sensor_type = col_to_type(sensor)
            if sensor_type in exclude_sensor_types:
                continue

        input_sensors.append(sensor)

    # 3. 모델 예측 수행
    try:
        model_result = predictor.predict(
            input_sensors=input_sensors,
            query_positions=query_positions,
            query_types=query_types,
            start_time=start_date,
            end_time=end_date,
            # step_mode='overlapping',
            # step_size=1,
            overlap_strategy="median",
        )
        # end_date 00:00:00 시점 제거 (exclusive end)
        model_result = model_result[model_result["timestamp"] < pd.to_datetime(end_date)]
    except Exception as e:
        print(f"모델 예측 실패: {e}")
        model_result = pd.DataFrame()

    # 4. 나이브 예측 수행
    try:
        naive_result = naive_predictor.predict(
            input_sensors=input_sensors,
            query_positions=query_positions,
            query_types=query_types,
            start_time=start_date,
            end_time=end_date,
        )
    except Exception as e:
        print(f"나이브 예측 실패: {e}")
        naive_result = pd.DataFrame()

    # 5. 실제 값 가져오기
    try:
        gt_result = data_feeder.get_ground_truth(
            query_positions=query_positions,
            query_types=query_types,
            start_time=start_date,
            end_time=end_date,
        )
    except Exception as e:
        print(f"실제 값 조회 실패: {e}")
        gt_result = pd.DataFrame()

    return model_result, naive_result, gt_result


def setup_predictors(
    model_path: str | None = None,
    data_path: str | None = None,
    normalizer_start_date: str = "2023-01-01",
    normalizer_end_date: str = "2023-04-09",
) -> tuple["CEiTPredictor", "IDWPredictor", "DataFeeder"]:
    """
    예측기들을 초기화합니다. 노트북의 셀 46835904와 동일한 로직입니다.

    Args:
        model_path: 모델 체크포인트 파일 경로 (None이면 __file__ 기반으로 자동 설정)
        data_path: 데이터셋 경로 (None이면 __file__ 기반으로 자동 설정)
        normalizer_start_date: 정규화기 학습 시작 날짜
        normalizer_end_date: 정규화기 학습 종료 날짜

    Returns
    -------
        Tuple[CEiTPredictor, IDWPredictor, DataFeeder]: 초기화된 예측기들
    """
    from pathlib import Path

    from .data import DataFeeder, QuantileNormalizer, load_from_data_path
    from .model import CEiT
    from .perceiver import PerceiverBaseline
    from .predict import CEiTPredictor, IDWPredictor

    # __file__ 기반으로 기본 경로 설정
    current_file = Path(__file__)
    project_root = (
        current_file.parent.parent.parent
    )  # src/smartfarm/optimization.py -> 프로젝트 루트

    if model_path is None:
        model_path = str(project_root / "outputs" / "checkpoints" / "best_model.pth")

    if data_path is None:
        data_path = str(project_root / "dataset" / "SmartFarmData")

    # 정규화기 설정
    df = load_from_data_path(data_path)
    normalizer = QuantileNormalizer()
    normalizer.fit(df, start_date=normalizer_start_date, end_date=normalizer_end_date)

    # 모델 클래스 탐지 및 로드
    import torch

    checkpoint = torch.load(model_path, map_location="cpu")
    model_class = checkpoint.get("model_class", "CEiT")

    if model_class == "PerceiverBaseline":
        model, _metadata = PerceiverBaseline.load_model(model_path)
    else:
        model, _metadata = CEiT.load_model(model_path, use_custom_encoder=True)

    # 데이터 피더 설정
    data_feeder = DataFeeder(
        data_path=data_path,
        normalizer=normalizer,
    )

    # 예측기들 초기화
    predictor = CEiTPredictor(model, normalizer, data_feeder)
    naive_predictor = IDWPredictor(data_feeder, normalizer)

    return predictor, naive_predictor, data_feeder


@dataclass
class MetricResult:
    """센서 조합에 대한 성능 지표 결과."""

    # 개별 센서 메트릭
    sensor_metrics: dict[str, dict] = field(default_factory=dict)
    # {sensor_id: {'mae': float, 'rmse': float, 'coverage': float, 'cmae': float, 'risk_score': float}}

    # 통합 메트릭 (단순 평균)
    combined_mae: float = 0.0
    combined_rmse: float = 0.0
    combined_coverage: float = 0.0
    combined_cmae: float = 0.0
    combined_risk_score: float = 0.0

    # 보조 정보 (naive 비교용)
    naive_mae: float = 0.0
    naive_rmse: float = 0.0
    naive_coverage: float = 0.0


@dataclass
class ExperimentResult:
    """
    개별 실험 결과를 저장하는 클래스.

    용도:
    1. 실험 결과를 구조화하여 저장
    2. 시계열 데이터 선택적 저장/로드
    3. 실험 재현을 위한 설정 보존
    4. JSON/Pickle 형식으로 전체 결과 저장
    """

    # 실험 식별 정보
    experiment_id: str
    sensor_type: SensorType
    actual_sensors: list[str]
    virtual_sensors: list[str]

    # 메트릭 결과
    metrics: MetricResult
    naive_metrics: MetricResult | None = None

    # 시계열 데이터 (선택적 저장)
    predictions: pd.DataFrame | None = None
    naive_predictions: pd.DataFrame | None = None
    ground_truth: pd.DataFrame | None = None

    # 실험 설정 (재실행용)
    experiment_config: dict = field(default_factory=dict)
    # {'start_date', 'end_date', 'exclude_sensor_types', 'timestamp', 'duration_seconds'}

    def to_dict(self, include_timeseries: bool = False) -> dict:
        """결과를 딕셔너리로 변환 (JSON 저장용)."""
        result = {
            "experiment_id": self.experiment_id,
            "sensor_type": self.sensor_type.name,
            "actual_sensors": self.actual_sensors,
            "virtual_sensors": self.virtual_sensors,
            "metrics": {
                "combined_mae": self.metrics.combined_mae,
                "combined_rmse": self.metrics.combined_rmse,
                "combined_coverage": self.metrics.combined_coverage,
                "combined_cmae": self.metrics.combined_cmae,
                "combined_risk_score": self.metrics.combined_risk_score,
                "sensor_metrics": self.metrics.sensor_metrics,
                "naive_mae": self.metrics.naive_mae,
                "naive_rmse": self.metrics.naive_rmse,
                "naive_coverage": self.metrics.naive_coverage,
            },
            "experiment_config": self.experiment_config,
        }

        if include_timeseries and self.predictions is not None:
            result["predictions_shape"] = self.predictions.shape
            result["has_timeseries"] = True
        else:
            result["has_timeseries"] = False

        return result

    def save_to_json(self, filepath: str, include_timeseries: bool = False):
        """JSON 형식으로 저장."""
        import json
        from pathlib import Path

        data = self.to_dict(include_timeseries)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        # 시계열 데이터는 별도 CSV로 저장
        if include_timeseries and self.predictions is not None:
            base_path = filepath.replace(".json", "")
            self.save_timeseries(base_path)

    def save_to_pickle(self, filepath: str):
        """Pickle 형식으로 전체 객체 저장 (시계열 포함)."""
        import pickle
        from pathlib import Path

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_from_pickle(cls, filepath: str) -> "ExperimentResult":
        """Pickle 파일에서 로드."""
        import pickle

        with open(filepath, "rb") as f:
            return pickle.load(f)

    def save_timeseries(self, base_path: str):
        """시계열 데이터를 별도 CSV 파일로 저장."""
        from pathlib import Path

        Path(base_path).mkdir(parents=True, exist_ok=True)

        if self.predictions is not None:
            self.predictions.to_csv(f"{base_path}/predictions.csv", index=False)
        if self.naive_predictions is not None:
            self.naive_predictions.to_csv(f"{base_path}/naive.csv", index=False)
        if self.ground_truth is not None:
            self.ground_truth.to_csv(f"{base_path}/ground_truth.csv", index=False)

    def load_timeseries(self, base_path: str):
        """저장된 시계열 데이터 로드."""
        import os

        pred_path = f"{base_path}/predictions.csv"
        naive_path = f"{base_path}/naive.csv"
        gt_path = f"{base_path}/ground_truth.csv"

        if os.path.exists(pred_path):
            self.predictions = pd.read_csv(pred_path)
            self.predictions["timestamp"] = pd.to_datetime(self.predictions["timestamp"])
        if os.path.exists(naive_path):
            self.naive_predictions = pd.read_csv(naive_path)
            self.naive_predictions["timestamp"] = pd.to_datetime(
                self.naive_predictions["timestamp"]
            )
        if os.path.exists(gt_path):
            self.ground_truth = pd.read_csv(gt_path)
            self.ground_truth["timestamp"] = pd.to_datetime(self.ground_truth["timestamp"])

    def clear_timeseries(self):
        """메모리 절약을 위해 시계열 데이터 제거."""
        self.predictions = None
        self.naive_predictions = None
        self.ground_truth = None


def apply_rolling_to_timeseries(
    df: pd.DataFrame, rolling_window: int | None, value_column: str
) -> pd.DataFrame:
    """
    시계열 데이터에 rolling window를 적용합니다.

    Args:
        df: 시계열 데이터프레임
        rolling_window: 윈도우 크기 (None이거나 1 이하면 적용 안함)
        value_column: 평활화할 컬럼명 ('predicted_value' 또는 'ground_truth_value')

    Returns
    -------
        Rolling window가 적용된 데이터프레임 (복사본)
    """
    if df is None or df.empty or rolling_window is None or rolling_window <= 1:
        return df

    df_smoothed = df.copy()

    # 원본 dtype 저장
    original_dtype = df_smoothed[value_column].dtype

    # query_index별로 rolling 적용
    if "query_index" in df.columns:
        for idx in df["query_index"].unique():
            mask = df_smoothed["query_index"] == idx
            smoothed_values = (
                df_smoothed.loc[mask, value_column]
                .rolling(window=rolling_window, min_periods=1)
                .mean()
                .astype(original_dtype)
            )
            df_smoothed.loc[mask, value_column] = smoothed_values
    else:
        # query_index가 없으면 전체에 적용
        df_smoothed[value_column] = (
            df_smoothed[value_column]
            .rolling(window=rolling_window, min_periods=1)
            .mean()
            .astype(original_dtype)  # 원본 dtype으로 변환
        )

    return df_smoothed


def get_tolerance_by_type(sensor_type: SensorType) -> float:
    """
    센서 타입별 허용 오차(ε) 반환.

    Args:
        sensor_type: 센서 타입

    Returns
    -------
        허용 오차 값
    """
    tolerance_map = {
        SensorType.INT_TEMP: 0.5,  # ±0.5°C
        SensorType.INT_HUMID: 3.0,  # ±3%
        SensorType.INT_CO2: 200.0,  # ±200ppm
        SensorType.INT_AMMONIA: 0.1,
    }
    return tolerance_map.get(sensor_type, 0.0)


def get_risk_intervals_by_type(sensor_type: SensorType) -> list[tuple[float, float, float]]:
    """
    센서 타입별 리스크 구간과 가중치 반환.

    Args:
        sensor_type: 센서 타입

    Returns
    -------
        [(min_error, max_error, weight), ...] 형태의 리스크 구간
    """
    risk_map = {
        SensorType.INT_TEMP: [
            (0, 0.5, 0),  # 우수
            (0.5, 1.0, 1),  # 양호
            (1.0, 2.0, 5),  # 주의
            (2.0, float("inf"), 10),  # 위험
        ],
        SensorType.INT_HUMID: [
            (0, 3, 0),  # 우수
            (3, 5, 1),  # 양호
            (5, 10, 5),  # 주의
            (10, float("inf"), 10),  # 위험
        ],
        SensorType.INT_CO2: [
            (0, 50, 0),  # 우수
            (50, 100, 1),  # 양호
            (100, 200, 5),  # 주의
            (200, float("inf"), 10),  # 위험
        ],
        SensorType.INT_AMMONIA: [
            (0, 2, 0),  # 우수
            (2, 5, 1),  # 양호
            (5, 10, 5),  # 주의
            (10, float("inf"), 10),  # 위험
        ],
    }
    return risk_map.get(sensor_type, [(0, float("inf"), 0)])


def calculate_metrics(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    virtual_sensors: list[str],
    sensor_type: SensorType,
    rolling_window: int | None = None,
) -> MetricResult:
    """
    예측 결과와 실제 값을 비교하여 성능 지표 계산.

    메트릭 계산 시에만 rolling window를 적용하며, 시계열 데이터 자체는
    별도로 apply_rolling_to_timeseries()를 통해 평활화합니다.

    Args:
        predictions: 예측 결과 DataFrame
        ground_truth: 실제 값 DataFrame
        virtual_sensors: 가상 센서 ID 리스트
        sensor_type: 센서 타입
        rolling_window: 롤링 윈도우 크기 (센서 플럭츄에이션이 심한 경우 사용)

    Returns
    -------
        MetricResult 객체
    """
    result = MetricResult()

    # 허용 오차와 리스크 구간 가져오기
    tolerance = get_tolerance_by_type(sensor_type)
    risk_intervals = get_risk_intervals_by_type(sensor_type)

    # 각 가상 센서별로 메트릭 계산
    for idx, sensor_id in enumerate(virtual_sensors):
        # 해당 센서의 예측값과 실제값 추출
        if "query_index" in predictions.columns:
            pred_sensor = predictions[predictions["query_index"] == idx]["predicted_value"].values
        else:
            continue

        if "query_index" in ground_truth.columns:
            gt_sensor = ground_truth[ground_truth["query_index"] == idx][
                "ground_truth_value"
            ].values
        else:
            continue

        # 길이 맞추기 (짧은 쪽에 맞춤)
        min_len = min(len(pred_sensor), len(gt_sensor))
        pred_sensor = pred_sensor[:min_len]
        gt_sensor = gt_sensor[:min_len]

        if len(pred_sensor) == 0:
            continue

        # 롤링 윈도우 적용 (선택적)
        if rolling_window is not None and rolling_window > 1:
            # pandas Series로 변환하여 rolling 적용
            pred_series = (
                pd.Series(pred_sensor).rolling(window=rolling_window, min_periods=1).mean()
            )
            gt_series = pd.Series(gt_sensor).rolling(window=rolling_window, min_periods=1).mean()
            pred_sensor = pred_series.values
            gt_sensor = gt_series.values

        # 오차 계산
        errors = np.abs(pred_sensor - gt_sensor)

        # MAE
        mae = np.mean(errors)

        # RMSE
        rmse = np.sqrt(np.mean((pred_sensor - gt_sensor) ** 2))

        # Coverage@ε
        coverage = np.sum(errors <= tolerance) / len(errors) * 100

        # CMAE (Conditional MAE - 허용 범위를 벗어난 경우만)
        out_of_tolerance = errors[errors > tolerance]
        cmae = np.mean(out_of_tolerance) if len(out_of_tolerance) > 0 else 0.0

        # Risk Score
        risk_score = 0.0
        for min_err, max_err, weight in risk_intervals:
            count = np.sum((errors >= min_err) & (errors < max_err))
            risk_score += (count / len(errors)) * weight

        # 센서별 메트릭 저장
        result.sensor_metrics[sensor_id] = {
            "mae": mae,
            "rmse": rmse,
            "coverage": coverage,
            "cmae": cmae,
            "risk_score": risk_score,
        }

    # 통합 메트릭 계산 (단순 평균)
    if result.sensor_metrics:
        metrics_list = list(result.sensor_metrics.values())
        result.combined_mae = np.mean([m["mae"] for m in metrics_list])
        result.combined_rmse = np.mean([m["rmse"] for m in metrics_list])
        result.combined_coverage = np.mean([m["coverage"] for m in metrics_list])
        result.combined_cmae = np.mean([m["cmae"] for m in metrics_list])
        result.combined_risk_score = np.mean([m["risk_score"] for m in metrics_list])

    return result


def calculate_metrics_with_naive(
    model_predictions: pd.DataFrame,
    naive_predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    virtual_sensors: list[str],
    sensor_type: SensorType,
    rolling_window: int | None = None,
) -> tuple[MetricResult, MetricResult]:
    """
    모델과 나이브 예측 모두에 대해 메트릭 계산.

    Args:
        model_predictions: 모델 예측 결과
        naive_predictions: 나이브 예측 결과
        ground_truth: 실제 값
        virtual_sensors: 가상 센서 ID 리스트
        sensor_type: 센서 타입
        rolling_window: 롤링 윈도우 크기 (센서 플럭츄에이션이 심한 경우 사용)

    Returns
    -------
        (model_metrics, naive_metrics) 튜플
    """
    # 모델 메트릭 계산
    model_metrics = calculate_metrics(
        model_predictions, ground_truth, virtual_sensors, sensor_type, rolling_window
    )

    # 나이브 메트릭 계산
    naive_metrics = calculate_metrics(
        naive_predictions, ground_truth, virtual_sensors, sensor_type, rolling_window
    )

    # 모델 메트릭에 나이브 정보 추가 (참고용)
    model_metrics.naive_mae = naive_metrics.combined_mae
    model_metrics.naive_rmse = naive_metrics.combined_rmse
    model_metrics.naive_coverage = naive_metrics.combined_coverage

    return model_metrics, naive_metrics


def reproduce_experiment(
    result: ExperimentResult,
    include_timeseries: bool = True,
    predictor: Optional["CEiTPredictor"] = None,
    naive_predictor: Optional["IDWPredictor"] = None,
    data_feeder: Optional["DataFeeder"] = None,
    rolling_window: int | None = None,
) -> ExperimentResult:
    """
    저장된 실험 설정으로 실험을 재실행.

    Args:
        result: 재실행할 실험 결과 객체
        include_timeseries: 시계열 데이터 포함 여부
        predictor: 모델 예측기 (None이면 새로 생성)
        naive_predictor: 나이브 예측기 (None이면 새로 생성)
        data_feeder: 데이터 피더 (None이면 새로 생성)
        rolling_window: 롤링 윈도우 크기 (None이면 원래 실험의 설정 사용)

    Returns
    -------
        새로운 ExperimentResult 객체
    """
    # 예측기가 없으면 생성
    if predictor is None or naive_predictor is None or data_feeder is None:
        predictor, naive_predictor, data_feeder = setup_predictors()

    # 실험 설정 추출
    config = result.experiment_config
    start_date = config.get("start_date", "2023-05-01")
    end_date = config.get("end_date", "2023-05-02")
    exclude_types = config.get("exclude_sensor_types", [])

    # rolling_window가 None이면 원래 실험의 설정 사용
    if rolling_window is None:
        rolling_window = config.get("rolling_window", None)

    # 실험 재실행
    import time

    start_time = time.time()

    model_pred, naive_pred, gt = run_prediction_experiment(
        actual_sensors=result.actual_sensors,
        virtual_sensors=result.virtual_sensors,
        start_date=start_date,
        end_date=end_date,
        predictor=predictor,
        naive_predictor=naive_predictor,
        data_feeder=data_feeder,
        exclude_sensor_types=exclude_types,
    )

    # 메트릭 재계산 (원본 데이터로 계산 후 rolling window 적용)
    model_metrics, naive_metrics = calculate_metrics_with_naive(
        model_pred, naive_pred, gt, result.virtual_sensors, result.sensor_type, rolling_window
    )

    # 시계열에 rolling window 적용 (include_timeseries가 True인 경우에만)
    # 시각화 및 분석을 위해 smoothed 버전으로 저장
    if include_timeseries:
        model_pred_smoothed = apply_rolling_to_timeseries(
            model_pred, rolling_window, "predicted_value"
        )
        naive_pred_smoothed = apply_rolling_to_timeseries(
            naive_pred, rolling_window, "predicted_value"
        )
        gt_smoothed = apply_rolling_to_timeseries(gt, rolling_window, "ground_truth_value")
    else:
        model_pred_smoothed = None
        naive_pred_smoothed = None
        gt_smoothed = None

    # 새 결과 객체 생성
    new_result = ExperimentResult(
        experiment_id=f"{result.experiment_id}_reproduced",
        sensor_type=result.sensor_type,
        actual_sensors=result.actual_sensors,
        virtual_sensors=result.virtual_sensors,
        metrics=model_metrics,
        naive_metrics=naive_metrics,
        predictions=model_pred_smoothed,
        naive_predictions=naive_pred_smoothed,
        ground_truth=gt_smoothed,
        experiment_config={
            **config,
            "reproduced_at": pd.Timestamp.now().isoformat(),
            "duration_seconds": time.time() - start_time,
        },
    )

    return new_result


def run_sensor_type_experiments(
    sensor_type: SensorType,
    n_actual_list: list[int] | None = None,
    start_date: str = "2023-05-01",
    end_date: str = "2023-05-03",  # 테스트용 짧은 기간
    exclude_sensor_types: list[SensorType] | None = None,
    max_combinations: int | None = None,
    save_timeseries_top_n: int = 0,
    output_dir: str = "./experiment_results",
    verbose: bool = True,
    rolling_window: int | None = None,
    checkpoint_path: str | None = None,
) -> list[ExperimentResult]:
    """
    특정 센서 타입에 대해 전체 실험 수행.

    Args:
        sensor_type: 실험할 센서 타입
        n_actual_list: 실제 센서 개수 리스트 (None이면 1부터 N-1까지)
        start_date: 실험 시작 날짜
        end_date: 실험 종료 날짜 (5월 전체는 '2023-06-01' 사용)
        exclude_sensor_types: 제외할 센서 타입들
        max_combinations: 각 n_actual당 최대 조합 수
        save_timeseries_top_n: 상위 N개 결과의 시계열 저장
        output_dir: 결과 저장 디렉토리
        verbose: 진행 상황 출력 여부
        rolling_window: 롤링 윈도우 크기 (암모니아 등 플럭츄에이션이 심한 센서용)
        checkpoint_path: 사용할 모델 체크포인트 파일 경로 (None이면 기본 경로 사용)

    Returns
    -------
        모든 실험 결과 리스트
    """
    import time
    from pathlib import Path

    from tqdm import tqdm

    # 예측기 초기화
    if verbose:
        print("예측기 초기화 중...")
    predictor, naive_predictor, data_feeder = setup_predictors(model_path=checkpoint_path)

    # 센서 풀 가져오기
    all_sensors = get_sensors_by_type(sensor_type)
    n_total = len(all_sensors)

    if n_actual_list is None:
        n_actual_list = list(range(1, n_total))

    # 결과 저장 리스트
    all_results = []

    # 출력 디렉토리 생성
    output_path = Path(output_dir) / sensor_type.name
    output_path.mkdir(parents=True, exist_ok=True)

    # 전체 실험 수 계산
    total_experiments = 0
    for n_actual in n_actual_list:
        count = get_combination_count(sensor_type, n_actual)
        if max_combinations:
            count = min(count, max_combinations)
        total_experiments += count

    if verbose:
        print(f"\n=== {sensor_type.name} 센서 실험 ===")
        print(f"전체 센서: {n_total}개")
        print(f"실험할 n_actual: {n_actual_list}")
        print(f"총 실험 수: {total_experiments}개")
        print(f"기간: {start_date} ~ {end_date}")
        if rolling_window:
            print(f"롤링 윈도우: {rolling_window} (플럭츄에이션 평활화)")
        print()

    # 진행 바 생성
    pbar = tqdm(total=total_experiments, desc="실험 진행") if verbose else None

    # 각 n_actual에 대해 실험
    for n_actual in n_actual_list:
        combinations = generate_sensor_combinations(sensor_type, n_actual)

        if max_combinations and len(combinations) > max_combinations:
            # 랜덤 샘플링
            import random

            combinations = random.sample(combinations, max_combinations)

        for i, (actual_sensors, virtual_sensors) in enumerate(combinations):
            experiment_id = f"{sensor_type.name}_n{n_actual}_c{i:03d}"

            # 실험 실행
            start_time = time.time()
            try:
                model_pred, naive_pred, gt = run_prediction_experiment(
                    actual_sensors=actual_sensors,
                    virtual_sensors=virtual_sensors,
                    start_date=start_date,
                    end_date=end_date,
                    predictor=predictor,
                    naive_predictor=naive_predictor,
                    data_feeder=data_feeder,
                    exclude_sensor_types=exclude_sensor_types,
                )

                # 메트릭 계산 (원본 데이터로 계산 후 rolling window 적용)
                model_metrics, naive_metrics = calculate_metrics_with_naive(
                    model_pred, naive_pred, gt, virtual_sensors, sensor_type, rolling_window
                )

                # 시계열에 rolling window 적용 (저장 및 시각화용)
                # 메트릭과 별도로 시계열 데이터도 smoothing하여 저장
                model_pred_smoothed = apply_rolling_to_timeseries(
                    model_pred, rolling_window, "predicted_value"
                )
                naive_pred_smoothed = apply_rolling_to_timeseries(
                    naive_pred, rolling_window, "predicted_value"
                )
                gt_smoothed = apply_rolling_to_timeseries(gt, rolling_window, "ground_truth_value")

                # 결과 객체 생성
                result = ExperimentResult(
                    experiment_id=experiment_id,
                    sensor_type=sensor_type,
                    actual_sensors=actual_sensors,
                    virtual_sensors=virtual_sensors,
                    metrics=model_metrics,
                    naive_metrics=naive_metrics,
                    predictions=model_pred_smoothed,
                    naive_predictions=naive_pred_smoothed,
                    ground_truth=gt_smoothed,
                    experiment_config={
                        "start_date": start_date,
                        "end_date": end_date,
                        "exclude_sensor_types": [t.name for t in exclude_sensor_types]
                        if exclude_sensor_types
                        else [],
                        "timestamp": pd.Timestamp.now().isoformat(),
                        "duration_seconds": time.time() - start_time,
                        "n_actual": n_actual,
                        "n_virtual": len(virtual_sensors),
                        "rolling_window": rolling_window,
                    },
                )

                all_results.append(result)

            except Exception as e:
                if verbose:
                    print(f"\n❌ 실험 {experiment_id} 실패: {e}")
                continue

            if pbar:
                pbar.update(1)
                pbar.set_postfix(
                    {
                        "MAE": f"{model_metrics.combined_mae:.1f}",
                        "Coverage": f"{model_metrics.combined_coverage:.1f}%",
                    }
                )

    if pbar:
        pbar.close()

    # 결과 정렬 (Coverage 기준)
    all_results.sort(key=lambda x: x.metrics.combined_coverage, reverse=True)

    # 상위 N개 시계열 저장
    if save_timeseries_top_n > 0:
        if verbose:
            print(f"\n상위 {save_timeseries_top_n}개 시계열 저장 중...")

        for i, result in enumerate(all_results[:save_timeseries_top_n]):
            result_dir = output_path / f"top_{i + 1:02d}_{result.experiment_id}"
            result.save_timeseries(str(result_dir))
            result.save_to_json(str(result_dir / "result.json"), include_timeseries=True)

    # 나머지는 시계열 제거하고 저장
    summary_results = []
    for result in all_results:
        # 메모리 절약을 위해 시계열 제거
        result_copy = ExperimentResult(
            experiment_id=result.experiment_id,
            sensor_type=result.sensor_type,
            actual_sensors=result.actual_sensors,
            virtual_sensors=result.virtual_sensors,
            metrics=result.metrics,
            naive_metrics=result.naive_metrics,
            predictions=None,
            naive_predictions=None,
            ground_truth=None,
            experiment_config=result.experiment_config,
        )
        summary_results.append(result_copy.to_dict())

    # 전체 요약 저장
    import json

    with open(output_path / "summary.json", "w") as f:
        json.dump(
            {
                "sensor_type": sensor_type.name,
                "n_experiments": len(all_results),
                "date_range": f"{start_date} ~ {end_date}",
                "best_coverage": all_results[0].metrics.combined_coverage if all_results else 0,
                "best_mae": min(r.metrics.combined_mae for r in all_results) if all_results else 0,
                "results": summary_results,
            },
            f,
            indent=2,
        )

    if verbose:
        print("\n✅ 실험 완료!")
        print(f"총 {len(all_results)}개 실험 수행")
        print(f"결과 저장: {output_path}")
        if all_results:
            print(f"최고 Coverage: {all_results[0].metrics.combined_coverage:.1f}%")
            print(f"최저 MAE: {min(r.metrics.combined_mae for r in all_results):.2f}")

    return all_results


@dataclass
class OptimalConfiguration:
    """최적 센서 구성 결과."""

    sensor_type: SensorType
    recommendations: dict[str, dict] = field(default_factory=dict)
    # {'basic': {...}, 'standard': {...}, 'premium': {...}}

    knee_point: dict | None = None
    # {'n_sensors': int, 'coverage': float, 'mae': float, 'cost_efficiency': float}

    performance_curve: list[dict] = field(default_factory=list)
    # [{'n_sensors': int, 'best_coverage': float, 'avg_coverage': float, 'best_mae': float, ...}]

    cost_benefit_analysis: dict = field(default_factory=dict)
    # {'roi_curve': [...], 'diminishing_returns_point': {...}}


def analyze_performance_curve(results: list[ExperimentResult]) -> list[dict]:
    """
    센서 개수별 성능 곡선 분석.

    Args:
        results: 실험 결과 리스트

    Returns
    -------
        센서 개수별 성능 통계
    """
    # 센서 개수별 그룹화
    by_n_sensors = {}
    for result in results:
        n_actual = result.experiment_config.get("n_actual", len(result.actual_sensors))
        if n_actual not in by_n_sensors:
            by_n_sensors[n_actual] = []
        by_n_sensors[n_actual].append(result)

    # 각 센서 개수별 통계 계산
    performance_data = []
    for n_sensors in sorted(by_n_sensors.keys()):
        group_results = by_n_sensors[n_sensors]

        coverages = [r.metrics.combined_coverage for r in group_results]
        maes = [r.metrics.combined_mae for r in group_results]
        risk_scores = [r.metrics.combined_risk_score for r in group_results]

        stats = {
            "n_sensors": n_sensors,
            "n_combinations": len(group_results),
            "best_coverage": max(coverages),
            "avg_coverage": np.mean(coverages),
            "std_coverage": np.std(coverages),
            "best_mae": min(maes),
            "avg_mae": np.mean(maes),
            "std_mae": np.std(maes),
            "best_risk": min(risk_scores),
            "avg_risk": np.mean(risk_scores),
            "improvement_rate": 0.0,  # 다음 단계에서 계산
        }
        performance_data.append(stats)

    # 개선율 계산 (이전 단계 대비)
    for i in range(1, len(performance_data)):
        prev_coverage = performance_data[i - 1]["best_coverage"]
        curr_coverage = performance_data[i]["best_coverage"]
        improvement = (curr_coverage - prev_coverage) / prev_coverage * 100
        performance_data[i]["improvement_rate"] = improvement

    return performance_data


def find_knee_point(performance_data: list[dict], metric: str = "best_coverage") -> dict | None:
    """
    성능 곡선에서 knee point (성능 수렴 지점) 찾기.

    Args:
        performance_data: analyze_performance_curve의 결과
        metric: 분석할 메트릭 ('best_coverage', 'avg_coverage' 등)

    Returns
    -------
        knee point 정보
    """
    if len(performance_data) < 3:
        return None

    # 성능 값들 추출
    n_sensors = [d["n_sensors"] for d in performance_data]
    values = [d[metric] for d in performance_data]

    # 정규화 (0-1 범위)
    values_norm = np.array(values)
    values_norm = (values_norm - min(values_norm)) / (max(values_norm) - min(values_norm))
    n_sensors_norm = np.array(n_sensors)
    n_sensors_norm = (n_sensors_norm - min(n_sensors_norm)) / (
        max(n_sensors_norm) - min(n_sensors_norm)
    )

    # 각 점에서 직선(시작점-끝점)까지의 거리 계산
    distances = []
    for i in range(len(values_norm)):
        # 시작점: (0, values_norm[0]), 끝점: (1, values_norm[-1])
        # 현재점: (n_sensors_norm[i], values_norm[i])

        # 직선의 방정식: y = mx + b
        # m = (y2-y1)/(x2-x1), b = y1
        m = values_norm[-1] - values_norm[0]  # x2-x1 = 1
        b = values_norm[0]

        # 점 (x0, y0)에서 직선 mx - y + b = 0까지의 거리
        x0, y0 = n_sensors_norm[i], values_norm[i]
        distance = abs(m * x0 - y0 + b) / np.sqrt(m**2 + 1)
        distances.append(distance)

    # 거리가 최대인 점이 knee point
    knee_idx = np.argmax(distances)

    return {
        "n_sensors": n_sensors[knee_idx],
        "coverage": values[knee_idx],
        "distance_score": distances[knee_idx],
        "cost_efficiency": values[knee_idx] / n_sensors[knee_idx],  # 센서 개당 성능
        "improvement_rate": performance_data[knee_idx]["improvement_rate"],
    }


def calculate_roi_curve(performance_data: list[dict], cost_per_sensor: float = 1.0) -> list[dict]:
    """
    투자 수익률(ROI) 곡선 계산.

    Args:
        performance_data: 성능 데이터
        cost_per_sensor: 센서당 비용 (상대적 단위)

    Returns
    -------
        ROI 곡선 데이터
    """
    roi_data = []

    for i, data in enumerate(performance_data):
        n_sensors = data["n_sensors"]
        coverage = data["best_coverage"]
        cost = n_sensors * cost_per_sensor

        # ROI = (성능 / 비용) * 100
        roi = (coverage / cost) if cost > 0 else 0

        # 한계 효용 (marginal utility)
        if i > 0:
            prev_coverage = performance_data[i - 1]["best_coverage"]
            prev_cost = performance_data[i - 1]["n_sensors"] * cost_per_sensor
            marginal_benefit = coverage - prev_coverage
            marginal_cost = cost - prev_cost
            marginal_roi = (marginal_benefit / marginal_cost) if marginal_cost > 0 else 0
        else:
            marginal_roi = roi

        roi_data.append(
            {
                "n_sensors": n_sensors,
                "total_cost": cost,
                "coverage": coverage,
                "roi": roi,
                "marginal_roi": marginal_roi,
                "cost_per_coverage": cost / coverage if coverage > 0 else float("inf"),
            }
        )

    return roi_data


def generate_recommendations(
    performance_data: list[dict],
    knee_point: dict | None,
    roi_data: list[dict],
    coverage_thresholds: dict[str, float] | None = None,
) -> dict[str, dict]:
    """
    단계별 센서 설치 권장사항 생성.

    Args:
        performance_data: 성능 분석 데이터
        knee_point: 성능 수렴점
        roi_data: ROI 분석 데이터
        coverage_thresholds: 커버리지 임계값 {'basic': 80, 'standard': 90, 'premium': 95}

    Returns
    -------
        단계별 권장사항
    """
    if coverage_thresholds is None:
        coverage_thresholds = {"basic": 80.0, "standard": 90.0, "premium": 95.0}

    recommendations = {}

    # 각 레벨별 최소 센서 구성 찾기
    for level, target_coverage in coverage_thresholds.items():
        best_config = None
        min_sensors = float("inf")

        for data in performance_data:
            if data["best_coverage"] >= target_coverage and data["n_sensors"] < min_sensors:
                min_sensors = data["n_sensors"]
                best_config = data

        if best_config:
            # 해당 ROI 데이터 찾기
            roi_info = next((r for r in roi_data if r["n_sensors"] == best_config["n_sensors"]), {})

            recommendations[level] = {
                "target_coverage": target_coverage,
                "recommended_sensors": best_config["n_sensors"],
                "achieved_coverage": best_config["best_coverage"],
                "expected_mae": best_config["best_mae"],
                "cost_efficiency": roi_info.get("roi", 0),
                "description": f"Coverage@ε ≥ {target_coverage}%를 달성하는 최소 구성",
            }
        else:
            recommendations[level] = {
                "target_coverage": target_coverage,
                "recommended_sensors": None,
                "achieved_coverage": 0,
                "expected_mae": float("inf"),
                "cost_efficiency": 0,
                "description": f"Coverage@ε {target_coverage}% 달성 불가",
            }

    # Knee point 기반 권장사항 추가
    if knee_point:
        recommendations["optimal"] = {
            "target_coverage": knee_point["coverage"],
            "recommended_sensors": knee_point["n_sensors"],
            "achieved_coverage": knee_point["coverage"],
            "cost_efficiency": knee_point["cost_efficiency"],
            "description": "비용 대비 효과가 최적인 구성 (knee point)",
        }

    return recommendations


def find_optimal_sensor_configuration(
    results: list[ExperimentResult],
    coverage_thresholds: dict[str, float] | None = None,
    cost_per_sensor: float = 1.0,
    verbose: bool = True,
) -> OptimalConfiguration:
    """
    실험 결과에서 최적 센서 구성 찾기.

    Args:
        results: 전체 실험 결과
        coverage_thresholds: 레벨별 커버리지 목표
        cost_per_sensor: 센서당 비용
        verbose: 상세 출력 여부

    Returns
    -------
        OptimalConfiguration 객체
    """
    if not results:
        raise ValueError("실험 결과가 비어있습니다.")

    sensor_type = results[0].sensor_type

    if verbose:
        print(f"\n=== {sensor_type.name} 센서 최적 구성 분석 ===")

    # 1. 성능 곡선 분석
    performance_data = analyze_performance_curve(results)

    if verbose:
        print("\n📊 센서 개수별 성능 분석:")
        print("센서수\t조합수\t최고Coverage\t평균Coverage\t개선율")
        for data in performance_data:
            print(
                f"{data['n_sensors']}\t{data['n_combinations']}\t"
                f"{data['best_coverage']:.1f}%\t{data['avg_coverage']:.1f}%\t"
                f"{data['improvement_rate']:+.1f}%"
            )

    # 2. Knee point 찾기
    knee_point = find_knee_point(performance_data, "best_coverage")

    if verbose and knee_point:
        print("\n🎯 최적 수렴점 (Knee Point):")
        print(f"센서 개수: {knee_point['n_sensors']}개")
        print(f"달성 Coverage: {knee_point['coverage']:.1f}%")
        print(f"비용 효율성: {knee_point['cost_efficiency']:.2f}")

    # 3. ROI 분석
    roi_data = calculate_roi_curve(performance_data, cost_per_sensor)

    if verbose:
        print("\n💰 투자 수익률 분석:")
        print("센서수\t총비용\tROI\t한계ROI")
        for data in roi_data:
            print(
                f"{data['n_sensors']}\t{data['total_cost']:.1f}\t"
                f"{data['roi']:.1f}\t{data['marginal_roi']:.1f}"
            )

    # 4. 권장사항 생성
    recommendations = generate_recommendations(
        performance_data, knee_point, roi_data, coverage_thresholds
    )

    if verbose:
        print("\n🏆 단계별 권장 구성:")
        for level, rec in recommendations.items():
            if rec["recommended_sensors"]:
                print(
                    f"{level.upper():>8}: {rec['recommended_sensors']}개 센서 "
                    f"(Coverage: {rec['achieved_coverage']:.1f}%)"
                )
            else:
                print(f"{level.upper():>8}: {rec['description']}")

    # 결과 객체 생성
    return OptimalConfiguration(
        sensor_type=sensor_type,
        recommendations=recommendations,
        knee_point=knee_point,
        performance_curve=performance_data,
        cost_benefit_analysis={"roi_curve": roi_data, "diminishing_returns_point": knee_point},
    )


def load_results_from_summary(summary_path: str) -> list[ExperimentResult]:
    """
    summary.json 파일에서 실험 결과를 복원합니다.

    Args:
        summary_path: summary.json 파일 경로

    Returns
    -------
        복원된 ExperimentResult 객체 리스트
    """
    import json

    with open(summary_path) as f:
        summary = json.load(f)

    results = []

    # summary의 results 섹션에서 각 결과 복원
    for result_data in summary.get("results", []):
        # 센서 타입 문자열을 enum으로 변환
        sensor_type_str = result_data["sensor_type"]
        sensor_type = getattr(SensorType, sensor_type_str)

        # MetricResult 복원
        metrics_data = result_data["metrics"]
        metrics = MetricResult(
            sensor_metrics=metrics_data["sensor_metrics"],
            combined_mae=metrics_data["combined_mae"],
            combined_rmse=metrics_data["combined_rmse"],
            combined_coverage=metrics_data["combined_coverage"],
            combined_cmae=metrics_data["combined_cmae"],
            combined_risk_score=metrics_data["combined_risk_score"],
            naive_mae=metrics_data["naive_mae"],
            naive_rmse=metrics_data["naive_rmse"],
            naive_coverage=metrics_data["naive_coverage"],
        )

        # ExperimentResult 복원 (시계열 데이터 없이)
        result = ExperimentResult(
            experiment_id=result_data["experiment_id"],
            sensor_type=sensor_type,
            actual_sensors=result_data["actual_sensors"],
            virtual_sensors=result_data["virtual_sensors"],
            metrics=metrics,
            naive_metrics=None,  # summary에는 저장되지 않음
            predictions=None,  # 시계열 데이터는 별도 로드 필요
            naive_predictions=None,
            ground_truth=None,
            experiment_config=result_data["experiment_config"],
        )

        results.append(result)

    return results


if __name__ == "__main__":
    # 예제 실행
    print_sensor_pools()

    # CO2 센서에서 3개를 실제로 사용하는 경우의 조합 수
    sensor_type = SensorType.INT_CO2
    n_actual = 3

    count = get_combination_count(sensor_type, n_actual)
    print(f"{sensor_type.name} 센서에서 {n_actual}개 사용 시 조합 수: {count}")

    # 처음 5개 조합만 출력
    combinations_list = generate_sensor_combinations(sensor_type, n_actual)
    print("\n처음 5개 조합:")
    for i, (actual, virtual) in enumerate(combinations_list[:5]):
        print(f"조합 {i + 1}:")
        print(f"  실제 센서: {actual}")
        print(f"  가상 센서: {virtual}")
        print()
