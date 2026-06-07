"""Sensor dataset loading, normalization, and preprocessing utilities.

This module provides the building blocks for working with smart-farm sensor
data: enumerations and helpers for sensor types, raw CSV/Excel loading,
quantile-based normalization, fault masking and preprocessing pipelines, a
``DataFeeder`` that exposes windowed sensor readings together with sensor
positions, a PyTorch ``Dataset`` for training, and a ``collate_fn`` that
pads variable-length sensor batches.
"""

from datetime import datetime
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich import print
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class SensorType(IntEnum):
    """Integer codes identifying each sensor modality used in the dataset."""

    INT_AMMONIA = 1
    INT_TEMP = 2
    INT_HUMID = 3
    INT_CO2 = 4
    EXT_TEMP = 5
    EXT_HUMID = 6
    # EXT_CO2 = 7
    # EXT_WIND_SPEED = 8
    # EXT_WIND_DIRECTION = 9


def col_to_type(col: str) -> SensorType:
    """
    컬럼 이름을 받아서 시리즈 타입을 반환합니다.

    Parameters
    ----------
    col : str
        컬럼 이름.

    Returns
    -------
    SensorType
        시리즈 타입.
    """
    if col.startswith("FDS010N"):
        return SensorType.INT_AMMONIA
    elif col.startswith("FDS001T"):
        return SensorType.INT_TEMP
    elif col.startswith("FDS001H"):
        return SensorType.INT_HUMID
    elif col.startswith("FDS001C"):
        return SensorType.INT_CO2
    elif col == "FDS016W01":
        return SensorType.EXT_TEMP
    elif col == "FDS016W02":
        return SensorType.EXT_HUMID
    # elif col == 'FDS016W03':
    #     return SensorType.EXT_CO2
    # elif col == 'FDS016W04':
    #     return SensorType.EXT_WIND_SPEED
    # elif col == 'FDS016W05':
    #     return SensorType.EXT_WIND_DIRECTION
    else:
        raise ValueError(f"Invalid column name: {col}")


def load_merged_df(data_path: str | Path):
    """Load and concatenate ammonia, THC, and weather resampled CSVs.

    Parameters
    ----------
    data_path : str or Path
        Directory containing ``ammonia_1m-6m_resampled.csv``,
        ``thc_1m-6m_resampled.csv``, and ``weather_1m-6m_resampled.csv``.

    Returns
    -------
    pd.DataFrame
        Column-wise concatenation of the three sensor dataframes, indexed
        by timestamp.
    """
    data_path = Path(data_path)
    ammonia_df = pd.read_csv(
        data_path / "ammonia_1m-6m_resampled.csv", index_col=0, parse_dates=True
    )
    thc_df = pd.read_csv(data_path / "thc_1m-6m_resampled.csv", index_col=0, parse_dates=True)
    weather_df = pd.read_csv(
        data_path / "weather_1m-6m_resampled.csv", index_col=0, parse_dates=True
    )

    # Concatenate all dataframes.
    df = pd.concat([ammonia_df, thc_df, weather_df], axis=1)

    return df


def drop_useless_cols(df: pd.DataFrame, keep_sensor_types: list[SensorType] | None = None):
    """
    불필요한 컬럼을 제거합니다.

    Parameters
    ----------
    df : pd.DataFrame
        처리할 데이터프레임.
    keep_sensor_types : list[SensorType] | None, optional
        유지할 센서 타입 리스트. None이면 모든 센서 타입을 유지합니다.
        기본값은 None.

    Returns
    -------
    pd.DataFrame
        처리된 데이터프레임.

    Examples
    --------
    >>> # 온도와 습도 센서만 유지
    >>> df_filtered = drop_useless_cols(df, [SensorType.INT_TEMP, SensorType.INT_HUMID])
    """
    df = df.copy()

    # 풍향, 풍속 데이터 제거 (기존 로직 유지)
    df = df.drop(columns=[f"FDS016W{x:02d}" for x in range(3, 12)], errors="ignore")

    # 특정 센서 타입만 유지하는 경우
    if keep_sensor_types is not None:
        keep_sensor_types_set = set(keep_sensor_types)
        columns_to_keep = []

        for col in df.columns:
            try:
                col_type = col_to_type(col)
                if col_type in keep_sensor_types_set:
                    columns_to_keep.append(col)
            except ValueError:
                # 매칭되지 않는 컬럼은 제거
                continue

        df = df[columns_to_keep]

    return df


class QuantileNormalizer:
    """
    Quantile 기반으로 데이터를 정규화하는 클래스.

    같은 타입의 센서들을 그룹화하여 quantile을 계산하고,
    이를 기반으로 정규화 및 역변환을 수행합니다.

    Parameters
    ----------
    quantile_range : tuple[float, float], optional
        정규화에 사용할 quantile 범위. 기본값은 (0.01, 0.99).
        극단값의 영향을 줄이기 위해 1%와 99% quantile을 사용합니다.

    Attributes
    ----------
    quantiles_ : dict[SensorType, tuple[float, float]]
        각 센서 타입별 (min_val, max_val) quantile 값을 저장.

    Examples
    --------
    >>> normalizer = QuantileNormalizer()
    >>> normalizer.fit(df, "2023-01-01", "2023-03-31")
    >>> df_normalized = normalizer.transform(df)
    >>> df_original = normalizer.inverse_transform(df_normalized)
    """

    def __init__(self, quantile_range: tuple[float, float] = (0.01, 0.99)):
        self.quantile_range = quantile_range
        self.quantiles_ = {}
        self._is_fitted = False

    def fit(
        self, df: pd.DataFrame, start_date: str | None = None, end_date: str | None = None
    ) -> "QuantileNormalizer":
        """
        주어진 기간의 데이터로 센서 타입별 quantile을 계산합니다.

        Parameters
        ----------
        df : pd.DataFrame
            학습할 데이터프레임.
        start_date : str | None, optional
            시작 날짜. None이면 전체 데이터 사용.
        end_date : str | None, optional
            종료 날짜. None이면 전체 데이터 사용.

        Returns
        -------
        self
            학습된 normalizer 객체.
        """
        # 날짜 범위로 필터링
        if start_date is not None or end_date is not None:
            df_fit = df.loc[start_date:end_date].copy()
        else:
            df_fit = df.copy()

        # 센서 타입별로 그룹화하여 quantile 계산
        for series_type in SensorType:
            # 해당 타입의 모든 센서 컬럼 찾기
            cols_of_type = []
            for col in df_fit.columns:
                try:
                    if col_to_type(col) == series_type:
                        cols_of_type.append(col)
                except ValueError:
                    # 매칭되지 않는 컬럼은 무시
                    continue

            if cols_of_type:
                # 해당 타입의 모든 센서 데이터를 하나로 합치기
                all_values = df_fit[cols_of_type].values.flatten()
                # NaN 제거
                all_values = all_values[~np.isnan(all_values)]

                if len(all_values) > 0:
                    # Quantile 계산
                    min_val = np.quantile(all_values, self.quantile_range[0])
                    max_val = np.quantile(all_values, self.quantile_range[1])

                    self.quantiles_[series_type] = (min_val, max_val)

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        학습된 quantile을 사용하여 데이터를 정규화합니다.

        Parameters
        ----------
        df : pd.DataFrame
            정규화할 데이터프레임.

        Returns
        -------
        pd.DataFrame
            정규화된 데이터프레임.

        Raises
        ------
        RuntimeError
            fit이 호출되지 않은 경우.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "QuantileNormalizer가 아직 학습되지 않았습니다. 먼저 fit()을 호출하세요."
            )

        df_normalized = df.copy()

        for col in df.columns:
            try:
                col_type = col_to_type(col)
                if col_type in self.quantiles_:
                    min_val, max_val = self.quantiles_[col_type]
                    # Min-Max 정규화를 quantile 범위에 적용
                    df_normalized[col] = (df[col] - min_val) / (max_val - min_val)
                    # # 범위를 [0, 1]로 클리핑
                    # df_normalized[col] = np.clip(df_normalized[col], 0, 1)
            except ValueError:
                # 매칭되지 않는 컬럼은 그대로 유지
                continue

        return df_normalized

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        정규화된 데이터를 원래 스케일로 역변환합니다.

        Parameters
        ----------
        df : pd.DataFrame
            역변환할 정규화된 데이터프레임.

        Returns
        -------
        pd.DataFrame
            원래 스케일로 역변환된 데이터프레임.

        Raises
        ------
        RuntimeError
            fit이 호출되지 않은 경우.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "QuantileNormalizer가 아직 학습되지 않았습니다. 먼저 fit()을 호출하세요."
            )

        df_denormalized = df.copy()

        for col in df.columns:
            try:
                col_type = col_to_type(col)
                if col_type in self.quantiles_:
                    min_val, max_val = self.quantiles_[col_type]
                    # 역변환: normalized * (max - min) + min
                    df_denormalized[col] = df[col] * (max_val - min_val) + min_val
            except ValueError:
                # 매칭되지 않는 컬럼은 그대로 유지
                continue

        return df_denormalized

    def fit_transform(
        self, df: pd.DataFrame, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """
        데이터를 학습하고 바로 정규화합니다.

        Parameters
        ----------
        df : pd.DataFrame
            학습 및 정규화할 데이터프레임.
        start_date : str | None, optional
            학습에 사용할 시작 날짜.
        end_date : str | None, optional
            학습에 사용할 종료 날짜.

        Returns
        -------
        pd.DataFrame
            정규화된 데이터프레임.
        """
        self.fit(df, start_date, end_date)
        return self.transform(df)

    def get_quantiles_summary(self) -> pd.DataFrame:
        """
        학습된 quantile 정보를 요약하여 반환합니다.

        Returns
        -------
        pd.DataFrame
            센서 타입별 quantile 정보.
        """
        if not self._is_fitted:
            raise RuntimeError("QuantileNormalizer가 아직 학습되지 않았습니다.")

        summary_data = []
        for series_type, (min_val, max_val) in self.quantiles_.items():
            summary_data.append(
                {
                    "sensor_type": series_type.name,
                    "min_quantile": min_val,
                    "max_quantile": max_val,
                    "range": max_val - min_val,
                }
            )

        return pd.DataFrame(summary_data)


def mark_fault_as_nan(df: pd.DataFrame):
    """고장 데이터를 NaN으로 표시합니다."""
    df = df.copy()

    # 3번 온습도 센서 오류 제거
    df.loc["2023-03-27":, "FDS001T03"] = np.nan
    df.loc["2023-03-27":, "FDS001H03"] = np.nan

    # 1번 암모니아 센서 오류 제거
    df.loc[:"2023-01-31", "FDS010N01"] = np.nan

    # 모든 센서 오류 제거.
    df.loc["2023-06-01":] = np.nan
    df.loc["2023-04-10":"2023-04-13"] = np.nan

    # # 풍속 데이터 오류 제거.
    # df.loc['2023-03-18':, 'FDS016W04'] = np.nan

    return df


def preprocess_df(
    df: pd.DataFrame,
    normalizer: QuantileNormalizer,
    keep_sensor_types: list[SensorType] | None = None,
    apply_ammonia_smoothing: bool = False,
):
    """
    데이터를 전처리합니다.

    Parameters
    ----------
    df : pd.DataFrame
        전처리할 데이터프레임.
    normalizer : QuantileNormalizer
        학습된 normalizer 객체.
    keep_sensor_types : list[SensorType] | None, optional
        유지할 센서 타입 리스트. None이면 모든 센서 타입을 유지합니다.
        기본값은 None.
    apply_ammonia_smoothing : bool, optional
        암모니아 센서에 rolling average를 적용할지 여부.
        기본값은 False (load_from_data_path에서 이미 적용된 경우를 가정).

    Returns
    -------
    pd.DataFrame
        전처리된 데이터프레임.
    """
    df = drop_useless_cols(df, keep_sensor_types)
    df = mark_fault_as_nan(df)

    # 옵션에 따라 암모니아 센서 컬럼에 moving window average 적용
    if apply_ammonia_smoothing:
        ammonia_cols = [col for col in df.columns if col.startswith("FDS010N")]
        if ammonia_cols:
            # window 크기 3으로 rolling average 적용
            # center=True로 중앙 정렬, min_periods=1로 시작 부분 NaN 방지
            df[ammonia_cols] = df[ammonia_cols].rolling(window=3, center=True, min_periods=1).mean()

    df = normalizer.transform(df)

    return df


def load_from_data_path(data_path: str, keep_sensor_types: list[SensorType] | None = None):
    """
    데이터 경로에서 데이터를 로드하고 전처리합니다.

    Parameters
    ----------
    data_path : str
        데이터 경로.
    keep_sensor_types : list[SensorType] | None, optional
        유지할 센서 타입 리스트. None이면 모든 센서 타입을 유지합니다.
        기본값은 None.

    Returns
    -------
    pd.DataFrame
        전처리된 데이터프레임.
    """
    data_path = Path(data_path)
    df = load_merged_df(data_path)
    df = df.resample("30min").mean()
    df = drop_useless_cols(df, keep_sensor_types)
    df = mark_fault_as_nan(df)

    # 암모니아 센서 컬럼에 대해 추가적인 moving window average 적용
    ammonia_cols = [col for col in df.columns if col.startswith("FDS010N")]
    if ammonia_cols:
        # window 크기 3으로 rolling average 적용
        # center=True로 중앙 정렬, min_periods=1로 시작 부분 NaN 방지
        df[ammonia_cols] = df[ammonia_cols].rolling(window=3, center=True, min_periods=1).mean()

    return df


class DataFeeder:
    """Load preprocessed sensor data and expose windowed access by sensor IDs.

    The feeder merges raw CSVs, resamples to 30-minute means, applies fault
    masking and ammonia smoothing, normalizes values via the given
    ``QuantileNormalizer``, and joins per-sensor positional metadata.

    Attributes
    ----------
    data_path : Path
        Root path used to locate sensor CSVs and ``sensor_positions.csv``.
    df : pd.DataFrame
        Preprocessed, normalized sensor time series indexed by timestamp.
    normalizer : QuantileNormalizer
        Fitted normalizer used for transform / inverse-transform.
    position_df : pd.DataFrame
        Raw sensor position table.
    position_dict : dict[str, tuple[float, float, float]]
        Map from sensor ID to its normalized (x, y, z) position.
    sensor_ids : list[str]
        All sensor column names available in ``df``.
    sensor_ids_w_position : list[str]
        Sensor IDs that have a known position.
    sensor_ids_wo_position : list[str]
        Sensor IDs without positional metadata (e.g., weather sensors).
    """

    def __init__(
        self,
        data_path: str,
        normalizer: QuantileNormalizer,
        keep_sensor_types: list[SensorType] | None = None,
    ):
        """
        데이터 피더 클래스.

        Parameters
        ----------
        data_path : str
            데이터 경로.
        normalizer : QuantileNormalizer
            학습된 normalizer 객체.
        keep_sensor_types : list[SensorType] | None, optional
            유지할 센서 타입 리스트. None이면 모든 센서 타입을 유지합니다.
            기본값은 None.
        """
        self.data_path = Path(data_path)
        self.df = load_merged_df(self.data_path)
        # Angle은 360, 0도 부근에서 흔들리면 평균이 180이 되어 이상해질 수 있지만 무시함.
        self.df = self.df.resample("30min").mean()

        # Normalizer 처리
        self.normalizer = normalizer
        # DataFeeder는 load_merged_df를 사용하므로 암모니아 smoothing을 여기서 적용
        self.df = preprocess_df(
            self.df, normalizer, keep_sensor_types, apply_ammonia_smoothing=True
        )
        self.position_df = pd.read_csv(self.data_path / "sensor_positions.csv")

        # Normalize position.
        self.position_df["x"] = (self.position_df["x"] - 0) / (10200 - 0)
        self.position_df["y"] = (self.position_df["y"] - 0) / (4450 - 0)
        self.position_df["z"] = (self.position_df["z"] - 0) / (3530 - 0)

        self.position_dict = {
            row["metrics_identifier"]: (row["x"], row["y"], row["z"])
            for _, row in self.position_df.iterrows()
            if row["metrics_identifier"] in self.df.columns
        }

        self.sensor_ids = list(self.df.columns)
        self.sensor_ids_w_position = list(self.position_dict.keys())
        self.sensor_ids_wo_position = [
            col for col in self.sensor_ids if col not in self.sensor_ids_w_position
        ]

    def get_sensor_data(self, istart: int, window: int, sensor_ids: list[str]):
        """
        특정 센서의 데이터를 반환합니다.

        Parameters
        ----------
        istart : int
            시작 인덱스.
        window : int
            윈도우 크기.
        sensor_ids : list[str]
            센서 아이디 리스트.
        """
        values = self.df.iloc[istart : istart + window][sensor_ids].values.T
        positions = np.array(
            [self.position_dict.get(col, (np.nan, np.nan, np.nan)) for col in sensor_ids]
        )
        types = np.array([col_to_type(col) for col in sensor_ids])

        return values, positions, types

    def _parse_time(self, time_str: str | datetime) -> datetime:
        """시간 문자열 또는 datetime을 datetime으로 변환합니다."""
        if isinstance(time_str, str):
            return pd.to_datetime(time_str).to_pydatetime()
        return time_str

    def _get_sensor_positions_and_types(
        self,
        query_positions: list[tuple[float, float, float] | str],
        query_types: list[SensorType | str | int],
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """
        쿼리 위치와 타입을 센서 ID, 위치 배열, 타입 배열로 변환합니다.

        Parameters
        ----------
        query_positions : list
            위치 리스트. (x, y, z) 튜플 또는 센서 ID 문자열
        query_types : list
            센서 타입 리스트. SensorType, 문자열, 또는 정수

        Returns
        -------
        tuple[list[str], np.ndarray, np.ndarray]
            센서 ID 리스트, 위치 배열, 타입 배열
        """
        sensor_ids = []
        positions = []
        types = []

        for pos, type_val in zip(query_positions, query_types, strict=False):
            # 타입 처리 먼저
            if isinstance(type_val, SensorType):
                target_type = type_val
                type_value = type_val.value
            elif isinstance(type_val, str):
                try:
                    target_type = SensorType[type_val]
                    type_value = target_type.value
                except KeyError as e:
                    raise ValueError(f"알 수 없는 센서 타입: {type_val}") from e
            elif isinstance(type_val, int):
                target_type = SensorType(type_val)
                type_value = type_val
            else:
                raise ValueError(f"지원하지 않는 타입 형식: {type_val}")

            # 위치 처리
            if isinstance(pos, str):
                # 센서 ID로 위치 찾기
                if pos in self.position_dict:
                    sensor_ids.append(pos)
                    positions.append(self.position_dict[pos])
                else:
                    raise ValueError(f"센서 ID '{pos}'를 찾을 수 없습니다.")
            else:
                # 직접 좌표 입력 - 해당 타입과 위치에 가장 가까운 센서 찾기
                if len(pos) != 3:
                    raise ValueError("위치는 (x, y, z) 형태의 3차원 튜플이어야 합니다.")

                # 정규화 적용 (데이터피더와 동일한 방식)
                normalized_pos = (
                    (pos[0] - 0) / (10200 - 0),
                    (pos[1] - 0) / (4450 - 0),
                    (pos[2] - 0) / (3530 - 0),
                )

                # 해당 타입의 센서들 중에서 가장 가까운 센서 찾기
                candidate_sensors = []
                for sensor_id in self.sensor_ids_w_position:
                    try:
                        if col_to_type(sensor_id) == target_type:
                            candidate_sensors.append(sensor_id)
                    except ValueError:
                        continue

                if not candidate_sensors:
                    raise ValueError(f"타입 {target_type.name}의 센서를 찾을 수 없습니다.")

                # 가장 가까운 센서 찾기
                min_distance = float("inf")
                closest_sensor = None
                for sensor_id in candidate_sensors:
                    sensor_pos = self.position_dict[sensor_id]
                    distance = np.sqrt(
                        sum((a - b) ** 2 for a, b in zip(normalized_pos, sensor_pos, strict=False))
                    )
                    if distance < min_distance:
                        min_distance = distance
                        closest_sensor = sensor_id

                if closest_sensor is None:
                    raise ValueError(
                        f"위치 {pos}에 가장 가까운 {target_type.name} 센서를 찾을 수 없습니다."
                    )

                sensor_ids.append(closest_sensor)
                positions.append(self.position_dict[closest_sensor])

            types.append(type_value)

        return sensor_ids, np.array(positions), np.array(types)

    def get_ground_truth(
        self,
        query_positions: list[tuple[float, float, float] | str],
        query_types: list[SensorType | str | int],
        start_time: str | datetime,
        end_time: str | datetime,
        window: int = 48,
        step_mode: str = "non_overlapping",
        step_size: int | None = None,
        return_format: str = "dataframe",
    ) -> pd.DataFrame | dict:
        """
        CEiTPredictor.predict와 동일한 포맷으로 참값(ground truth)을 반환합니다.

        Parameters
        ----------
        query_positions : list
            예측할 위치들. (x, y, z) 튜플 또는 센서 ID 문자열
        query_types : list
            예측할 센서 타입들
        start_time : str or datetime
            시작 시간
        end_time : str or datetime
            종료 시간
        window : int, optional
            윈도우 크기. 기본값은 48 (24시간)
        step_mode : str, optional
            스텝 모드. 'overlapping' 또는 'non_overlapping'. 기본값은 'non_overlapping'
        step_size : int, optional
            스텝 크기. None이면 윈도우 크기 사용 (non_overlapping) 또는 1 사용 (overlapping)
        return_format : str, optional
            반환 형식. 'dataframe' 또는 'dict'. 기본값은 'dataframe'

        Returns
        -------
        pd.DataFrame or dict
            참값 데이터. CEiTPredictor.predict와 동일한 포맷

        Examples
        --------
        >>> # 예측값과 참값을 같은 조건으로 뽑기
        >>> gt_result = data_feeder.get_ground_truth(
        ...     query_positions=[(3500, 1500, 1000)],
        ...     query_types=[SensorType.INT_TEMP],
        ...     start_time="2023-02-01",
        ...     end_time="2023-02-03",
        ... )
        >>> pred_result = predictor.predict(
        ...     input_sensors=["FDS001T01", "FDS001H01"],
        ...     query_positions=[(3500, 1500, 1000)],
        ...     query_types=[SensorType.INT_TEMP],
        ...     start_time="2023-02-01",
        ...     end_time="2023-02-03",
        ... )
        >>>
        >>> # 같은 포맷으로 비교 가능
        >>> comparison = pd.merge(
        ...     gt_result,
        ...     pred_result,
        ...     on=["timestamp", "sensor_type", "x", "y", "z"],
        ...     suffixes=("_gt", "_pred"),
        ... )
        """
        # 시간 파싱
        start_dt = self._parse_time(start_time)
        end_dt = self._parse_time(end_time)

        # 데이터프레임의 시간 인덱스에서 해당하는 인덱스 찾기
        try:
            start_idx = self.df.index.get_loc(start_dt)
        except KeyError:
            # 정확한 시간이 없으면 가장 가까운 시간 찾기
            start_idx = self.df.index.get_indexer([start_dt], method="nearest")[0]

        try:
            end_idx = self.df.index.get_loc(end_dt)
        except KeyError:
            end_idx = self.df.index.get_indexer([end_dt], method="nearest")[0]

        # 실제 센서 ID, 위치, 타입 정보 가져오기
        sensor_ids, positions_array, _types_array = self._get_sensor_positions_and_types(
            query_positions, query_types
        )

        # 스텝 크기 설정
        if step_size is None:
            step_size = 1 if step_mode == "overlapping" else window

        # 참값 데이터 수집
        all_ground_truths = []
        all_timestamps = []

        current_idx = start_idx
        while current_idx + window <= end_idx + 1:
            try:
                # 해당 윈도우의 센서 데이터 가져오기
                values, _positions, _types = self.get_sensor_data(current_idx, window, sensor_ids)

                # NaN 값이 있는 센서 확인
                nan_mask = np.isnan(values).any(axis=1)
                if nan_mask.all():
                    print(f"인덱스 {current_idx}에서 모든 센서 데이터가 NaN입니다.")
                    current_idx += step_size
                    continue

                # 역정규화 (참값은 이미 정규화된 상태이므로)
                denormalized_values = self.normalizer.inverse_transform(
                    pd.DataFrame(values.T, columns=sensor_ids)
                ).values.T

                all_ground_truths.append(denormalized_values)

                # 타임스탬프 생성
                window_start = self.df.index[current_idx]
                window_timestamps = pd.date_range(start=window_start, periods=window, freq="30min")
                all_timestamps.append(window_timestamps)

            except Exception as e:
                print(f"인덱스 {current_idx}에서 참값 추출 실패: {e}")

            current_idx += step_size

        if not all_ground_truths:
            raise ValueError("추출할 수 있는 참값 데이터가 없습니다.")

        # 결과 포맷팅
        if return_format == "dataframe":
            return self._format_ground_truth_as_dataframe(
                all_ground_truths,
                all_timestamps,
                query_positions,
                query_types,
                sensor_ids,
                positions_array,
                step_mode,
            )
        else:
            return self._format_ground_truth_as_dict(
                all_ground_truths, all_timestamps, query_positions, query_types, sensor_ids
            )

    def _format_ground_truth_as_dataframe(
        self,
        ground_truths: list[np.ndarray],
        timestamps: list[pd.DatetimeIndex],
        query_positions: list,
        query_types: list,
        sensor_ids: list[str],
        positions_array: np.ndarray,
        step_mode: str,
    ) -> pd.DataFrame:
        """참값을 DataFrame으로 형식화합니다."""
        combined_data = []

        for gt_batch, time_idx in zip(ground_truths, timestamps, strict=False):
            for query_idx, (_pos, qtype, sensor_id) in enumerate(
                zip(query_positions, query_types, sensor_ids, strict=False)
            ):
                for time_step, timestamp in enumerate(time_idx):
                    # 위치 정보 처리 (역정규화)
                    pos_info = positions_array[query_idx]
                    pos_info = (pos_info[0] * 10200, pos_info[1] * 4450, pos_info[2] * 3530)

                    # 타입 정보 처리
                    if isinstance(qtype, SensorType):
                        type_name = qtype.name
                    elif isinstance(qtype, str):
                        type_name = qtype
                    else:
                        type_name = SensorType(qtype).name

                    combined_data.append(
                        {
                            "timestamp": timestamp,
                            "sensor_type": type_name,
                            "x": pos_info[0],
                            "y": pos_info[1],
                            "z": pos_info[2],
                            "ground_truth_value": gt_batch[query_idx, time_step],
                            "sensor_id": sensor_id,
                            "query_index": query_idx,
                        }
                    )

        df = pd.DataFrame(combined_data)

        # overlapping 모드에서 중복 제거
        if step_mode == "overlapping" and len(df) > 0:
            df = df.drop_duplicates(
                subset=["timestamp", "sensor_type", "x", "y", "z"], keep="first"
            )

        # 정렬
        if len(df) > 0:
            df = df.sort_values(["timestamp", "query_index"]).reset_index(drop=True)

        return df

    def _format_ground_truth_as_dict(
        self,
        ground_truths: list[np.ndarray],
        timestamps: list[pd.DatetimeIndex],
        query_positions: list,
        query_types: list,
        sensor_ids: list[str],
    ) -> dict:
        """참값을 딕셔너리로 형식화합니다."""
        result = {
            "ground_truths": ground_truths,
            "timestamps": [ts.tolist() for ts in timestamps],
            "query_info": {
                "positions": query_positions,
                "types": query_types,
                "sensor_ids": sensor_ids,
            },
        }

        return result


class SensorDataset(Dataset):
    """PyTorch dataset that yields randomized input/query sensor splits per window.

    For each time-window the dataset chooses a subset of position-bearing
    sensors as model inputs and uses the remainder as prediction targets,
    optionally applying teacher forcing and weather-sensor injection.

    Attributes
    ----------
    feeder : DataFeeder
        Underlying data source restricted to ``[start_date, end_date]``.
    window : int
        Number of time steps per sample.
    teacher_forcing_prob : float
        Probability of feeding a target sensor as an additional input.
    min_sensors : int
        Lower bound on the number of input sensors when
        ``randomize_sensor_types`` is False.
    deterministic : bool
        If True, the same index always produces the same split.
    randomize_sensor_types : bool
        If True, choose a random subset of sensor types per sample and
        split each type's sensors into inputs and targets.
    """

    def __init__(
        self,
        data_path: str,
        window: int,
        start_date: str,
        end_date: str,
        normalizer: QuantileNormalizer,
        teacher_forcing_prob: float = 0.0,
        min_sensors: int = 10,
        deterministic: bool = True,
        keep_sensor_types: list[SensorType] | None = None,
        randomize_sensor_types: bool = True,
    ):
        """
        스마트팜 데이터셋.

        Parameters
        ----------
        data_path : str
            데이터 경로.
        window : int
            시계열 윈도우 크기.
        start_date : str
            시작 날짜.
        end_date : str
            종료 날짜.
        normalizer : QuantileNormalizer
            학습된 normalizer 객체.
        teacher_forcing_prob : float, optional
            예측 대상 센서를 입력으로 포함시킬 확률. 0.0이면 비활성화.
            기본값은 0.0.
        min_sensors : int, optional
            입력으로 사용할 최소 센서 수. 기본값은 10.
            주의: randomize_sensor_types=True일 경우 이 파라미터는 무시됩니다.
        deterministic : bool, optional
            True일 경우 같은 인덱스는 항상 같은 센서 조합을 반환.
            False일 경우 매번 다른 랜덤 마스킹 적용.
            학습 시에는 False, 평가 시에는 True 권장. 기본값은 True.
        keep_sensor_types : list[SensorType] | None, optional
            유지할 센서 타입 리스트. None이면 모든 센서 타입을 유지합니다.
            기본값은 None.
        randomize_sensor_types : bool, optional
            사용할 센서 타입의 수를 랜덤하게 결정.
            True일 경우 각 타입별로 최소 1개는 입력으로, 나머지는 타겟으로 사용.
            이 모드에서는 min_sensors 파라미터가 무시되고, 입력 센서 수는
            선택된 타입과 각 타입별 센서 분할에 의해 결정됩니다.
            기본값은 True.
        """
        self.feeder = DataFeeder(
            data_path, normalizer=normalizer, keep_sensor_types=keep_sensor_types
        )
        self.window = window
        self.feeder.df = self.feeder.df.loc[start_date:end_date]
        self.teacher_forcing_prob = teacher_forcing_prob
        self.min_sensors = min_sensors
        self.deterministic = deterministic
        self.randomize_sensor_types = randomize_sensor_types

        # 센서 타입별 그룹화 캐싱 (성능 최적화)
        self._sensor_groups_cache = self._group_sensors_by_type()

    def __len__(self):
        """Return the number of valid window start indices."""
        return len(self.feeder.df) - self.window + 1

    def _group_sensors_by_type(self) -> dict[SensorType, list[str]]:
        """
        위치 정보를 가진 센서들을 타입별로 그룹화합니다.

        Note
        ----
        이 메서드는 __init__에서 한 번만 호출되고 결과가 캐시됩니다.
        성능상 이유로 직접 호출하지 말고 self._sensor_groups_cache를 사용하세요.

        Returns
        -------
        dict[SensorType, list[str]]
            센서 타입별 센서 ID 리스트.
        """
        sensor_groups = {}
        for sensor_id in self.feeder.sensor_ids_w_position:
            try:
                sensor_type = col_to_type(sensor_id)
                if sensor_type not in sensor_groups:
                    sensor_groups[sensor_type] = []
                sensor_groups[sensor_type].append(sensor_id)
            except ValueError:
                # 타입을 알 수 없는 센서는 무시
                continue
        return sensor_groups

    def __getitem__(self, idx: int, hash_offset: int = 0):
        """Return one randomized input/query split for the window at ``idx``."""
        # 랜덤 시드 생성
        if self.deterministic:
            # 인덱스 기반 결정론적 랜덤 시드 생성
            # 각 인덱스마다 고유한 해시값을 생성하여 시드로 사용
            hash_value = hash(idx + hash_offset * len(self))
            # Python hash는 음수가 될 수 있으므로 절대값 사용
            seed = abs(hash_value) % (2**32)
            rng = np.random.RandomState(seed)
        else:
            # 비결정론적 모드: 글로벌 numpy random 사용
            rng = np.random

        # 센서 선택 로직
        if not self.randomize_sensor_types:
            # 기존 로직: 백워드 호환성 보장
            # 위치 정보를 가지는 센서, 즉 예측 대상이 될 수 있는 센서의 수를 계산한다.
            n = len(self.feeder.sensor_ids_w_position)
            # 실제 예측에 사용될 센서의 수를 선택합니다. 최소 하나의 센서를 예측 대상으로 사용합니다.
            n_used = rng.randint(self.min_sensors, n - 1)

            # 센서를 섞어서 일관된 방식으로 선택
            all_position_sensors = self.feeder.sensor_ids_w_position.copy()
            rng.shuffle(all_position_sensors)

            # 예측에 사용될 센서를 선택합니다.
            used_sensor_ids = all_position_sensors[:n_used]

            # 사용될 센서 말고는 예측 대상입니다.
            target_sensor_ids = all_position_sensors[n_used:]
        else:
            # 새로운 로직: 타입별 센서 선택
            sensor_groups = self._sensor_groups_cache

            # 사용할 센서 타입들 결정
            available_types = list(sensor_groups.keys())
            n_types = rng.randint(1, len(available_types) + 1)
            selected_types = rng.choice(available_types, n_types, replace=False).tolist()

            used_sensor_ids = []
            target_sensor_ids = []

            # 각 타입별로 센서 분할: 최소 1개는 입력으로, 나머지는 타겟으로
            for sensor_type in selected_types:
                type_sensors = sensor_groups[sensor_type].copy()
                rng.shuffle(type_sensors)

                if len(type_sensors) == 1:
                    # 해당 타입에 센서가 1개뿐이면 입력으로 사용
                    # (Fig. 5 caption / Algorithm 1과 정합: "≥1 input per active type")
                    used_sensor_ids.extend(type_sensors)
                else:
                    # 최소 1개는 입력으로, 최소 1개는 타겟으로 (랜덤하게 분할)
                    n_used = rng.randint(1, len(type_sensors) - 1)  # 1개~(총개수-1)개
                    used_sensor_ids.extend(type_sensors[:n_used])
                    target_sensor_ids.extend(type_sensors[n_used:])

        # Teacher forcing 적용
        teacher_forced_ids = []
        if self.teacher_forcing_prob > 0.0 and len(target_sensor_ids) > 0:
            # 각 타겟 센서에 대해 teacher forcing 확률 적용
            for target_id in target_sensor_ids:
                if rng.random() < self.teacher_forcing_prob:
                    teacher_forced_ids.append(target_id)

            # Teacher forcing된 센서들을 입력에 추가
            # 주의: 타겟에서는 제거하지 않음 (입력과 타겟 모두에 존재)
            if teacher_forced_ids:
                used_sensor_ids.extend(teacher_forced_ids)

        # 기상 센서 중 예측에 사용될 센서를 선택합니다.
        n_weather = rng.randint(len(self.feeder.sensor_ids_wo_position) + 1)
        weather_sensor_ids = rng.choice(
            self.feeder.sensor_ids_wo_position,
            n_weather,
            replace=False,
        ).tolist()

        in_values, in_positions, in_types = self.feeder.get_sensor_data(
            idx, self.window, used_sensor_ids + weather_sensor_ids
        )

        # Remove nan values.
        nan_mask = np.isnan(in_values).any(axis=1)
        in_values = in_values[~nan_mask]
        in_positions = in_positions[~nan_mask]
        in_types = in_types[~nan_mask]

        out_values, out_positions, out_types = self.feeder.get_sensor_data(
            idx, self.window, target_sensor_ids
        )

        nan_mask = np.isnan(out_values).any(axis=1)
        out_values = out_values[~nan_mask]
        out_positions = out_positions[~nan_mask]
        out_types = out_types[~nan_mask]

        if len(in_values) == 0 or len(out_values) == 0:
            return self.__getitem__(idx, hash_offset + 1)

        return {
            "input_values": in_values,
            "input_positions": in_positions,
            "input_types": in_types,
            "query_values": out_values,
            "query_positions": out_positions,
            "query_types": out_types,
        }


def collate_fn(batch):
    """Pad a batch of variable-length sensor samples for the model.

    Parameters
    ----------
    batch : list of dict
        Each item must contain ``input_values``, ``input_types``,
        ``input_positions``, ``query_values``, ``query_types``, and
        ``query_positions`` arrays produced by ``SensorDataset``.

    Returns
    -------
    dict
        Dictionary of padded tensors plus ``input_mask`` and ``query_mask``
        boolean masks marking the original (non-pad) positions.
    """
    # batch: list of dicts with keys:
    # 'input_values', 'input_types', 'input_positions',
    # 'query_values', 'query_types', 'query_positions'

    input_values = [torch.tensor(b["input_values"], dtype=torch.float32) for b in batch]
    input_types = [torch.tensor(b["input_types"], dtype=torch.long) for b in batch]
    input_positions = [torch.tensor(b["input_positions"], dtype=torch.float32) for b in batch]

    query_values = [torch.tensor(b["query_values"], dtype=torch.float32) for b in batch]
    query_types = [torch.tensor(b["query_types"], dtype=torch.long) for b in batch]
    query_positions = [torch.tensor(b["query_positions"], dtype=torch.float32) for b in batch]

    # Pad to max N_s
    input_values_padded = pad_sequence(input_values, batch_first=True)  # [B, N_s_max, T]
    input_types_padded = pad_sequence(input_types, batch_first=True)  # [B, N_s_max]
    input_positions_padded = pad_sequence(
        input_positions,
        batch_first=True,
        padding_value=np.nan,
    )  # [B, N_s_max, 3]

    input_mask = torch.tensor(
        [[1] * len(x) + [0] * (input_values_padded.size(1) - len(x)) for x in input_values]
    )

    # Pad to max N_q
    query_values_padded = pad_sequence(query_values, batch_first=True)  # [B, N_q_max, T]
    query_types_padded = pad_sequence(query_types, batch_first=True)  # [B, N_q_max]
    query_positions_padded = pad_sequence(
        query_positions,
        batch_first=True,
        padding_value=np.nan,
    )  # [B, N_q_max, 3]

    query_mask = torch.tensor(
        [[1] * len(x) + [0] * (query_values_padded.size(1) - len(x)) for x in query_values]
    )

    return {
        "input_values": input_values_padded,  # [B, N_s_max, T]
        "input_types": input_types_padded,  # [B, N_s_max]
        "input_positions": input_positions_padded,  # [B, N_s_max, 3]
        "input_mask": input_mask,  # [B, N_s_max]
        "query_values": query_values_padded,  # [B, N_q_max, T]
        "query_types": query_types_padded,  # [B, N_q_max]
        "query_positions": query_positions_padded,  # [B, N_q_max, 3]
        "query_mask": query_mask,  # [B, N_q_max]
    }


class SmartFarmData:
    """Loader for raw monthly smart-farm Excel/CSV data from disk.

    Attributes
    ----------
    data_path : Path
        Root directory containing ``ammonia/``, ``temp_humid_co2/``,
        ``weather/``, and ``sensor_mapping.csv``.
    """

    def __init__(self, data_path: str):
        """Store the dataset root path.

        Parameters
        ----------
        data_path : str
            Path to the smart-farm raw data directory.
        """
        self.data_path = Path(data_path)

    def load_data(self, month: int):
        """
        특정 월의 데이터를 불러옵니다. metrics_identifier 컬럼을 추가합니다.

        Parameters
        ----------
        month : int
            데이터를 불러올 월.

        Returns
        -------
        amonia_df : pd.DataFrame
            암모니아 데이터.
        thc_df : pd.DataFrame
            온도, 습도, 이산화탄소 데이터.
        weather_df : pd.DataFrame
            기상 데이터.
        """
        mapping_df = pd.read_csv(self.data_path / "sensor_mapping.csv")
        mapping_dict = mapping_df.set_index("metrics_info_id")["metrics_identifier"].to_dict()

        # Load amonia data.
        amonia_df = pd.read_excel(self.data_path / "ammonia" / f"{month}m_ammonia.xlsx")

        amonia_df["metrics_identifier"] = [
            mapping_dict[v] for v in amonia_df["metrics_info_id"].to_list()
        ]

        # Load temperature, humidity, CO2 data.
        thc_df = pd.read_excel(self.data_path / "temp_humid_co2" / f"{month}m_thc.xlsx")

        thc_df["metrics_identifier"] = [
            mapping_dict[v] for v in thc_df["metrics_info_id"].to_list()
        ]

        # Load weather data.
        weather_df = pd.read_csv(self.data_path / "weather" / f"{month}m.csv")

        weather_df["metrics_identifier"] = [mapping_dict[v] for v in weather_df["metrics_info_id"]]

        return amonia_df, thc_df, weather_df

    def load_data_list(self, months: list[int]):
        """
        특정 범위의 데이터를 불러옵니다. metrics_identifier 컬럼을 추가합니다.

        Parameters
        ----------
        months : list[int]
            데이터를 불러올 월의 리스트.

        Returns
        -------
        amonia_df : pd.DataFrame
            암모니아 데이터.
        thc_df : pd.DataFrame
            온도, 습도, 이산화탄소 데이터.
        weather_df : pd.DataFrame
            기상 데이터.
        """
        amonia_df_list = []
        thc_df_list = []
        weather_df_list = []

        for month in months:
            print(f"Loading data for {month} month...")
            amonia_df, thc_df, weather_df = self.load_data(month)
            amonia_df_list.append(amonia_df)
            thc_df_list.append(thc_df)
            weather_df_list.append(weather_df)

        amonia_df = pd.concat(amonia_df_list)
        thc_df = pd.concat(thc_df_list)
        weather_df = pd.concat(weather_df_list)

        return amonia_df, thc_df, weather_df
