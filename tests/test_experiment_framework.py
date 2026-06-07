"""전체 실험 프레임워크 테스트."""

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd

from ceit.optimization import (
    ExperimentResult,
    MetricResult,
    OptimalConfiguration,
    SensorType,
    find_optimal_sensor_configuration,
    reproduce_experiment,
    run_sensor_type_experiments,
)


def test_full_experiment_pipeline():
    """전체 실험 파이프라인 테스트."""
    print("=" * 60)
    print("TEST: 전체 실험 파이프라인")
    print("=" * 60)

    # 임시 디렉토리 생성
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"임시 디렉토리: {temp_dir}")

        # 1. 실험 실행
        print("\n1. 실험 실행 중...")
        results = run_sensor_type_experiments(
            sensor_type=SensorType.INT_CO2,
            n_actual_list=[2, 3],  # 빠른 테스트
            start_date="2023-05-01",
            end_date="2023-05-02",
            max_combinations=3,
            save_timeseries_top_n=1,
            output_dir=temp_dir,
            verbose=False,
        )

        assert len(results) > 0, "실험 결과가 비어있음"
        print(f"✅ {len(results)}개 실험 완료")

        # 2. 결과 파일 검증
        print("\n2. 결과 파일 검증...")
        output_dirs = list(Path(temp_dir).glob("INT_CO2/*"))
        assert len(output_dirs) == 1, "출력 디렉토리가 생성되지 않음"

        output_dir = output_dirs[0]
        summary_file = output_dir / "summary.json"
        assert summary_file.exists(), "summary.json이 생성되지 않음"

        # summary.json 내용 검증
        with open(summary_file) as f:
            summary = json.load(f)

        assert summary["sensor_type"] == "INT_CO2"
        assert summary["n_experiments"] == len(results)
        assert "best_coverage" in summary
        print("✅ summary.json 검증 완료")

        # 3. 상위 결과 시계열 파일 검증
        print("\n3. 시계열 파일 검증...")
        top_dirs = list(output_dir.glob("top_*"))
        assert len(top_dirs) >= 1, "상위 결과 디렉토리가 생성되지 않음"

        top_dir = top_dirs[0]
        required_files = ["predictions.csv", "naive.csv", "ground_truth.csv", "result.json"]
        for filename in required_files:
            file_path = top_dir / filename
            assert file_path.exists(), f"{filename}이 생성되지 않음"

        print("✅ 시계열 파일 검증 완료")

        # 4. 최적 구성 분석
        print("\n4. 최적 구성 분석...")
        optimal_config = find_optimal_sensor_configuration(results=results, verbose=False)

        assert isinstance(optimal_config, OptimalConfiguration)
        assert optimal_config.sensor_type == SensorType.INT_CO2
        assert len(optimal_config.performance_curve) > 0
        assert len(optimal_config.recommendations) > 0
        print("✅ 최적 구성 분석 완료")

        # 5. 실험 재실행 테스트
        print("\n5. 실험 재실행...")
        best_result = max(results, key=lambda x: x.metrics.combined_coverage)
        reproduced = reproduce_experiment(best_result, include_timeseries=False)

        assert reproduced.experiment_id.endswith("_reproduced")
        assert reproduced.sensor_type == best_result.sensor_type
        assert len(reproduced.actual_sensors) == len(best_result.actual_sensors)
        print("✅ 실험 재실행 완료")

        return "PASS"


def test_experiment_result_serialization():
    """ExperimentResult 직렬화 테스트."""
    print("=" * 60)
    print("TEST: ExperimentResult 직렬화")
    print("=" * 60)

    # 테스트 데이터 생성
    metrics = MetricResult()
    metrics.combined_mae = 100.5
    metrics.combined_coverage = 85.2

    result = ExperimentResult(
        experiment_id="test_experiment",
        sensor_type=SensorType.INT_CO2,
        actual_sensors=["FDS001C01", "FDS001C02"],
        virtual_sensors=["FDS001C03"],
        metrics=metrics,
        experiment_config={"start_date": "2023-05-01", "end_date": "2023-05-02", "n_actual": 2},
    )

    # 가짜 시계열 데이터 추가
    result.predictions = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-05-01", periods=5, freq="30min"),
            "predicted_value": [100, 105, 110, 108, 112],
            "sensor_type": "INT_CO2",
            "query_index": [0, 0, 0, 0, 0],
        }
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        # 1. JSON 저장/로드 테스트
        print("\n1. JSON 직렬화 테스트...")
        json_path = Path(temp_dir) / "test_result.json"
        result.save_to_json(str(json_path), include_timeseries=True)

        assert json_path.exists(), "JSON 파일이 생성되지 않음"

        # JSON 내용 검증
        with open(json_path) as f:
            data = json.load(f)

        assert data["experiment_id"] == "test_experiment"
        assert data["sensor_type"] == "INT_CO2"
        assert data["has_timeseries"]
        print("✅ JSON 저장 완료")

        # 2. Pickle 저장/로드 테스트
        print("\n2. Pickle 직렬화 테스트...")
        pickle_path = Path(temp_dir) / "test_result.pkl"
        result.save_to_pickle(str(pickle_path))

        loaded_result = ExperimentResult.load_from_pickle(str(pickle_path))

        assert loaded_result.experiment_id == result.experiment_id
        assert loaded_result.sensor_type == result.sensor_type
        assert len(loaded_result.actual_sensors) == len(result.actual_sensors)
        assert loaded_result.metrics.combined_mae == result.metrics.combined_mae
        print("✅ Pickle 저장/로드 완료")

        # 3. 시계열 별도 저장/로드 테스트
        print("\n3. 시계열 별도 저장/로드...")
        timeseries_dir = Path(temp_dir) / "timeseries"
        result.save_timeseries(str(timeseries_dir))

        # 시계열 데이터 제거 후 다시 로드
        result.clear_timeseries()
        assert result.predictions is None

        result.load_timeseries(str(timeseries_dir))
        assert result.predictions is not None
        assert len(result.predictions) == 5
        print("✅ 시계열 별도 저장/로드 완료")

        return "PASS"


def test_optimal_configuration_analysis():
    """최적 구성 분석 알고리즘 테스트."""
    print("=" * 60)
    print("TEST: 최적 구성 분석 알고리즘")
    print("=" * 60)

    # 가짜 실험 결과 생성
    print("\n가짜 실험 결과 생성...")
    fake_results = []

    # 센서 개수별로 다양한 성능의 결과 생성
    for n_sensors in [2, 3, 4, 5]:
        for i in range(5):  # 각 센서 개수당 5개 조합
            metrics = MetricResult()
            # 센서 개수가 많을수록 약간 더 좋은 성능 (노이즈 포함)
            base_coverage = 60 + n_sensors * 5 + np.random.normal(0, 3)
            metrics.combined_coverage = max(0, min(100, base_coverage))
            metrics.combined_mae = 100 - base_coverage / 2 + np.random.normal(0, 5)

            result = ExperimentResult(
                experiment_id=f"fake_n{n_sensors}_c{i}",
                sensor_type=SensorType.INT_CO2,
                actual_sensors=[f"sensor_{j}" for j in range(n_sensors)],
                virtual_sensors=[f"virtual_{j}" for j in range(2)],
                metrics=metrics,
                experiment_config={"n_actual": n_sensors},
            )
            fake_results.append(result)

    print(f"✅ {len(fake_results)}개 가짜 결과 생성")

    # 최적 구성 분석 실행
    print("\n최적 구성 분석 실행...")
    optimal_config = find_optimal_sensor_configuration(
        results=fake_results,
        coverage_thresholds={"basic": 65, "standard": 70, "premium": 75},
        verbose=False,
    )

    # 결과 검증
    assert isinstance(optimal_config, OptimalConfiguration)
    assert optimal_config.sensor_type == SensorType.INT_CO2

    # 성능 곡선 검증
    assert len(optimal_config.performance_curve) == 4  # 2,3,4,5 센서
    for data in optimal_config.performance_curve:
        assert "n_sensors" in data
        assert "best_coverage" in data
        assert "avg_coverage" in data
        assert data["n_combinations"] == 5

    # Knee point 검증
    if optimal_config.knee_point:
        assert "n_sensors" in optimal_config.knee_point
        assert "coverage" in optimal_config.knee_point
        assert "cost_efficiency" in optimal_config.knee_point
        print(f"✅ Knee point: {optimal_config.knee_point['n_sensors']}개 센서")

    # 권장사항 검증
    assert len(optimal_config.recommendations) > 0
    for level, rec in optimal_config.recommendations.items():
        assert "recommended_sensors" in rec
        assert "achieved_coverage" in rec
        if rec["recommended_sensors"] is not None:
            print(
                f"✅ {level}: {rec['recommended_sensors']}개 센서 ({rec['achieved_coverage']:.1f}%)"
            )

    # ROI 분석 검증
    roi_curve = optimal_config.cost_benefit_analysis["roi_curve"]
    assert len(roi_curve) == 4
    for roi_data in roi_curve:
        assert "n_sensors" in roi_data
        assert "roi" in roi_data
        assert "marginal_roi" in roi_data

    print("✅ 최적 구성 분석 검증 완료")

    return "PASS"


def test_performance_metrics():
    """성능 메트릭 계산 테스트."""
    print("=" * 60)
    print("TEST: 성능 메트릭 계산")
    print("=" * 60)

    # 테스트 데이터 생성 (완벽한 예측)
    print("\n1. 완벽한 예측 테스트...")
    predictions = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-05-01", periods=10, freq="30min"),
            "predicted_value": [100, 105, 110, 108, 112, 115, 118, 120, 116, 114],
            "query_index": [0] * 10,
        }
    )

    ground_truth = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-05-01", periods=10, freq="30min"),
            "ground_truth_value": [100, 105, 110, 108, 112, 115, 118, 120, 116, 114],  # 동일
            "query_index": [0] * 10,
        }
    )

    from ceit.optimization import calculate_metrics

    metrics = calculate_metrics(
        predictions=predictions,
        ground_truth=ground_truth,
        virtual_sensors=["test_sensor"],
        sensor_type=SensorType.INT_CO2,
    )

    # 완벽한 예측이므로 오차가 0이어야 함
    assert metrics.combined_mae == 0.0, f"MAE should be 0, got {metrics.combined_mae}"
    assert metrics.combined_rmse == 0.0, f"RMSE should be 0, got {metrics.combined_rmse}"
    assert metrics.combined_coverage == 100.0, (
        f"Coverage should be 100%, got {metrics.combined_coverage}"
    )
    assert metrics.combined_cmae == 0.0, f"CMAE should be 0, got {metrics.combined_cmae}"
    print("✅ 완벽한 예측 메트릭 검증")

    # 테스트 데이터 생성 (일정한 오차)
    print("\n2. 일정한 오차 테스트...")
    predictions_error = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-05-01", periods=10, freq="30min"),
            "predicted_value": [110, 115, 120, 118, 122, 125, 128, 130, 126, 124],  # +10 오차
            "query_index": [0] * 10,
        }
    )

    metrics_error = calculate_metrics(
        predictions=predictions_error,
        ground_truth=ground_truth,
        virtual_sensors=["test_sensor"],
        sensor_type=SensorType.INT_CO2,
    )

    # +10 일정한 오차
    assert abs(metrics_error.combined_mae - 10.0) < 0.1, (
        f"MAE should be ~10, got {metrics_error.combined_mae}"
    )
    assert abs(metrics_error.combined_rmse - 10.0) < 0.1, (
        f"RMSE should be ~10, got {metrics_error.combined_rmse}"
    )
    # CO2 허용오차 50ppm이므로 10ppm 오차는 모두 허용범위 내
    assert metrics_error.combined_coverage == 100.0, (
        f"Coverage should be 100%, got {metrics_error.combined_coverage}"
    )
    print("✅ 일정한 오차 메트릭 검증")

    return "PASS"


def run_all_experiment_tests(output_file="test_experiment_results.txt"):
    """모든 실험 프레임워크 테스트 실행."""
    # 출력을 파일과 콘솔에 동시에 기록
    import io
    from contextlib import redirect_stdout

    output = io.StringIO()

    # 테스트 시작 시간
    start_time = datetime.now()

    # 헤더 출력
    header = f"""
╔══════════════════════════════════════════════════════════╗
║              실험 프레임워크 테스트 결과                     ║
║              {start_time.strftime("%Y-%m-%d %H:%M:%S")}                            ║
╚══════════════════════════════════════════════════════════╝
"""
    print(header)
    output.write(header)

    # 테스트 함수들
    tests = [
        ("전체 실험 파이프라인", test_full_experiment_pipeline),
        ("ExperimentResult 직렬화", test_experiment_result_serialization),
        ("최적 구성 분석", test_optimal_configuration_analysis),
        ("성능 메트릭 계산", test_performance_metrics),
    ]

    results = []

    # 각 테스트 실행
    for test_name, test_func in tests:
        try:
            # 콘솔과 StringIO에 동시 출력
            with redirect_stdout(output):
                result = test_func()

            # 콘솔에도 출력
            test_func()

            results.append((test_name, result))
        except Exception as e:
            error_msg = f"\n❌ {test_name} 테스트 실패: {e}\n"
            print(error_msg)
            output.write(error_msg)
            results.append((test_name, "FAIL"))

    # 테스트 종료 시간
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # 요약 출력
    summary = """
╔══════════════════════════════════════════════════════════╗
║                    테스트 요약                              ║
╚══════════════════════════════════════════════════════════╝

실험 프레임워크 테스트 결과:
"""
    print(summary)
    output.write(summary)

    passed = 0
    failed = 0

    for test_name, result in results:
        status = "✅ PASS" if result == "PASS" else "❌ FAIL"
        line = f"  {test_name:25s} : {status}\n"
        print(line, end="")
        output.write(line)

        if result == "PASS":
            passed += 1
        else:
            failed += 1

    footer = f"""
총 테스트: {len(tests)}개
통과: {passed}개
실패: {failed}개
실행 시간: {duration:.2f}초

테스트 완료: {end_time.strftime("%Y-%m-%d %H:%M:%S")}
"""
    print(footer)
    output.write(footer)

    # 파일로 저장
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(output.getvalue())

    print(f"\n📄 테스트 결과가 '{output_file}'에 저장되었습니다.")

    return passed == len(tests)


if __name__ == "__main__":
    import sys

    # 테스트 실행
    success = run_all_experiment_tests("test_experiment_framework_results.txt")

    # 종료 코드 설정 (CI/CD용)
    sys.exit(0 if success else 1)
