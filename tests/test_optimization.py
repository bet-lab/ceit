"""센서 최적화 모듈 테스트."""

import sys
from datetime import datetime
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ceit.optimization import (
    MetricResult,
    SensorType,
    calculate_metrics_with_naive,
    generate_sensor_combinations,
    get_combination_count,
    get_risk_intervals_by_type,
    get_sensor_pools,
    get_sensors_by_type,
    get_tolerance_by_type,
    run_prediction_experiment,
    setup_predictors,
)


def test_sensor_pools():
    """센서 풀 구성 테스트."""
    print("=" * 60)
    print("TEST 1: 센서 풀 구성 테스트")
    print("=" * 60)

    pools = get_sensor_pools()

    # 각 센서 타입별 개수 확인
    assert len(pools.temperature) == 8, (
        f"온도 센서는 8개여야 함 (T03 제외), 실제: {len(pools.temperature)}"
    )
    assert len(pools.humidity) == 8, (
        f"습도 센서는 8개여야 함 (H03 제외), 실제: {len(pools.humidity)}"
    )
    assert len(pools.co2) == 9, f"CO2 센서는 9개여야 함, 실제: {len(pools.co2)}"
    assert len(pools.ammonia) == 6, f"암모니아 센서는 6개여야 함, 실제: {len(pools.ammonia)}"

    # 고장난 센서 제외 확인
    assert "FDS001T03" not in pools.temperature, "T03은 제외되어야 함"
    assert "FDS001H03" not in pools.humidity, "H03은 제외되어야 함"

    print("✅ 센서 풀 구성 정상")
    print(f"  - 온도: {len(pools.temperature)}개 (T03 제외)")
    print(f"  - 습도: {len(pools.humidity)}개 (H03 제외)")
    print(f"  - CO2: {len(pools.co2)}개")
    print(f"  - 암모니아: {len(pools.ammonia)}개")
    print()

    return "PASS"


def test_sensor_combinations():
    """센서 조합 생성 테스트."""
    print("=" * 60)
    print("TEST 2: 센서 조합 생성 테스트")
    print("=" * 60)

    # CO2 센서로 테스트 (9개 중 3개 선택)
    sensor_type = SensorType.INT_CO2
    n_actual = 3

    combinations = generate_sensor_combinations(sensor_type, n_actual)
    expected_count = get_combination_count(sensor_type, n_actual)

    assert len(combinations) == expected_count, (
        f"조합 개수 불일치: {len(combinations)} != {expected_count}"
    )
    assert expected_count == 84, f"C(9,3) = 84여야 함, 실제: {expected_count}"

    # 각 조합 검증
    for actual, virtual in combinations:
        assert len(actual) == n_actual, f"실제 센서 개수: {len(actual)} != {n_actual}"
        assert len(virtual) == 9 - n_actual, f"가상 센서 개수: {len(virtual)} != {9 - n_actual}"
        assert len(set(actual) & set(virtual)) == 0, "실제와 가상 센서가 겹침"
        assert len(actual) + len(virtual) == 9, "전체 센서 개수가 9개가 아님"

    print(f"✅ {sensor_type.name} 센서 조합 생성 정상")
    print("  - 전체 센서: 9개")
    print(f"  - 실제 사용: {n_actual}개")
    print(f"  - 가상 센서: {9 - n_actual}개")
    print(f"  - 생성된 조합: {len(combinations)}개")
    print()

    # 다른 센서 타입들도 테스트
    test_cases = [
        (SensorType.INT_TEMP, 2, 28),  # C(8,2) = 28
        (SensorType.INT_HUMID, 3, 56),  # C(8,3) = 56
        (SensorType.INT_AMMONIA, 2, 15),  # C(6,2) = 15
    ]

    for sensor_type, n_actual, expected in test_cases:
        count = get_combination_count(sensor_type, n_actual)
        assert count == expected, (
            f"{sensor_type.name}: C({len(get_sensors_by_type(sensor_type))},{n_actual}) = {expected}, 실제: {count}"
        )
        print(f"✅ {sensor_type.name}: {count}개 조합 확인")

    print()
    return "PASS"


def test_prediction_experiment():
    """예측 실험 테스트."""
    print("=" * 60)
    print("TEST 3: 예측 실험 테스트")
    print("=" * 60)

    try:
        # 예측기 초기화
        predictor, naive_predictor, data_feeder = setup_predictors()
        print("✅ 예측기 초기화 성공")
    except Exception as e:
        print(f"❌ 예측기 초기화 실패: {e}")
        return "FAIL"

    # 간단한 조합으로 테스트
    sensor_type = SensorType.INT_CO2
    combinations = generate_sensor_combinations(sensor_type, 5)
    actual_sensors, virtual_sensors = combinations[0]
    virtual_sensors = virtual_sensors[:2]  # 2개만 테스트

    print(f"  - 실제 센서: {len(actual_sensors)}개")
    print(f"  - 가상 센서: {len(virtual_sensors)}개")

    # 예측 실행
    model_result, naive_result, gt_result = run_prediction_experiment(
        actual_sensors=actual_sensors,
        virtual_sensors=virtual_sensors,
        start_date="2023-05-01",
        end_date="2023-05-02",  # 1일간
        predictor=predictor,
        naive_predictor=naive_predictor,
        data_feeder=data_feeder,
    )

    # 결과 검증
    assert not model_result.empty, "모델 예측 결과가 비어있음"
    assert not naive_result.empty, "나이브 예측 결과가 비어있음"
    assert not gt_result.empty, "실제 값이 비어있음"

    # 길이 일치 확인
    assert len(model_result) == len(naive_result) == len(gt_result), (
        f"결과 길이 불일치: 모델={len(model_result)}, 나이브={len(naive_result)}, 실제={len(gt_result)}"
    )

    print("✅ 예측 실험 정상 실행")
    print(f"  - 예측 결과: {len(model_result)}개 데이터포인트")
    print(f"  - 시간 범위: {model_result['timestamp'].min()} ~ {model_result['timestamp'].max()}")

    # 센서 타입 제외 테스트
    print("\n센서 타입 제외 기능 테스트:")
    exclude_types = [SensorType.INT_HUMID, SensorType.EXT_TEMP]

    _model_result2, _, _ = run_prediction_experiment(
        actual_sensors=actual_sensors,
        virtual_sensors=virtual_sensors,
        start_date="2023-05-01",
        end_date="2023-05-02",
        predictor=predictor,
        naive_predictor=naive_predictor,
        data_feeder=data_feeder,
        exclude_sensor_types=exclude_types,
    )

    print("✅ 센서 타입 제외 기능 정상")
    print(f"  - 제외 타입: {[t.name for t in exclude_types]}")
    print()

    return "PASS"


def test_metric_calculation():
    """메트릭 계산 테스트."""
    print("=" * 60)
    print("TEST 4: 메트릭 계산 테스트")
    print("=" * 60)

    # 예측기 초기화
    predictor, naive_predictor, data_feeder = setup_predictors()

    # 각 센서 타입별 테스트
    test_cases = [
        (SensorType.INT_CO2, 50.0, "ppm"),
        (SensorType.INT_TEMP, 0.5, "°C"),
        (SensorType.INT_HUMID, 3.0, "%"),
        (SensorType.INT_AMMONIA, 2.0, "ppm"),
    ]

    for sensor_type, expected_tolerance, unit in test_cases:
        # 허용 오차 확인
        tolerance = get_tolerance_by_type(sensor_type)
        assert tolerance == expected_tolerance, (
            f"{sensor_type.name} 허용 오차: {tolerance} != {expected_tolerance}"
        )

        # 리스크 구간 확인
        risk_intervals = get_risk_intervals_by_type(sensor_type)
        assert len(risk_intervals) == 4, f"{sensor_type.name} 리스크 구간은 4개여야 함"

        print(f"✅ {sensor_type.name} 메트릭 설정 확인")
        print(f"  - 허용 오차: ±{tolerance}{unit}")
        print(f"  - 리스크 구간: {len(risk_intervals)}개")

    # 실제 메트릭 계산 테스트
    print("\n실제 메트릭 계산 테스트:")

    sensor_type = SensorType.INT_CO2
    combinations = generate_sensor_combinations(sensor_type, 6)
    actual_sensors, virtual_sensors = combinations[0]
    virtual_sensors = virtual_sensors[:2]

    # 예측 실행
    model_result, naive_result, gt_result = run_prediction_experiment(
        actual_sensors=actual_sensors,
        virtual_sensors=virtual_sensors,
        start_date="2023-05-01",
        end_date="2023-05-02",
        predictor=predictor,
        naive_predictor=naive_predictor,
        data_feeder=data_feeder,
    )

    # 메트릭 계산
    model_metrics, _naive_metrics = calculate_metrics_with_naive(
        model_result, naive_result, gt_result, virtual_sensors, sensor_type
    )

    # 메트릭 검증
    assert isinstance(model_metrics, MetricResult), "모델 메트릭이 MetricResult 타입이어야 함"
    assert model_metrics.combined_mae >= 0, "MAE는 0 이상이어야 함"
    assert model_metrics.combined_rmse >= model_metrics.combined_mae, "RMSE >= MAE여야 함"
    assert 0 <= model_metrics.combined_coverage <= 100, "Coverage는 0-100% 범위여야 함"
    assert model_metrics.combined_risk_score >= 0, "Risk Score는 0 이상이어야 함"
    assert len(model_metrics.sensor_metrics) == len(virtual_sensors), "개별 센서 메트릭 개수 불일치"

    print("✅ 메트릭 계산 정상")
    print(f"  - MAE: {model_metrics.combined_mae:.2f} ppm")
    print(f"  - RMSE: {model_metrics.combined_rmse:.2f} ppm")
    print(f"  - Coverage@{tolerance}ppm: {model_metrics.combined_coverage:.1f}%")
    print(f"  - CMAE: {model_metrics.combined_cmae:.2f} ppm")
    print(f"  - Risk Score: {model_metrics.combined_risk_score:.2f}")
    print(f"  - 개별 센서 메트릭: {len(model_metrics.sensor_metrics)}개")
    print()

    return "PASS"


def run_all_tests(output_file="test_results.txt"):
    """모든 테스트 실행 및 결과 저장."""
    # 출력을 파일과 콘솔에 동시에 기록
    import io
    from contextlib import redirect_stdout

    # StringIO로 출력 캡처
    output = io.StringIO()

    # 테스트 시작 시간
    start_time = datetime.now()

    # 헤더 출력
    header = f"""
╔══════════════════════════════════════════════════════════╗
║           센서 최적화 모듈 테스트 결과                      ║
║           {start_time.strftime("%Y-%m-%d %H:%M:%S")}                            ║
╚══════════════════════════════════════════════════════════╝
"""
    print(header)
    output.write(header)

    # 테스트 함수들
    tests = [
        ("센서 풀 구성", test_sensor_pools),
        ("센서 조합 생성", test_sensor_combinations),
        ("예측 실험", test_prediction_experiment),
        ("메트릭 계산", test_metric_calculation),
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

테스트 결과:
"""
    print(summary)
    output.write(summary)

    passed = 0
    failed = 0

    for test_name, result in results:
        status = "✅ PASS" if result == "PASS" else "❌ FAIL"
        line = f"  {test_name:20s} : {status}\n"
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
    success = run_all_tests("test_optimization_results.txt")

    # 종료 코드 설정 (CI/CD용)
    sys.exit(0 if success else 1)
