"""CEiT evaluation script — subcommands for each paper experiment.

Usage:
    uv run python scripts/evaluate.py same-type --config configs/eval.yaml
    uv run python scripts/evaluate.py cross-type --config configs/eval.yaml
    uv run python scripts/evaluate.py removal --config configs/eval.yaml
    uv run python scripts/evaluate.py placement --config configs/eval.yaml
    uv run python scripts/evaluate.py field --config configs/eval.yaml
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from ceit.config import Config
from ceit.data import DataFeeder, SensorType, col_to_type
from ceit.interpolation import create_prediction_grid
from ceit.optimization import (
    denorm_position,
    get_sensors_by_type,
    run_sensor_type_experiments,
    setup_predictors,
)

log = logging.getLogger(__name__)

# Broken sensors (paper §2)
BROKEN_SENSORS = ["FDS001T03", "FDS001H03"]

# Sensor types for main experiments (NH3 excluded from removal per paper)
MAIN_TYPES = [SensorType.INT_TEMP, SensorType.INT_HUMID, SensorType.INT_CO2]
ALL_TYPES = [*MAIN_TYPES, SensorType.INT_AMMONIA]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _init_predictors(cfg: Config):
    """Initialize model predictor, IDW baseline, and data feeder from config."""
    return setup_predictors(
        model_path=cfg.eval.checkpoint,
        data_path=cfg.data.path,
    )


def _get_same_type_inputs(
    data_feeder: DataFeeder, target: str, target_type: SensorType, include_external: bool = True
) -> list[str]:
    """Same-type input sensors excluding target and broken sensors."""
    same = [
        s
        for s in data_feeder.sensor_ids
        if s != target and s not in BROKEN_SENSORS and col_to_type(s) == target_type
    ]
    if include_external:
        ext = [s for s in data_feeder.sensor_ids if col_to_type(s).name.startswith("EXT")]
        same = same + [s for s in ext if s not in same]
    return same


def _get_all_inputs(data_feeder: DataFeeder, target: str) -> list[str]:
    """All input sensors excluding target and broken sensors."""
    return [s for s in data_feeder.sensor_ids if s != target and s not in BROKEN_SENSORS]


def _predict_rmse(
    predictor, data_feeder, target_sensor, input_sensors, sensor_type, start_date, end_date
) -> float:
    """Run prediction for a single target and return RMSE."""
    pred_df = predictor.predict(
        input_sensors=input_sensors,
        query_positions=[target_sensor],
        query_types=[sensor_type],
        start_time=start_date,
        end_time=end_date,
        step_mode="non_overlapping",
    )
    gt_df = data_feeder.get_ground_truth(
        query_positions=[target_sensor],
        query_types=[sensor_type],
        start_time=start_date,
        end_time=end_date,
        step_mode="non_overlapping",
    )
    pred_vals = pred_df["predicted_value"].values
    gt_vals = gt_df["ground_truth_value"].values
    n = min(len(pred_vals), len(gt_vals))
    return float(np.sqrt(np.mean((pred_vals[:n] - gt_vals[:n]) ** 2)))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def eval_same_type(cfg: Config) -> None:
    """Task 1: Same-type virtual sensing (leave-one-out per sensor type)."""
    predictor, naive, data_feeder = _init_predictors(cfg)
    results = {}

    for stype in ALL_TYPES:
        sensors = get_sensors_by_type(stype)
        per_sensor = {}

        for target in sensors:
            inputs = _get_same_type_inputs(data_feeder, target, stype)
            rmse_m = _predict_rmse(
                predictor,
                data_feeder,
                target,
                inputs,
                stype,
                cfg.eval.start_date,
                cfg.eval.end_date,
            )
            rmse_n = _predict_rmse(
                naive, data_feeder, target, inputs, stype, cfg.eval.start_date, cfg.eval.end_date
            )
            delta = (1 - rmse_m / rmse_n) * 100 if rmse_n > 0 else 0.0
            per_sensor[target] = {"ceit_rmse": rmse_m, "idw_rmse": rmse_n, "improvement_pct": delta}
            log.info(
                "%s target=%s  CEiT=%.4f  IDW=%.4f  Δ=%.1f%%",
                stype.name,
                target,
                rmse_m,
                rmse_n,
                delta,
            )

        rmses_m = [v["ceit_rmse"] for v in per_sensor.values()]
        rmses_n = [v["idw_rmse"] for v in per_sensor.values()]
        avg_m, std_m, avg_n = np.mean(rmses_m), np.std(rmses_m), np.mean(rmses_n)
        results[stype.name] = {
            "ceit_rmse": avg_m,
            "ceit_std": std_m,
            "idw_rmse": avg_n,
            "improvement_pct": (1 - avg_m / avg_n) * 100,
            "per_sensor": per_sensor,
        }
        log.info(
            "%s  CEiT=%.4f±%.4f  IDW=%.4f  Δ=%.1f%%",
            stype.name,
            avg_m,
            std_m,
            avg_n,
            results[stype.name]["improvement_pct"],
        )

    out = Path(cfg.eval.output_dir) / "same_type_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    log.info("Saved: %s", out)


def eval_cross_type(cfg: Config) -> None:
    """Task 2: Cross-type prediction (heterogeneous sensor input)."""
    predictor, _, data_feeder = _init_predictors(cfg)
    results = {}

    for stype in ALL_TYPES:
        sensors = get_sensors_by_type(stype)
        rmses_same, rmses_cross, target_ids = [], [], []

        for target in sensors:
            same_inputs = _get_same_type_inputs(data_feeder, target, stype)
            all_inputs = _get_all_inputs(data_feeder, target)

            rmse_same = _predict_rmse(
                predictor,
                data_feeder,
                target,
                same_inputs,
                stype,
                cfg.eval.start_date,
                cfg.eval.end_date,
            )
            rmse_cross = _predict_rmse(
                predictor,
                data_feeder,
                target,
                all_inputs,
                stype,
                cfg.eval.start_date,
                cfg.eval.end_date,
            )
            rmses_same.append(rmse_same)
            rmses_cross.append(rmse_cross)
            target_ids.append(target)

        same_arr = np.array(rmses_same)
        cross_arr = np.array(rmses_cross)
        avg_same = float(np.mean(same_arr))
        avg_cross = float(np.mean(cross_arr))
        std_same = float(np.std(same_arr))
        std_cross = float(np.std(cross_arr))
        delta_pct = (avg_cross - avg_same) / avg_same * 100
        results[stype.name] = {
            "same_type_rmse": avg_same,
            "cross_type_rmse": avg_cross,
            "same_type_std": std_same,
            "cross_type_std": std_cross,
            "delta_pct": delta_pct,
            "per_sensor": {
                tid: {
                    "same_rmse": float(s),
                    "cross_rmse": float(c),
                }
                for tid, s, c in zip(target_ids, rmses_same, rmses_cross, strict=True)
            },
        }
        log.info(
            "%s  same=%.4f (±%.4f)  cross=%.4f (±%.4f)  Δ=%.1f%%",
            stype.name, avg_same, std_same, avg_cross, std_cross, delta_pct,
        )

    out = Path(cfg.eval.output_dir) / "cross_type_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    log.info("Saved: %s", out)


def eval_removal(cfg: Config) -> None:
    """Task 3: Sensor removal experiment (Rm-Top3 / Rm-Bot3)."""
    predictor, _, data_feeder = _init_predictors(cfg)
    k = cfg.eval.k_remove
    all_results = []

    for stype in MAIN_TYPES:
        sensors = get_sensors_by_type(stype)
        per_target = {}

        for target in sensors:
            same_inputs = _get_same_type_inputs(data_feeder, target, stype, include_external=False)
            ext_inputs = [
                s for s in data_feeder.sensor_ids if col_to_type(s).name.startswith("EXT")
            ]

            # Extract attention — faithfully ported from original extract_attention_for_target()
            # NOTE: Indices are computed pre-NaN-filtering. This is safe because
            # test period (Apr 21 - May 13) has no NaN sensors after fault exclusion.
            # If extending to periods with sensor faults, indices must be recomputed
            # after NaN filtering in _create_model_input().
            input_sensors_for_attn = same_inputs + ext_inputs
            same_type_indices = [input_sensors_for_attn.index(s) for s in same_inputs]
            query_idx_in_seq = len(input_sensors_for_attn)  # query token position after all inputs

            try:
                attn_result = predictor.predict(
                    input_sensors=input_sensors_for_attn,
                    query_positions=[target],
                    query_types=[stype],
                    start_time=cfg.eval.start_date,
                    end_time=cfg.eval.end_date,
                    return_attention=True,
                    return_format="dict",
                )
                attn_weights = attn_result.get("attn_weights", [])
                if attn_weights and attn_weights[0] is not None:
                    attn_accum = np.zeros(len(same_inputs))
                    n_chunks = 0
                    for chunk_attn in attn_weights:
                        if chunk_attn is None:
                            continue
                        for layer_attn in chunk_attn:
                            attn_matrix = layer_attn[0].detach().cpu().numpy()  # [nhead, seq, seq]
                            for head_idx in range(attn_matrix.shape[0]):
                                for i, sensor_idx in enumerate(same_type_indices):
                                    attn_accum[i] += attn_matrix[
                                        head_idx, query_idx_in_seq, sensor_idx
                                    ]
                        n_chunks += 1
                    n_layers = len(attn_weights[0]) if attn_weights[0] is not None else 1
                    n_heads = attn_weights[0][0].shape[1] if attn_weights[0] is not None else 1
                    attn_accum /= n_chunks * n_layers * n_heads
                    mean_attn = {
                        same_inputs[i]: float(attn_accum[i]) for i in range(len(same_inputs))
                    }
                else:
                    mean_attn = {s: 1.0 / max(i + 1, 1) for i, s in enumerate(same_inputs)}
            except Exception:
                mean_attn = dict.fromkeys(same_inputs, 1.0)

            sorted_by_attn = sorted(mean_attn.items(), key=lambda x: x[1], reverse=True)
            top_k = [s for s, _ in sorted_by_attn[:k]]
            bot_k = [s for s, _ in sorted_by_attn[-k:]]

            # 6 conditions
            conditions = {}
            full_same = same_inputs + ext_inputs
            full_cross = _get_all_inputs(data_feeder, target)
            rm_top_same = [s for s in full_same if s not in top_k]
            rm_top_cross = [s for s in full_cross if s not in top_k]
            rm_bot_same = [s for s in full_same if s not in bot_k]
            rm_bot_cross = [s for s in full_cross if s not in bot_k]

            for name, inputs in [
                ("full_same", full_same),
                ("full_cross", full_cross),
                ("rm_top_same", rm_top_same),
                ("rm_top_cross", rm_top_cross),
                ("rm_bot_same", rm_bot_same),
                ("rm_bot_cross", rm_bot_cross),
            ]:
                if inputs:
                    conditions[name] = _predict_rmse(
                        predictor,
                        data_feeder,
                        target,
                        inputs,
                        stype,
                        cfg.eval.start_date,
                        cfg.eval.end_date,
                    )
                else:
                    conditions[name] = float("nan")

            per_target[target] = {"conditions": conditions, "top_k": top_k, "bot_k": bot_k}
            log.info(
                "%s target=%s full=%.4f rm_top=%.4f rm_bot=%.4f",
                stype.name,
                target,
                conditions["full_same"],
                conditions["rm_top_same"],
                conditions["rm_bot_same"],
            )

        # Aggregate
        agg = {}
        for cond in [
            "full_same",
            "full_cross",
            "rm_top_same",
            "rm_top_cross",
            "rm_bot_same",
            "rm_bot_cross",
        ]:
            vals = [
                v["conditions"][cond]
                for v in per_target.values()
                if not np.isnan(v["conditions"][cond])
            ]
            agg[cond] = float(np.mean(vals)) if vals else float("nan")

        all_results.append(
            {"sensor_type": stype.name, "k_remove": k, "aggregated": agg, "per_target": per_target}
        )

    out = Path(cfg.eval.output_dir) / f"removal_results_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "config": {"start": cfg.eval.start_date, "end": cfg.eval.end_date, "k": k},
                "results": all_results,
            },
            indent=2,
            default=str,
        )
    )
    log.info("Saved: %s", out)


def eval_placement(cfg: Config) -> None:
    """Task 4: Optimal sensor placement (exhaustive search)."""
    results = {}
    for stype in ALL_TYPES:
        log.info("Running placement for %s ...", stype.name)
        exp_results = run_sensor_type_experiments(
            sensor_type=stype,
            start_date=cfg.eval.start_date,
            end_date=cfg.eval.end_date,
            exclude_sensor_types=[t for t in ALL_TYPES if t != stype],
            output_dir=cfg.eval.output_dir,
            checkpoint_path=cfg.eval.checkpoint,
        )
        # Summarize RMSE curve
        from collections import defaultdict

        by_n: dict[int, list[tuple[float, list[str]]]] = defaultdict(list)
        for r in exp_results:
            by_n[len(r.actual_sensors)].append(
                (r.metrics.combined_rmse, list(r.actual_sensors))
            )
        curve = []
        for n in sorted(by_n):
            entries = by_n[n]
            vals = [v for v, _ in entries]
            best_idx = int(np.argmin(vals))
            curve.append(
                {
                    "n_sensors": n,
                    "best_rmse": float(min(vals)),
                    "avg_rmse": float(np.mean(vals)),
                    "worst_rmse": float(max(vals)),
                    "std_rmse": float(np.std(vals)),
                    "n_combinations": len(entries),
                    "all_rmses": [float(v) for v in vals],
                    "all_combinations": [list(c) for _, c in entries],
                    "best_combination": list(entries[best_idx][1]),
                }
            )
        results[stype.name] = curve
        log.info("%s: %d combinations tested", stype.name, len(exp_results))

    out = Path(cfg.eval.output_dir) / "placement_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    log.info("Saved: %s", out)


def eval_field(cfg: Config) -> None:
    """Task 5: Spatial field reconstruction (dense grid query)."""
    predictor, _, data_feeder = _init_predictors(cfg)

    # Build 3x3 grid from CO2 sensor positions (9 sensors in 3x3 grid, no faults).
    # position_dict holds normalized coordinates; predict() takes millimetres.
    co2_sensors = get_sensors_by_type(SensorType.INT_CO2)
    grid_3x3 = np.array([denorm_position(data_feeder.position_dict[s]) for s in co2_sensors[:9]])
    interp_grid = create_prediction_grid(grid_3x3, n=cfg.eval.grid_n)
    log.info("Interpolation grid: %d points (from %d original)", len(interp_grid), len(grid_3x3))

    out_dir = Path(cfg.eval.output_dir) / "field_reconstruction"
    out_dir.mkdir(parents=True, exist_ok=True)

    for stype in [SensorType.INT_TEMP, SensorType.INT_HUMID, SensorType.INT_CO2]:
        sensors = get_sensors_by_type(stype)
        ext = [s for s in data_feeder.sensor_ids if col_to_type(s).name.startswith("EXT")]
        input_sensors = sensors + ext

        query_positions = [tuple(p) for p in interp_grid]
        query_types = [stype] * len(query_positions)

        log.info("Predicting %s field (%d queries)...", stype.name, len(query_positions))
        result_df = predictor.predict(
            input_sensors=input_sensors,
            query_positions=query_positions,
            query_types=query_types,
            start_time=cfg.eval.start_date,
            end_time=cfg.eval.end_date,
            step_mode="non_overlapping",
        )
        csv_path = out_dir / f"field_{stype.name}.csv"
        result_df.to_csv(csv_path, index=False)
        log.info("Saved: %s (%d rows)", csv_path, len(result_df))

    meta = {
        "grid_n": cfg.eval.grid_n,
        "n_grid_points": len(interp_grid),
        "start_date": cfg.eval.start_date,
        "end_date": cfg.eval.end_date,
        "checkpoint": cfg.eval.checkpoint,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Field reconstruction complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SUBCOMMANDS = {
    "same-type": eval_same_type,
    "cross-type": eval_cross_type,
    "removal": eval_removal,
    "placement": eval_placement,
    "field": eval_field,
}


def main():
    """Parse CLI arguments and dispatch to the requested evaluation subcommand."""
    parser = argparse.ArgumentParser(description="CEiT evaluation")
    parser.add_argument("mode", choices=SUBCOMMANDS.keys(), help="Evaluation mode")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    args, overrides = parser.parse_known_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    cfg = Config.from_yaml(args.config)
    if overrides:
        cfg.apply_overrides(overrides)

    SUBCOMMANDS[args.mode](cfg)


if __name__ == "__main__":
    main()
