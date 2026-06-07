"""Curate experiment outputs into results/paper_results.json for git tracking.

Usage:
    uv run python scripts/curate_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_ROOT = PROJECT_ROOT / "outputs" / "eval"
OUTPUT_PATH = PROJECT_ROOT / "results" / "paper_results.json"

# Same-type baseline (deterministic same-type inference from one checkpoint) must
# be identical in both same_type_results.json and cross_type_results.json. A
# nonzero gap means the two files were produced from different model/code states.
SAME_CROSS_TOL = 1e-6


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _curate_same(eval_dir: Path) -> dict | None:
    """Re-emit same-type results in the legacy paper_results schema."""
    src = _load(eval_dir / "same_type_results.json")
    if src is None:
        return None
    return {
        stype: {
            "ceit_rmse": v["ceit_rmse"],
            "ceit_std": v["ceit_std"],
            "idw_rmse": v["idw_rmse"],
            "improvement_pct": v["improvement_pct"],
            "per_sensor": v["per_sensor"],
        }
        for stype, v in src.items()
    }


def _curate_cross(eval_dir: Path) -> dict | None:
    """Re-emit cross-type results in the legacy paper_results schema.

    Guards against stale cross-type artifacts: the ``same_type_rmse`` baseline
    recorded in ``cross_type_results.json`` is the same deterministic same-type
    inference as ``ceit_rmse`` in the sibling ``same_type_results.json``. If they
    disagree, the two files were generated from different checkpoint/code states
    and must not be mixed into the paper results, so curation aborts.
    """
    src = _load(eval_dir / "cross_type_results.json")
    if src is None:
        return None
    same = _load(eval_dir / "same_type_results.json")
    if same is not None:
        for stype, v in src.items():
            if stype not in same:
                continue
            cross_same = v["same_type_rmse"]
            ref_same = same[stype]["ceit_rmse"]
            if abs(cross_same - ref_same) > SAME_CROSS_TOL:
                raise SystemExit(
                    f"Stale cross-type artifact in {eval_dir}: {stype} "
                    f"same_type_rmse={cross_same} (cross_type_results.json) "
                    f"!= ceit_rmse={ref_same} (same_type_results.json), "
                    f"|Δ|={abs(cross_same - ref_same):.3e} > tol={SAME_CROSS_TOL:.0e}. "
                    f"Regenerate cross-type from the current checkpoint before curating."
                )
    out = {}
    for stype, v in src.items():
        entry = {
            "same_type_rmse": v["same_type_rmse"],
            "cross_type_rmse": v["cross_type_rmse"],
            "delta_pct": v["delta_pct"],
        }
        if "same_type_std" in v:
            entry["same_type_std"] = v["same_type_std"]
        if "cross_type_std" in v:
            entry["cross_type_std"] = v["cross_type_std"]
        if "per_sensor" in v:
            entry["per_sensor"] = v["per_sensor"]
        out[stype] = entry
    return out


def main() -> None:
    """Curate experiment outputs into ``results/paper_results.json``."""
    payload: dict[str, dict] = {}

    sections = [
        ("full_ceit", "full_ceit", _curate_same),
        ("no_type", "no_type", _curate_same),
        ("no_srt", "no_srt", _curate_same),
        ("perceiver", "perceiver", _curate_same),
        ("full_ceit_cross", "full_ceit", _curate_cross),
        ("no_type_cross", "no_type", _curate_cross),
    ]

    for key, run_dir, fn in sections:
        data = fn(EVAL_ROOT / run_dir)
        if data is not None:
            payload[key] = data
            print(f"  curated {key}  ({len(data)} sensor types)")
        else:
            print(f"  skipped {key}  (no source)")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
