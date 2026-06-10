"""Convert results/paper_results.json from physical keys to spatial labels.

Reads ``results/paper_results.json`` (curated by ``curate_results.py``,
keyed by physical sensor IDs such as ``FDS001T01``) and writes
``results/paper_results_spatial.json`` with the ``per_sensor`` blocks
re-keyed using ``sensor_index.display_label()`` (``T9``, ``N2``, ...).

This file is the single source of truth for paper authors writing
manuscript text — they should never have to consult the physical-key
JSON and translate mentally, which is the regression path that issue
#32 plan §11 M2 (dual JSON) was designed to close.

Aggregate keys (``ceit_rmse``, ``idw_rmse``, ``improvement_pct``, etc.)
are passed through unchanged.

Usage
-----

    uv run python scripts/relabel_results.py
    # or via the Makefile (PR-2a):
    make relabel

The Makefile ``all`` target chains ``curate`` → ``relabel`` automatically
so the spatial JSON stays in sync with paper_results.json on every
re-evaluation.

See ``docs/issue_32_spatial_refactor_plan.md`` §3 D4 and §11 M2.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ceit.sensor_index import display_label

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "results" / "paper_results.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "paper_results_spatial.json"

_SPATIAL_LABEL_RE = re.compile(r"^[THCN]\d+$")


def _relabel_per_sensor(per_sensor: dict[str, dict]) -> dict[str, dict]:
    """Re-key a per_sensor dict from physical IDs to spatial labels.

    Entries whose key is not a known physical ID are passed through
    unchanged (e.g., aggregate placeholders). ``display_label`` raises
    ``KeyError`` only for truly unknown IDs, which surfaces drift between
    the curator and sensor_index.
    """
    relabeled: dict[str, dict] = {}
    for physical_id, metrics in per_sensor.items():
        try:
            spatial = display_label(physical_id)
        except KeyError:
            # Pass through unknown keys — caller will see and decide.
            relabeled[physical_id] = metrics
            continue
        relabeled[spatial] = metrics
    return relabeled


def _relabel_type_block(type_block: dict) -> dict:
    """Re-key a single type block (e.g., ``INT_TEMP``)."""
    out = {}
    for k, v in type_block.items():
        if k == "per_sensor" and isinstance(v, dict):
            out[k] = _relabel_per_sensor(v)
        else:
            out[k] = v
    return out


def _relabel_variant(variant_block: dict) -> dict:
    """Re-key all type blocks under one variant (e.g., ``full_ceit``)."""
    out = {}
    for type_name, type_block in variant_block.items():
        if isinstance(type_block, dict):
            out[type_name] = _relabel_type_block(type_block)
        else:
            out[type_name] = type_block
    return out


def relabel(data: dict) -> dict:
    """Re-key every per_sensor block in the curated results dict."""
    out = {}
    for variant, variant_block in data.items():
        if isinstance(variant_block, dict):
            out[variant] = _relabel_variant(variant_block)
        else:
            out[variant] = variant_block
    return out


def _sanity_check(spatial: dict) -> None:
    """Verify all per_sensor keys match the spatial label regex.

    Skipped keys (unknown physical IDs) would still match the original
    pattern and fail this check, surfacing the drift.
    """
    bad: list[tuple[str, str, str]] = []
    for variant, variant_block in spatial.items():
        if not isinstance(variant_block, dict):
            continue
        for type_name, type_block in variant_block.items():
            if not isinstance(type_block, dict):
                continue
            for sensor_key in type_block.get("per_sensor", {}):
                if not _SPATIAL_LABEL_RE.match(sensor_key):
                    bad.append((variant, type_name, sensor_key))
    if bad:
        raise RuntimeError(
            "relabel failed sanity check — these per_sensor keys are not "
            f"spatial labels: {bad}"
        )


def main() -> None:
    data = json.loads(INPUT_PATH.read_text())
    spatial = relabel(data)
    _sanity_check(spatial)
    OUTPUT_PATH.write_text(json.dumps(spatial, indent=2, ensure_ascii=False))
    n_variants = len(spatial)
    n_per_sensor = sum(
        len(t.get("per_sensor", {}))
        for v in spatial.values() if isinstance(v, dict)
        for t in v.values() if isinstance(t, dict)
    )
    print(f"Wrote {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  variants: {n_variants}")
    print(f"  total per_sensor entries (spatial-keyed): {n_per_sensor}")


if __name__ == "__main__":
    main()
