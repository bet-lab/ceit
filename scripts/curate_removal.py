"""Curate the sensor-removal eval output into a stable spatial SSOT.

The removal experiment (``scripts/evaluate.py removal``) writes a
timestamped raw file under ``outputs/eval/full_ceit/removal_results_*.json``
keyed by physical sensor IDs (``FDS001T01``). That file is the **only**
source backing manuscript Table 11 (``tab:removal_results``), yet — unlike
the same/cross/ablation results — it was never promoted into ``results/``.
This script closes that gap, mirroring the ``curate -> relabel`` pattern
that produces ``results/paper_results_spatial.json``.

It reads the latest canonical removal output, re-keys ``per_target`` /
``top_k`` / ``bot_k`` from physical IDs to spatial display labels
(``T9``, ``C4``, ...), and writes
``results/removal_results_spatial.json`` with a ``_provenance`` block.

Integrity guard: each type's ``aggregated.full_same`` (no-removal,
same-type RMSE) is checked against ``full_ceit[type].ceit_rmse`` in
``results/paper_results_spatial.json``; a mismatch means the picked
removal run is from a different checkpoint than the main SSOT and the
script aborts rather than emit an inconsistent file.

Usage
-----

    uv run python scripts/curate_removal.py
    # or via the Makefile:
    make curate-removal

NH3 is intentionally absent: the removal experiment excludes it (only six
NH3 sensors; leave-one-out cannot form non-overlapping HighAttn3/LowAttn3
sets). The output therefore contains INT_TEMP, INT_HUMID, INT_CO2 only.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from ceit.sensor_index import display_label

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REMOVAL_DIR = PROJECT_ROOT / "outputs" / "eval" / "full_ceit"
MAIN_SSOT = PROJECT_ROOT / "results" / "paper_results_spatial.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "removal_results_spatial.json"
CHECKPOINT = "outputs/checkpoints/full_ceit/best_swa_model.pth"

_SPATIAL_LABEL_RE = re.compile(r"^[THCN]\d+$")
_AGG_KEYS = (
    "full_same",
    "full_cross",
    "rm_top_same",
    "rm_top_cross",
    "rm_bot_same",
    "rm_bot_cross",
)
_RMSE_TOL = 1e-6  # full_same vs main SSOT must match to numerical precision


def _latest_removal_file() -> Path:
    candidates = sorted(REMOVAL_DIR.glob("removal_results_*.json"))
    if not candidates:
        raise FileNotFoundError(f"no removal_results_*.json under {REMOVAL_DIR}")
    return candidates[-1]  # filenames carry YYYYMMDD_HHMMSS -> last == newest


def _relabel_ids(ids: list[str]) -> list[str]:
    return [display_label(s) for s in ids]


def _relabel_per_target(per_target: dict) -> dict:
    out: dict[str, dict] = {}
    for physical_id, block in per_target.items():
        spatial = display_label(physical_id)
        relabeled = dict(block)
        for k in ("top_k", "bot_k"):
            if k in relabeled:
                relabeled[k] = _relabel_ids(relabeled[k])
        out[spatial] = relabeled
    return out


def _guard_against_main_ssot(curated: dict) -> None:
    main = json.loads(MAIN_SSOT.read_text())["full_ceit"]
    bad: list[tuple[str, float, float]] = []
    for type_name, block in curated.items():
        if type_name.startswith("_"):
            continue
        fs = block["aggregated"]["full_same"]
        ref = main[type_name]["ceit_rmse"]
        if abs(fs - ref) > _RMSE_TOL:
            bad.append((type_name, fs, ref))
    if bad:
        raise RuntimeError(
            "removal run is inconsistent with the main SSOT "
            "(full_same != full_ceit.ceit_rmse); refusing to write. "
            f"Mismatches: {bad}"
        )


def _sanity_check(curated: dict) -> None:
    bad: list[str] = []
    for type_name, block in curated.items():
        if type_name.startswith("_"):
            continue
        for key in block.get("per_target", {}):
            if not _SPATIAL_LABEL_RE.match(key):
                bad.append(key)
    if bad:
        raise RuntimeError(f"non-spatial per_target keys after relabel: {bad}")


def main() -> None:
    src = _latest_removal_file()
    raw = json.loads(src.read_text())
    cfg = raw.get("config", {})

    curated: dict = {
        "_provenance": {
            "source": str(src.relative_to(PROJECT_ROOT)),
            "checkpoint": CHECKPOINT,
            "window": f"{cfg.get('start')}..{cfg.get('end')}",
            "k": cfg.get("k"),
            "backs": "manuscript Table 11 (tab:removal_results)",
            "generated_by": "scripts/curate_removal.py",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": (
                "aggregated.* are leave-one-out mean RMSE across targets; "
                "_same = same-type input only, _cross = heterogeneous input "
                "included. NH3 excluded by design."
            ),
        }
    }
    for result in raw["results"]:
        type_name = result["sensor_type"]
        curated[type_name] = {
            "aggregated": {k: result["aggregated"][k] for k in _AGG_KEYS},
            "per_target": _relabel_per_target(result.get("per_target", {})),
        }

    _guard_against_main_ssot(curated)
    _sanity_check(curated)

    OUTPUT_PATH.write_text(json.dumps(curated, indent=2, ensure_ascii=False))

    types = [k for k in curated if not k.startswith("_")]
    print(f"Wrote {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  source : {curated['_provenance']['source']}")
    print(f"  types  : {types}")
    for t in types:
        a = curated[t]["aggregated"]
        print(
            f"  {t:12} full_same={a['full_same']:.4f} full_cross={a['full_cross']:.4f} "
            f"rm_top_cross={a['rm_top_cross']:.4f} rm_bot_cross={a['rm_bot_cross']:.4f}"
        )


if __name__ == "__main__":
    main()
