"""Spatial sensor index — single source of truth for physical→display mapping.

The mapping converts a physical ``metrics_identifier`` (e.g., ``"FDS001T01"``)
to a spatial display label (e.g., ``"T9"``). The spatial label encodes a
position on the 9-cell barn grid using a fixed ordering:

  top-left = 1, top-center = 2, top-right = 3,
  middle-left = 4, center = 5, middle-right = 6,
  bottom-left = 7, bottom-center = 8, bottom-right = 9.

T, H, C sensor types occupy all 9 grid cells. NH3 (N) occupies only 6 of
the 9 cells, so ``N1``, ``N3``, ``N9`` do not exist.

The mapping is computed from ``dataset/SmartFarmData/sensor_positions.csv``
at import time and asserted against the dict literal below. If they
disagree, importing this module raises ``RuntimeError`` — preventing
silent drift between data and code.

See ``docs/issue_32_spatial_refactor_plan.md`` §5 for the full specification.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_POSITIONS_CSV = (
    Path(__file__).resolve().parents[2]
    / "dataset"
    / "SmartFarmData"
    / "sensor_positions.csv"
)

# Canonical mapping (physical metrics_identifier → spatial display label).
PHYSICAL_TO_SPATIAL: dict[str, str] = {
    # Temperature (9/9 occupied)
    "FDS001T01": "T9",
    "FDS001T02": "T8",
    "FDS001T03": "T7",
    "FDS001T04": "T6",
    "FDS001T05": "T5",
    "FDS001T06": "T4",
    "FDS001T07": "T3",
    "FDS001T08": "T2",
    "FDS001T09": "T1",
    # Humidity (9/9 occupied)
    "FDS001H01": "H9",
    "FDS001H02": "H8",
    "FDS001H03": "H7",
    "FDS001H04": "H6",
    "FDS001H05": "H5",
    "FDS001H06": "H4",
    "FDS001H07": "H3",
    "FDS001H08": "H2",
    "FDS001H09": "H1",
    # CO2 (9/9 occupied)
    "FDS001C01": "C9",
    "FDS001C02": "C8",
    "FDS001C03": "C7",
    "FDS001C04": "C6",
    "FDS001C05": "C5",
    "FDS001C06": "C4",
    "FDS001C07": "C3",
    "FDS001C08": "C2",
    "FDS001C09": "C1",
    # NH3 (6/9 occupied; N1, N3, N9 do not exist)
    "FDS010N01": "N8",  # (3400, 0)    bottom-center
    "FDS010N02": "N7",  # (0, 0)       bottom-left
    "FDS010N03": "N6",  # (6800, 1225) middle-right
    "FDS010N04": "N5",  # (3400, 1225) center
    "FDS010N05": "N4",  # (0, 1225)    middle-left
    "FDS010N06": "N2",  # (3400, 2450) top-center
}

SPATIAL_TO_PHYSICAL: dict[str, str] = {v: k for k, v in PHYSICAL_TO_SPATIAL.items()}

# These spatial labels do not exist because no NH3 probe occupies these cells.
NONEXISTENT_NH3_LABELS = frozenset({"N1", "N3", "N9"})


def display_label(physical_id: str) -> str:
    """Return the spatial display label for a physical metrics_identifier.

    Parameters
    ----------
    physical_id : str
        Sensor identifier as it appears in ``sensor_positions.csv`` or
        the column header of the resampled CSVs (e.g., ``"FDS001T01"``).

    Returns
    -------
    str
        Spatial display label such as ``"T9"`` or ``"N2"``.

    Raises
    ------
    KeyError
        If ``physical_id`` is not a known sensor.
    """
    return PHYSICAL_TO_SPATIAL[physical_id]


def physical_id(display: str) -> str:
    """Return the physical metrics_identifier for a spatial display label.

    Parameters
    ----------
    display : str
        Spatial label such as ``"T1"`` or ``"N2"``.

    Returns
    -------
    str
        Physical sensor identifier (e.g., ``"FDS001T09"``).

    Raises
    ------
    KeyError
        If ``display`` is not a defined label (including the nonexistent
        ``N1`` / ``N3`` / ``N9``).
    """
    return SPATIAL_TO_PHYSICAL[display]


def _verify_against_csv() -> None:
    """Recompute the mapping from positions CSV and assert agreement.

    The position CSV is the canonical source for sensor coordinates; this
    module mirrors that data as a Python literal for fast import-time
    access. If the CSV is edited (e.g., a sensor moved or added) the
    next import will fail loud, forcing the dict to be regenerated.

    The spatial index is computed by sorting unique ``(x, y)`` cells in
    row-major order with ``y`` descending (top first) and ``x`` ascending
    (left first). Each sensor's spatial label is then
    ``f"{type_letter}{index}"``, where ``type_letter`` is character 6 of
    the metrics_identifier (``T``, ``H``, ``C``, or ``N``).
    """
    df = pd.read_csv(_POSITIONS_CSV)

    # Build (x, y) → spatial index using (-y, +x) ordering.
    unique_cells = sorted(
        {(int(r.x), int(r.y)) for r in df.itertuples(index=False)},
        key=lambda p: (-p[1], p[0]),
    )
    cell_to_index = {cell: i + 1 for i, cell in enumerate(unique_cells)}

    computed: dict[str, str] = {}
    for row in df.itertuples(index=False):
        type_letter = row.metrics_identifier[6]
        idx = cell_to_index[(int(row.x), int(row.y))]
        computed[row.metrics_identifier] = f"{type_letter}{idx}"

    if computed != PHYSICAL_TO_SPATIAL:
        only_in_csv = set(computed) - set(PHYSICAL_TO_SPATIAL)
        only_in_dict = set(PHYSICAL_TO_SPATIAL) - set(computed)
        differing = {
            k: (computed[k], PHYSICAL_TO_SPATIAL[k])
            for k in set(computed) & set(PHYSICAL_TO_SPATIAL)
            if computed[k] != PHYSICAL_TO_SPATIAL[k]
        }
        raise RuntimeError(
            "sensor_index drift detected — sensor_positions.csv no longer "
            "agrees with PHYSICAL_TO_SPATIAL dict. "
            f"only_in_csv={sorted(only_in_csv)} "
            f"only_in_dict={sorted(only_in_dict)} "
            f"differing={differing}"
        )


_verify_against_csv()
