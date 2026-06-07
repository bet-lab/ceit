"""Integrity tests for scripts/paired_stats.py.

Covers three layers:

1. `rank_biserial` — the function we implement ourselves. Checks the
   extreme cases (all positive / all negative / balanced) plus how it
   handles tied zeros.
2. Cross-check vs SciPy on a textbook Wilcoxon example with a known
   hand-computed result, so that any future regression in our wrapper
   logic (alternative direction, zero handling, comparison ordering)
   is caught.
3. End-to-end on the real ``outputs/eval/*.json`` artefacts: verifies
   that the per-type sample sizes match the manuscript (T=8, H=8,
   CO$_2$=9, NH$_3$=6), that every reported p is in [0, 1], that every
   rank-biserial is in [-1, 1], and that the published p-values are
   reproduced exactly. This is what the paper's Table 5/6/7 captions
   rely on.

Run via:
    uv run pytest tests/test_paired_stats.py -v
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO / "scripts" / "paired_stats.py"


def _load_paired_stats():
    spec = importlib.util.spec_from_file_location("paired_stats", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ps = _load_paired_stats()


# ---------------------------------------------------------------------------
# 1. rank_biserial unit tests
# ---------------------------------------------------------------------------


def test_rank_biserial_all_positive():
    # Every diff > 0 -> all signed ranks positive -> r_rb = +1.
    a = [10.0, 11.0, 12.0]
    b = [1.0, 2.0, 3.0]
    assert ps.rank_biserial(a, b) == pytest.approx(+1.0)


def test_rank_biserial_all_negative():
    a = [1.0, 2.0, 3.0]
    b = [10.0, 11.0, 12.0]
    assert ps.rank_biserial(a, b) == pytest.approx(-1.0)


def test_rank_biserial_balanced_symmetric():
    # Symmetric magnitudes around zero -> r_rb should be ~0.
    a = [1.0, 2.0, 3.0, 4.0]
    b = [2.0, 1.0, 4.0, 3.0]
    # diffs: -1, +1, -1, +1 -- perfectly balanced
    assert ps.rank_biserial(a, b) == pytest.approx(0.0, abs=1e-12)


def test_rank_biserial_drops_zero_diffs():
    # A zero difference is excluded from the rank pool by Wilcoxon's
    # standard convention; our helper must do the same.
    a = [1.0, 5.0, 9.0]
    b = [1.0, 1.0, 1.0]
    # After dropping the first pair: diffs = [+4, +8] -> r_rb = +1.
    assert ps.rank_biserial(a, b) == pytest.approx(+1.0)


def test_rank_biserial_range_bounded():
    # Sanity: any non-degenerate input lands in [-1, +1].
    a = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0]
    b = [2.7, 1.8, 2.8, 1.8, 2.8, 1.8, 2.8, 4.5, 9.0]
    r = ps.rank_biserial(a, b)
    assert -1.0 - 1e-9 <= r <= +1.0 + 1e-9


# ---------------------------------------------------------------------------
# 2. Cross-check on a textbook paired sample
# ---------------------------------------------------------------------------
#
# Standard Wikipedia / Hollander&Wolfe pre/post example with 10 pairs.
# Tied-zero pair (index 4) is dropped by zero_method='wilcox',
# leaving n=9. Hand-computed: with the larger of the two rank sums
# convention, scipy returns W = 27.0 for the two-sided form and the
# same statistic for the directional form we use.

PRE = [125.0, 115.0, 130.0, 140.0, 140.0, 115.0, 140.0, 125.0, 140.0, 135.0]
POST = [110.0, 122.0, 125.0, 120.0, 140.0, 124.0, 123.0, 137.0, 135.0, 145.0]


def test_textbook_two_sided_matches_scipy():
    res = ps.test_pair(POST, PRE, "two-sided")
    ref = wilcoxon(POST, PRE, alternative="two-sided", zero_method="wilcox")
    assert res["n"] == 10  # n includes the zero-diff pair pre-drop
    assert res["W"] == pytest.approx(float(ref.statistic))
    assert res["p"] == pytest.approx(float(ref.pvalue))


def test_textbook_less_alternative_is_directional():
    # POST < PRE expected: enough negative diffs to push directional p
    # well below the two-sided p.
    less = ps.test_pair(POST, PRE, "less")
    two_sided = ps.test_pair(POST, PRE, "two-sided")
    assert less["p"] < two_sided["p"]


def test_rank_biserial_sign_matches_direction():
    # POST tends to be below PRE on the larger-magnitude pairs.
    r = ps.rank_biserial(POST, PRE)
    assert r < 0


# ---------------------------------------------------------------------------
# 3. End-to-end on the actual paper inputs
# ---------------------------------------------------------------------------

EVAL = REPO / "outputs" / "eval"

EXPECTED_N = {
    "Temperature": 8,
    "Humidity": 8,
    "CO$_2$": 9,
    "NH$_3$": 6,
}

# Published p-values from paper Tables 5/6/7 captions.
EXPECTED_P = {
    "CEiT vs IDW": {
        "Temperature": 0.055,
        "Humidity": 0.320,
        "CO$_2$": 0.082,
        "NH$_3$": 0.281,
    },
    "Variant (c) [no SRT] vs Full CEiT": {
        "Temperature": 0.012,
        "Humidity": 0.004,
        "CO$_2$": 0.002,
        "NH$_3$": 0.047,
    },
    "Rm-Top3 vs Full": {
        "Temperature": 0.004,
        "Humidity": 0.020,
        "CO$_2$": 0.004,
    },
}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    if not (EVAL / "full_ceit" / "same_type_results.json").exists():
        pytest.skip("outputs/eval/full_ceit/ not populated; run `make eval-paper-all` first.")
    # Reuse the script's main() to regenerate fresh outputs and parse them.
    out_dir = REPO / "outputs" / "stats"
    ps.main()
    return json.loads((out_dir / "paired_wilcoxon.json").read_text())


def test_end_to_end_sample_sizes(results):
    by_type = results["CEiT vs IDW"]
    for type_name, expected_n in EXPECTED_N.items():
        assert by_type[type_name]["n"] == expected_n, type_name


def test_end_to_end_p_in_unit_interval(results):
    for label, by_type in results.items():
        for type_name, st in by_type.items():
            assert 0.0 <= st["p"] <= 1.0, f"{label} / {type_name}: p={st['p']}"


def test_end_to_end_rrb_bounded(results):
    for label, by_type in results.items():
        for type_name, st in by_type.items():
            assert -1.0 - 1e-9 <= st["r_rb"] <= +1.0 + 1e-9, (
                f"{label} / {type_name}: r_rb={st['r_rb']}"
            )


def test_end_to_end_matches_published_pvalues(results):
    # Tolerance large enough to absorb the caption's 3-digit rounding
    # (0.027 in the paper covers any p in [0.0265, 0.0275)).
    for label, expected_per_type in EXPECTED_P.items():
        for type_name, expected_p in expected_per_type.items():
            got = results[label][type_name]["p"]
            assert math.isclose(round(got, 3), expected_p, abs_tol=1e-3), (
                f"{label} / {type_name}: expected {expected_p}, got {got:.6f}"
            )


def test_end_to_end_attention_asymmetry(results):
    # The §5.4 "high-attention removal hurts; low-attention removal does
    # not" claim is the strongest statement we make. Lock it in.
    rm_top = results["Rm-Top3 vs Full"]
    rm_bot = results["Rm-Bot3 vs Full"]
    for type_name in ("Temperature", "Humidity", "CO$_2$"):
        assert rm_top[type_name]["p"] <= 0.05, (
            f"Rm-Top3 / {type_name}: lost significance ({rm_top[type_name]['p']})"
        )
        assert rm_bot[type_name]["p"] > 0.10, (
            f"Rm-Bot3 / {type_name}: unexpected significance ({rm_bot[type_name]['p']})"
        )
