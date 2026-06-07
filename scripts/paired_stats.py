"""Paired Wilcoxon signed-rank tests for all RMSE comparisons (issue #50).

Compares CEiT/Perceiver/IDW/variant/removal RMSE per LOO target sensor and
emits both JSON (machine-readable) and Markdown (paper-ready) outputs.

All input data are existing per-sensor RMSE records under outputs/eval/.
No model training or new inference is performed.

Usage:
    /home/xlsw91/Workspace/code-ceit/.venv/bin/python3 scripts/paired_stats.py
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "outputs" / "eval"
OUT_DIR = REPO / "outputs" / "stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TYPES = OrderedDict(
    [
        ("INT_TEMP", "Temperature"),
        ("INT_HUMID", "Humidity"),
        ("INT_CO2", "CO$_2$"),
        ("INT_AMMONIA", "NH$_3$"),
    ]
)


def load_per_sensor_rmse(path: Path, key: str) -> dict[str, dict[str, float]]:
    """Return {sensor_id: {key: rmse}} from same_type_results.json."""
    data = json.loads(path.read_text())
    out = {}
    for type_key, blob in data.items():
        for sensor_id, rec in blob["per_sensor"].items():
            out.setdefault(type_key, {})[sensor_id] = rec[key]
    return out


def load_removal(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """{type_key: {sensor_id: {condition: rmse}}} from removal_results_*.json."""
    data = json.loads(path.read_text())
    out = {}
    for entry in data["results"]:
        tk = entry["sensor_type"]
        out[tk] = {sid: rec["conditions"] for sid, rec in entry["per_target"].items()}
    return out


def rank_biserial(a: list[float], b: list[float]) -> float:
    """Matched-pairs rank-biserial correlation.

    r_rb = (W+ - W-) / (n(n+1)/2), where W+/W- are sums of positive/negative
    signed ranks on the differences a - b. Ranks are over |a-b| using the
    average-rank convention for ties (consistent with SciPy's wilcoxon);
    zero differences are dropped. Range [-1, 1]; positive means a > b.
    """
    diff = np.array(a) - np.array(b)
    diff = diff[diff != 0.0]
    n = len(diff)
    if n == 0:
        return 0.0
    abs_ranks = rankdata(np.abs(diff), method="average")
    w_pos = float(abs_ranks[diff > 0].sum())
    w_neg = float(abs_ranks[diff < 0].sum())
    total = n * (n + 1) / 2.0
    return (w_pos - w_neg) / total


def test_pair(a: list[float], b: list[float], alt: str) -> dict:
    """Wilcoxon signed-rank with effect size. alt: 'less'|'greater'|'two-sided'."""
    if len(a) < 2 or len(a) != len(b):
        return {"n": len(a), "p": None, "W": None, "r_rb": None, "note": "n<2"}
    res = wilcoxon(a, b, alternative=alt, zero_method="wilcox")
    return {
        "n": len(a),
        "p": float(res.pvalue),
        "W": float(res.statistic),
        "r_rb": rank_biserial(a, b),
    }


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.3f}"


def main() -> None:
    full = load_per_sensor_rmse(EVAL / "full_ceit" / "same_type_results.json", "ceit_rmse")
    idw = load_per_sensor_rmse(EVAL / "full_ceit" / "same_type_results.json", "idw_rmse")
    no_type = load_per_sensor_rmse(EVAL / "no_type" / "same_type_results.json", "ceit_rmse")
    no_srt = load_per_sensor_rmse(EVAL / "no_srt" / "same_type_results.json", "ceit_rmse")
    perceiver_path = EVAL / "perceiver" / "same_type_results.json"
    perceiver = (
        load_per_sensor_rmse(perceiver_path, "ceit_rmse") if perceiver_path.exists() else None
    )

    removal_files = sorted((EVAL / "full_ceit").glob("removal_results_*.json"))
    removal = load_removal(removal_files[-1])  # use the latest

    comparisons = [
        ("CEiT vs IDW", full, idw, "less"),
        ("Variant (b) [no Type] vs Full CEiT", no_type, full, "greater"),
        ("Variant (c) [no SRT] vs Full CEiT", no_srt, full, "greater"),
    ]
    if perceiver is not None:
        comparisons.insert(1, ("Perceiver IO vs CEiT", perceiver, full, "greater"))

    results: dict[str, dict] = {}

    # Per-type same-type comparisons (CEiT vs IDW, Perceiver vs CEiT, b vs Full, c vs Full).
    for label, a_all, b_all, alt in comparisons:
        results[label] = {}
        for type_key, type_name in TYPES.items():
            if type_key not in a_all or type_key not in b_all:
                continue
            sensors = sorted(set(a_all[type_key]) & set(b_all[type_key]))
            a = [a_all[type_key][s] for s in sensors]
            b = [b_all[type_key][s] for s in sensors]
            stat = test_pair(a, b, alt)
            stat.update({"alternative": alt, "sensors": sensors})
            results[label][type_name] = stat

    # Removal: Rm-Top3 vs Full, Rm-Bot3 vs Full (greater = removal hurts).
    for cond, label in [("rm_top_same", "Rm-Top3 vs Full"), ("rm_bot_same", "Rm-Bot3 vs Full")]:
        results[label] = {}
        for type_key, type_name in TYPES.items():
            if type_key not in removal:
                continue
            sensors = sorted(removal[type_key])
            a = [removal[type_key][s][cond] for s in sensors]
            b = [removal[type_key][s]["full_same"] for s in sensors]
            stat = test_pair(a, b, "greater")
            stat.update({"alternative": "greater", "sensors": sensors})
            results[label][type_name] = stat

    out_json = OUT_DIR / "paired_wilcoxon.json"
    out_json.write_text(json.dumps(results, indent=2))

    md_lines = ["# Paired Wilcoxon signed-rank — RMSE comparisons\n"]
    for label, by_type in results.items():
        md_lines.append(f"## {label}\n")
        md_lines.append("| Type | n | W | p | rank-biserial r |")
        md_lines.append("|---|---|---|---|---|")
        for type_name, st in by_type.items():
            md_lines.append(
                f"| {type_name} | {st['n']} | {st['W']:.1f} | {fmt_p(st['p'])} | "
                f"{st['r_rb']:+.3f} |"
            )
        md_lines.append("")
    (OUT_DIR / "paired_wilcoxon.md").write_text("\n".join(md_lines))

    print(f"wrote {out_json}")
    print(f"wrote {OUT_DIR / 'paired_wilcoxon.md'}")
    print()
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
