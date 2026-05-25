from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

from experiments.stats import (
    clean_numeric,
    compare_two_binary_groups,
    compare_two_numeric_groups,
    contingency_test,
    holm_bonferroni,
    kruskal_wallis,
    mean_or_none,
    std_or_none,
    welch_anova,
)


SUMMARY_NUMERIC_FIELDS = [
    "cascade_size_C",
    "spatial_extent_L",
    "cascade_duration",
    "recovery_time_last_shock",
    "recovery_price",
    "equilibrium_shift_rel",
    "pre_mean_spread",
    "post_mean_spread",
    "pre_mean_bid_volume",
    "post_mean_bid_volume",
    "pre_mean_ask_volume",
    "post_mean_ask_volume",
    "pre_mean_fixed_volume_spread",
    "post_mean_fixed_volume_spread",
]

SUMMARY_BINARY_FIELDS = [
    "cascade_indicator",
    "recovered_flag",
    "censored_flag",
    "regime_shift_flag",
]

PAIRWISE_NUMERIC_METRICS = [
    "cascade_size_C",
    "spatial_extent_L",
    "cascade_duration",
    "recovery_time_last_shock",
    "recovery_price",
]

PAIRWISE_BINARY_METRICS = [
    "cascade_indicator",
    "recovered_flag",
]

GLOBAL_NUMERIC_METRICS = [
    "cascade_size_C",
    "spatial_extent_L",
    "recovery_time_last_shock",
]

GLOBAL_BINARY_METRICS = [
    "cascade_indicator",
    "recovered_flag",
]


def _group_rows(rows: Sequence[Dict], key_fields: Sequence[str]) -> Dict[tuple, List[Dict]]:
    grouped: Dict[tuple, List[Dict]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        grouped[key].append(row)
    return grouped


def _mean_std(values: Iterable[float]) -> Dict[str, float]:
    clean = clean_numeric(values)
    return {
        "mean": mean_or_none(clean),
        "std": std_or_none(clean),
    }


def build_scenario_summary(rows: Sequence[Dict]) -> List[Dict]:
    grouped = _group_rows(rows, ["scenario_name", "sweep_name", "varied_param", "varied_value"])
    summary_rows = []

    for key, group_rows in grouped.items():
        exemplar = group_rows[0]
        row = {
            "scenario_name": key[0],
            "sweep_name": key[1],
            "varied_param": key[2],
            "varied_value": key[3],
            "n_runs": len(group_rows),
            "step": exemplar.get("step"),
            "n_shocks": exemplar.get("n_shocks"),
            "cash_change": exemplar.get("cash_change"),
            "n_market_makers": exemplar.get("n_market_makers"),
            "threshold_mu": exemplar.get("threshold_mu"),
            "threshold_sigma": exemplar.get("threshold_sigma"),
        }
        for metric in SUMMARY_NUMERIC_FIELDS:
            if metric == "recovery_time_last_shock":
                values = [item.get(metric) for item in group_rows if item.get("recovered_flag") is True]
            elif metric == "recovery_price":
                values = [item.get(metric) for item in group_rows if item.get("recovered_flag") is True]
            else:
                values = [item.get(metric) for item in group_rows]
            stats = _mean_std(values)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        for metric in SUMMARY_BINARY_FIELDS:
            values = [item.get(metric) for item in group_rows if item.get(metric) is not None]
            row[f"{metric}_rate"] = None if not values else sum(int(bool(value)) for value in values) / len(values)
        summary_rows.append(row)

    return sorted(summary_rows, key=lambda item: (item["sweep_name"], item["scenario_name"]))


def _baseline_rows(rows: Sequence[Dict]) -> List[Dict]:
    return [row for row in rows if row.get("scenario_name") == "baseline"]


def _rows_for_sweep(rows: Sequence[Dict], sweep_name: str) -> List[Dict]:
    return [row for row in rows if row.get("sweep_name") == sweep_name or row.get("scenario_name") == "baseline"]


def build_pairwise_stats(rows: Sequence[Dict]) -> Dict[str, List[Dict]]:
    baseline_rows = _baseline_rows(rows)
    numeric_rows: List[Dict] = []
    binary_rows: List[Dict] = []
    sweep_names = sorted({row["sweep_name"] for row in rows if row.get("sweep_name") != "baseline"})

    for sweep_name in sweep_names:
        sweep_rows = [row for row in rows if row.get("sweep_name") == sweep_name]
        for scenario_name in sorted({row["scenario_name"] for row in sweep_rows}):
            scenario_rows = [row for row in sweep_rows if row.get("scenario_name") == scenario_name]
            for metric in PAIRWISE_NUMERIC_METRICS:
                if metric in ("recovery_time_last_shock", "recovery_price"):
                    base_values = [row.get(metric) for row in baseline_rows if row.get("recovered_flag") is True]
                    scenario_values = [row.get(metric) for row in scenario_rows if row.get("recovered_flag") is True]
                else:
                    base_values = [row.get(metric) for row in baseline_rows]
                    scenario_values = [row.get(metric) for row in scenario_rows]
                comparison = compare_two_numeric_groups(scenario_values, base_values)
                numeric_rows.append(
                    {
                        "comparison_type": "baseline_vs_level",
                        "sweep_name": sweep_name,
                        "scenario_name": scenario_name,
                        "metric": metric,
                        **comparison,
                    }
                )

            for metric in PAIRWISE_BINARY_METRICS:
                base_values = [row.get(metric) for row in baseline_rows]
                scenario_values = [row.get(metric) for row in scenario_rows]
                comparison = compare_two_binary_groups(scenario_values, base_values)
                binary_rows.append(
                    {
                        "comparison_type": "baseline_vs_level",
                        "sweep_name": sweep_name,
                        "scenario_name": scenario_name,
                        "metric": metric,
                        **comparison,
                    }
                )

    for sweep_name in sweep_names:
        for metric in PAIRWISE_NUMERIC_METRICS:
            family = [row for row in numeric_rows if row["sweep_name"] == sweep_name and row["metric"] == metric]
            holm_bonferroni(family, "welch_t_p", "welch_t_p_holm")
            holm_bonferroni(family, "mann_whitney_p", "mann_whitney_p_holm")
            holm_bonferroni(family, "brown_forsythe_p", "brown_forsythe_p_holm")
        for metric in PAIRWISE_BINARY_METRICS:
            family = [row for row in binary_rows if row["sweep_name"] == sweep_name and row["metric"] == metric]
            holm_bonferroni(family, "p_value", "p_value_holm")

    return {"numeric": numeric_rows, "binary": binary_rows}


def build_global_stats(rows: Sequence[Dict]) -> Dict[str, List[Dict]]:
    global_numeric: List[Dict] = []
    global_binary: List[Dict] = []
    sweep_names = ["n_market_makers", "threshold_mu", "threshold_sigma"]

    for sweep_name in sweep_names:
        sweep_rows = _rows_for_sweep(rows, sweep_name)
        if not sweep_rows:
            continue

        for metric in GLOBAL_NUMERIC_METRICS:
            grouped = defaultdict(list)
            for row in sweep_rows:
                key = row.get(sweep_name)
                if metric in ("recovery_time_last_shock", "recovery_price") and row.get("recovered_flag") is not True:
                    continue
                value = row.get(metric)
                if value is not None:
                    grouped[key].append(value)
            if len(grouped) < 2:
                continue
            welch = welch_anova(grouped)
            kw = kruskal_wallis(grouped)
            global_numeric.append(
                {
                    "sweep_name": sweep_name,
                    "metric": metric,
                    "welch_anova_f": welch["f_stat"],
                    "welch_anova_p": welch["p_value"],
                    "omega_squared": welch["omega_squared"],
                    "kruskal_h": kw["h_stat"],
                    "kruskal_p": kw["p_value"],
                }
            )

        for metric in GLOBAL_BINARY_METRICS:
            levels = sorted({row.get(sweep_name) for row in sweep_rows})
            table = []
            for level in levels:
                level_rows = [row for row in sweep_rows if row.get(sweep_name) == level and row.get(metric) is not None]
                successes = sum(int(bool(row.get(metric))) for row in level_rows)
                failures = len(level_rows) - successes
                table.append([successes, failures])
            if len(table) < 2:
                continue
            test = contingency_test(table)
            global_binary.append(
                {
                    "sweep_name": sweep_name,
                    "metric": metric,
                    "chi2_stat": test["chi2_stat"],
                    "p_value": test["p_value"],
                    "cramers_v": test["cramers_v"],
                }
            )

    mm_rows = _rows_for_sweep(rows, "n_market_makers")
    mm_zero = [row for row in mm_rows if row.get("n_market_makers") == 0]
    mm_present = [row for row in mm_rows if row.get("n_market_makers", 0) > 0]

    for metric in PAIRWISE_NUMERIC_METRICS:
        if metric in ("recovery_time_last_shock", "recovery_price"):
            zero_values = [row.get(metric) for row in mm_zero if row.get("recovered_flag") is True]
            present_values = [row.get(metric) for row in mm_present if row.get("recovered_flag") is True]
        else:
            zero_values = [row.get(metric) for row in mm_zero]
            present_values = [row.get(metric) for row in mm_present]
        comparison = compare_two_numeric_groups(present_values, zero_values)
        global_numeric.append(
            {
                "sweep_name": "n_market_makers",
                "metric": metric,
                "comparison_type": "mm_present_vs_mm_zero",
                **comparison,
            }
        )

    for metric in PAIRWISE_BINARY_METRICS:
        zero_values = [row.get(metric) for row in mm_zero]
        present_values = [row.get(metric) for row in mm_present]
        comparison = compare_two_binary_groups(present_values, zero_values)
        global_binary.append(
            {
                "sweep_name": "n_market_makers",
                "metric": metric,
                "comparison_type": "mm_present_vs_mm_zero",
                **comparison,
            }
        )

    return {"numeric": global_numeric, "binary": global_binary}


def _find_summary_row(summary_rows: Sequence[Dict], scenario_name: str) -> Dict:
    for row in summary_rows:
        if row.get("scenario_name") == scenario_name:
            return row
    return {}


def _find_pairwise_row(rows: Sequence[Dict], sweep_name: str, scenario_name: str, metric: str) -> Dict:
    for row in rows:
        if row.get("sweep_name") == sweep_name and row.get("scenario_name") == scenario_name and row.get("metric") == metric:
            return row
    return {}


def _find_global_row(rows: Sequence[Dict], sweep_name: str, metric: str, comparison_type: str = None) -> Dict:
    for row in rows:
        if row.get("sweep_name") != sweep_name or row.get("metric") != metric:
            continue
        if comparison_type is not None and row.get("comparison_type") != comparison_type:
            continue
        if comparison_type is None and row.get("comparison_type") is not None:
            continue
        return row
    return {}


def render_short_report(summary_rows: Sequence[Dict], pairwise_stats: Dict[str, List[Dict]], global_stats: Dict[str, List[Dict]]) -> str:
    baseline = _find_summary_row(summary_rows, "baseline")
    no_shock = _find_summary_row(summary_rows, "baseline_no_shock")
    suppressed = _find_summary_row(summary_rows, "baseline_propagation_suppressed")

    threshold_mu_rows = [row for row in summary_rows if row.get("sweep_name") == "threshold_mu"] + ([baseline] if baseline else [])
    threshold_sigma_rows = [row for row in summary_rows if row.get("sweep_name") == "threshold_sigma"] + ([baseline] if baseline else [])
    mm_rows = [row for row in summary_rows if row.get("sweep_name") == "n_market_makers"] + ([baseline] if baseline else [])
    mm_rows = sorted({row.get("scenario_name"): row for row in mm_rows if row}.values(), key=lambda item: item.get("n_market_makers", item.get("varied_value", 0)))

    mm_recovery = _find_global_row(global_stats["numeric"], "n_market_makers", "recovery_time_last_shock", "mm_present_vs_mm_zero")
    mm_cascade = _find_global_row(global_stats["numeric"], "n_market_makers", "cascade_size_C", "mm_present_vs_mm_zero")
    mm_recovered = _find_global_row(global_stats["binary"], "n_market_makers", "recovered_flag", "mm_present_vs_mm_zero")

    lines = [
        "# Controlled Sweeps Report",
        "",
        "## Hypothesis 1: localized micro-shocks can propagate beyond the initial region",
        "",
    ]

    if baseline:
        lines.append(
            f"- Baseline propagation rate: {baseline.get('cascade_indicator_rate'):.3f} | mean cascade size C: {baseline.get('cascade_size_C_mean'):.3f}"
            if baseline.get("cascade_indicator_rate") is not None and baseline.get("cascade_size_C_mean") is not None
            else "- Baseline summary unavailable."
        )
    if suppressed:
        lines.append(
            f"- Propagation-suppressed control propagation rate: {suppressed.get('cascade_indicator_rate'):.3f} | mean cascade size C: {suppressed.get('cascade_size_C_mean'):.3f}"
            if suppressed.get("cascade_indicator_rate") is not None and suppressed.get("cascade_size_C_mean") is not None
            else "- Propagation-suppressed control summary unavailable."
        )
    if no_shock:
        lines.append(
            f"- No-shock control propagation rate: {no_shock.get('cascade_indicator_rate'):.3f}"
            if no_shock.get("cascade_indicator_rate") is not None
            else "- No-shock control summary unavailable."
        )

    prop_binary = _find_pairwise_row(pairwise_stats["binary"], "control", "baseline_propagation_suppressed", "cascade_indicator")
    if prop_binary:
        lines.append(
            f"- Baseline vs propagation-suppressed: {prop_binary.get('test_name')} p={prop_binary.get('p_value')}, risk diff={prop_binary.get('risk_difference')}."
        )

    lines.extend([
        "",
        "## Hypothesis 2: threshold parameters affect cascade probability and cascade size",
        "",
        "- Threshold mu sweep (cascade probability, mean C):",
    ])
    for row in sorted(threshold_mu_rows, key=lambda item: item.get("threshold_mu", 0.0)):
        if not row:
            continue
        lines.append(
            f"  - mu={row.get('threshold_mu')} | propagation={row.get('cascade_indicator_rate')} | C={row.get('cascade_size_C_mean')}"
        )
    mu_global = _find_global_row(global_stats["numeric"], "threshold_mu", "cascade_size_C")
    mu_binary = _find_global_row(global_stats["binary"], "threshold_mu", "cascade_indicator")
    if mu_global:
        lines.append(
            f"- Global threshold_mu effect on cascade size: Welch ANOVA p={mu_global.get('welch_anova_p')}, Kruskal p={mu_global.get('kruskal_p')}."
        )
    if mu_binary:
        lines.append(
            f"- Global threshold_mu effect on cascade probability: chi-square p={mu_binary.get('p_value')}."
        )

    lines.append("- Threshold sigma sweep (cascade probability, mean C):")
    for row in sorted(threshold_sigma_rows, key=lambda item: item.get("threshold_sigma", 0.0)):
        if not row:
            continue
        lines.append(
            f"  - sigma={row.get('threshold_sigma')} | propagation={row.get('cascade_indicator_rate')} | C={row.get('cascade_size_C_mean')}"
        )
    sigma_global = _find_global_row(global_stats["numeric"], "threshold_sigma", "cascade_size_C")
    sigma_binary = _find_global_row(global_stats["binary"], "threshold_sigma", "cascade_indicator")
    if sigma_global:
        lines.append(
            f"- Global threshold_sigma effect on cascade size: Welch ANOVA p={sigma_global.get('welch_anova_p')}, Kruskal p={sigma_global.get('kruskal_p')}."
        )
    if sigma_binary:
        lines.append(
            f"- Global threshold_sigma effect on cascade probability: chi-square p={sigma_binary.get('p_value')}."
        )

    lines.extend([
        "",
        "## Hypothesis 3: more market makers improve resilience and recovery",
        "",
        "- Market maker levels summary:",
    ])
    for row in mm_rows:
        lines.append(
            f"  - MM={row.get('n_market_makers', row.get('varied_value'))} | recovered={row.get('recovered_flag_rate')} | recovery_time={row.get('recovery_time_last_shock_mean')} | C={row.get('cascade_size_C_mean')}"
        )
    mm_global_recovery = _find_global_row(global_stats["numeric"], "n_market_makers", "recovery_time_last_shock")
    mm_global_cascade = _find_global_row(global_stats["numeric"], "n_market_makers", "cascade_size_C")
    if mm_global_recovery:
        lines.append(
            f"- Global MM effect on recovery time: Welch ANOVA p={mm_global_recovery.get('welch_anova_p')}, Kruskal p={mm_global_recovery.get('kruskal_p')}."
        )
    if mm_global_cascade:
        lines.append(
            f"- Global MM effect on cascade size: Welch ANOVA p={mm_global_cascade.get('welch_anova_p')}, Kruskal p={mm_global_cascade.get('kruskal_p')}."
        )
    if mm_recovery:
        lines.append(
            f"- MM present vs MM=0 recovery time: Welch p={mm_recovery.get('welch_t_p')} (Holm not applied across this single contrast), Hedges g={mm_recovery.get('hedges_g')}."
        )
    if mm_cascade:
        lines.append(
            f"- MM present vs MM=0 cascade size: Welch p={mm_cascade.get('welch_t_p')}, Hedges g={mm_cascade.get('hedges_g')}."
        )
    if mm_recovered:
        lines.append(
            f"- MM present vs MM=0 recovered rate: {mm_recovered.get('test_name')} p={mm_recovered.get('p_value')}, odds ratio={mm_recovered.get('odds_ratio')}."
        )

    return "\n".join(lines) + "\n"
