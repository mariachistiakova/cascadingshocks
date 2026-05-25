from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT_DIR))

from experiments.metrics import shock_interval
from experiments.run_controlled_sweeps import (
    ExperimentScenario,
    build_controlled_scenarios,
    default_baseline_scenario,
    simulate_scenario,
)
from experiments.stats import (
    bootstrap_difference_ci,
    bootstrap_proportion_difference_ci,
    clean_numeric,
    compare_two_binary_groups,
    compare_two_numeric_groups,
    contingency_test,
    holm_bonferroni,
    kruskal_wallis,
    rankdata,
    welch_anova,
)
from run_resonance_scan import (
    ResonanceConfig,
    benchmark_scenario,
    compute_metrics as compute_resonance_metrics,
    n_shocks_for_budget,
    repeated_scenarios,
    run_simulation,
)


BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 12345
NORMAL = NormalDist()

warnings.filterwarnings(
    "ignore",
    message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated.*",
    category=FutureWarning,
)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    import csv

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_dataframe(path: Path, df: pd.DataFrame) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def write_json(path: Path, payload: Dict) -> None:
    ensure_dir(path.parent)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def corrected_failed_fraction_series_from_traders(traders: Sequence, n_steps: int) -> np.ndarray:
    n_agents = len(traders)
    if n_agents == 0 or n_steps <= 0:
        return np.zeros(max(n_steps, 0), dtype=float)
    fail_its = [getattr(trader, "fail_it", None) for trader in traders]
    series = []
    for t in range(n_steps):
        failed_now = sum(1 for fail_it in fail_its if fail_it is not None and fail_it <= t)
        series.append(failed_now / n_agents)
    return np.asarray(series, dtype=float)


def max_drawdown_pct_from_series(
    prices: Sequence[float],
    reference_price: Optional[float],
    start_it: int,
) -> Optional[float]:
    if reference_price in (None, 0) or not prices:
        return None
    post_prices = list(prices[max(0, int(start_it)):])
    if not post_prices:
        return None
    min_price = min(post_prices)
    return max(0.0, (reference_price - min_price) / reference_price * 100.0)


def augment_local_run_row(sim, scenario: ExperimentScenario, seed: int) -> Dict:
    from experiments.metrics import compute_run_metrics

    row = compute_run_metrics(sim, scenario, seed)
    prices = list(sim.info.prices)
    failed_series = corrected_failed_fraction_series_from_traders(sim.traders, len(prices))
    final_failed_count = sum(1 for trader in sim.traders if getattr(trader, "failed", False))
    peak_failed_fraction = float(np.max(failed_series)) if len(failed_series) else 0.0
    outside_failed_fraction = (
        row["outside_region_failures"] / row["n_agents_total"] if row["n_agents_total"] else 0.0
    )
    max_drawdown_pct = max_drawdown_pct_from_series(
        prices=prices,
        reference_price=row.get("pre_shock_mean_price"),
        start_it=scenario.start_it,
    )
    return {
        "family": "local",
        "scenario_label": row["scenario_name"],
        "scenario_kind": "local_cash_shock" if scenario.shock_enabled else "control",
        "amplitude_pct": None,
        "frequency": None,
        "pct_change": None,
        "outside_failed_fraction": outside_failed_fraction,
        "max_drawdown_pct": max_drawdown_pct,
        "peak_failed_fraction": peak_failed_fraction,
        "final_failed_count": final_failed_count,
        "final_failed_fraction": row["final_fraction_failed"],
        "initial_shock_region": ";".join(
            str(pos)
            for pos in shock_interval(
                center_pos=row["center_pos"],
                width=row["width"],
                n_agents=row["n_agents_total"],
            )
        ),
        "recovery_time": row.get("recovery_time_last_shock"),
        **row,
    }


def augment_resonance_run_row(sim, scenario, seed: int, config: ResonanceConfig) -> Dict:
    row = compute_resonance_metrics(sim, scenario, seed, config)
    final_failed_count = sum(1 for trader in sim.traders if getattr(trader, "failed", False))
    peak_failed_count = int(round(float(row["peak_failed_fraction"]) * config.n_agents_total))
    row.pop("price_series", None)
    row.pop("failed_fraction_series", None)
    return {
        "family": "resonance",
        "scenario_name": row["scenario_label"],
        "peak_failed_count": peak_failed_count,
        "final_failed_count": final_failed_count,
        "recovered_flag": row.get("recovery_time") is not None,
        "censored_flag": row.get("recovery_time") is None,
        "cascade_indicator": None,
        "cascade_size_C": None,
        "outside_region_failures": None,
        "outside_failed_fraction": None,
        "spatial_extent_L": None,
        **row,
    }


def select_local_scenarios(baseline: ExperimentScenario) -> List[ExperimentScenario]:
    all_scenarios = build_controlled_scenarios(baseline)
    by_name = {scenario.scenario_name: scenario for scenario in all_scenarios}
    names = [
        "baseline",
        "baseline_propagation_suppressed",
        "baseline_no_shock",
        "threshold_mu_0p15",
        "threshold_mu_0p35",
        "threshold_mu_0p45",
    ]
    return [by_name[name] for name in names]


def independent_numeric_stats(
    group_a: Sequence[float],
    group_b: Sequence[float],
    hypothesis: str,
    comparison: str,
    metric: str,
    expected_direction: str,
) -> Dict:
    stats = compare_two_numeric_groups(group_a, group_b)
    values_a = clean_numeric(group_a)
    values_b = clean_numeric(group_b)
    ci_low, ci_high = bootstrap_difference_ci(
        values_a,
        values_b,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    stats["mean_diff_ci_low"] = ci_low
    stats["mean_diff_ci_high"] = ci_high
    return {
        "hypothesis": hypothesis,
        "comparison": comparison,
        "metric": metric,
        "comparison_type": "independent_numeric",
        "expected_direction": expected_direction,
        "primary_test": "welch_t",
        "primary_p_value": stats.get("welch_t_p"),
        "robustness_test": "mann_whitney_u",
        "robustness_p_value": stats.get("mann_whitney_p"),
        **stats,
    }


def independent_binary_stats(
    group_a: Sequence[int],
    group_b: Sequence[int],
    hypothesis: str,
    comparison: str,
    metric: str,
    expected_direction: str,
) -> Dict:
    stats = compare_two_binary_groups(group_a, group_b)
    values_a = [int(bool(value)) for value in group_a if value is not None]
    values_b = [int(bool(value)) for value in group_b if value is not None]
    ci_low, ci_high = bootstrap_proportion_difference_ci(
        values_a,
        values_b,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    stats["risk_difference_ci_low"] = ci_low
    stats["risk_difference_ci_high"] = ci_high
    return {
        "hypothesis": hypothesis,
        "comparison": comparison,
        "metric": metric,
        "comparison_type": "independent_binary",
        "expected_direction": expected_direction,
        "primary_test": stats.get("test_name"),
        "primary_p_value": stats.get("p_value"),
        "robustness_test": None,
        "robustness_p_value": None,
        **stats,
    }


def paired_bootstrap_difference_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[Optional[float], Optional[float]]:
    if not values_a or not values_b or len(values_a) != len(values_b):
        return None, None
    diffs = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    if len(diffs) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        sample = rng.choice(diffs, size=len(diffs), replace=True)
        estimates.append(float(np.mean(sample)))
    return (
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def paired_wilcoxon_signed_rank(group_a: Sequence[float], group_b: Sequence[float]) -> Dict[str, Optional[float]]:
    if len(group_a) != len(group_b):
        return {"n_pairs": None, "w_stat": None, "p_value": None}
    diffs = []
    for value_a, value_b in zip(group_a, group_b):
        if value_a is None or value_b is None:
            continue
        if isinstance(value_a, float) and np.isnan(value_a):
            continue
        if isinstance(value_b, float) and np.isnan(value_b):
            continue
        diff = float(value_a) - float(value_b)
        if diff != 0:
            diffs.append(diff)
    n = len(diffs)
    if n == 0:
        return {"n_pairs": 0, "w_stat": None, "p_value": None}

    abs_diffs = np.abs(np.asarray(diffs, dtype=float))
    ranks = rankdata(abs_diffs.tolist())
    w_plus = float(np.sum(ranks[np.asarray(diffs) > 0]))
    w_minus = float(np.sum(ranks[np.asarray(diffs) < 0]))
    w_stat = min(w_plus, w_minus)

    tie_counts: Dict[float, int] = {}
    for value in abs_diffs:
        tie_counts[float(value)] = tie_counts.get(float(value), 0) + 1
    tie_term = sum(count * (count + 1) * (2 * count + 1) for count in tie_counts.values())
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - tie_term) / 24.0
    if var_w <= 0:
        return {"n_pairs": n, "w_stat": w_stat, "p_value": None}
    correction = 0.5 if w_stat > mean_w else -0.5
    z_stat = (w_stat - mean_w - correction) / np.sqrt(var_w)
    p_value = 2.0 * (1.0 - NORMAL.cdf(abs(z_stat)))
    return {"n_pairs": n, "w_stat": w_stat, "p_value": p_value}


def paired_numeric_stats(
    df: pd.DataFrame,
    scenario_a: str,
    scenario_b: str,
    metric: str,
    hypothesis: str,
    comparison: str,
    expected_direction: str,
) -> Dict:
    left = (
        df.loc[df["scenario_label"] == scenario_a, ["seed", metric]]
        .rename(columns={metric: "a"})
        .dropna()
    )
    right = (
        df.loc[df["scenario_label"] == scenario_b, ["seed", metric]]
        .rename(columns={metric: "b"})
        .dropna()
    )
    merged = left.merge(right, on="seed", how="inner").sort_values("seed")
    values_a = merged["a"].tolist()
    values_b = merged["b"].tolist()
    independent = compare_two_numeric_groups(values_a, values_b)
    independent["mean_diff_ci_low"], independent["mean_diff_ci_high"] = bootstrap_difference_ci(
        values_a,
        values_b,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    paired_mean_diff = None if merged.empty else float(np.mean(merged["a"] - merged["b"]))
    paired_ci_low, paired_ci_high = paired_bootstrap_difference_ci(values_a, values_b)
    wilcoxon = paired_wilcoxon_signed_rank(values_a, values_b)
    return {
        "hypothesis": hypothesis,
        "comparison": comparison,
        "metric": metric,
        "comparison_type": "paired_numeric",
        "expected_direction": expected_direction,
        "primary_test": "wilcoxon_signed_rank",
        "primary_p_value": wilcoxon.get("p_value"),
        "robustness_test": "welch_t",
        "robustness_p_value": independent.get("welch_t_p"),
        "paired_n": wilcoxon.get("n_pairs"),
        "paired_mean_diff": paired_mean_diff,
        "paired_mean_diff_ci_low": paired_ci_low,
        "paired_mean_diff_ci_high": paired_ci_high,
        "paired_wilcoxon_w": wilcoxon.get("w_stat"),
        "paired_wilcoxon_p": wilcoxon.get("p_value"),
        **independent,
    }


def scenario_summary_table(run_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "family",
        "scenario_name",
        "scenario_label",
        "scenario_kind",
        "sweep_name",
        "varied_param",
        "varied_value",
        "shock_enabled",
        "propagation_suppressed",
        "n_agents_total",
        "n_market_makers",
        "threshold_mu",
        "threshold_sigma",
        "interaction_radius",
        "contagion_beta",
        "amplitude_pct",
        "step",
        "frequency",
        "n_shocks",
        "pct_change",
        "n_iter",
    ]
    metric_cols = [
        "cascade_indicator",
        "cascade_size_C",
        "outside_region_failures",
        "outside_failed_fraction",
        "spatial_extent_L",
        "max_drawdown_pct",
        "peak_failed_fraction",
        "final_failed_fraction",
        "recovery_time",
        "final_failed_count",
        "peak_failed_count",
    ]
    present_metric_cols = [col for col in metric_cols if col in run_df.columns]
    summary = run_df.groupby(group_cols, dropna=False).agg(
        n_runs=("seed", "count"),
        **{
            f"{col}_mean": (col, "mean")
            for col in present_metric_cols
        },
        **{
            f"{col}_std": (col, "std")
            for col in present_metric_cols
        },
    )
    return summary.reset_index()


def h1_analysis(local_df: pd.DataFrame) -> List[Dict]:
    results: List[Dict] = []
    baseline = local_df.loc[local_df["scenario_name"] == "baseline"].copy()
    suppressed = local_df.loc[local_df["scenario_name"] == "baseline_propagation_suppressed"].copy()
    no_shock = local_df.loc[local_df["scenario_name"] == "baseline_no_shock"].copy()

    numeric_metrics = [
        "cascade_size_C",
        "outside_region_failures",
        "outside_failed_fraction",
        "spatial_extent_L",
        "max_drawdown_pct",
    ]
    for metric in numeric_metrics:
        results.append(
            independent_numeric_stats(
                baseline[metric].tolist(),
                suppressed[metric].tolist(),
                hypothesis="H1",
                comparison="baseline_vs_propagation_suppressed",
                metric=metric,
                expected_direction="baseline > control",
            )
        )
        results.append(
            independent_numeric_stats(
                baseline[metric].tolist(),
                no_shock[metric].tolist(),
                hypothesis="H1",
                comparison="baseline_vs_no_shock",
                metric=metric,
                expected_direction="baseline > control",
            )
        )

    results.append(
        independent_binary_stats(
            baseline["cascade_indicator"].tolist(),
            suppressed["cascade_indicator"].tolist(),
            hypothesis="H1",
            comparison="baseline_vs_propagation_suppressed",
            metric="cascade_indicator",
            expected_direction="baseline > control",
        )
    )
    results.append(
        independent_binary_stats(
            baseline["cascade_indicator"].tolist(),
            no_shock["cascade_indicator"].tolist(),
            hypothesis="H1",
            comparison="baseline_vs_no_shock",
            metric="cascade_indicator",
            expected_direction="baseline > control",
        )
    )
    holm_bonferroni(results, "primary_p_value", "primary_p_holm")
    return results


def threshold_mu_dataset(local_df: pd.DataFrame) -> pd.DataFrame:
    keep = {"baseline", "threshold_mu_0p15", "threshold_mu_0p35", "threshold_mu_0p45"}
    df = local_df.loc[local_df["scenario_name"].isin(keep)].copy()
    return df


def h3_analysis(local_df: pd.DataFrame) -> List[Dict]:
    results: List[Dict] = []
    df = threshold_mu_dataset(local_df)
    threshold_levels = sorted(df["threshold_mu"].dropna().unique().tolist())
    numeric_metrics = [
        "cascade_size_C",
        "outside_region_failures",
        "outside_failed_fraction",
        "spatial_extent_L",
        "max_drawdown_pct",
    ]

    for metric in numeric_metrics:
        groups = {
            f"{level:.2f}": df.loc[df["threshold_mu"] == level, metric].tolist()
            for level in threshold_levels
        }
        welch = welch_anova(groups)
        kruskal = kruskal_wallis(groups)
        results.append(
            {
                "hypothesis": "H3",
                "comparison": "threshold_mu_global",
                "metric": metric,
                "comparison_type": "global_numeric",
                "expected_direction": "higher threshold_mu reduces cascade metrics",
                "primary_test": "welch_anova",
                "primary_p_value": welch.get("p_value"),
                "robustness_test": "kruskal_wallis",
                "robustness_p_value": kruskal.get("p_value"),
                "threshold_levels": ";".join(f"{level:.2f}" for level in threshold_levels),
                "welch_anova_f": welch.get("f_stat"),
                "welch_anova_p": welch.get("p_value"),
                "kruskal_h": kruskal.get("h_stat"),
                "kruskal_p": kruskal.get("p_value"),
                "omega_squared": welch.get("omega_squared"),
            }
        )

    low = df.loc[df["threshold_mu"] == min(threshold_levels)].copy()
    high = df.loc[df["threshold_mu"] == max(threshold_levels)].copy()
    for metric in numeric_metrics:
        results.append(
            independent_numeric_stats(
                low[metric].tolist(),
                high[metric].tolist(),
                hypothesis="H3",
                comparison="threshold_mu_low_vs_high",
                metric=metric,
                expected_direction="low threshold_mu > high threshold_mu",
            )
        )
    results.append(
        independent_binary_stats(
            low["cascade_indicator"].tolist(),
            high["cascade_indicator"].tolist(),
            hypothesis="H3",
            comparison="threshold_mu_low_vs_high",
            metric="cascade_indicator",
            expected_direction="low threshold_mu > high threshold_mu",
        )
    )

    binary_groups = [
        df.loc[df["threshold_mu"] == level, "cascade_indicator"].astype(int).tolist()
        for level in threshold_levels
    ]
    contingency_table = [
        [sum(group), len(group) - sum(group)]
        for group in binary_groups
    ]
    contingency = contingency_test(contingency_table)
    results.append(
        {
            "hypothesis": "H3",
            "comparison": "threshold_mu_global",
            "metric": "cascade_indicator",
            "comparison_type": "global_binary",
            "expected_direction": "higher threshold_mu reduces cascade probability",
            "primary_test": "chi_square",
            "primary_p_value": contingency.get("p_value"),
            "robustness_test": None,
            "robustness_p_value": None,
            "threshold_levels": ";".join(f"{level:.2f}" for level in threshold_levels),
            "chi2_stat": contingency.get("chi2_stat"),
            "chi2_p": contingency.get("p_value"),
            "cramers_v": contingency.get("cramers_v"),
        }
    )

    results.append(
        {
            "hypothesis": "H3",
            "comparison": "beta_radius_component",
            "metric": "not_run",
            "comparison_type": "availability_note",
            "expected_direction": "higher beta/radius increase fragility",
            "primary_test": None,
            "primary_p_value": None,
            "robustness_test": None,
            "robustness_p_value": None,
            "note": "Final repository does not implement controlled sweeps over contagion_beta or interaction_radius in experiments/run_controlled_sweeps.py; no inferential p-values were generated for this component.",
        }
    )

    holm_bonferroni(results, "primary_p_value", "primary_p_holm")
    return results


def h2_benchmark_like(summary_df: pd.DataFrame) -> pd.DataFrame:
    benchmark = summary_df.loc[summary_df["scenario_kind"] == "benchmark"].iloc[0]
    repeated = summary_df.loc[summary_df["scenario_kind"] == "repeated"].copy()
    repeated["drawdown_abs_gap"] = (repeated["max_drawdown_pct_mean"] - benchmark["max_drawdown_pct_mean"]).abs()
    repeated["peak_failed_abs_gap"] = (
        repeated["peak_failed_fraction_mean"] - benchmark["peak_failed_fraction_mean"]
    ).abs()
    repeated["benchmark_like"] = (
        (repeated["drawdown_abs_gap"] <= 1.0)
        | (repeated["peak_failed_abs_gap"] <= 0.02)
    )
    repeated["pattern"] = np.where(repeated["benchmark_like"], "benchmark_like", "not_benchmark_like")
    return repeated


def critical_frequency_abs(summary_df: pd.DataFrame) -> pd.DataFrame:
    repeated = h2_benchmark_like(summary_df)
    rows = []
    for amplitude_pct, group in repeated.groupby("amplitude_pct", sort=True):
        ordered = group.sort_values("step").copy()
        steps = ordered["step"].astype(int).tolist()
        mask = ordered["benchmark_like"].astype(bool).tolist()
        islands: List[List[int]] = []
        current: List[int] = []
        for step, is_ok in zip(steps, mask):
            if is_ok:
                current.append(step)
            elif current:
                islands.append(current)
                current = []
        if current:
            islands.append(current)
        critical_step = None
        critical_frequency = None
        if islands and islands[0][0] == min(steps) and len(islands) == 1:
            critical_step = islands[0][-1]
            critical_frequency = 1.0 / critical_step
        rows.append(
            {
                "amplitude_pct": amplitude_pct,
                "n_shocks_rule": n_shocks_for_budget(amplitude_pct, 20.0),
                "comparable_steps": ";".join(str(step) for step in ordered.loc[ordered["benchmark_like"], "step"].astype(int).tolist()),
                "critical_step": critical_step,
                "critical_frequency": critical_frequency,
                "pattern": ";".join(
                    str(island[0]) if len(island) == 1 else f"{island[0]}..{island[-1]}"
                    for island in islands
                ) or "none",
                "decision": "monotone_prefix" if critical_step is not None else ("islands" if islands else "none"),
            }
        )
    return pd.DataFrame(rows).sort_values("amplitude_pct").reset_index(drop=True)


def h2_main_stats(raw_df: pd.DataFrame) -> List[Dict]:
    results: List[Dict] = []
    comparisons = [
        ("repeated_1p0pct_step_5", "benchmark_single_-20pct", "step5_vs_benchmark"),
        ("repeated_1p0pct_step_10", "benchmark_single_-20pct", "step10_vs_benchmark"),
        ("repeated_1p0pct_step_40", "benchmark_single_-20pct", "step40_vs_benchmark"),
        ("repeated_1p0pct_step_5", "repeated_1p0pct_step_40", "step5_vs_step40"),
    ]
    metrics = [
        "max_drawdown_pct",
        "peak_failed_fraction",
        "final_failed_fraction",
        "recovery_time",
    ]
    for left, right, label in comparisons:
        for metric in metrics:
            results.append(
                paired_numeric_stats(
                    df=raw_df,
                    scenario_a=left,
                    scenario_b=right,
                    metric=metric,
                    hypothesis="H2",
                    comparison=label,
                    expected_direction="shorter step increases damage",
                )
            )
    holm_bonferroni(results, "primary_p_value", "primary_p_holm")
    return results


def decision_h1(h1_df: pd.DataFrame) -> str:
    primary = h1_df.loc[h1_df["comparison"] == "baseline_vs_propagation_suppressed"].copy()
    binary = primary.loc[primary["metric"] == "cascade_indicator"]
    numeric = primary.loc[primary["metric"].isin(["outside_failed_fraction", "spatial_extent_L"])]
    binary_ok = (
        not binary.empty
        and float(binary.iloc[0]["risk_difference"]) > 0
        and (binary.iloc[0]["primary_p_holm"] is not None)
        and float(binary.iloc[0]["primary_p_holm"]) < 0.05
    )
    numeric_hits = 0
    for _, row in numeric.iterrows():
        if row["mean_diff"] is not None and row["mean_diff"] > 0 and row["primary_p_holm"] is not None and row["primary_p_holm"] < 0.05:
            numeric_hits += 1
    if binary_ok and numeric_hits >= 1:
        return "supported"
    if binary_ok or numeric_hits >= 1:
        return "partially supported"
    return "not supported"


def decision_h2(h2_summary: pd.DataFrame, h2_stats_df: pd.DataFrame) -> str:
    repeated = h2_benchmark_like(h2_summary)
    one_pct = repeated.loc[repeated["amplitude_pct"] == 1.0]
    if one_pct.empty:
        return "not supported"
    short_step_ok = bool(one_pct.loc[one_pct["step"].isin([5, 10]), "benchmark_like"].any())
    long_step_ok = bool(one_pct.loc[one_pct["step"] >= 20, "benchmark_like"].any())
    critical = critical_frequency_abs(h2_summary)
    critical_one_pct = critical.loc[critical["amplitude_pct"] == 1.0]
    monotone_threshold = (
        not critical_one_pct.empty
        and pd.notna(critical_one_pct.iloc[0]["critical_step"])
    )
    if short_step_ok and monotone_threshold and not long_step_ok:
        return "supported"
    if short_step_ok or bool(one_pct["benchmark_like"].any()):
        return "partially supported"
    return "not supported"


def decision_h3(h3_df: pd.DataFrame) -> str:
    global_row = h3_df.loc[
        (h3_df["comparison"] == "threshold_mu_global")
        & (h3_df["metric"] == "cascade_size_C")
    ]
    pair_row = h3_df.loc[
        (h3_df["comparison"] == "threshold_mu_low_vs_high")
        & (h3_df["metric"] == "cascade_size_C")
    ]
    binary_row = h3_df.loc[
        (h3_df["comparison"] == "threshold_mu_low_vs_high")
        & (h3_df["metric"] == "cascade_indicator")
    ]
    global_ok = (
        not global_row.empty
        and global_row.iloc[0]["primary_p_holm"] is not None
        and float(global_row.iloc[0]["primary_p_holm"]) < 0.05
    )
    pair_ok = (
        not pair_row.empty
        and pair_row.iloc[0]["mean_diff"] is not None
        and float(pair_row.iloc[0]["mean_diff"]) > 0
        and pair_row.iloc[0]["primary_p_holm"] is not None
        and float(pair_row.iloc[0]["primary_p_holm"]) < 0.05
    )
    binary_ok = (
        not binary_row.empty
        and binary_row.iloc[0]["risk_difference"] is not None
        and float(binary_row.iloc[0]["risk_difference"]) > 0
        and binary_row.iloc[0]["primary_p_holm"] is not None
        and float(binary_row.iloc[0]["primary_p_holm"]) < 0.05
    )
    if global_ok and (pair_ok or binary_ok):
        return "partially supported"
    if global_ok or pair_ok or binary_ok:
        return "partially supported"
    return "not supported"


def markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> str:
    if df.empty:
        return "_No rows_"
    subset = df.loc[:, list(columns)].copy()
    headers = list(subset.columns)
    rows = [headers]
    for row in subset.itertuples(index=False, name=None):
        formatted = []
        for value in row:
            if value is None:
                formatted.append("")
            elif isinstance(value, float):
                if np.isnan(value):
                    formatted.append("")
                else:
                    formatted.append(f"{value:.6g}")
            else:
                formatted.append(str(value))
        rows.append(formatted)

    widths = [max(len(str(row[idx])) for row in rows) for idx in range(len(headers))]

    def render_line(values: Sequence[str]) -> str:
        cells = [f" {str(value).ljust(widths[idx])} " for idx, value in enumerate(values)]
        return "|" + "|".join(cells) + "|"

    separator = "|" + "|".join(f" {'-' * widths[idx]} " for idx in range(len(headers))) + "|"
    lines = [render_line(headers), separator]
    lines.extend(render_line(row) for row in rows[1:])
    return "\n".join(lines)


def seed_range_text(seeds: Sequence[int]) -> str:
    if not seeds:
        return "[]"
    if len(seeds) == 1:
        return str(seeds[0])
    return f"{seeds[0]}..{seeds[-1]} (n={len(seeds)})"


def build_summary_markdown(
    h1_df: pd.DataFrame,
    h2_stats_df: pd.DataFrame,
    h2_summary: pd.DataFrame,
    h2_critical: pd.DataFrame,
    h3_df: pd.DataFrame,
    scenario_summary_df: pd.DataFrame,
    local_seeds: Sequence[int],
    resonance_seeds: Sequence[int],
    consistency_checks: Dict,
    local_runtime: float,
    resonance_runtime: float,
) -> str:
    h1_primary = h1_df.loc[h1_df["comparison"] == "baseline_vs_propagation_suppressed"].copy()
    h2_main = h2_stats_df.loc[
        h2_stats_df["comparison"].isin(["step5_vs_benchmark", "step10_vs_benchmark", "step40_vs_benchmark", "step5_vs_step40"])
    ].copy()
    h2_benchmark_like_df = h2_benchmark_like(h2_summary)
    h2_one_pct = h2_benchmark_like_df.loc[h2_benchmark_like_df["amplitude_pct"] == 1.0].sort_values("step")
    h3_core = h3_df.loc[
        h3_df["comparison"].isin(["threshold_mu_global", "threshold_mu_low_vs_high"])
        & h3_df["metric"].isin(["cascade_indicator", "cascade_size_C", "outside_failed_fraction", "spatial_extent_L", "max_drawdown_pct"])
    ].copy()

    lines = [
        "# Statistical Validation Summary",
        "",
        "## Reproducibility status",
        f"- Local seeds: `{seed_range_text(local_seeds)}`",
        f"- Resonance seeds: `{seed_range_text(resonance_seeds)}`",
        f"- Bootstrap resamples: `{BOOTSTRAP_N}` with seed `{BOOTSTRAP_SEED}`",
        f"- Local runtime (s): `{local_runtime:.2f}`",
        f"- Resonance runtime (s): `{resonance_runtime:.2f}`",
        "",
        "## H1",
        f"Decision: **{decision_h1(h1_df)}**",
        "",
        markdown_table(
            h1_primary,
            [
                "metric",
                "mean_a",
                "mean_b",
                "mean_diff",
                "mean_diff_ci_low",
                "mean_diff_ci_high",
                "risk_difference",
                "primary_p_value",
                "primary_p_holm",
            ],
        ),
        "",
        "## H2",
        f"Decision: **{decision_h2(h2_summary, h2_stats_df)}**",
        "",
        "### Main paired comparisons",
        markdown_table(
            h2_main,
            [
                "comparison",
                "metric",
                "paired_mean_diff",
                "paired_mean_diff_ci_low",
                "paired_mean_diff_ci_high",
                "paired_wilcoxon_p",
                "primary_p_holm",
            ],
        ),
        "",
        "### 1% repeated shocks vs frequency",
        markdown_table(
            h2_one_pct,
            [
                "step",
                "frequency",
                "max_drawdown_pct_mean",
                "peak_failed_fraction_mean",
                "final_failed_fraction_mean",
                "benchmark_like",
            ],
        ),
        "",
        "### Critical frequency table",
        markdown_table(
            h2_critical,
            ["amplitude_pct", "n_shocks_rule", "comparable_steps", "critical_step", "critical_frequency", "pattern", "decision"],
        ),
        "",
        "## H3",
        f"Decision: **{decision_h3(h3_df)}**",
        "",
        markdown_table(
            h3_core,
            [
                "comparison",
                "metric",
                "mean_diff",
                "mean_diff_ci_low",
                "mean_diff_ci_high",
                "risk_difference",
                "primary_p_value",
                "primary_p_holm",
                "welch_anova_p",
                "kruskal_p",
                "omega_squared",
            ],
        ),
        "",
        "## Consistency checks",
        f"- Existing 12 `figures/*` scripts do not use the same defaults as this validation baseline: the figure CLI defaults in `figures/cascade_utils.py` are `n_iter=300`, `threshold_mu=0.20`, `contagion_beta=0.40`, so those plots are not parameter-identical to the H1/H3 tables unless explicitly overridden.",
        f"- Existing `outputs/resonance/*` artifacts in the repository were generated with a different seed count than this validation run. Statistical tables here are based only on the seeds reported above.",
        f"- Report statement `16 failed traders vs 10 failed traders`: `{consistency_checks['failed_trader_statement_status']}`",
        f"- interaction_radius=0 edge case: `_local_failed_fraction()` returns 0.0 when a trader has no neighbors, so the failed-neighbor share is well-defined in the suppressed-propagation control.",
        f"- recovery_time handling: `{consistency_checks['recovery_time_note']}`",
        f"- repeated percentage shocks note: `{consistency_checks['nominal_budget_note']}`",
        "",
        "## Available scenario summary table",
        markdown_table(
            scenario_summary_df.head(12),
            [col for col in scenario_summary_df.columns[:12]],
        ),
        "",
    ]
    return "\n".join(lines)


def representative_failed_trader_check(h2_raw_df: pd.DataFrame) -> Dict[str, str]:
    benchmark_seed1 = h2_raw_df.loc[
        (h2_raw_df["scenario_label"] == "benchmark_single_-20pct")
        & (h2_raw_df["seed"] == 1)
    ]
    repeated_seed1 = h2_raw_df.loc[
        (h2_raw_df["scenario_label"] == "repeated_1p0pct_step_5")
        & (h2_raw_df["seed"] == 1)
    ]
    if benchmark_seed1.empty or repeated_seed1.empty:
        return {
            "failed_trader_statement_status": "could not be checked because the representative seed-1 scenarios were not found",
        }
    b = benchmark_seed1.iloc[0]
    r = repeated_seed1.iloc[0]
    if int(b["peak_failed_count"]) == 16 and int(r["peak_failed_count"]) == 10:
        status = "reproduced exactly on seed 1 by peak_failed_count"
    elif int(b["final_failed_count"]) == 16 and int(r["final_failed_count"]) == 10:
        status = "reproduced exactly on seed 1 by final_failed_count"
    else:
        status = (
            "not reproduced exactly; "
            f"seed 1 gives peak_failed_count={int(b['peak_failed_count'])} vs {int(r['peak_failed_count'])} "
            f"and final_failed_count={int(b['final_failed_count'])} vs {int(r['final_failed_count'])}. "
            "Recommend replacing the exact integers with a qualitative sentence tied to the statistical tables."
        )
    return {"failed_trader_statement_status": status}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible statistical validation for hypotheses H1-H3.")
    parser.add_argument("--output-dir", type=str, default="results/stat_validation")
    parser.add_argument("--local-seed-count", type=int, default=100)
    parser.add_argument("--resonance-seed-count", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--skip-tests", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir))

    local_seeds = list(range(args.seed_start, args.seed_start + args.local_seed_count))
    resonance_seeds = list(range(args.seed_start, args.seed_start + args.resonance_seed_count))

    baseline = default_baseline_scenario(n_iter=700)
    local_scenarios = select_local_scenarios(baseline)

    local_rows: List[Dict] = []
    local_start = time.time()
    for idx, scenario in enumerate(local_scenarios, start=1):
        print(f"[local] {idx}/{len(local_scenarios)} {scenario.scenario_name}")
        for seed in local_seeds:
            sim = simulate_scenario(scenario, seed)
            local_rows.append(augment_local_run_row(sim, scenario, seed))
    local_runtime = time.time() - local_start
    local_df = pd.DataFrame(local_rows)

    resonance_config = ResonanceConfig(
        output_dir=str(output_dir / "resonance_unused"),
        seeds=tuple(resonance_seeds),
        export_png=False,
    )
    resonance_scenarios = [benchmark_scenario(resonance_config), *repeated_scenarios(resonance_config)]

    resonance_rows: List[Dict] = []
    resonance_start = time.time()
    for idx, scenario in enumerate(resonance_scenarios, start=1):
        print(f"[resonance] {idx}/{len(resonance_scenarios)} {scenario.label}")
        for seed in resonance_seeds:
            sim = run_simulation(scenario, seed, resonance_config)
            resonance_rows.append(augment_resonance_run_row(sim, scenario, seed, resonance_config))
    resonance_runtime = time.time() - resonance_start
    resonance_df = pd.DataFrame(resonance_rows)

    run_level_df = pd.concat([local_df, resonance_df], ignore_index=True, sort=False)
    summary_df = scenario_summary_table(run_level_df)

    h1_rows = h1_analysis(local_df)
    h1_df = pd.DataFrame(h1_rows)

    h3_rows = h3_analysis(local_df)
    h3_df = pd.DataFrame(h3_rows)

    h2_raw_df = resonance_df.copy()
    h2_summary_df = (
        h2_raw_df.groupby(
            [
                "scenario_kind",
                "scenario_label",
                "amplitude_pct",
                "step",
                "frequency",
                "n_shocks",
                "pct_change",
                "t0",
                "last_shock_it",
                "n_iter",
                "cumulative_exogenous_pct_budget",
            ],
            dropna=False,
        )
        .agg(
            n_runs=("seed", "count"),
            max_drawdown_pct_mean=("max_drawdown_pct", "mean"),
            max_drawdown_pct_std=("max_drawdown_pct", "std"),
            peak_failed_fraction_mean=("peak_failed_fraction", "mean"),
            peak_failed_fraction_std=("peak_failed_fraction", "std"),
            final_failed_fraction_mean=("final_failed_fraction", "mean"),
            final_failed_fraction_std=("final_failed_fraction", "std"),
            recovery_time_mean=("recovery_time", "mean"),
            recovery_time_std=("recovery_time", "std"),
        )
        .reset_index()
    )
    h2_stats_rows = h2_main_stats(h2_raw_df)
    h2_stats_df = pd.DataFrame(h2_stats_rows)
    h2_critical_df = critical_frequency_abs(h2_summary_df)

    consistency_checks = {
        **representative_failed_trader_check(h2_raw_df),
        "recovery_time_note": "Recovery comparisons use only non-missing run-level values. Runs without recovery remain NaN in CSV outputs and are marked via censored_flag=1.",
        "nominal_budget_note": "Repeated percentage shocks use K(a)=ceil(20/a) as a nominal exogenous budget match to -20%; because shocks compound multiplicatively, this is not an exact cumulative equality.",
    }

    write_dataframe(output_dir / "run_level_metrics.csv", run_level_df)
    write_dataframe(output_dir / "scenario_summary.csv", summary_df)
    write_dataframe(output_dir / "h1_stats.csv", h1_df)
    write_dataframe(output_dir / "h2_stats.csv", h2_stats_df)
    write_dataframe(output_dir / "h3_stats.csv", h3_df)
    write_dataframe(output_dir / "h2_critical_frequency.csv", h2_critical_df)
    write_json(
        output_dir / "stat_validation_config.json",
        {
            "local_seed_range": local_seeds,
            "resonance_seed_range": resonance_seeds,
            "bootstrap_resamples": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "local_scenarios": [asdict(scenario) for scenario in local_scenarios],
            "resonance_config": asdict(resonance_config),
            "consistency_checks": consistency_checks,
        },
    )

    summary_md = build_summary_markdown(
        h1_df=h1_df,
        h2_stats_df=h2_stats_df,
        h2_summary=h2_summary_df,
        h2_critical=h2_critical_df,
        h3_df=h3_df,
        scenario_summary_df=summary_df,
        local_seeds=local_seeds,
        resonance_seeds=resonance_seeds,
        consistency_checks=consistency_checks,
        local_runtime=local_runtime,
        resonance_runtime=resonance_runtime,
    )
    (output_dir / "statistical_validation_summary.md").write_text(summary_md)

    reproducibility_lines = [
        "Statistical validation reproducibility log",
        f"python_executable={sys.executable}",
        f"python_version={sys.version}",
        f"local_seed_range={seed_range_text(local_seeds)}",
        f"resonance_seed_range={seed_range_text(resonance_seeds)}",
        f"bootstrap_resamples={BOOTSTRAP_N}",
        f"bootstrap_seed={BOOTSTRAP_SEED}",
        f"local_runtime_seconds={local_runtime:.4f}",
        f"resonance_runtime_seconds={resonance_runtime:.4f}",
        f"output_dir={output_dir}",
        "patches=none_to_model_logic; wrapper_only",
    ]
    (output_dir / "reproducibility_log.txt").write_text("\n".join(reproducibility_lines) + "\n")


if __name__ == "__main__":
    main()
