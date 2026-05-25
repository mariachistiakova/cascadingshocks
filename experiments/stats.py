from __future__ import annotations

from math import comb, erf, exp, lgamma, log, sqrt
from statistics import NormalDist
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

NORMAL = NormalDist()
EPS = 1e-12


def clean_numeric(values: Iterable[Optional[float]]) -> List[float]:
    out = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        out.append(float(value))
    return out


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(values))


def variance_or_none(values: Sequence[float], ddof: int = 1) -> Optional[float]:
    if len(values) <= ddof:
        return None
    return float(np.var(values, ddof=ddof))


def std_or_none(values: Sequence[float], ddof: int = 0) -> Optional[float]:
    if not values:
        return None
    if len(values) <= ddof:
        return 0.0
    return float(np.std(values, ddof=ddof))


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break

    return h


def regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def regularized_gamma_q(a: float, x: float) -> float:
    if x <= 0.0:
        return 1.0

    if x < a + 1.0:
        ap = a
        summation = 1.0 / a
        delta = summation
        for _ in range(1, 200):
            ap += 1.0
            delta *= x / ap
            summation += delta
            if abs(delta) < abs(summation) * 3e-14:
                break
        prefactor = exp(-x + a * log(x) - lgamma(a))
        return 1.0 - summation * prefactor

    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    prefactor = exp(-x + a * log(x) - lgamma(a))
    return prefactor * h


def student_t_two_sided_pvalue(t_stat: float, df: float) -> Optional[float]:
    if df <= 0:
        return None
    x = df / (df + t_stat * t_stat)
    return min(1.0, regularized_beta(df / 2.0, 0.5, x))


def f_survival(f_stat: float, df1: float, df2: float) -> Optional[float]:
    if df1 <= 0 or df2 <= 0 or f_stat < 0:
        return None
    x = (df1 * f_stat) / (df1 * f_stat + df2)
    return max(0.0, min(1.0, 1.0 - regularized_beta(df1 / 2.0, df2 / 2.0, x)))


def chi_square_survival(stat: float, df: float) -> Optional[float]:
    if df <= 0 or stat < 0:
        return None
    return max(0.0, min(1.0, regularized_gamma_q(df / 2.0, stat / 2.0)))


def hedges_g(group_a: Sequence[float], group_b: Sequence[float]) -> Optional[float]:
    if len(group_a) < 2 or len(group_b) < 2:
        return None
    var_a = np.var(group_a, ddof=1)
    var_b = np.var(group_b, ddof=1)
    pooled_df = len(group_a) + len(group_b) - 2
    pooled_var = ((len(group_a) - 1) * var_a + (len(group_b) - 1) * var_b) / pooled_df
    if pooled_var <= 0:
        return 0.0
    correction = 1.0 - 3.0 / (4.0 * (len(group_a) + len(group_b)) - 9.0)
    return correction * ((np.mean(group_a) - np.mean(group_b)) / sqrt(pooled_var))


def cliffs_delta(group_a: Sequence[float], group_b: Sequence[float]) -> Optional[float]:
    if not group_a or not group_b:
        return None
    total = 0
    for value_a in group_a:
        for value_b in group_b:
            if value_a > value_b:
                total += 1
            elif value_a < value_b:
                total -= 1
    return total / (len(group_a) * len(group_b))


def bootstrap_difference_ci(
    group_a: Sequence[float],
    group_b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Tuple[Optional[float], Optional[float]]:
    if not group_a or not group_b:
        return (None, None)
    rng = np.random.default_rng(seed)
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    estimates = []
    for _ in range(n_boot):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)
        estimates.append(float(np.mean(sample_a) - np.mean(sample_b)))
    lower = float(np.quantile(estimates, alpha / 2.0))
    upper = float(np.quantile(estimates, 1.0 - alpha / 2.0))
    return lower, upper


def bootstrap_proportion_difference_ci(
    group_a: Sequence[int],
    group_b: Sequence[int],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Tuple[Optional[float], Optional[float]]:
    if not group_a or not group_b:
        return (None, None)
    rng = np.random.default_rng(seed)
    a = np.asarray(group_a, dtype=int)
    b = np.asarray(group_b, dtype=int)
    estimates = []
    for _ in range(n_boot):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)
        estimates.append(float(np.mean(sample_a) - np.mean(sample_b)))
    lower = float(np.quantile(estimates, alpha / 2.0))
    upper = float(np.quantile(estimates, 1.0 - alpha / 2.0))
    return lower, upper


def rankdata(values: Sequence[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.zeros(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        ranks[order[i:j + 1]] = rank
        i = j + 1
    return ranks


def compare_two_numeric_groups(group_a: Sequence[float], group_b: Sequence[float]) -> Dict[str, Optional[float]]:
    values_a = clean_numeric(group_a)
    values_b = clean_numeric(group_b)
    result = {
        "n_a": len(values_a),
        "n_b": len(values_b),
        "mean_a": mean_or_none(values_a),
        "mean_b": mean_or_none(values_b),
        "variance_a": variance_or_none(values_a),
        "variance_b": variance_or_none(values_b),
        "mean_diff": None,
        "mean_diff_ci_low": None,
        "mean_diff_ci_high": None,
        "welch_t_stat": None,
        "welch_t_p": None,
        "mann_whitney_u": None,
        "mann_whitney_p": None,
        "brown_forsythe_f": None,
        "brown_forsythe_p": None,
        "hedges_g": None,
        "cliffs_delta": None,
    }
    if not values_a or not values_b:
        return result

    result["mean_diff"] = result["mean_a"] - result["mean_b"]
    ci_low, ci_high = bootstrap_difference_ci(values_a, values_b)
    result["mean_diff_ci_low"] = ci_low
    result["mean_diff_ci_high"] = ci_high
    result["hedges_g"] = hedges_g(values_a, values_b)
    result["cliffs_delta"] = cliffs_delta(values_a, values_b)

    var_a = np.var(values_a, ddof=1) if len(values_a) > 1 else 0.0
    var_b = np.var(values_b, ddof=1) if len(values_b) > 1 else 0.0
    denom = sqrt(var_a / len(values_a) + var_b / len(values_b))
    if denom > 0:
        t_stat = (np.mean(values_a) - np.mean(values_b)) / denom
        df_num = (var_a / len(values_a) + var_b / len(values_b)) ** 2
        df_den = 0.0
        if len(values_a) > 1:
            df_den += ((var_a / len(values_a)) ** 2) / (len(values_a) - 1)
        if len(values_b) > 1:
            df_den += ((var_b / len(values_b)) ** 2) / (len(values_b) - 1)
        df = df_num / df_den if df_den > 0 else None
        result["welch_t_stat"] = float(t_stat)
        result["welch_t_p"] = None if df is None else student_t_two_sided_pvalue(float(t_stat), float(df))

    pooled = np.concatenate([values_a, values_b])
    ranks = rankdata(pooled)
    n_a = len(values_a)
    n_b = len(values_b)
    rank_sum_a = np.sum(ranks[:n_a])
    u_a = rank_sum_a - n_a * (n_a + 1) / 2.0
    u_b = n_a * n_b - u_a
    u = min(u_a, u_b)
    ties = {}
    for value in pooled:
        ties[value] = ties.get(value, 0) + 1
    tie_term = sum(count ** 3 - count for count in ties.values())
    mean_u = n_a * n_b / 2.0
    var_u = n_a * n_b / 12.0 * ((n_a + n_b + 1) - tie_term / ((n_a + n_b) * (n_a + n_b - 1)))
    if var_u > 0:
        correction = 0.5 if u > mean_u else -0.5
        z = (u - mean_u - correction) / sqrt(var_u)
        result["mann_whitney_u"] = float(u_a)
        result["mann_whitney_p"] = 2.0 * (1.0 - NORMAL.cdf(abs(z)))

    deviations_a = [abs(value - float(np.median(values_a))) for value in values_a]
    deviations_b = [abs(value - float(np.median(values_b))) for value in values_b]
    bf = one_way_anova({"a": deviations_a, "b": deviations_b})
    result["brown_forsythe_f"] = bf["f_stat"]
    result["brown_forsythe_p"] = bf["p_value"]
    return result


def one_way_anova(groups: Mapping[str, Sequence[float]]) -> Dict[str, Optional[float]]:
    clean_groups = {name: clean_numeric(values) for name, values in groups.items() if clean_numeric(values)}
    if len(clean_groups) < 2:
        return {"f_stat": None, "p_value": None, "df1": None, "df2": None}

    ns = {name: len(values) for name, values in clean_groups.items()}
    means = {name: float(np.mean(values)) for name, values in clean_groups.items()}
    total_n = sum(ns.values())
    grand_mean = sum(ns[name] * means[name] for name in clean_groups) / total_n

    ss_between = sum(ns[name] * (means[name] - grand_mean) ** 2 for name in clean_groups)
    ss_within = sum(sum((value - means[name]) ** 2 for value in clean_groups[name]) for name in clean_groups)

    df1 = len(clean_groups) - 1
    df2 = total_n - len(clean_groups)
    if df1 <= 0 or df2 <= 0:
        return {"f_stat": None, "p_value": None, "df1": df1, "df2": df2}

    ms_between = ss_between / df1
    ms_within = ss_within / df2 if ss_within > 0 else EPS
    f_stat = ms_between / ms_within
    return {"f_stat": f_stat, "p_value": f_survival(f_stat, df1, df2), "df1": df1, "df2": df2}


def welch_anova(groups: Mapping[str, Sequence[float]]) -> Dict[str, Optional[float]]:
    clean_groups = {name: clean_numeric(values) for name, values in groups.items() if len(clean_numeric(values)) >= 2}
    if len(clean_groups) < 2:
        return {"f_stat": None, "p_value": None, "df1": None, "df2": None, "omega_squared": None}

    names = list(clean_groups.keys())
    ns = np.array([len(clean_groups[name]) for name in names], dtype=float)
    means = np.array([np.mean(clean_groups[name]) for name in names], dtype=float)
    variances = np.array([max(np.var(clean_groups[name], ddof=1), EPS) for name in names], dtype=float)

    weights = ns / variances
    weight_sum = float(np.sum(weights))
    mean_hat = float(np.sum(weights * means) / weight_sum)
    k = len(names)

    numerator = np.sum(weights * (means - mean_hat) ** 2) / (k - 1)
    correction_term = np.sum(((1.0 - weights / weight_sum) ** 2) / (ns - 1.0))
    denominator = 1.0 + (2.0 * (k - 2.0) / (k ** 2 - 1.0)) * correction_term
    f_stat = float(numerator / denominator) if denominator > 0 else None
    df1 = k - 1
    df2 = (k ** 2 - 1.0) / (3.0 * correction_term) if correction_term > 0 else None

    anova = one_way_anova(clean_groups)
    ss_total = 0.0
    ss_between = 0.0
    grand_mean = float(np.mean(np.concatenate([np.asarray(values) for values in clean_groups.values()])))
    total_n = sum(len(values) for values in clean_groups.values())
    for values in clean_groups.values():
        group_mean = float(np.mean(values))
        ss_between += len(values) * (group_mean - grand_mean) ** 2
        ss_total += sum((value - grand_mean) ** 2 for value in values)
    ms_within = EPS
    if total_n > k:
        ms_within = max((ss_total - ss_between) / (total_n - k), EPS)
    omega = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within) if ss_total > 0 else 0.0

    return {
        "f_stat": f_stat,
        "p_value": None if f_stat is None or df2 is None else f_survival(f_stat, df1, df2),
        "df1": df1,
        "df2": df2,
        "omega_squared": omega,
        "classical_f_stat": anova["f_stat"],
        "classical_p_value": anova["p_value"],
    }


def kruskal_wallis(groups: Mapping[str, Sequence[float]]) -> Dict[str, Optional[float]]:
    clean_groups = {name: clean_numeric(values) for name, values in groups.items() if clean_numeric(values)}
    if len(clean_groups) < 2:
        return {"h_stat": None, "p_value": None, "df": None}

    pooled = []
    labels = []
    for name, values in clean_groups.items():
        pooled.extend(values)
        labels.extend([name] * len(values))
    pooled = np.asarray(pooled, dtype=float)
    ranks = rankdata(pooled)

    tie_counts = {}
    for value in pooled:
        tie_counts[value] = tie_counts.get(value, 0) + 1
    tie_correction = 1.0 - sum(count ** 3 - count for count in tie_counts.values()) / (len(pooled) ** 3 - len(pooled))
    if tie_correction <= 0:
        tie_correction = 1.0

    h_stat = 0.0
    for name, values in clean_groups.items():
        mask = [idx for idx, label in enumerate(labels) if label == name]
        rank_sum = float(np.sum(ranks[mask]))
        h_stat += rank_sum ** 2 / len(values)
    h_stat = 12.0 / (len(pooled) * (len(pooled) + 1.0)) * h_stat - 3.0 * (len(pooled) + 1.0)
    h_stat /= tie_correction

    df = len(clean_groups) - 1
    return {"h_stat": h_stat, "p_value": chi_square_survival(h_stat, df), "df": df}


def contingency_test(table: Sequence[Sequence[int]]) -> Dict[str, Optional[float]]:
    array = np.asarray(table, dtype=float)
    row_sums = np.sum(array, axis=1)
    col_sums = np.sum(array, axis=0)
    total = float(np.sum(array))
    if total <= 0:
        return {"chi2_stat": None, "p_value": None, "df": None, "cramers_v": None}
    expected = np.outer(row_sums, col_sums) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_stat = float(np.nansum((array - expected) ** 2 / expected))
    df = (array.shape[0] - 1) * (array.shape[1] - 1)
    denom = total * min(array.shape[0] - 1, array.shape[1] - 1)
    cramers_v = sqrt(max(chi2_stat / denom, 0.0)) if denom > 0 else None
    return {
        "chi2_stat": chi2_stat,
        "p_value": chi_square_survival(chi2_stat, df),
        "df": df,
        "cramers_v": cramers_v,
        "min_expected": float(np.min(expected)),
    }


def fisher_exact_2x2(table: Sequence[Sequence[int]]) -> Dict[str, Optional[float]]:
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2

    def probability(x: int) -> float:
        return comb(col1, x) * comb(total - col1, row1 - x) / comb(total, row1)

    low = max(0, row1 - (total - col1), col1 - row2)
    high = min(row1, col1)
    observed_p = probability(a)
    p_value = 0.0
    for x in range(low, high + 1):
        p = probability(x)
        if p <= observed_p + 1e-12:
            p_value += p

    adj = 0.5 if 0 in (a, b, c, d) else 0.0
    odds_ratio = ((a + adj) * (d + adj)) / ((b + adj) * (c + adj)) if (b + adj) * (c + adj) > 0 else None
    ci_low = None
    ci_high = None
    if odds_ratio is not None:
        se = sqrt(1.0 / (a + adj) + 1.0 / (b + adj) + 1.0 / (c + adj) + 1.0 / (d + adj))
        log_or = log(odds_ratio)
        z = NORMAL.inv_cdf(0.975)
        ci_low = exp(log_or - z * se)
        ci_high = exp(log_or + z * se)

    return {
        "p_value": min(1.0, p_value),
        "odds_ratio": odds_ratio,
        "odds_ratio_ci_low": ci_low,
        "odds_ratio_ci_high": ci_high,
    }


def compare_two_binary_groups(group_a: Sequence[int], group_b: Sequence[int]) -> Dict[str, Optional[float]]:
    values_a = [int(bool(value)) for value in group_a if value is not None]
    values_b = [int(bool(value)) for value in group_b if value is not None]
    n_a = len(values_a)
    n_b = len(values_b)
    successes_a = int(sum(values_a))
    successes_b = int(sum(values_b))
    result = {
        "n_a": n_a,
        "n_b": n_b,
        "successes_a": successes_a,
        "successes_b": successes_b,
        "rate_a": None if n_a == 0 else successes_a / n_a,
        "rate_b": None if n_b == 0 else successes_b / n_b,
        "risk_difference": None,
        "risk_difference_ci_low": None,
        "risk_difference_ci_high": None,
        "odds_ratio": None,
        "odds_ratio_ci_low": None,
        "odds_ratio_ci_high": None,
        "test_name": None,
        "p_value": None,
    }
    if n_a == 0 or n_b == 0:
        return result

    result["risk_difference"] = result["rate_a"] - result["rate_b"]
    ci_low, ci_high = bootstrap_proportion_difference_ci(values_a, values_b)
    result["risk_difference_ci_low"] = ci_low
    result["risk_difference_ci_high"] = ci_high

    table = [
        [successes_a, n_a - successes_a],
        [successes_b, n_b - successes_b],
    ]
    contingency = contingency_test(table)
    if contingency["min_expected"] is not None and contingency["min_expected"] < 5:
        fisher = fisher_exact_2x2(table)
        result["test_name"] = "fisher_exact"
        result["p_value"] = fisher["p_value"]
        result["odds_ratio"] = fisher["odds_ratio"]
        result["odds_ratio_ci_low"] = fisher["odds_ratio_ci_low"]
        result["odds_ratio_ci_high"] = fisher["odds_ratio_ci_high"]
    else:
        fisher = fisher_exact_2x2(table)
        result["test_name"] = "chi_square"
        result["p_value"] = contingency["p_value"]
        result["odds_ratio"] = fisher["odds_ratio"]
        result["odds_ratio_ci_low"] = fisher["odds_ratio_ci_low"]
        result["odds_ratio_ci_high"] = fisher["odds_ratio_ci_high"]
    return result


def holm_bonferroni(rows: List[Dict], p_key: str, out_key: str) -> None:
    indexed = [(idx, row.get(p_key)) for idx, row in enumerate(rows) if row.get(p_key) is not None]
    indexed.sort(key=lambda item: item[1])
    adjusted = [None] * len(rows)
    prev = 0.0
    m = len(indexed)
    for rank, (idx, p_value) in enumerate(indexed, start=1):
        adj = min(1.0, (m - rank + 1) * p_value)
        prev = max(prev, adj)
        adjusted[idx] = prev
    for idx, row in enumerate(rows):
        row[out_key] = adjusted[idx]
