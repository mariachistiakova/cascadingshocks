from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def shock_times(start_it: int, step: int, n_shocks: int) -> List[int]:
    if n_shocks <= 0:
        return []
    return [int(start_it + k * step) for k in range(n_shocks)]


def shock_interval(center_pos: int, width: int, n_agents: int) -> List[int]:
    half = int(width) // 2
    lo = max(0, int(center_pos) - half)
    hi = min(int(n_agents) - 1, int(center_pos) + half)
    return list(range(lo, hi + 1))


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(values))


def std_or_none(values: Sequence[float], ddof: int = 0) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1 and ddof > 0:
        return 0.0
    return float(np.std(values, ddof=ddof))


def safe_relative_change(after: Optional[float], before: Optional[float]) -> Optional[float]:
    if after is None or before in (None, 0):
        return None
    return (after - before) / before


def window_slice(length: int, start: int, end: int) -> slice:
    lo = max(0, int(start))
    hi = min(int(end), int(length))
    return slice(lo, hi)


def clean_numeric(values: Iterable[Optional[float]]) -> List[float]:
    out = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        out.append(float(value))
    return out


def extract_window(values: Sequence, start: int, end: int) -> List:
    sl = window_slice(len(values), start, end)
    return list(values[sl])


def find_recovery(
    prices: Sequence[float],
    baseline_mean: Optional[float],
    start_index: int,
    tolerance: float,
    hold_period: int,
) -> Dict[str, Optional[float]]:
    if baseline_mean is None or hold_period <= 0:
        return {
            "recovered_flag": None,
            "censored_flag": None,
            "recovery_index": None,
            "recovery_price": None,
        }

    lower = baseline_mean * (1.0 - tolerance)
    upper = baseline_mean * (1.0 + tolerance)
    start = max(0, int(start_index))
    last_start = len(prices) - int(hold_period) + 1

    for idx in range(start, max(start, last_start)):
        window = prices[idx:idx + hold_period]
        if all(lower <= price <= upper for price in window):
            return {
                "recovered_flag": True,
                "censored_flag": False,
                "recovery_index": idx,
                "recovery_price": float(np.mean(window)),
            }

    return {
        "recovered_flag": False,
        "censored_flag": True,
        "recovery_index": None,
        "recovery_price": None,
    }


def compute_recovery_metrics(
    prices: Sequence[float],
    start_it: int,
    step: int,
    n_shocks: int,
    baseline_window: int,
    tolerance: float,
    hold_period: int,
) -> Dict[str, Optional[float]]:
    schedule = shock_times(start_it, step, n_shocks)
    pre_window = extract_window(prices, start_it - baseline_window, start_it)
    baseline_mean = mean_or_none(pre_window)

    if not schedule:
        return {
            "first_shock_it": None,
            "last_shock_it": None,
            "pre_shock_mean_price": baseline_mean,
            "recovered_flag": None,
            "censored_flag": None,
            "recovery_iteration": None,
            "recovery_time_last_shock": None,
            "time_from_first_shock": None,
            "recovery_price": None,
        }

    recovery = find_recovery(
        prices=prices,
        baseline_mean=baseline_mean,
        start_index=schedule[-1],
        tolerance=tolerance,
        hold_period=hold_period,
    )
    recovery_index = recovery["recovery_index"]

    return {
        "first_shock_it": schedule[0],
        "last_shock_it": schedule[-1],
        "pre_shock_mean_price": baseline_mean,
        "recovered_flag": recovery["recovered_flag"],
        "censored_flag": recovery["censored_flag"],
        "recovery_iteration": recovery_index,
        "recovery_time_last_shock": None if recovery_index is None else recovery_index - schedule[-1],
        "time_from_first_shock": None if recovery_index is None else recovery_index - schedule[0],
        "recovery_price": recovery["recovery_price"],
    }


def compute_cascade_metrics(traders: Sequence, center_pos: int, width: int) -> Dict[str, Optional[float]]:
    n_agents = len(traders)
    initial_region = set(shock_interval(center_pos, width, n_agents))
    failed_traders = [tr for tr in traders if getattr(tr, "failed", False)]
    failed_positions = [int(getattr(tr, "position", 0)) for tr in failed_traders]
    failed_outside = [tr for tr in failed_traders if int(getattr(tr, "position", 0)) not in initial_region]

    fail_its = [int(getattr(tr, "fail_it")) for tr in failed_traders if getattr(tr, "fail_it", None) is not None]
    fail_its_outside = [int(getattr(tr, "fail_it")) for tr in failed_outside if getattr(tr, "fail_it", None) is not None]

    cascade_size = len(failed_traders) / n_agents if n_agents else 0.0
    spatial_extent = max((abs(pos - center_pos) for pos in failed_positions), default=0)

    return {
        "cascade_indicator": bool(failed_outside),
        "cascade_size_C": cascade_size,
        "spatial_extent_L": spatial_extent,
        "cascade_duration": 0 if not fail_its else max(fail_its) - min(fail_its) + 1,
        "propagation_duration": 0 if not fail_its_outside else max(fail_its_outside) - min(fail_its_outside) + 1,
        "outside_region_failures": len(failed_outside),
        "initial_region_failures": sum(1 for pos in failed_positions if pos in initial_region),
        "final_fraction_failed": cascade_size,
    }


def compute_window_liquidity(info, start: int, end: int) -> Dict[str, Optional[float]]:
    spread_values = clean_numeric(extract_window(info.spread_sizes, start, end))
    bid_volume_values = clean_numeric(entry.get("bid") for entry in extract_window(info.book_volumes, start, end))
    ask_volume_values = clean_numeric(entry.get("ask") for entry in extract_window(info.book_volumes, start, end))
    fixed_spread_values = clean_numeric(
        entry.get("spread") if entry is not None else None
        for entry in extract_window(info.fixed_volume_spreads, start, end)
    )

    return {
        "mean_spread": mean_or_none(spread_values),
        "mean_bid_volume": mean_or_none(bid_volume_values),
        "mean_ask_volume": mean_or_none(ask_volume_values),
        "mean_fixed_volume_spread": mean_or_none(fixed_spread_values),
    }


def compute_regime_metrics(
    prices: Sequence[float],
    info,
    start_it: int,
    baseline_window: int,
    post_window: int,
    tolerance: float,
) -> Dict[str, Optional[float]]:
    pre_prices = extract_window(prices, start_it - baseline_window, start_it)
    post_prices = extract_window(prices, len(prices) - post_window, len(prices))

    pre_mean = mean_or_none(pre_prices)
    post_mean = mean_or_none(post_prices)
    pre_vol = std_or_none(pre_prices)
    post_vol = std_or_none(post_prices)

    pre_liquidity = compute_window_liquidity(info, start_it - baseline_window, start_it)
    post_liquidity = compute_window_liquidity(info, len(prices) - post_window, len(prices))

    shift_rel = safe_relative_change(post_mean, pre_mean)

    return {
        "post_shock_mean_price": post_mean,
        "pre_shock_volatility": pre_vol,
        "post_shock_volatility": post_vol,
        "equilibrium_shift_abs": None if pre_mean is None or post_mean is None else post_mean - pre_mean,
        "equilibrium_shift_rel": shift_rel,
        "regime_shift_flag": None if shift_rel is None else abs(shift_rel) > tolerance,
        "pre_mean_spread": pre_liquidity["mean_spread"],
        "post_mean_spread": post_liquidity["mean_spread"],
        "pre_mean_bid_volume": pre_liquidity["mean_bid_volume"],
        "post_mean_bid_volume": post_liquidity["mean_bid_volume"],
        "pre_mean_ask_volume": pre_liquidity["mean_ask_volume"],
        "post_mean_ask_volume": post_liquidity["mean_ask_volume"],
        "pre_mean_fixed_volume_spread": pre_liquidity["mean_fixed_volume_spread"],
        "post_mean_fixed_volume_spread": post_liquidity["mean_fixed_volume_spread"],
    }


def compute_final_liquidity(info) -> Dict[str, Optional[float]]:
    if not info.spreads:
        return {
            "final_spread": None,
            "final_bid_volume": None,
            "final_ask_volume": None,
            "final_fixed_volume_spread": None,
        }

    final_fixed = info.fixed_volume_spreads[-1]
    return {
        "final_spread": info.spread_sizes[-1],
        "final_bid_volume": info.book_volumes[-1].get("bid"),
        "final_ask_volume": info.book_volumes[-1].get("ask"),
        "final_fixed_volume_spread": None if final_fixed is None else final_fixed.get("spread"),
    }


def compute_run_metrics(sim, scenario, seed: int) -> Dict[str, Optional[float]]:
    center_pos = scenario.resolved_center_pos()
    prices = list(sim.info.prices)

    recovery = compute_recovery_metrics(
        prices=prices,
        start_it=scenario.start_it,
        step=scenario.step,
        n_shocks=scenario.n_shocks if scenario.shock_enabled else 0,
        baseline_window=scenario.baseline_window,
        tolerance=scenario.recovery_tolerance,
        hold_period=scenario.recovery_hold_period,
    )
    cascade = compute_cascade_metrics(sim.traders, center_pos=center_pos, width=scenario.width)
    regime = compute_regime_metrics(
        prices=prices,
        info=sim.info,
        start_it=scenario.start_it,
        baseline_window=scenario.baseline_window,
        post_window=scenario.post_window,
        tolerance=scenario.recovery_tolerance,
    )
    final_liquidity = compute_final_liquidity(sim.info)

    return {
        "scenario_name": scenario.scenario_name,
        "sweep_name": scenario.sweep_name,
        "varied_param": scenario.varied_param,
        "varied_value": scenario.varied_value,
        "seed": seed,
        "shock_enabled": scenario.shock_enabled,
        "propagation_suppressed": scenario.propagation_suppressed,
        "n_agents_total": scenario.n_agents_total,
        "n_random_traders": scenario.n_random_traders(),
        "n_market_makers": scenario.n_market_makers,
        "n_iter": scenario.n_iter,
        "start_it": scenario.start_it,
        "step": scenario.step,
        "n_shocks": scenario.n_shocks if scenario.shock_enabled else 0,
        "cash_change": scenario.cash_change if scenario.shock_enabled else 0.0,
        "width": scenario.width,
        "center_pos": center_pos,
        "threshold_mu": scenario.threshold_mu,
        "threshold_sigma": scenario.threshold_sigma,
        "interaction_radius": scenario.interaction_radius,
        "contagion_beta": scenario.contagion_beta,
        "fixed_volume": scenario.liquidity_volume,
        "shock_region_size": len(shock_interval(center_pos, scenario.width, scenario.n_agents_total)),
        "final_price": None if not prices else prices[-1],
        **recovery,
        **cascade,
        **regime,
        **final_liquidity,
    }
