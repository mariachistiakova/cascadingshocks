from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from AgentBasedModel import (
    ExchangeAgent,
    MarketMaker,
    Random,
    RelativeCascadingMarketPriceShock,
    RelativeMarketPriceShock,
    Simulator,
)


SVG_WIDTH = 1400
SVG_HEIGHT = 1400
PLOT_MARGIN = {"left": 140, "right": 340, "top": 120, "bottom": 170}
DEFAULT_COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
]


@dataclass(frozen=True)
class ResonanceConfig:
    output_dir: str = "outputs/resonance"
    n_agents_total: int = 50
    n_market_makers: int = 1
    cash: float = 1_000.0
    exchange_price: float = 100.0
    exchange_std: float = 25.0
    exchange_volume: int = 1000
    risk_free: float = 5e-4
    transaction_cost: float = 0.0
    seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)
    t0: int = 100
    pre_shock_window: int = 50
    post_shock_buffer: int = 250
    benchmark_pct: float = -0.20
    repeated_amplitudes_pct: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    steps: Tuple[int, ...] = (1, 2, 3, 5, 8, 10, 15, 20, 30, 40)
    cumulative_budget_target_pct: float = 20.0
    benchmark_like_tolerance_drawdown_pct: float = 1.0
    benchmark_like_tolerance_peak_failed: float = 0.02
    benchmark_like_rule: str = "or"
    panic_drawdown_pct: float = 10.0
    recovery_tolerance_pct: float = 2.0
    recovery_hold_period: int = 10
    cascade_layer: bool = True
    interaction_radius: int = 1
    threshold_mu: float = 0.25
    threshold_sigma: float = 0.05
    threshold_min: float = 0.05
    threshold_max: float = 0.80
    contagion_beta: float = 0.5
    enable_liquidation: bool = True
    boundary: str = "open"
    liquidity_volume: float = 1000.0
    export_png: bool = True
    png_thumbnail_size: int = 1600


@dataclass(frozen=True)
class ResonanceScenario:
    scenario_kind: str
    label: str
    amplitude_pct: float
    step: Optional[int]
    n_shocks: int
    pct_change: float
    t0: int
    n_iter: int
    cumulative_budget_pct: float

    @property
    def frequency(self) -> Optional[float]:
        if self.step in (None, 0):
            return None
        return 1.0 / self.step


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def amplitude_pct_to_fraction(amplitude_pct: float) -> float:
    return amplitude_pct / 100.0


def n_shocks_for_budget(amplitude_pct: float, target_budget_pct: float) -> int:
    return max(1, math.ceil(target_budget_pct / amplitude_pct))


def scenario_n_iter(config: ResonanceConfig, n_shocks: int, step: Optional[int]) -> int:
    if step is None or n_shocks <= 1:
        last_shock = config.t0
    else:
        last_shock = config.t0 + (n_shocks - 1) * step
    return max(config.t0 + config.post_shock_buffer, last_shock + config.post_shock_buffer)


def benchmark_scenario(config: ResonanceConfig) -> ResonanceScenario:
    return ResonanceScenario(
        scenario_kind="benchmark",
        label="benchmark_single_-20pct",
        amplitude_pct=abs(config.benchmark_pct) * 100.0,
        step=None,
        n_shocks=1,
        pct_change=config.benchmark_pct,
        t0=config.t0,
        n_iter=scenario_n_iter(config, 1, None),
        cumulative_budget_pct=abs(config.benchmark_pct) * 100.0,
    )


def repeated_scenarios(config: ResonanceConfig) -> List[ResonanceScenario]:
    scenarios = []
    for amplitude_pct in config.repeated_amplitudes_pct:
        n_shocks = n_shocks_for_budget(amplitude_pct, config.cumulative_budget_target_pct)
        cumulative_budget_pct = n_shocks * amplitude_pct
        for step in config.steps:
            scenarios.append(
                ResonanceScenario(
                    scenario_kind="repeated",
                    label=f"repeated_{str(amplitude_pct).replace('.', 'p')}pct_step_{step}",
                    amplitude_pct=amplitude_pct,
                    step=step,
                    n_shocks=n_shocks,
                    pct_change=-amplitude_pct_to_fraction(amplitude_pct),
                    t0=config.t0,
                    n_iter=scenario_n_iter(config, n_shocks, step),
                    cumulative_budget_pct=cumulative_budget_pct,
                )
            )
    return scenarios


def all_scenarios(config: ResonanceConfig) -> List[ResonanceScenario]:
    return [benchmark_scenario(config), *repeated_scenarios(config)]


def make_exchange(config: ResonanceConfig) -> ExchangeAgent:
    return ExchangeAgent(
        price=config.exchange_price,
        std=config.exchange_std,
        volume=config.exchange_volume,
        rf=config.risk_free,
        transaction_cost=config.transaction_cost,
    )


def make_traders(exchange: ExchangeAgent, config: ResonanceConfig) -> List:
    n_random = config.n_agents_total - config.n_market_makers
    if n_random < 0:
        raise ValueError("n_market_makers cannot exceed n_agents_total")
    traders = [Random(exchange, config.cash, 0) for _ in range(n_random)]
    traders.extend(MarketMaker(exchange, config.cash, 0) for _ in range(config.n_market_makers))
    return traders


def make_events(scenario: ResonanceScenario):
    if scenario.scenario_kind == "benchmark":
        return [RelativeMarketPriceShock(it=scenario.t0, pct_change=scenario.pct_change)]
    return [
        RelativeCascadingMarketPriceShock(
            start_it=scenario.t0,
            step=int(scenario.step),
            n_shocks=scenario.n_shocks,
            pct_change=scenario.pct_change,
        )
    ]


def run_simulation(scenario: ResonanceScenario, seed: int, config: ResonanceConfig) -> Simulator:
    seed_all(seed)
    exchange = make_exchange(config)
    traders = make_traders(exchange, config)
    events = make_events(scenario)
    sim = Simulator(
        exchange=exchange,
        traders=traders,
        events=events,
        cascade_layer=config.cascade_layer,
        interaction_radius=config.interaction_radius,
        threshold_mu=config.threshold_mu,
        threshold_sigma=config.threshold_sigma,
        threshold_min=config.threshold_min,
        threshold_max=config.threshold_max,
        contagion_beta=config.contagion_beta,
        enable_liquidation=config.enable_liquidation,
        boundary=config.boundary,
        liquidity_volume=config.liquidity_volume,
    )
    sim.simulate(scenario.n_iter, silent=True)
    return sim


def shock_times(scenario: ResonanceScenario) -> List[int]:
    if scenario.scenario_kind == "benchmark":
        return [scenario.t0]
    return [scenario.t0 + k * int(scenario.step) for k in range(scenario.n_shocks)]


def corrected_failed_fraction_series(sim: Simulator) -> np.ndarray:
    n_agents = len(sim.traders)
    if n_agents == 0:
        return np.zeros(len(sim.info.prices), dtype=float)
    fail_its = [
        getattr(trader, "fail_it", None)
        for trader in sim.traders
    ]
    series = []
    for t in range(len(sim.info.prices)):
        failed_now = sum(1 for fail_it in fail_its if fail_it is not None and fail_it <= t)
        series.append(failed_now / n_agents)
    return np.asarray(series, dtype=float)


def find_recovery_time(
    prices: Sequence[float],
    reference_price: Optional[float],
    start_index: int,
    tolerance_pct: float,
    hold_period: int,
) -> Tuple[Optional[int], Optional[float]]:
    if reference_price in (None, 0) or hold_period <= 0:
        return None, None
    tolerance = tolerance_pct / 100.0
    lower = reference_price * (1.0 - tolerance)
    upper = reference_price * (1.0 + tolerance)
    last_start = len(prices) - hold_period + 1
    for idx in range(max(0, start_index), max(max(0, start_index), last_start)):
        window = prices[idx:idx + hold_period]
        if len(window) < hold_period:
            break
        if all(lower <= price <= upper for price in window):
            return idx - start_index, float(np.mean(window))
    return None, None


def cumulative_exogenous_pct_until_time(scenario: ResonanceScenario, until_it: Optional[int]) -> Optional[float]:
    if until_it is None:
        return None
    count = sum(1 for shock_it in shock_times(scenario) if shock_it <= until_it)
    if count <= 0:
        return None
    return count * abs(scenario.pct_change) * 100.0


def time_to_panic(prices: Sequence[float], reference_price: Optional[float], t0: int, panic_drawdown_pct: float) -> Optional[int]:
    if reference_price in (None, 0):
        return None
    for idx in range(t0, len(prices)):
        drawdown_pct = max(0.0, (reference_price - prices[idx]) / reference_price * 100.0)
        if drawdown_pct >= panic_drawdown_pct:
            return idx
    return None


def compute_metrics(sim: Simulator, scenario: ResonanceScenario, seed: int, config: ResonanceConfig) -> Dict[str, Optional[float]]:
    prices = np.asarray(sim.info.prices, dtype=float)
    failed_series = corrected_failed_fraction_series(sim)
    pre_window = prices[max(0, scenario.t0 - config.pre_shock_window):scenario.t0]
    reference_price = float(np.mean(pre_window)) if len(pre_window) else None
    post_prices = prices[scenario.t0:] if scenario.t0 < len(prices) else np.array([], dtype=float)
    min_price_after_t0 = float(np.min(post_prices)) if len(post_prices) else None
    max_drawdown_pct = None
    if reference_price not in (None, 0) and min_price_after_t0 is not None:
        max_drawdown_pct = max(0.0, (reference_price - min_price_after_t0) / reference_price * 100.0)

    final_failed_fraction = sum(1 for trader in sim.traders if getattr(trader, "failed", False)) / len(sim.traders) if sim.traders else 0.0
    peak_failed_fraction = float(np.max(failed_series)) if len(failed_series) else 0.0
    panic_it = time_to_panic(prices, reference_price, scenario.t0, config.panic_drawdown_pct)
    last_shock_it = shock_times(scenario)[-1]
    recovery_time, recovery_price = find_recovery_time(
        prices=prices,
        reference_price=reference_price,
        start_index=last_shock_it,
        tolerance_pct=config.recovery_tolerance_pct,
        hold_period=config.recovery_hold_period,
    )
    cumulative_until_panic = cumulative_exogenous_pct_until_time(scenario, panic_it)
    amplification_ratio = None
    if max_drawdown_pct is not None and cumulative_until_panic not in (None, 0):
        amplification_ratio = max_drawdown_pct / cumulative_until_panic

    return {
        "scenario_kind": scenario.scenario_kind,
        "scenario_label": scenario.label,
        "seed": seed,
        "amplitude_pct": scenario.amplitude_pct,
        "step": scenario.step,
        "frequency": scenario.frequency,
        "n_shocks": scenario.n_shocks,
        "pct_change": scenario.pct_change,
        "t0": scenario.t0,
        "last_shock_it": last_shock_it,
        "n_iter": scenario.n_iter,
        "pre_shock_reference_price": reference_price,
        "min_price_after_t0": min_price_after_t0,
        "max_drawdown_pct": max_drawdown_pct,
        "final_failed_fraction": final_failed_fraction,
        "peak_failed_fraction": peak_failed_fraction,
        "time_to_panic": None if panic_it is None else panic_it - scenario.t0,
        "panic_iteration": panic_it,
        "recovery_time": recovery_time,
        "recovery_price": recovery_price,
        "cumulative_exogenous_pct_budget": scenario.cumulative_budget_pct,
        "cumulative_exogenous_pct_until_panic": cumulative_until_panic,
        "amplification_ratio": amplification_ratio,
        "price_series": prices.tolist(),
        "failed_fraction_series": failed_series.tolist(),
    }


def aggregate_results(raw_results: Sequence[Dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = pd.DataFrame(raw_results)
    metric_cols = [
        "pre_shock_reference_price",
        "min_price_after_t0",
        "max_drawdown_pct",
        "final_failed_fraction",
        "peak_failed_fraction",
        "time_to_panic",
        "recovery_time",
        "recovery_price",
        "amplification_ratio",
    ]
    group_cols = [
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
    ]
    summary = raw_df.groupby(group_cols, dropna=False).agg({col: ["mean", "std"] for col in metric_cols})
    summary.columns = ["_".join([part for part in col if part]) for col in summary.columns]
    summary = summary.reset_index()
    return raw_df, summary


def annotate_summary(summary_df: pd.DataFrame, config: ResonanceConfig) -> pd.DataFrame:
    annotated = summary_df.copy()
    benchmark_row = annotated.loc[annotated["scenario_kind"] == "benchmark"].iloc[0]
    repeated_mask = annotated["scenario_kind"] == "repeated"
    annotated["benchmark_like"] = False
    annotated["drawdown_gap_to_benchmark_pct"] = benchmark_row["max_drawdown_pct_mean"] - annotated["max_drawdown_pct_mean"]
    annotated["peak_failed_gap_to_benchmark"] = benchmark_row["peak_failed_fraction_mean"] - annotated["peak_failed_fraction_mean"]
    annotated.loc[repeated_mask, "benchmark_like"] = benchmark_like_mask(
        annotated.loc[repeated_mask],
        benchmark_row,
        config,
    ).values
    return annotated


def benchmark_like_mask(summary_df: pd.DataFrame, benchmark_row: pd.Series, config: ResonanceConfig) -> pd.Series:
    drawdown_ok = (
        summary_df["max_drawdown_pct_mean"] >=
        benchmark_row["max_drawdown_pct_mean"] - config.benchmark_like_tolerance_drawdown_pct
    )
    failed_ok = (
        summary_df["peak_failed_fraction_mean"] >=
        benchmark_row["peak_failed_fraction_mean"] - config.benchmark_like_tolerance_peak_failed
    )
    if config.benchmark_like_rule == "and":
        return drawdown_ok & failed_ok
    if config.benchmark_like_rule == "drawdown_only":
        return drawdown_ok
    if config.benchmark_like_rule == "failed_only":
        return failed_ok
    return drawdown_ok | failed_ok


def find_critical_frequency(summary_df: pd.DataFrame, config: ResonanceConfig) -> pd.DataFrame:
    benchmark_row = summary_df.loc[summary_df["scenario_kind"] == "benchmark"].iloc[0]
    repeated = summary_df.loc[summary_df["scenario_kind"] == "repeated"].copy()
    repeated["benchmark_like"] = benchmark_like_mask(repeated, benchmark_row, config)

    rows = []
    for amplitude_pct, group in repeated.groupby("amplitude_pct", sort=True):
        ordered = group.sort_values("step")
        comparable_steps = ordered.loc[ordered["benchmark_like"], "step"].astype(int).tolist()
        comparable_freqs = ordered.loc[ordered["benchmark_like"], "frequency"].astype(float).tolist()

        mask = ordered["benchmark_like"].tolist()
        steps = ordered["step"].astype(int).tolist()
        islands = []
        current = []
        for step, is_ok in zip(steps, mask):
            if is_ok:
                current.append(step)
            elif current:
                islands.append(current)
                current = []
        if current:
            islands.append(current)

        monotone_prefix = False
        critical_step = None
        critical_frequency = None
        if islands and islands[0][0] == min(steps) and all(not ok for ok in mask[len(islands[0]):]):
            monotone_prefix = True
            critical_step = islands[0][-1]
            critical_frequency = 1.0 / critical_step

        island_strings = []
        for island in islands:
            if len(island) == 1:
                island_strings.append(str(island[0]))
            else:
                island_strings.append(f"{island[0]}..{island[-1]}")

        rows.append(
            {
                "amplitude_pct": amplitude_pct,
                "comparable_steps": ";".join(str(step) for step in comparable_steps),
                "comparable_frequencies": ";".join(f"{freq:.6f}" for freq in comparable_freqs),
                "critical_step": critical_step,
                "critical_frequency": critical_frequency,
                "monotone_prefix": monotone_prefix,
                "islands": ";".join(island_strings),
            }
        )
    return pd.DataFrame(rows).sort_values("amplitude_pct").reset_index(drop=True)


def mean_trajectory(raw_df: pd.DataFrame, scenario_label: str, series_key: str) -> Tuple[np.ndarray, np.ndarray]:
    rows = raw_df.loc[raw_df["scenario_label"] == scenario_label, series_key].tolist()
    if not rows:
        return np.array([], dtype=float), np.array([], dtype=float)
    arr = np.asarray(rows, dtype=float)
    x = np.arange(arr.shape[1], dtype=float)
    return x, np.mean(arr, axis=0)


def write_dataframe_csv(path: Path, df: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> None:
    ensure_dir(path.parent)
    output_df = df if columns is None else df.loc[:, list(columns)]
    output_df.to_csv(path, index=False)


def write_json(path: Path, payload: Dict) -> None:
    ensure_dir(path.parent)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def html_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def split_title(title: str, max_line_length: int = 42) -> List[str]:
    if len(title) <= max_line_length:
        return [title]
    words = title.split()
    if len(words) <= 1:
        return [title]

    lines: List[str] = []
    current: List[str] = []
    current_length = 0
    for word in words:
        candidate = current_length + len(word) + (1 if current else 0)
        if current and candidate > max_line_length:
            lines.append(" ".join(current))
            current = [word]
            current_length = len(word)
        else:
            current.append(word)
            current_length = candidate
    if current:
        lines.append(" ".join(current))
    return lines


def title_block_height(title: str, line_height: int = 30) -> int:
    return line_height * len(split_title(title))


def draw_title(lines: List[str], title: str, width: int, y: float, font_size: int = 24, line_height: int = 30) -> None:
    title_lines = split_title(title)
    for idx, title_line in enumerate(title_lines):
        yy = y + idx * line_height
        lines.append(
            f'<text x="{width / 2:.1f}" y="{yy:.1f}" text-anchor="middle" font-size="{font_size}" font-family="Arial">'
            f"{html_escape(title_line)}</text>"
        )


def svg_header(width: int = SVG_WIDTH, height: int = SVG_HEIGHT) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]


def svg_footer() -> List[str]:
    return ["</svg>"]


def data_to_screen(x: float, y: float, xlim: Tuple[float, float], ylim: Tuple[float, float], width: int, height: int) -> Tuple[float, float]:
    plot_width = width - PLOT_MARGIN["left"] - PLOT_MARGIN["right"]
    plot_height = height - PLOT_MARGIN["top"] - PLOT_MARGIN["bottom"]
    x0 = PLOT_MARGIN["left"]
    y0 = height - PLOT_MARGIN["bottom"]
    sx = x0 + (x - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * plot_width
    sy = y0 - (y - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * plot_height
    return sx, sy


def save_svg(path: Path, lines: List[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w") as handle:
        handle.write("\n".join(lines) + "\n")


def export_svg_to_png(svg_path: Path, thumbnail_size: int) -> Optional[Path]:
    png_path = svg_path.with_suffix(".png")
    try:
        with tempfile.TemporaryDirectory(prefix="qlthumb_", dir=str(svg_path.parent)) as tmp_dir:
            proc = subprocess.run(
                ["qlmanage", "-t", "-s", str(int(thumbnail_size)), "-o", tmp_dir, str(svg_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return None
            generated = Path(tmp_dir) / f"{svg_path.name}.png"
            if not generated.exists():
                return None
            png_path.write_bytes(generated.read_bytes())
            return png_path
    except (FileNotFoundError, OSError, PermissionError):
        return None


def nice_limits(values: Sequence[float], pad_ratio: float = 0.05) -> Tuple[float, float]:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    lo = min(finite)
    hi = max(finite)
    if math.isclose(lo, hi):
        delta = max(1.0, abs(lo) * 0.1)
        return lo - delta, hi + delta
    pad = (hi - lo) * pad_ratio
    return lo - pad, hi + pad


def draw_axes(lines: List[str], title: str, xlabel: str, ylabel: str, xlim: Tuple[float, float], ylim: Tuple[float, float], width: int = SVG_WIDTH, height: int = SVG_HEIGHT, x_ticks: Optional[List[Tuple[float, str]]] = None, y_ticks: Optional[List[Tuple[float, str]]] = None) -> None:
    left = PLOT_MARGIN["left"]
    right = width - PLOT_MARGIN["right"]
    top = PLOT_MARGIN["top"]
    bottom = height - PLOT_MARGIN["bottom"]
    draw_title(lines, title, width, y=48, font_size=24, line_height=30)
    lines.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="black" stroke-width="2"/>')
    lines.append(f'<line x1="{left}" y1="{bottom}" x2="{left}" y2="{top}" stroke="black" stroke-width="2"/>')
    lines.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 55}" text-anchor="middle" font-size="20" font-family="Arial">{html_escape(xlabel)}</text>')
    lines.append(
        f'<text x="45" y="{(top + bottom) / 2:.1f}" text-anchor="middle" font-size="20" font-family="Arial" transform="rotate(-90 45 {(top + bottom) / 2:.1f})">{html_escape(ylabel)}</text>'
    )

    if x_ticks is None:
        x_ticks = [(value, f"{value:g}") for value in np.linspace(xlim[0], xlim[1], 6)]
    if y_ticks is None:
        y_ticks = [(value, f"{value:g}") for value in np.linspace(ylim[0], ylim[1], 6)]

    for value, label in x_ticks:
        sx, sy = data_to_screen(value, ylim[0], xlim, ylim, width, height)
        lines.append(f'<line x1="{sx:.1f}" y1="{bottom}" x2="{sx:.1f}" y2="{bottom + 8}" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{sx:.1f}" y="{bottom + 30}" text-anchor="middle" font-size="16" font-family="Arial">{html_escape(label)}</text>')

    for value, label in y_ticks:
        sx, sy = data_to_screen(xlim[0], value, xlim, ylim, width, height)
        lines.append(f'<line x1="{left - 8}" y1="{sy:.1f}" x2="{left}" y2="{sy:.1f}" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{left - 14}" y="{sy + 6:.1f}" text-anchor="end" font-size="16" font-family="Arial">{html_escape(label)}</text>')


def save_line_plot_svg(path: Path, title: str, xlabel: str, ylabel: str, series_list: Sequence[Dict], horizontal_lines: Optional[Sequence[Dict]] = None, vertical_lines: Optional[Sequence[Dict]] = None, width: int = SVG_WIDTH, height: int = SVG_HEIGHT) -> None:
    x_values = [x for series in series_list for x in series["x"]]
    y_values = [y for series in series_list for y in series["y"]]
    if horizontal_lines:
        y_values.extend(line["value"] for line in horizontal_lines)
    if not x_values or not y_values:
        save_svg(path, svg_header(width, height) + svg_footer())
        return

    x_max = max(float(x) for x in x_values)
    xlim = (0.0, max(1.0, x_max))
    ylim = nice_limits(y_values, pad_ratio=0.08)
    x_ticks = []
    for value in np.linspace(xlim[0], xlim[1], 6):
        x_ticks.append((float(value), f"{int(round(value))}"))
    lines = svg_header(width, height)
    draw_axes(lines, title, xlabel, ylabel, xlim, ylim, width, height, x_ticks=x_ticks)

    if vertical_lines:
        for line in vertical_lines:
            x = line["value"]
            sx, _ = data_to_screen(x, ylim[0], xlim, ylim, width, height)
            lines.append(
                f'<line x1="{sx:.1f}" y1="{PLOT_MARGIN["top"]}" x2="{sx:.1f}" y2="{height - PLOT_MARGIN["bottom"]}" '
                f'stroke="{line.get("color", "#999999")}" stroke-width="1.5" stroke-dasharray="5,5"/>'
            )

    if horizontal_lines:
        for line in horizontal_lines:
            _, sy = data_to_screen(xlim[0], line["value"], xlim, ylim, width, height)
            lines.append(
                f'<line x1="{PLOT_MARGIN["left"]}" y1="{sy:.1f}" x2="{width - PLOT_MARGIN["right"]}" y2="{sy:.1f}" '
                f'stroke="{line.get("color", "#555555")}" stroke-width="1.5" stroke-dasharray="6,4"/>'
            )
            if line.get("label"):
                lines.append(
                    f'<text x="{width - PLOT_MARGIN["right"] + 14}" y="{sy + 6:.1f}" font-size="14" font-family="Arial" fill="{line.get("color", "#555555")}">{html_escape(line["label"])}</text>'
                )

    for idx, series in enumerate(series_list):
        color = series.get("color", DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])
        points = [
            data_to_screen(float(x), float(y), xlim, ylim, width, height)
            for x, y in zip(series["x"], series["y"])
        ]
        point_str = " ".join(f"{sx:.2f},{sy:.2f}" for sx, sy in points)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{point_str}"/>'
        )

    legend_x = width - PLOT_MARGIN["right"] + 30
    legend_y = PLOT_MARGIN["top"] + 30
    for idx, series in enumerate(series_list):
        color = series.get("color", DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])
        y = legend_y + idx * 32
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 30}" y2="{y}" stroke="{color}" stroke-width="4"/>')
        lines.append(f'<text x="{legend_x + 40}" y="{y + 6}" font-size="16" font-family="Arial">{html_escape(series["label"])}</text>')

    lines.extend(svg_footer())
    save_svg(path, lines)


def interpolate_color(value: float, vmin: float, vmax: float) -> str:
    if not np.isfinite(value):
        return "#eeeeee"
    if vmax <= vmin:
        ratio = 0.5
    else:
        ratio = (value - vmin) / (vmax - vmin)
    ratio = max(0.0, min(1.0, ratio))
    r = int(30 + ratio * 200)
    g = int(80 + (1.0 - abs(ratio - 0.5) * 2.0) * 120)
    b = int(220 - ratio * 180)
    return f"rgb({r},{g},{b})"


def save_heatmap_svg(path: Path, title: str, x_labels: Sequence[str], y_labels: Sequence[str], values: np.ndarray, color_label: str, binary: bool = False, width: int = SVG_WIDTH, height: int = SVG_HEIGHT) -> None:
    lines = svg_header(width, height)
    draw_title(lines, title, width, y=48, font_size=24, line_height=30)

    left = PLOT_MARGIN["left"] + 40
    top = PLOT_MARGIN["top"] + 40
    grid_width = width - PLOT_MARGIN["left"] - PLOT_MARGIN["right"] - 100
    grid_height = height - PLOT_MARGIN["top"] - PLOT_MARGIN["bottom"] - 100
    cell_w = grid_width / max(len(x_labels), 1)
    cell_h = grid_height / max(len(y_labels), 1)

    finite_values = values[np.isfinite(values)] if values.size else np.array([])
    vmin = float(np.min(finite_values)) if finite_values.size else 0.0
    vmax = float(np.max(finite_values)) if finite_values.size else 1.0

    for row_idx, y_label in enumerate(y_labels):
        y = top + row_idx * cell_h
        lines.append(f'<text x="{left - 12}" y="{y + cell_h / 2 + 6:.1f}" text-anchor="end" font-size="16" font-family="Arial">{html_escape(y_label)}</text>')
        for col_idx, x_label in enumerate(x_labels):
            x = left + col_idx * cell_w
            value = values[row_idx, col_idx]
            if binary:
                fill = "#d62728" if bool(value) else "#f1f1f1"
            else:
                fill = interpolate_color(float(value), vmin, vmax) if np.isfinite(value) else "#f1f1f1"
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{fill}" stroke="#bbbbbb" stroke-width="1"/>')
            label = ""
            if np.isfinite(value):
                label = "1" if binary else f"{value:.2f}"
            lines.append(f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 6:.1f}" text-anchor="middle" font-size="14" font-family="Arial">{html_escape(label)}</text>')

    for col_idx, x_label in enumerate(x_labels):
        x = left + col_idx * cell_w + cell_w / 2
        lines.append(f'<text x="{x:.1f}" y="{top + grid_height + 28:.1f}" text-anchor="middle" font-size="16" font-family="Arial">{html_escape(x_label)}</text>')

    lines.append(f'<text x="{left + grid_width / 2:.1f}" y="{height - 55}" text-anchor="middle" font-size="20" font-family="Arial">step</text>')
    lines.append(f'<text x="45" y="{top + grid_height / 2:.1f}" text-anchor="middle" font-size="20" font-family="Arial" transform="rotate(-90 45 {top + grid_height / 2:.1f})">amplitude (%)</text>')

    legend_x = left + grid_width + 40
    legend_y = top
    if not binary:
        legend_h = 300
        for i in range(80):
            ratio = i / 79.0
            y = legend_y + (1.0 - ratio) * legend_h
            value = vmin + ratio * (vmax - vmin)
            fill = interpolate_color(value, vmin, vmax)
            lines.append(f'<rect x="{legend_x}" y="{y:.1f}" width="20" height="{legend_h / 80 + 1:.2f}" fill="{fill}" stroke="none"/>')
        lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="20" height="{legend_h}" fill="none" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 32}" y="{legend_y + 6}" font-size="14" font-family="Arial">{vmax:.2f}</text>')
        lines.append(f'<text x="{legend_x + 32}" y="{legend_y + legend_h + 6}" font-size="14" font-family="Arial">{vmin:.2f}</text>')
        lines.append(f'<text x="{legend_x - 10}" y="{legend_y - 16}" font-size="16" font-family="Arial">{html_escape(color_label)}</text>')
    else:
        lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="20" height="20" fill="#d62728" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 30}" y="{legend_y + 15}" font-size="14" font-family="Arial">benchmark-like</text>')
        lines.append(f'<rect x="{legend_x}" y="{legend_y + 30}" width="20" height="20" fill="#f1f1f1" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 30}" y="{legend_y + 45}" font-size="14" font-family="Arial">not comparable</text>')

    lines.extend(svg_footer())
    save_svg(path, lines)


def select_one_percent_plot_labels(summary_df: pd.DataFrame) -> List[str]:
    amp = summary_df.loc[(summary_df["scenario_kind"] == "repeated") & (summary_df["amplitude_pct"] == 1.0)].copy()
    if amp.empty:
        return []
    amp = amp.sort_values("step")
    best = amp.sort_values("max_drawdown_pct_mean", ascending=False).iloc[0]["scenario_label"]
    labels = [best]
    for step in [amp["step"].min(), amp["step"].max(), 20]:
        subset = amp.loc[amp["step"] == step]
        if not subset.empty:
            label = subset.iloc[0]["scenario_label"]
            if label not in labels:
                labels.append(label)
        if len(labels) >= 3:
            break
    return labels


def pretty_scenario_label(label: str) -> str:
    if label == "benchmark_single_-20pct":
        return "benchmark -20%"
    if label.startswith("repeated_") and "_step_" in label:
        amplitude_part, step_part = label.replace("repeated_", "").split("_step_")
        amplitude = amplitude_part.replace("pct", "").replace("p", ".")
        return f"{amplitude}% step={step_part}"
    return label


def plot_one_percent_vs_frequency(path: Path, summary_df: pd.DataFrame, benchmark_row: pd.Series) -> None:
    amp = summary_df.loc[(summary_df["scenario_kind"] == "repeated") & (summary_df["amplitude_pct"] == 1.0)].copy()
    if amp.empty:
        save_svg(path, svg_header() + svg_footer())
        return
    amp = amp.sort_values("frequency")
    lines = svg_header()
    draw_title(lines, "1% shocks: metrics vs frequency", SVG_WIDTH, y=48, font_size=24, line_height=30)

    panel_top = 170
    panel_gap = 120
    panel_bottom_margin = 160
    panel_height = (SVG_HEIGHT - panel_top - panel_bottom_margin - panel_gap) / 2
    panels = [
        {
            "title": "Mean max drawdown (%)",
            "metric": "max_drawdown_pct_mean",
            "y_label": "drawdown %",
            "benchmark": benchmark_row["max_drawdown_pct_mean"],
            "top": panel_top,
        },
        {
            "title": "Mean peak failed fraction",
            "metric": "peak_failed_fraction_mean",
            "y_label": "peak failed fraction",
            "benchmark": benchmark_row["peak_failed_fraction_mean"],
            "top": panel_top + panel_height + panel_gap,
        },
    ]

    x_values = amp["frequency"].astype(float).tolist()
    for panel in panels:
        top = panel["top"]
        height = panel_height
        left = 140
        right = SVG_WIDTH - 140
        bottom = top + height
        y_values = amp[panel["metric"]].astype(float).tolist() + [float(panel["benchmark"])]
        xlim = nice_limits(x_values, pad_ratio=0.04)
        ylim = nice_limits(y_values, pad_ratio=0.08)
        lines.append(f'<text x="{(left + right) / 2:.1f}" y="{top - 18:.1f}" text-anchor="middle" font-size="20" font-family="Arial">{html_escape(panel["title"])}</text>')
        lines.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="black" stroke-width="2"/>')
        lines.append(f'<line x1="{left}" y1="{bottom}" x2="{left}" y2="{top}" stroke="black" stroke-width="2"/>')
        lines.append(
            f'<text x="50" y="{(top + bottom) / 2:.1f}" text-anchor="middle" font-size="18" font-family="Arial" transform="rotate(-90 50 {(top + bottom) / 2:.1f})">{html_escape(panel["y_label"])}</text>'
        )
        for value in np.linspace(xlim[0], xlim[1], 5):
            sx = left + (value - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * (right - left)
            lines.append(f'<line x1="{sx:.1f}" y1="{bottom}" x2="{sx:.1f}" y2="{bottom + 6}" stroke="black" stroke-width="1"/>')
            lines.append(f'<text x="{sx:.1f}" y="{bottom + 28}" text-anchor="middle" font-size="14" font-family="Arial">{value:.3f}</text>')
        for value in np.linspace(ylim[0], ylim[1], 5):
            sy = bottom - (value - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (bottom - top)
            lines.append(f'<line x1="{left - 5}" y1="{sy:.1f}" x2="{left}" y2="{sy:.1f}" stroke="black" stroke-width="1"/>')
            lines.append(f'<text x="{left - 12}" y="{sy + 5:.1f}" text-anchor="end" font-size="14" font-family="Arial">{value:.2f}</text>')
        bench_y = bottom - (panel["benchmark"] - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (bottom - top)
        lines.append(f'<line x1="{left}" y1="{bench_y:.1f}" x2="{right}" y2="{bench_y:.1f}" stroke="#d62728" stroke-width="1.5" stroke-dasharray="6,4"/>')
        points = []
        for x, y in zip(x_values, amp[panel["metric"]].astype(float).tolist()):
            sx = left + (x - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * (right - left)
            sy = bottom - (y - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (bottom - top)
            points.append((sx, sy))
        point_str = " ".join(f"{sx:.2f},{sy:.2f}" for sx, sy in points)
        lines.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="2.5" points="{point_str}"/>')
        for sx, sy in points:
            lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3" fill="#1f77b4"/>')

    lines.append(f'<text x="{SVG_WIDTH / 2:.1f}" y="{SVG_HEIGHT - 55}" text-anchor="middle" font-size="20" font-family="Arial">frequency = 1 / step</text>')
    lines.extend(svg_footer())
    save_svg(path, lines)


def plot_critical_frequency_svg(path: Path, critical_df: pd.DataFrame) -> None:
    amplitudes = critical_df["amplitude_pct"].astype(float).tolist()
    comparable_points = []
    critical_points = []
    for _, row in critical_df.iterrows():
        amp = float(row["amplitude_pct"])
        if isinstance(row["comparable_frequencies"], str) and row["comparable_frequencies"]:
            for item in row["comparable_frequencies"].split(";"):
                comparable_points.append((amp, float(item)))
        if pd.notna(row["critical_frequency"]):
            critical_points.append((amp, float(row["critical_frequency"])))

    lines = svg_header()
    if not amplitudes:
        lines.extend(svg_footer())
        save_svg(path, lines)
        return

    x_values = amplitudes
    y_values = [point[1] for point in comparable_points] or [0.0, 1.0]
    xlim = nice_limits(x_values, pad_ratio=0.08)
    ylim = nice_limits(y_values, pad_ratio=0.08)
    draw_axes(lines, "Critical frequency vs amplitude", "amplitude (%)", "frequency = 1 / step", xlim, ylim)

    for amp, freq in comparable_points:
        sx, sy = data_to_screen(amp, freq, xlim, ylim, SVG_WIDTH, SVG_HEIGHT)
        lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4" fill="#bbbbbb"/>')
    if critical_points:
        point_str = " ".join(
            f"{data_to_screen(amp, freq, xlim, ylim, SVG_WIDTH, SVG_HEIGHT)[0]:.2f},{data_to_screen(amp, freq, xlim, ylim, SVG_WIDTH, SVG_HEIGHT)[1]:.2f}"
            for amp, freq in critical_points
        )
        lines.append(f'<polyline fill="none" stroke="#d62728" stroke-width="2.5" points="{point_str}"/>')
        for amp, freq in critical_points:
            sx, sy = data_to_screen(amp, freq, xlim, ylim, SVG_WIDTH, SVG_HEIGHT)
            lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="#d62728"/>')
    lines.append(f'<text x="{SVG_WIDTH - 300}" y="{PLOT_MARGIN["top"] + 20}" font-size="16" font-family="Arial" fill="#666666">gray = all comparable frequencies</text>')
    lines.append(f'<text x="{SVG_WIDTH - 300}" y="{PLOT_MARGIN["top"] + 48}" font-size="16" font-family="Arial" fill="#d62728">red = critical frequency when monotone</text>')
    lines.extend(svg_footer())
    save_svg(path, lines)


def plot_results(raw_df: pd.DataFrame, summary_df: pd.DataFrame, critical_df: pd.DataFrame, config: ResonanceConfig) -> Dict[str, str]:
    out_dir = ensure_dir(Path(config.output_dir))
    benchmark_row = summary_df.loc[summary_df["scenario_kind"] == "benchmark"].iloc[0]
    benchmark_label = benchmark_row["scenario_label"]
    one_percent_labels = select_one_percent_plot_labels(summary_df)
    line_labels = [benchmark_label, *one_percent_labels]
    plot_paths: Dict[str, str] = {}

    price_series = []
    failed_series = []
    for idx, label in enumerate(line_labels):
        x, y = mean_trajectory(raw_df, label, "price_series")
        if len(x):
            price_series.append({"label": pretty_scenario_label(label), "x": x, "y": y, "color": DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]})
        x, y = mean_trajectory(raw_df, label, "failed_fraction_series")
        if len(x):
            failed_series.append({"label": pretty_scenario_label(label), "x": x, "y": y, "color": DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]})

    vertical_lines = [{"value": benchmark_row["t0"], "label": "t0", "color": "#999999"}]
    price_path = out_dir / "price_vs_time_selected.svg"
    save_line_plot_svg(
        price_path,
        "Price vs time: benchmark vs repeated shocks",
        "iteration",
        "midprice",
        price_series,
        vertical_lines=vertical_lines,
    )
    plot_paths["price_vs_time"] = str(price_path)

    failed_path = out_dir / "failed_fraction_vs_time_selected.svg"
    save_line_plot_svg(
        failed_path,
        "Failed fraction vs time: benchmark vs repeated shocks",
        "iteration",
        "failed fraction",
        failed_series,
        vertical_lines=vertical_lines,
    )
    plot_paths["failed_fraction_vs_time"] = str(failed_path)

    repeated = summary_df.loc[summary_df["scenario_kind"] == "repeated"].copy()
    amplitudes = list(config.repeated_amplitudes_pct)
    steps = list(config.steps)

    def pivot_metric(metric: str) -> np.ndarray:
        matrix = np.full((len(amplitudes), len(steps)), np.nan, dtype=float)
        for i, amplitude in enumerate(amplitudes):
            for j, step in enumerate(steps):
                subset = repeated.loc[(repeated["amplitude_pct"] == amplitude) & (repeated["step"] == step)]
                if not subset.empty:
                    matrix[i, j] = float(subset.iloc[0][metric])
        return matrix

    drawdown_matrix = pivot_metric("max_drawdown_pct_mean")
    failed_matrix = pivot_metric("peak_failed_fraction_mean")
    benchmark_like_series = benchmark_like_mask(repeated, benchmark_row, config)
    repeated = repeated.assign(benchmark_like=benchmark_like_series.values)
    binary_matrix = np.zeros((len(amplitudes), len(steps)), dtype=float)
    for i, amplitude in enumerate(amplitudes):
        for j, step in enumerate(steps):
            subset = repeated.loc[(repeated["amplitude_pct"] == amplitude) & (repeated["step"] == step)]
            if not subset.empty:
                binary_matrix[i, j] = 1.0 if bool(subset.iloc[0]["benchmark_like"]) else 0.0

    drawdown_path = out_dir / "heatmap_mean_max_drawdown.svg"
    save_heatmap_svg(
        drawdown_path,
        "Mean max drawdown by amplitude and step",
        x_labels=[str(step) for step in steps],
        y_labels=[str(amplitude) for amplitude in amplitudes],
        values=drawdown_matrix,
        color_label="max drawdown %",
    )
    plot_paths["heatmap_drawdown"] = str(drawdown_path)

    failed_heatmap_path = out_dir / "heatmap_mean_peak_failed_fraction.svg"
    save_heatmap_svg(
        failed_heatmap_path,
        "Mean peak failed fraction by amplitude and step",
        x_labels=[str(step) for step in steps],
        y_labels=[str(amplitude) for amplitude in amplitudes],
        values=failed_matrix,
        color_label="peak failed fraction",
    )
    plot_paths["heatmap_peak_failed_fraction"] = str(failed_heatmap_path)

    comparable_path = out_dir / "heatmap_benchmark_like.svg"
    save_heatmap_svg(
        comparable_path,
        "Benchmark-like damage map",
        x_labels=[str(step) for step in steps],
        y_labels=[str(amplitude) for amplitude in amplitudes],
        values=binary_matrix,
        color_label="benchmark-like",
        binary=True,
    )
    plot_paths["heatmap_benchmark_like"] = str(comparable_path)

    critical_path = out_dir / "critical_frequency_vs_amplitude.svg"
    plot_critical_frequency_svg(critical_path, critical_df)
    plot_paths["critical_frequency"] = str(critical_path)

    one_percent_path = out_dir / "one_percent_metrics_vs_frequency.svg"
    plot_one_percent_vs_frequency(one_percent_path, summary_df, benchmark_row)
    plot_paths["one_percent_vs_frequency"] = str(one_percent_path)

    if config.export_png:
        png_entries = {}
        for key, path_str in plot_paths.items():
            if not path_str.endswith(".svg"):
                continue
            png_path = export_svg_to_png(Path(path_str), config.png_thumbnail_size)
            if png_path is not None:
                png_entries[f"{key}_png"] = str(png_path)
        plot_paths.update(png_entries)
    return plot_paths


def build_report_markdown(summary_df: pd.DataFrame, critical_df: pd.DataFrame, config: ResonanceConfig) -> str:
    benchmark_row = summary_df.loc[summary_df["scenario_kind"] == "benchmark"].iloc[0]
    repeated = summary_df.loc[summary_df["scenario_kind"] == "repeated"].copy()
    one_percent = repeated.loc[repeated["amplitude_pct"] == 1.0].sort_values("max_drawdown_pct_mean", ascending=False)
    best_one_percent = one_percent.iloc[0] if not one_percent.empty else None

    lines = [
        "# Resonance Scan Summary",
        "",
        f"- Benchmark: single `{benchmark_row['pct_change'] * 100:.1f}%` relative market-price shock at `t0={int(benchmark_row['t0'])}`.",
        f"- Repeated-shock design: amplitudes `{', '.join(str(x) for x in config.repeated_amplitudes_pct)}` %, steps `{', '.join(str(x) for x in config.steps)}`.",
        f"- Exogenous budget rule: `n_shocks = ceil({config.cumulative_budget_target_pct} / amplitude_pct)` to keep total nominal exogenous pressure close to `{config.cumulative_budget_target_pct}%`.",
        f"- Benchmark-like rule: `{config.benchmark_like_rule}` with tolerances drawdown `{config.benchmark_like_tolerance_drawdown_pct}` pp and peak failed fraction `{config.benchmark_like_tolerance_peak_failed}`.",
        "",
        "## Benchmark Means",
        "",
        f"- Mean max drawdown: `{benchmark_row['max_drawdown_pct_mean']:.3f}%`",
        f"- Mean peak failed fraction: `{benchmark_row['peak_failed_fraction_mean']:.3f}`",
        f"- Mean final failed fraction: `{benchmark_row['final_failed_fraction_mean']:.3f}`",
        "",
        "## Critical Frequencies by Amplitude",
        "",
        "| amplitude % | comparable steps | critical step | critical frequency | monotone | islands |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in critical_df.iterrows():
        critical_step = "" if pd.isna(row["critical_step"]) else str(int(row["critical_step"]))
        critical_frequency = "" if pd.isna(row["critical_frequency"]) else f"{float(row['critical_frequency']):.6f}"
        lines.append(
            f"| {float(row['amplitude_pct']):.1f} | {row['comparable_steps'] or '-'} | {critical_step or '-'} | "
            f"{critical_frequency or '-'} | {bool(row['monotone_prefix'])} | {row['islands'] or '-'} |"
        )

    lines.extend(["", "## Detailed 1% Result", ""])
    if best_one_percent is None:
        lines.append("- No 1% scenarios were run.")
    else:
        lines.extend(
            [
                f"- Best 1% regime by mean max drawdown: `step={int(best_one_percent['step'])}` (`frequency={float(best_one_percent['frequency']):.6f}`)",
                f"- Mean max drawdown: `{best_one_percent['max_drawdown_pct_mean']:.3f}%`",
                f"- Mean peak failed fraction: `{best_one_percent['peak_failed_fraction_mean']:.3f}`",
                f"- Benchmark-like: `{bool(best_one_percent['benchmark_like'])}`",
            ]
        )
    return "\n".join(lines) + "\n"


def run_benchmark(config: ResonanceConfig) -> List[Dict]:
    scenario = benchmark_scenario(config)
    results = []
    for seed in config.seeds:
        sim = run_simulation(scenario, seed, config)
        results.append(compute_metrics(sim, scenario, seed, config))
    return results


def run_grid(config: ResonanceConfig) -> List[Dict]:
    results = []
    for scenario in repeated_scenarios(config):
        for seed in config.seeds:
            sim = run_simulation(scenario, seed, config)
            results.append(compute_metrics(sim, scenario, seed, config))
    return results


def write_outputs(raw_df: pd.DataFrame, summary_df: pd.DataFrame, critical_df: pd.DataFrame, config: ResonanceConfig, plot_paths: Dict[str, str]) -> Dict[str, str]:
    out_dir = ensure_dir(Path(config.output_dir))
    trajectories_df = raw_df.loc[:, ["scenario_label", "seed", "price_series", "failed_fraction_series"]]
    run_metrics_df = raw_df.drop(columns=["price_series", "failed_fraction_series"])
    report_md = build_report_markdown(summary_df, critical_df, config)

    raw_csv = out_dir / "resonance_run_results.csv"
    raw_json = out_dir / "resonance_run_results.json"
    summary_csv = out_dir / "resonance_summary.csv"
    summary_json = out_dir / "resonance_summary.json"
    critical_csv = out_dir / "critical_frequency_summary.csv"
    critical_json = out_dir / "critical_frequency_summary.json"
    trajectories_json = out_dir / "trajectory_summary.json"
    config_json = out_dir / "resonance_config.json"
    report_path = out_dir / "resonance_report.md"

    write_dataframe_csv(raw_csv, run_metrics_df)
    write_dataframe_csv(summary_csv, summary_df)
    write_dataframe_csv(critical_csv, critical_df)
    write_json(raw_json, {"runs": run_metrics_df.to_dict(orient="records")})
    write_json(summary_json, {"summary": summary_df.to_dict(orient="records")})
    write_json(critical_json, {"critical_frequency": critical_df.to_dict(orient="records")})
    write_json(
        trajectories_json,
        {
            "trajectories": trajectories_df.to_dict(orient="records"),
        },
    )
    write_json(
        config_json,
        {
            "config": asdict(config),
            "plots": plot_paths,
        },
    )
    ensure_dir(report_path.parent)
    with report_path.open("w") as handle:
        handle.write(report_md)

    paths = {
        "raw_csv": str(raw_csv),
        "raw_json": str(raw_json),
        "summary_csv": str(summary_csv),
        "summary_json": str(summary_json),
        "critical_csv": str(critical_csv),
        "critical_json": str(critical_json),
        "trajectories_json": str(trajectories_json),
        "config_json": str(config_json),
        "report_md": str(report_path),
    }
    paths.update(plot_paths)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan resonance-like responses to repeated relative market price shocks.")
    parser.add_argument("--output-dir", type=str, default="outputs/resonance")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--n-agents-total", type=int, default=50)
    parser.add_argument("--n-market-makers", type=int, default=1)
    parser.add_argument("--post-shock-buffer", type=int, default=250)
    parser.add_argument("--benchmark-like-tolerance-drawdown-pct", type=float, default=1.0)
    parser.add_argument("--benchmark-like-tolerance-peak-failed", type=float, default=0.02)
    parser.add_argument("--benchmark-like-rule", type=str, default="or", choices=["or", "and", "drawdown_only", "failed_only"])
    parser.add_argument("--panic-drawdown-pct", type=float, default=10.0)
    parser.add_argument("--png-thumbnail-size", type=int, default=1600)
    parser.add_argument("--no-png-export", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ResonanceConfig:
    seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
    config = ResonanceConfig(
        output_dir=args.output_dir,
        seeds=seeds,
        n_agents_total=args.n_agents_total,
        n_market_makers=args.n_market_makers,
        post_shock_buffer=args.post_shock_buffer,
        benchmark_like_tolerance_drawdown_pct=args.benchmark_like_tolerance_drawdown_pct,
        benchmark_like_tolerance_peak_failed=args.benchmark_like_tolerance_peak_failed,
        benchmark_like_rule=args.benchmark_like_rule,
        panic_drawdown_pct=args.panic_drawdown_pct,
        export_png=not args.no_png_export,
        png_thumbnail_size=args.png_thumbnail_size,
    )
    if args.smoke:
        config = ResonanceConfig(
            **{
                **asdict(config),
                "seeds": tuple(seeds[:2] if len(seeds) >= 2 else (1, 2)),
                "n_agents_total": min(config.n_agents_total, 30),
                "post_shock_buffer": 80,
                "steps": (1, 5, 20, 40),
                "repeated_amplitudes_pct": (1.0, 5.0),
            }
        )
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)

    benchmark_results = run_benchmark(config)
    grid_results = run_grid(config)
    raw_df, summary_df = aggregate_results([*benchmark_results, *grid_results])
    summary_df = annotate_summary(summary_df, config)
    critical_df = find_critical_frequency(summary_df, config)
    plot_paths = plot_results(raw_df, summary_df, critical_df, config)
    write_outputs(raw_df, summary_df, critical_df, config, plot_paths)


if __name__ == "__main__":
    main()
