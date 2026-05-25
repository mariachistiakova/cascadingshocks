from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT_DIR))

from AgentBasedModel import (
    CascadingMarketPriceShock,
    ExchangeAgent,
    MarketPriceShock,
    Random,
    Simulator,
)
from experiments.metrics import compute_run_metrics, shock_times
from experiments.run_controlled_sweeps import ExperimentScenario, default_baseline_scenario, simulate_scenario
from run_resonance_scan import (
    DEFAULT_COLORS,
    PLOT_MARGIN,
    ResonanceConfig,
    SVG_HEIGHT,
    SVG_WIDTH,
    aggregate_results,
    annotate_summary,
    data_to_screen,
    draw_axes,
    draw_title,
    export_svg_to_png,
    find_critical_frequency,
    html_escape,
    interpolate_color,
    nice_limits,
    plot_results,
    run_benchmark,
    run_grid,
    save_svg,
    svg_footer,
    svg_header,
    write_outputs,
)


FIGURE_MANIFEST_COLUMNS = [
    "figure_file",
    "source_script",
    "command_or_function",
    "scenario",
    "seeds",
    "parameters",
    "notes",
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def csv_seed_text(seeds: Sequence[int]) -> str:
    return ",".join(str(seed) for seed in seeds)


def range_seed_text(seeds: Sequence[int]) -> str:
    if not seeds:
        return ""
    if len(seeds) == 1:
        return str(seeds[0])
    return f"{seeds[0]}..{seeds[-1]} (n={len(seeds)})"


def run_unit_tests() -> None:
    cmd = ["python3", "-m", "unittest", "discover", "-v"]
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def copy_file(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def write_manifest(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIGURE_MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in FIGURE_MANIFEST_COLUMNS})


def make_world(n_traders: int, seed: int) -> Tuple[ExchangeAgent, List]:
    seed_all(seed)
    exchange = ExchangeAgent(volume=1000)
    traders = [Random(exchange, cash=1_000) for _ in range(n_traders)]
    return exchange, traders


def simulate_absolute_price_shock_pair(
    seed: int,
    n_traders: int = 50,
    n_iter: int = 300,
    n_shocks: int = 5,
    step: int = 20,
    price_change: float = -5.0,
    start_it: int = 100,
) -> Tuple[Simulator, Simulator]:
    exchange1, traders1 = make_world(n_traders, seed)
    sim_cascade = Simulator(
        exchange=exchange1,
        traders=traders1,
        events=[CascadingMarketPriceShock(start_it=start_it, step=step, n_shocks=n_shocks, price_change=price_change)],
        cascade_layer=True,
        interaction_radius=1,
        contagion_beta=0.5,
        enable_liquidation=True,
        boundary="open",
    )
    sim_cascade.simulate(n_iter, silent=True)

    exchange2, traders2 = make_world(n_traders, seed)
    sim_benchmark = Simulator(
        exchange=exchange2,
        traders=traders2,
        events=[MarketPriceShock(it=start_it, price_change=n_shocks * price_change)],
        cascade_layer=True,
        interaction_radius=1,
        contagion_beta=0.5,
        enable_liquidation=True,
        boundary="open",
    )
    sim_benchmark.simulate(n_iter, silent=True)
    return sim_cascade, sim_benchmark


def corrected_failed_count_series(traders: Sequence, n_steps: int) -> np.ndarray:
    if n_steps <= 0:
        return np.zeros(0, dtype=float)
    fail_its = [getattr(trader, "fail_it", None) for trader in traders]
    series = []
    for t in range(n_steps):
        count = sum(1 for fail_it in fail_its if fail_it is not None and fail_it <= t)
        series.append(count)
    return np.asarray(series, dtype=float)


def ordered_trader_ids_by_position(traders: Sequence) -> List[int]:
    return [tr.id for tr in sorted(traders, key=lambda trader: int(getattr(trader, "position", 0)))]


def state_series_matrix(series: Sequence[Dict], ordered_ids: Sequence[int], default_value: float = 0.0) -> np.ndarray:
    matrix = np.zeros((len(series), len(ordered_ids)), dtype=float)
    for t, state in enumerate(series):
        matrix[t, :] = [float(state.get(trader_id, default_value)) for trader_id in ordered_ids]
    return matrix


def finalize_png(svg_path: Path, png_path: Path, png_thumbnail_size: int) -> Path:
    png_temp = export_svg_to_png(svg_path, png_thumbnail_size)
    if png_temp is None or not png_temp.exists():
        raise RuntimeError(f"PNG conversion failed for {svg_path}")
    if png_temp != png_path:
        copy_file(png_temp, png_path)
    return png_path


def make_svg_and_png(path_base: Path, lines: List[str], png_thumbnail_size: int) -> Tuple[Path, Path]:
    svg_path = path_base.with_suffix(".svg")
    png_path = path_base.with_suffix(".png")
    save_svg(svg_path, lines)
    finalize_png(svg_path, png_path, png_thumbnail_size)
    return svg_path, png_path


def save_series_plot_svg(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    series_list: Sequence[Dict],
    horizontal_lines: Optional[Sequence[Dict]] = None,
    vertical_lines: Optional[Sequence[Dict]] = None,
    x_ticks: Optional[List[Tuple[float, str]]] = None,
    y_ticks: Optional[List[Tuple[float, str]]] = None,
    width: int = SVG_WIDTH,
    height: int = SVG_HEIGHT,
) -> None:
    x_values = [float(x) for series in series_list for x in series["x"]]
    y_values = [float(y) for series in series_list for y in series["y"]]
    if horizontal_lines:
        y_values.extend(float(line["value"]) for line in horizontal_lines)
    if not x_values or not y_values:
        save_svg(path, svg_header(width, height) + svg_footer())
        return

    xlim = nice_limits(x_values, pad_ratio=0.04)
    ylim = nice_limits(y_values, pad_ratio=0.08)
    lines = svg_header(width, height)
    draw_axes(lines, title, xlabel, ylabel, xlim, ylim, width, height, x_ticks=x_ticks, y_ticks=y_ticks)

    if vertical_lines:
        for line in vertical_lines:
            sx, _ = data_to_screen(float(line["value"]), ylim[0], xlim, ylim, width, height)
            lines.append(
                f'<line x1="{sx:.1f}" y1="{PLOT_MARGIN["top"]}" x2="{sx:.1f}" y2="{height - PLOT_MARGIN["bottom"]}" '
                f'stroke="{line.get("color", "#999999")}" stroke-width="1.5" stroke-dasharray="5,5"/>'
            )

    if horizontal_lines:
        for line in horizontal_lines:
            _, sy = data_to_screen(xlim[0], float(line["value"]), xlim, ylim, width, height)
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
        if series.get("connect", True):
            point_str = " ".join(f"{sx:.2f},{sy:.2f}" for sx, sy in points)
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{point_str}"/>')
        marker = series.get("marker", "circle")
        radius = float(series.get("radius", 3.0))
        for sx, sy in points:
            if marker == "x":
                lines.append(f'<line x1="{sx - radius:.1f}" y1="{sy - radius:.1f}" x2="{sx + radius:.1f}" y2="{sy + radius:.1f}" stroke="{color}" stroke-width="2"/>')
                lines.append(f'<line x1="{sx - radius:.1f}" y1="{sy + radius:.1f}" x2="{sx + radius:.1f}" y2="{sy - radius:.1f}" stroke="{color}" stroke-width="2"/>')
            else:
                lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{radius:.1f}" fill="{color}"/>')

    legend_x = width - PLOT_MARGIN["right"] + 30
    legend_y = PLOT_MARGIN["top"] + 30
    for idx, series in enumerate(series_list):
        color = series.get("color", DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])
        y = legend_y + idx * 32
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 30}" y2="{y}" stroke="{color}" stroke-width="4"/>')
        lines.append(f'<text x="{legend_x + 40}" y="{y + 6}" font-size="16" font-family="Arial">{html_escape(series["label"])}</text>')

    lines.extend(svg_footer())
    save_svg(path, lines)


def save_time_position_heatmap_svg(
    path: Path,
    title: str,
    values: np.ndarray,
    xlabel: str,
    ylabel: str,
    color_label: str,
    binary: bool = False,
    width: int = SVG_WIDTH,
    height: int = SVG_HEIGHT,
) -> None:
    lines = svg_header(width, height)
    draw_title(lines, title, width, y=48, font_size=24, line_height=30)

    left = 140
    top = 140
    right = width - 220
    bottom = height - 140
    grid_width = right - left
    grid_height = bottom - top
    n_rows = max(values.shape[0], 1)
    n_cols = max(values.shape[1], 1)
    cell_w = grid_width / n_cols
    cell_h = grid_height / n_rows

    finite_values = values[np.isfinite(values)] if values.size else np.array([])
    vmin = float(np.min(finite_values)) if finite_values.size else 0.0
    vmax = float(np.max(finite_values)) if finite_values.size else 1.0

    lines.append(f'<rect x="{left}" y="{top}" width="{grid_width}" height="{grid_height}" fill="white" stroke="black" stroke-width="1"/>')
    for row_idx in range(values.shape[0]):
        y = top + row_idx * cell_h
        for col_idx in range(values.shape[1]):
            x = left + col_idx * cell_w
            value = float(values[row_idx, col_idx])
            if binary:
                fill = "#d62728" if value >= 0.5 else "#f7f7f7"
            else:
                fill = interpolate_color(value, vmin, vmax) if np.isfinite(value) else "#f7f7f7"
            lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w + 0.2:.2f}" height="{cell_h + 0.2:.2f}" fill="{fill}" stroke="none"/>')

    x_tick_values = np.linspace(0, max(values.shape[1] - 1, 1), 6)
    for tick in x_tick_values:
        x = left + (tick / max(values.shape[1] - 1, 1)) * grid_width
        lines.append(f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 8}" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{bottom + 28:.1f}" text-anchor="middle" font-size="14" font-family="Arial">{int(round(tick))}</text>')

    y_tick_values = np.linspace(0, max(values.shape[0] - 1, 1), 6)
    for tick in y_tick_values:
        y = top + (tick / max(values.shape[0] - 1, 1)) * grid_height
        lines.append(f'<line x1="{left - 8}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{left - 12:.1f}" y="{y + 5:.1f}" text-anchor="end" font-size="14" font-family="Arial">{int(round(tick))}</text>')

    lines.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 55:.1f}" text-anchor="middle" font-size="20" font-family="Arial">{html_escape(xlabel)}</text>')
    lines.append(
        f'<text x="45" y="{(top + bottom) / 2:.1f}" text-anchor="middle" font-size="20" font-family="Arial" transform="rotate(-90 45 {(top + bottom) / 2:.1f})">{html_escape(ylabel)}</text>'
    )

    legend_x = right + 50
    legend_y = top
    if binary:
        lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="24" height="24" fill="#d62728" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 34}" y="{legend_y + 18}" font-size="14" font-family="Arial">failed</text>')
        lines.append(f'<rect x="{legend_x}" y="{legend_y + 34}" width="24" height="24" fill="#f7f7f7" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 34}" y="{legend_y + 52}" font-size="14" font-family="Arial">not failed</text>')
    else:
        legend_h = 300
        for i in range(80):
            ratio = i / 79.0
            y = legend_y + (1.0 - ratio) * legend_h
            value = vmin + ratio * (vmax - vmin)
            fill = interpolate_color(value, vmin, vmax)
            lines.append(f'<rect x="{legend_x}" y="{y:.2f}" width="20" height="{legend_h / 80 + 1:.2f}" fill="{fill}" stroke="none"/>')
        lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="20" height="{legend_h}" fill="none" stroke="black" stroke-width="1"/>')
        lines.append(f'<text x="{legend_x + 32}" y="{legend_y + 6}" font-size="14" font-family="Arial">{vmax:.2f}</text>')
        lines.append(f'<text x="{legend_x + 32}" y="{legend_y + legend_h + 6}" font-size="14" font-family="Arial">{vmin:.2f}</text>')
        lines.append(f'<text x="{legend_x - 6}" y="{legend_y - 16}" font-size="16" font-family="Arial">{html_escape(color_label)}</text>')

    lines.extend(svg_footer())
    save_svg(path, lines)


def histogram_line_series(values: Sequence[float], bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    counts, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, counts


class LocalScenarioCache:
    def __init__(self):
        self._cache: Dict[Tuple[ExperimentScenario, int], Simulator] = {}

    def simulate(self, scenario: ExperimentScenario, seed: int) -> Simulator:
        key = (scenario, int(seed))
        if key not in self._cache:
            self._cache[key] = simulate_scenario(scenario, int(seed))
        return self._cache[key]


def resonance_output_dir(report_dir: Path) -> Path:
    return report_dir / "_resonance_raw"


def generate_resonance_report_figures(
    report_dir: Path,
    resonance_seeds: Sequence[int],
    png_thumbnail_size: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, str]]]:
    raw_dir = ensure_dir(resonance_output_dir(report_dir))
    config = ResonanceConfig(
        output_dir=str(raw_dir),
        seeds=tuple(int(seed) for seed in resonance_seeds),
        export_png=False,
        png_thumbnail_size=png_thumbnail_size,
    )
    benchmark_results = run_benchmark(config)
    grid_results = run_grid(config)
    raw_df, summary_df = aggregate_results([*benchmark_results, *grid_results])
    summary_df = annotate_summary(summary_df, config)
    critical_df = find_critical_frequency(summary_df, config)
    plot_paths = plot_results(raw_df, summary_df, critical_df, config)
    write_outputs(raw_df, summary_df, critical_df, config, plot_paths)

    rename_map = {
        "price_vs_time": "rfig01_price_repeated",
        "failed_fraction_vs_time": "rfig02_failed_fraction_repeated",
        "heatmap_drawdown": "rfig03_max_drawdown_heatmap",
        "heatmap_peak_failed_fraction": "rfig04_peak_failed_heatmap",
        "heatmap_benchmark_like": "rfig05_benchmark_map",
        "critical_frequency": "rfig06_critical_frequency",
        "one_percent_vs_frequency": "rfig07_1pct_frequency",
    }
    manifest_rows: List[Dict[str, str]] = []
    for plot_key, target_stem in rename_map.items():
        src_svg = Path(plot_paths[plot_key])
        dst_svg = report_dir / f"{target_stem}.svg"
        dst_png = report_dir / f"{target_stem}.png"
        copy_file(src_svg, dst_svg)
        finalize_png(dst_svg, dst_png, png_thumbnail_size)
        manifest_rows.append(
            {
                "figure_file": dst_png.name,
                "source_script": "run_resonance_scan.py",
                "command_or_function": "run_benchmark + run_grid + plot_results",
                "scenario": "Relative repeated market-price shocks vs single -20% benchmark",
                "seeds": range_seed_text(resonance_seeds),
                "parameters": json.dumps(
                    {
                        "benchmark_pct": -20,
                        "amplitudes_pct": [0.5, 1, 2, 3, 5],
                        "steps": [1, 2, 3, 5, 8, 10, 15, 20, 30, 40],
                        "n_agents_total": config.n_agents_total,
                        "n_market_makers": config.n_market_makers,
                        "benchmark_like_rule": config.benchmark_like_rule,
                        "benchmark_like_tolerance_drawdown_pct": config.benchmark_like_tolerance_drawdown_pct,
                        "benchmark_like_tolerance_peak_failed": config.benchmark_like_tolerance_peak_failed,
                    },
                    ensure_ascii=False,
                ),
                "notes": "safe as evidence; regenerated from final resonance scan with the same seed range as final statistical validation.",
            }
        )
    return raw_df, summary_df, critical_df, manifest_rows


def generate_absolute_benchmark_figures(
    report_dir: Path,
    absolute_seeds: Sequence[int],
    png_thumbnail_size: int,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    n_traders = 50
    n_iter = 300
    seed0 = 1
    n_shocks = 5
    delta_t = 20
    price_change = -5.0
    t0 = 100

    sim_cascade_seed1, sim_benchmark_seed1 = simulate_absolute_price_shock_pair(
        seed=seed0,
        n_traders=n_traders,
        n_iter=n_iter,
        n_shocks=n_shocks,
        step=delta_t,
        price_change=price_change,
        start_it=t0,
    )

    xticks = [(float(value), str(int(value))) for value in np.linspace(0, n_iter - 1, 6)]
    vertical_lines = [{"value": t0, "label": "t0", "color": "#888888"}]
    for shock_it in shock_times(t0, delta_t, n_shocks):
        vertical_lines.append({"value": shock_it, "color": "#bbbbbb"})

    base = report_dir / "fig01_price_benchmark_vs_cascade"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Price trajectories: repeated shocks vs benchmark",
        "iteration",
        "midprice",
        [
            {"label": "repeated shocks", "x": list(range(len(sim_cascade_seed1.info.prices))), "y": sim_cascade_seed1.info.prices, "color": DEFAULT_COLORS[0]},
            {"label": "single benchmark shock", "x": list(range(len(sim_benchmark_seed1.info.prices))), "y": sim_benchmark_seed1.info.prices, "color": DEFAULT_COLORS[1]},
        ],
        vertical_lines=vertical_lines,
        x_ticks=xticks,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    failed_cascade = corrected_failed_count_series(sim_cascade_seed1.traders, len(sim_cascade_seed1.info.prices))
    failed_benchmark = corrected_failed_count_series(sim_benchmark_seed1.traders, len(sim_benchmark_seed1.info.prices))
    base = report_dir / "fig02_failedcount_benchmark_vs_cascade"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Accumulated failed traders: repeated shocks vs benchmark",
        "iteration",
        "failed trader count",
        [
            {"label": "repeated shocks", "x": list(range(len(failed_cascade))), "y": failed_cascade.tolist(), "color": DEFAULT_COLORS[0]},
            {"label": "single benchmark shock", "x": list(range(len(failed_benchmark))), "y": failed_benchmark.tolist(), "color": DEFAULT_COLORS[1]},
        ],
        vertical_lines=vertical_lines,
        x_ticks=xticks,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    ordered_ids = ordered_trader_ids_by_position(sim_cascade_seed1.traders)
    failed_matrix = state_series_matrix(sim_cascade_seed1.info.failed, ordered_ids, default_value=0.0)
    base = report_dir / "fig03_heatmap_failures_cascade"
    save_time_position_heatmap_svg(
        base.with_suffix(".svg"),
        "Failure heatmap for repeated absolute shocks",
        failed_matrix,
        xlabel="trader position",
        ylabel="iteration",
        color_label="failed",
        binary=True,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    stress_matrix = state_series_matrix(sim_cascade_seed1.info.stresses, ordered_ids, default_value=0.0)
    base = report_dir / "fig04_heatmap_stress_cascade"
    save_time_position_heatmap_svg(
        base.with_suffix(".svg"),
        "Stress heatmap for repeated absolute shocks",
        stress_matrix,
        xlabel="trader position",
        ylabel="iteration",
        color_label="stress",
        binary=False,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    rows = []
    for seed in absolute_seeds:
        sim_cascade, sim_benchmark = simulate_absolute_price_shock_pair(
            seed=int(seed),
            n_traders=n_traders,
            n_iter=n_iter,
            n_shocks=n_shocks,
            step=delta_t,
            price_change=price_change,
            start_it=t0,
        )
        rows.append({"seed": seed, "scenario": "repeated", "final_failed_fraction": sum(1 for tr in sim_cascade.traders if getattr(tr, "failed", False)) / len(sim_cascade.traders)})
        rows.append({"seed": seed, "scenario": "benchmark", "final_failed_fraction": sum(1 for tr in sim_benchmark.traders if getattr(tr, "failed", False)) / len(sim_benchmark.traders)})
    abs_df = pd.DataFrame(rows)

    min_value = float(abs_df["final_failed_fraction"].min())
    max_value = float(abs_df["final_failed_fraction"].max())
    if math.isclose(min_value, max_value):
        max_value = min_value + 1.0 / n_traders
    bins = np.linspace(min_value, max_value, 12)
    hist_series = []
    for idx, scenario in enumerate(["repeated", "benchmark"]):
        subset = abs_df.loc[abs_df["scenario"] == scenario, "final_failed_fraction"].astype(float).tolist()
        x, y = histogram_line_series(subset, bins)
        hist_series.append(
            {
                "label": scenario,
                "x": x.tolist(),
                "y": y.tolist(),
                "color": DEFAULT_COLORS[idx],
            }
        )
    xticks_hist = [(float(value), f"{value:.2f}") for value in np.linspace(min_value, max_value, 6)]
    base = report_dir / "fig05_hist_cascadesize_across_seeds"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Distribution of final failed fraction across seeds",
        "final failed fraction",
        "count per bin",
        hist_series,
        x_ticks=xticks_hist,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    pivot = abs_df.pivot(index="seed", columns="scenario", values="final_failed_fraction").reset_index()
    pivot["delta_repeated_minus_benchmark"] = pivot["repeated"] - pivot["benchmark"]
    base = report_dir / "fig06_delta_cascade_minus_benchmark"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Repeated minus benchmark final failed fraction by seed",
        "seed",
        "delta failed fraction",
        [
            {
                "label": "repeated - benchmark",
                "x": pivot["seed"].astype(float).tolist(),
                "y": pivot["delta_repeated_minus_benchmark"].astype(float).tolist(),
                "color": DEFAULT_COLORS[2],
                "marker": "circle",
            }
        ],
        horizontal_lines=[{"value": 0.0, "label": "zero", "color": "#666666"}],
        x_ticks=[(float(seed), str(int(seed))) for seed in absolute_seeds[:: max(len(absolute_seeds) // 6, 1)]],
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    manifest_rows = [
        {
            "figure_file": "fig01_price_benchmark_vs_cascade.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair",
            "scenario": "Repeated absolute market-price shocks vs single benchmark shock",
            "seeds": "1",
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; single-seed trajectory from the absolute-price-shock scenario used in tests.py, not the final inferential H2 setup.",
        },
        {
            "figure_file": "fig02_failedcount_benchmark_vs_cascade.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair + corrected_failed_count_series",
            "scenario": "Repeated absolute market-price shocks vs single benchmark shock",
            "seeds": "1",
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; uses corrected fail counts from trader.fail_it to avoid the one-step logging lag of info.failed.",
        },
        {
            "figure_file": "fig03_heatmap_failures_cascade.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair + info.failed heatmap",
            "scenario": "Illustrative repeated absolute-shock cascade",
            "seeds": "1",
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; heatmap is built from info.failed exactly as logged, so failures are shown with the simulator's pre-cascade capture timing.",
        },
        {
            "figure_file": "fig04_heatmap_stress_cascade.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair + info.stresses heatmap",
            "scenario": "Illustrative repeated absolute-shock cascade",
            "seeds": "1",
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; stress heatmap is tied to the same single-seed run as fig03.",
        },
        {
            "figure_file": "fig05_hist_cascadesize_across_seeds.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair over seed grid",
            "scenario": "Absolute-price-shock benchmark vs repeated scenario",
            "seeds": range_seed_text(absolute_seeds),
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; descriptive across seeds, but not part of the final relative-shock statistical validation for H2.",
        },
        {
            "figure_file": "fig06_delta_cascade_minus_benchmark.png",
            "source_script": "tests.py",
            "command_or_function": "simulate_absolute_price_shock_pair over seed grid",
            "scenario": "Absolute-price-shock repeated minus benchmark comparison",
            "seeds": range_seed_text(absolute_seeds),
            "parameters": json.dumps({"N": n_traders, "T": n_iter, "K": n_shocks, "DeltaT": delta_t, "dp": price_change, "t0": t0}, ensure_ascii=False),
            "notes": "illustrative only; shows seed-level differences for the absolute-price-shock scenario, not the final relative-shock H2 evidence set.",
        },
    ]
    return abs_df, manifest_rows


def generate_local_cash_report_figures(
    report_dir: Path,
    threshold_seeds: Sequence[int],
    descriptive_seeds: Sequence[int],
    png_thumbnail_size: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, str]]]:
    cache = LocalScenarioCache()
    baseline = default_baseline_scenario(n_iter=700)

    threshold_levels = [0.15, 0.25, 0.35, 0.45]
    threshold_rows = []
    baseline_seed1_sim: Optional[Simulator] = None
    baseline_seed1_row: Optional[Dict] = None
    for threshold_mu in threshold_levels:
        scenario = replace(baseline, threshold_mu=float(threshold_mu))
        for seed in threshold_seeds:
            sim = cache.simulate(scenario, int(seed))
            row = compute_run_metrics(sim, scenario, int(seed))
            threshold_rows.append(
                {
                    "seed": int(seed),
                    "threshold_mu": float(threshold_mu),
                    "cascade_size_C": float(row["cascade_size_C"]),
                    "cascade_indicator": float(bool(row["cascade_indicator"])),
                    "final_failed_fraction": float(row["final_fraction_failed"]),
                }
            )
            if threshold_mu == 0.25 and seed == 1:
                baseline_seed1_sim = sim
                baseline_seed1_row = row
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_summary = (
        threshold_df.groupby("threshold_mu", dropna=False)
        .agg(
            mean_cascade_size_C=("cascade_size_C", "mean"),
            mean_cascade_indicator=("cascade_indicator", "mean"),
            mean_final_failed_fraction=("final_failed_fraction", "mean"),
        )
        .reset_index()
        .sort_values("threshold_mu")
    )

    xticks_threshold = [(float(value), f"{value:.2f}") for value in threshold_summary["threshold_mu"].tolist()]
    base = report_dir / "fig09_sweep_threshold_mu"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Threshold sweep: mean cascade metrics vs threshold_mu",
        "threshold_mu",
        "mean metric value",
        [
            {
                "label": "mean cascade_size_C",
                "x": threshold_summary["threshold_mu"].astype(float).tolist(),
                "y": threshold_summary["mean_cascade_size_C"].astype(float).tolist(),
                "color": DEFAULT_COLORS[0],
            },
            {
                "label": "mean cascade_indicator",
                "x": threshold_summary["threshold_mu"].astype(float).tolist(),
                "y": threshold_summary["mean_cascade_indicator"].astype(float).tolist(),
                "color": DEFAULT_COLORS[1],
            },
        ],
        x_ticks=xticks_threshold,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    if baseline_seed1_sim is None or baseline_seed1_row is None:
        raise RuntimeError("Baseline local-cash seed=1 simulation was not cached.")

    ordered_ids = ordered_trader_ids_by_position(baseline_seed1_sim.traders)
    failed_local_matrix = state_series_matrix(baseline_seed1_sim.info.failed, ordered_ids, default_value=0.0)
    stress_local_matrix = state_series_matrix(baseline_seed1_sim.info.stresses, ordered_ids, default_value=0.0)

    local_vertical_lines = [{"value": baseline.start_it + k * baseline.step, "color": "#bbbbbb"} for k in range(baseline.n_shocks)]
    xticks_local = [(float(value), str(int(value))) for value in np.linspace(0, baseline.n_iter - 1, 6)]
    base = report_dir / "fig10_price_local_cash_shocks"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Price trajectory under baseline local cash shocks",
        "iteration",
        "midprice",
        [
            {
                "label": "baseline local cash shocks",
                "x": list(range(len(baseline_seed1_sim.info.prices))),
                "y": baseline_seed1_sim.info.prices,
                "color": DEFAULT_COLORS[2],
            }
        ],
        vertical_lines=local_vertical_lines,
        x_ticks=xticks_local,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    base = report_dir / "fig11_heatmap_failures_local_cash"
    save_time_position_heatmap_svg(
        base.with_suffix(".svg"),
        "Failure heatmap under baseline local cash shocks",
        failed_local_matrix,
        xlabel="trader position",
        ylabel="iteration",
        color_label="failed",
        binary=True,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    positions = [int(getattr(trader, "position", 0)) for trader in sorted(baseline_seed1_sim.traders, key=lambda trader: int(getattr(trader, "position", 0)))]
    thresholds = [float(getattr(trader, "threshold", np.nan)) for trader in sorted(baseline_seed1_sim.traders, key=lambda trader: int(getattr(trader, "position", 0)))]
    failed_positions = [int(getattr(trader, "position", 0)) for trader in baseline_seed1_sim.traders if getattr(trader, "failed", False)]
    failed_thresholds = [float(getattr(trader, "threshold", np.nan)) for trader in baseline_seed1_sim.traders if getattr(trader, "failed", False)]
    xticks_positions = [(float(value), str(int(value))) for value in np.linspace(min(positions), max(positions), 6)]
    base = report_dir / "fig12_thresholds_failures"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Trader thresholds with failed positions marked",
        "trader position",
        "threshold",
        [
            {
                "label": "all traders",
                "x": positions,
                "y": thresholds,
                "color": DEFAULT_COLORS[0],
                "connect": False,
                "marker": "circle",
                "radius": 2.5,
            },
            {
                "label": "failed traders",
                "x": failed_positions,
                "y": failed_thresholds,
                "color": "#d62728",
                "connect": False,
                "marker": "x",
                "radius": 4.0,
            },
        ],
        x_ticks=xticks_positions,
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    descriptive_radius_values = [0, 1, 2, 3, 4]
    radius_rows = []
    for radius in descriptive_radius_values:
        scenario = replace(baseline, interaction_radius=int(radius))
        for seed in descriptive_seeds:
            sim = cache.simulate(scenario, int(seed))
            row = compute_run_metrics(sim, scenario, int(seed))
            radius_rows.append(
                {
                    "seed": int(seed),
                    "interaction_radius": int(radius),
                    "cascade_size_C": float(row["cascade_size_C"]),
                    "cascade_indicator": float(bool(row["cascade_indicator"])),
                }
            )
    radius_df = pd.DataFrame(radius_rows)
    radius_summary = (
        radius_df.groupby("interaction_radius", dropna=False)
        .agg(
            mean_cascade_size_C=("cascade_size_C", "mean"),
            mean_cascade_indicator=("cascade_indicator", "mean"),
        )
        .reset_index()
        .sort_values("interaction_radius")
    )
    base = report_dir / "fig07_sweep_radius"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Descriptive sensitivity to interaction_radius",
        "interaction_radius",
        "mean metric value",
        [
            {
                "label": "mean cascade_size_C",
                "x": radius_summary["interaction_radius"].astype(float).tolist(),
                "y": radius_summary["mean_cascade_size_C"].astype(float).tolist(),
                "color": DEFAULT_COLORS[3],
            },
            {
                "label": "mean cascade_indicator",
                "x": radius_summary["interaction_radius"].astype(float).tolist(),
                "y": radius_summary["mean_cascade_indicator"].astype(float).tolist(),
                "color": DEFAULT_COLORS[4],
            },
        ],
        x_ticks=[(float(value), str(int(value))) for value in descriptive_radius_values],
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    descriptive_beta_values = [0.0, 0.2, 0.5, 0.8, 1.0]
    beta_rows = []
    for beta in descriptive_beta_values:
        scenario = replace(baseline, contagion_beta=float(beta))
        for seed in descriptive_seeds:
            sim = cache.simulate(scenario, int(seed))
            row = compute_run_metrics(sim, scenario, int(seed))
            beta_rows.append(
                {
                    "seed": int(seed),
                    "contagion_beta": float(beta),
                    "cascade_size_C": float(row["cascade_size_C"]),
                    "cascade_indicator": float(bool(row["cascade_indicator"])),
                }
            )
    beta_df = pd.DataFrame(beta_rows)
    beta_summary = (
        beta_df.groupby("contagion_beta", dropna=False)
        .agg(
            mean_cascade_size_C=("cascade_size_C", "mean"),
            mean_cascade_indicator=("cascade_indicator", "mean"),
        )
        .reset_index()
        .sort_values("contagion_beta")
    )
    base = report_dir / "fig08_sweep_beta"
    save_series_plot_svg(
        base.with_suffix(".svg"),
        "Descriptive sensitivity to contagion_beta",
        "contagion_beta",
        "mean metric value",
        [
            {
                "label": "mean cascade_size_C",
                "x": beta_summary["contagion_beta"].astype(float).tolist(),
                "y": beta_summary["mean_cascade_size_C"].astype(float).tolist(),
                "color": DEFAULT_COLORS[5],
            },
            {
                "label": "mean cascade_indicator",
                "x": beta_summary["contagion_beta"].astype(float).tolist(),
                "y": beta_summary["mean_cascade_indicator"].astype(float).tolist(),
                "color": DEFAULT_COLORS[1],
            },
        ],
        x_ticks=[(float(value), f"{value:.1f}") for value in descriptive_beta_values],
    )
    finalize_png(base.with_suffix(".svg"), base.with_suffix(".png"), png_thumbnail_size)

    manifest_rows = [
        {
            "figure_file": "fig07_sweep_radius.png",
            "source_script": "experiments/generate_report_figures.py",
            "command_or_function": "generate_local_cash_report_figures (descriptive radius sweep)",
            "scenario": "Baseline local-cash scenario with varied interaction_radius",
            "seeds": range_seed_text(descriptive_seeds),
            "parameters": json.dumps({"interaction_radius_values": descriptive_radius_values, **asdict(baseline)}, ensure_ascii=False),
            "notes": "illustrative only; descriptive sensitivity because the final controlled pipeline does not implement an inferential interaction_radius sweep.",
        },
        {
            "figure_file": "fig08_sweep_beta.png",
            "source_script": "experiments/generate_report_figures.py",
            "command_or_function": "generate_local_cash_report_figures (descriptive beta sweep)",
            "scenario": "Baseline local-cash scenario with varied contagion_beta",
            "seeds": range_seed_text(descriptive_seeds),
            "parameters": json.dumps({"contagion_beta_values": descriptive_beta_values, **asdict(baseline)}, ensure_ascii=False),
            "notes": "illustrative only; descriptive sensitivity because the final controlled pipeline does not implement an inferential contagion_beta sweep.",
        },
        {
            "figure_file": "fig09_sweep_threshold_mu.png",
            "source_script": "experiments/run_controlled_sweeps.py",
            "command_or_function": "generate_local_cash_report_figures (threshold_mu sweep)",
            "scenario": "Baseline local-cash scenario with varied threshold_mu",
            "seeds": range_seed_text(threshold_seeds),
            "parameters": json.dumps({"threshold_mu_values": threshold_levels, **asdict(baseline)}, ensure_ascii=False),
            "notes": "safe as evidence; matches the final H3 threshold component setup and seed range used in the statistical validation.",
        },
        {
            "figure_file": "fig10_price_local_cash_shocks.png",
            "source_script": "experiments/run_controlled_sweeps.py",
            "command_or_function": "simulate_scenario baseline local-cash run",
            "scenario": "Baseline local-cash scenario",
            "seeds": "1",
            "parameters": json.dumps(asdict(baseline), ensure_ascii=False),
            "notes": "illustrative only; single-seed trajectory for the baseline local-cash scenario. Do not use as standalone statistical evidence for H1.",
        },
        {
            "figure_file": "fig11_heatmap_failures_local_cash.png",
            "source_script": "experiments/run_controlled_sweeps.py",
            "command_or_function": "simulate_scenario baseline local-cash run + info.failed heatmap",
            "scenario": "Baseline local-cash scenario",
            "seeds": "1",
            "parameters": json.dumps(asdict(baseline), ensure_ascii=False),
            "notes": "illustrative only; built from info.failed as logged, therefore visually useful but not proof of H1 after the final statistical validation.",
        },
        {
            "figure_file": "fig12_thresholds_failures.png",
            "source_script": "experiments/run_controlled_sweeps.py",
            "command_or_function": "simulate_scenario baseline local-cash run + trader threshold scatter",
            "scenario": "Baseline local-cash scenario",
            "seeds": "1",
            "parameters": json.dumps(asdict(baseline), ensure_ascii=False),
            "notes": "illustrative only; shows heterogeneous thresholds and which traders failed in one representative local-cash run.",
        },
    ]
    return threshold_df, threshold_summary, radius_summary, beta_summary, manifest_rows


def load_stat_validation_summary_if_available() -> Optional[pd.DataFrame]:
    path = ROOT_DIR / "results" / "stat_validation" / "scenario_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def consistency_notes(
    resonance_summary: pd.DataFrame,
    threshold_summary: pd.DataFrame,
) -> Dict[str, str]:
    notes = {
        "safe_as_evidence": (
            "rfig01_price_repeated.png, rfig02_failed_fraction_repeated.png, "
            "rfig03_max_drawdown_heatmap.png, rfig04_peak_failed_heatmap.png, "
            "rfig05_benchmark_map.png, rfig06_critical_frequency.png, "
            "rfig07_1pct_frequency.png, fig09_sweep_threshold_mu.png"
        ),
        "illustrative_only": (
            "fig01_price_benchmark_vs_cascade.png, fig02_failedcount_benchmark_vs_cascade.png, "
            "fig03_heatmap_failures_cascade.png, fig04_heatmap_stress_cascade.png, "
            "fig05_hist_cascadesize_across_seeds.png, fig06_delta_cascade_minus_benchmark.png, "
            "fig07_sweep_radius.png, fig08_sweep_beta.png, fig10_price_local_cash_shocks.png, "
            "fig11_heatmap_failures_local_cash.png, fig12_thresholds_failures.png"
        ),
        "should_be_removed_or_regenerated": (
            "No figure is automatically invalid, but any single-run local-cash figure framed as statistical proof of H1 should be relabeled as illustrative."
        ),
    }

    stat_summary = load_stat_validation_summary_if_available()
    if stat_summary is None:
        notes["validation_crosscheck"] = "Final statistical validation outputs were not found in results/stat_validation/, so no numerical cross-check was performed."
        return notes

    validation_rfig = stat_summary.loc[
        (stat_summary["family"] == "resonance")
        & (stat_summary["scenario_name"].isin(["benchmark_single_-20pct", "repeated_1p0pct_step_5", "repeated_1p0pct_step_10", "repeated_1p0pct_step_40"]))
    ].copy()
    regenerated_rfig = resonance_summary.loc[
        resonance_summary["scenario_label"].isin(["benchmark_single_-20pct", "repeated_1p0pct_step_5", "repeated_1p0pct_step_10", "repeated_1p0pct_step_40"])
    ].copy()
    crosscheck_ok = True
    for scenario_name in validation_rfig["scenario_name"].tolist():
        a = validation_rfig.loc[validation_rfig["scenario_name"] == scenario_name]
        b = regenerated_rfig.loc[regenerated_rfig["scenario_label"] == scenario_name]
        if a.empty or b.empty:
            crosscheck_ok = False
            break
        if abs(float(a.iloc[0]["max_drawdown_pct_mean"]) - float(b.iloc[0]["max_drawdown_pct_mean"])) > 1e-9:
            crosscheck_ok = False
            break
        if abs(float(a.iloc[0]["peak_failed_fraction_mean"]) - float(b.iloc[0]["peak_failed_fraction_mean"])) > 1e-9:
            crosscheck_ok = False
            break

    validation_threshold = stat_summary.loc[
        (stat_summary["family"] == "local")
        & (stat_summary["scenario_name"].isin(["baseline", "threshold_mu_0p15", "threshold_mu_0p35", "threshold_mu_0p45"]))
    ][["threshold_mu", "cascade_size_C_mean", "cascade_indicator_mean"]].sort_values("threshold_mu")
    regenerated_threshold = threshold_summary.copy().sort_values("threshold_mu")
    if len(validation_threshold) == len(regenerated_threshold):
        for (_, row_a), (_, row_b) in zip(validation_threshold.iterrows(), regenerated_threshold.iterrows()):
            if abs(float(row_a["cascade_size_C_mean"]) - float(row_b["mean_cascade_size_C"])) > 1e-9:
                crosscheck_ok = False
                break
            if abs(float(row_a["cascade_indicator_mean"]) - float(row_b["mean_cascade_indicator"])) > 1e-9:
                crosscheck_ok = False
                break
    else:
        crosscheck_ok = False

    if crosscheck_ok:
        notes["validation_crosscheck"] = "Resonance figures and fig09_threshold_mu are numerically consistent with the final statistical validation outputs."
    else:
        notes["validation_crosscheck"] = "At least one regenerated evidence figure does not numerically match results/stat_validation/; check seeds and parameters before using it in the report."
    return notes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reproducible report figures from the final 1D-ABM repository.")
    parser.add_argument("--output-dir", type=str, default="figures/report")
    parser.add_argument("--resonance-seeds", type=str, default=",".join(str(i) for i in range(1, 31)))
    parser.add_argument("--absolute-seeds", type=str, default=",".join(str(i) for i in range(1, 41)))
    parser.add_argument("--threshold-seeds", type=str, default=",".join(str(i) for i in range(1, 101)))
    parser.add_argument("--descriptive-seeds", type=str, default=",".join(str(i) for i in range(1, 31)))
    parser.add_argument("--png-thumbnail-size", type=int, default=2000)
    parser.add_argument("--skip-tests", action="store_true")
    return parser.parse_args()


def parse_seed_list(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    args = parse_args()
    report_dir = ensure_dir(ROOT_DIR / args.output_dir)
    resonance_seeds = parse_seed_list(args.resonance_seeds)
    absolute_seeds = parse_seed_list(args.absolute_seeds)
    threshold_seeds = parse_seed_list(args.threshold_seeds)
    descriptive_seeds = parse_seed_list(args.descriptive_seeds)

    if not args.skip_tests:
        run_unit_tests()

    manifest_rows: List[Dict[str, str]] = []
    resonance_raw_df, resonance_summary_df, critical_df, resonance_manifest = generate_resonance_report_figures(
        report_dir=report_dir,
        resonance_seeds=resonance_seeds,
        png_thumbnail_size=args.png_thumbnail_size,
    )
    manifest_rows.extend(resonance_manifest)

    absolute_df, absolute_manifest = generate_absolute_benchmark_figures(
        report_dir=report_dir,
        absolute_seeds=absolute_seeds,
        png_thumbnail_size=args.png_thumbnail_size,
    )
    manifest_rows.extend(absolute_manifest)

    threshold_df, threshold_summary, radius_summary, beta_summary, local_manifest = generate_local_cash_report_figures(
        report_dir=report_dir,
        threshold_seeds=threshold_seeds,
        descriptive_seeds=descriptive_seeds,
        png_thumbnail_size=args.png_thumbnail_size,
    )
    manifest_rows.extend(local_manifest)

    notes = consistency_notes(
        resonance_summary=resonance_summary_df,
        threshold_summary=threshold_summary,
    )

    evidence_classification_path = report_dir / "figure_consistency_notes.json"
    with evidence_classification_path.open("w") as handle:
        json.dump(notes, handle, indent=2, ensure_ascii=False)

    for row in manifest_rows:
        figure_file = row["figure_file"]
        if figure_file.startswith("rfig"):
            row["notes"] += f" Cross-check: {notes['validation_crosscheck']}"
        elif figure_file == "fig09_sweep_threshold_mu.png":
            row["notes"] += f" Cross-check: {notes['validation_crosscheck']}"
        elif figure_file in {"fig07_sweep_radius.png", "fig08_sweep_beta.png"}:
            row["notes"] += " descriptive only because no controlled inferential sweep exists in the final pipeline."
        elif figure_file in {"fig10_price_local_cash_shocks.png", "fig11_heatmap_failures_local_cash.png", "fig12_thresholds_failures.png"}:
            row["notes"] += " This does not overturn the final H1 decision, which remained unsupported in the statistical validation."

    write_manifest(report_dir / "manifest_report_figures.csv", manifest_rows)

    aux_summary = {
        "absolute_benchmark_seed_summary": absolute_df.to_dict(orient="records"),
        "threshold_summary": threshold_summary.to_dict(orient="records"),
        "radius_summary": radius_summary.to_dict(orient="records"),
        "beta_summary": beta_summary.to_dict(orient="records"),
        "resonance_critical_frequency": critical_df.to_dict(orient="records"),
    }
    with (report_dir / "report_figure_data_summary.json").open("w") as handle:
        json.dump(aux_summary, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
