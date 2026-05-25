from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT_DIR))

from AgentBasedModel import CascadingLocalCashShock, ExchangeAgent, MarketMaker, Random, Simulator
from experiments.metrics import compute_run_metrics
from experiments.report import build_global_stats, build_pairwise_stats, build_scenario_summary, render_short_report


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_csv_list(value: str, cast=int) -> List:
    if value is None:
        return []
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    ensure_dir(path.parent)
    if not rows:
        with path.open("w", newline="") as handle:
            handle.write("")
        return

    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@dataclass(frozen=True)
class ExperimentScenario:
    scenario_name: str = "baseline"
    sweep_name: str = "baseline"
    varied_param: str = "baseline"
    varied_value: str = "baseline"
    shock_enabled: bool = True
    propagation_suppressed: bool = False
    n_agents_total: int = 100
    n_iter: int = 700
    start_it: int = 100
    step: int = 20
    n_shocks: int = 5
    cash_change: float = -100.0
    width: int = 5
    center_pos: int | None = None
    threshold_mu: float = 0.25
    threshold_sigma: float = 0.05
    threshold_min: float = 0.05
    threshold_max: float = 0.80
    interaction_radius: int = 1
    contagion_beta: float = 0.5
    n_market_makers: int = 1
    cash: float = 1_000.0
    exchange_price: float = 100.0
    exchange_std: float = 25.0
    exchange_volume: int = 1000
    risk_free: float = 5e-4
    transaction_cost: float = 0.0
    enable_liquidation: bool = True
    boundary: str = "open"
    liquidity_volume: float = 1000.0
    baseline_window: int = 50
    post_window: int = 50
    recovery_tolerance: float = 0.02
    recovery_hold_period: int = 10

    def resolved_center_pos(self) -> int:
        return self.n_agents_total // 2 if self.center_pos is None else int(self.center_pos)

    def n_random_traders(self) -> int:
        return self.n_agents_total - self.n_market_makers


SWEEP_VALUES = {
    "step": [5, 10, 20, 40],
    "n_shocks": [1, 3, 5, 7],
    "cash_change": [-50.0, -100.0, -150.0, -200.0],
    "n_market_makers": [0, 1, 3, 5],
    "threshold_mu": [0.15, 0.25, 0.35, 0.45],
    "threshold_sigma": [0.00, 0.05, 0.10],
}


def default_baseline_scenario(
    n_agents_total: int = 100,
    n_iter: int = 700,
    liquidity_volume: float = 1000.0,
) -> ExperimentScenario:
    return ExperimentScenario(
        n_agents_total=n_agents_total,
        n_iter=n_iter,
        liquidity_volume=liquidity_volume,
    )


def _scenario_value_label(value) -> str:
    text = str(value)
    return text.replace(".", "p").replace("-", "m")


def build_controlled_scenarios(baseline: ExperimentScenario) -> List[ExperimentScenario]:
    scenarios = [baseline]
    scenarios.append(
        replace(
            baseline,
            scenario_name="baseline_no_shock",
            sweep_name="control",
            varied_param="shock_enabled",
            varied_value="no_shock",
            shock_enabled=False,
        )
    )
    scenarios.append(
        replace(
            baseline,
            scenario_name="baseline_propagation_suppressed",
            sweep_name="control",
            varied_param="propagation",
            varied_value="suppressed",
            propagation_suppressed=True,
            interaction_radius=0,
            contagion_beta=0.0,
        )
    )

    for param, values in SWEEP_VALUES.items():
        baseline_value = getattr(baseline, param)
        for value in values:
            if value == baseline_value:
                continue
            scenarios.append(
                replace(
                    baseline,
                    scenario_name=f"{param}_{_scenario_value_label(value)}",
                    sweep_name=param,
                    varied_param=param,
                    varied_value=str(value),
                    **{param: value},
                )
            )
    return scenarios


def make_exchange(scenario: ExperimentScenario) -> ExchangeAgent:
    return ExchangeAgent(
        price=scenario.exchange_price,
        std=scenario.exchange_std,
        volume=scenario.exchange_volume,
        rf=scenario.risk_free,
        transaction_cost=scenario.transaction_cost,
    )


def make_traders(exchange: ExchangeAgent, scenario: ExperimentScenario) -> List:
    n_random = scenario.n_random_traders()
    if n_random < 0:
        raise ValueError("n_market_makers cannot exceed n_agents_total")
    traders = [Random(exchange, scenario.cash, 0) for _ in range(n_random)]
    traders.extend(MarketMaker(exchange, scenario.cash, 0) for _ in range(scenario.n_market_makers))
    return traders


def make_events(scenario: ExperimentScenario) -> List:
    if not scenario.shock_enabled or scenario.n_shocks <= 0:
        return []
    return [
        CascadingLocalCashShock(
            start_it=scenario.start_it,
            step=scenario.step,
            n_shocks=scenario.n_shocks,
            center_pos=scenario.resolved_center_pos(),
            width=scenario.width,
            cash_change=scenario.cash_change,
        )
    ]


def simulate_scenario(scenario: ExperimentScenario, seed: int) -> Simulator:
    seed_all(seed)
    exchange = make_exchange(scenario)
    traders = make_traders(exchange, scenario)
    events = make_events(scenario)
    simulator = Simulator(
        exchange=exchange,
        traders=traders,
        events=events,
        cascade_layer=True,
        interaction_radius=scenario.interaction_radius,
        threshold_mu=scenario.threshold_mu,
        threshold_sigma=scenario.threshold_sigma,
        threshold_min=scenario.threshold_min,
        threshold_max=scenario.threshold_max,
        contagion_beta=scenario.contagion_beta,
        enable_liquidation=scenario.enable_liquidation,
        boundary=scenario.boundary,
        liquidity_volume=scenario.liquidity_volume,
    )
    simulator.simulate(scenario.n_iter, silent=True)
    return simulator


def run_scenarios(scenarios: Sequence[ExperimentScenario], seeds: Sequence[int]) -> List[Dict]:
    run_rows = []
    for scenario in scenarios:
        for seed in seeds:
            simulator = simulate_scenario(scenario, seed)
            run_rows.append(compute_run_metrics(simulator, scenario, seed))
    return run_rows


def write_metadata(path: Path, baseline: ExperimentScenario, scenarios: Sequence[ExperimentScenario], seeds: Sequence[int]) -> None:
    ensure_dir(path.parent)
    payload = {
        "baseline": asdict(baseline),
        "n_scenarios": len(scenarios),
        "scenario_names": [scenario.scenario_name for scenario in scenarios],
        "seeds": list(seeds),
        "sweeps": SWEEP_VALUES,
    }
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled parameter sweeps around the v1 baseline.")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/v1")
    parser.add_argument("--n-agents-total", type=int, default=100)
    parser.add_argument("--n-iter", type=int, default=700)
    parser.add_argument("--seeds", type=str, default=",".join(str(i) for i in range(1, 31)))
    parser.add_argument("--fixed-volume", type=float, default=1000.0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = parse_csv_list(args.seeds, int)
    baseline = default_baseline_scenario(
        n_agents_total=args.n_agents_total,
        n_iter=args.n_iter,
        liquidity_volume=args.fixed_volume,
    )

    if args.smoke:
        seeds = seeds[:2] if len(seeds) >= 2 else [1, 2]
        baseline = replace(baseline, n_iter=min(250, baseline.n_iter))

    scenarios = build_controlled_scenarios(baseline)
    output_dir = ensure_dir(Path(args.output_dir))

    write_metadata(output_dir / "metadata.json", baseline, scenarios, seeds)
    raw_rows = run_scenarios(scenarios, seeds)
    summary_rows = build_scenario_summary(raw_rows)
    pairwise_stats = build_pairwise_stats(raw_rows)
    global_stats = build_global_stats(raw_rows)
    report_text = render_short_report(summary_rows, pairwise_stats, global_stats)

    write_csv(output_dir / "run_level_metrics.csv", raw_rows)
    write_csv(output_dir / "scenario_summary.csv", summary_rows)
    write_csv(output_dir / "pairwise_numeric_stats.csv", pairwise_stats["numeric"])
    write_csv(output_dir / "pairwise_binary_stats.csv", pairwise_stats["binary"])
    write_csv(output_dir / "global_numeric_stats.csv", global_stats["numeric"])
    write_csv(output_dir / "global_binary_stats.csv", global_stats["binary"])
    with (output_dir / "short_report.md").open("w") as handle:
        handle.write(report_text)


if __name__ == "__main__":
    main()
