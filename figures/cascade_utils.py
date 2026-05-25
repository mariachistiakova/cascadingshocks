import os
import sys
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from AgentBasedModel import (
    ExchangeAgent,
    Random,
    Fundamentalist,
    Chartist,
    Universalist,
    MarketMaker,
    Simulator,
    CascadingLocalCashShock,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_csv_list(value: str, cast=float) -> List:
    if value is None:
        return []
    parts = [v.strip() for v in value.split(",")]
    return [cast(v) for v in parts if v != ""]


def ensure_out_path(path: str) -> str:
    out_dir = os.path.dirname(path) or "."
    os.makedirs(out_dir, exist_ok=True)
    return path


def default_cascade_params() -> Dict:
    return {
        "cascade_layer": True,
        "interaction_radius": 1,
        "threshold_mu": 0.20,
        "threshold_sigma": 0.05,
        "threshold_min": 0.05,
        "threshold_max": 0.80,
        "contagion_beta": 0.40,
        "enable_liquidation": True,
        "boundary": "open",
    }


def add_common_args(parser) -> None:
    parser.add_argument("--n-traders", type=int, default=100)
    parser.add_argument("--n-iter", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cash", type=float, default=1_000)
    parser.add_argument("--center-pos", type=int, default=None)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--cash-change", type=float, default=-200.0)
    parser.add_argument("--start-it", type=int, default=50)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--n-shocks", type=int, default=3)
    parser.add_argument("--interaction-radius", type=int, default=1)
    parser.add_argument("--contagion-beta", type=float, default=0.4)
    parser.add_argument("--threshold-mu", type=float, default=0.20)
    parser.add_argument("--threshold-sigma", type=float, default=0.05)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.80)
    parser.add_argument("--boundary", type=str, default="open")
    parser.add_argument("--disable-liquidation", action="store_true")


def cascade_params_from_args(args) -> Dict:
    params = default_cascade_params()
    params.update(
        {
            "interaction_radius": int(args.interaction_radius),
            "contagion_beta": float(args.contagion_beta),
            "threshold_mu": float(args.threshold_mu),
            "threshold_sigma": float(args.threshold_sigma),
            "threshold_min": float(args.threshold_min),
            "threshold_max": float(args.threshold_max),
            "boundary": str(args.boundary),
            "enable_liquidation": not bool(getattr(args, "disable_liquidation", False)),
        }
    )
    return params


def make_exchange(
    price: float = 100,
    std: float = 25,
    volume: int = 1000,
    rf: float = 5e-4,
    transaction_cost: float = 0.0,
) -> ExchangeAgent:
    return ExchangeAgent(price=price, std=std, volume=volume, rf=rf, transaction_cost=transaction_cost)


def make_traders(
    exchange: ExchangeAgent,
    n_random: int,
    n_fund: int = 0,
    n_chart: int = 0,
    n_univ: int = 0,
    n_mm: int = 0,
    cash: float = 1_000,
    assets: int = 0,
) -> List:
    traders = []
    traders.extend(Random(exchange, cash, assets) for _ in range(n_random))
    traders.extend(Fundamentalist(exchange, cash, assets) for _ in range(n_fund))
    traders.extend(Chartist(exchange, cash, assets) for _ in range(n_chart))
    traders.extend(Universalist(exchange, cash, assets) for _ in range(n_univ))
    traders.extend(MarketMaker(exchange, cash, assets) for _ in range(n_mm))
    return traders


def build_simulator(
    n_traders: int,
    seed: int,
    n_iter: int,
    events: List,
    cascade_params: Dict = None,
    exchange_params: Dict = None,
    trader_params: Dict = None,
) -> Simulator:
    seed_all(seed)
    exchange_params = exchange_params or {}
    trader_params = trader_params or {}
    cascade_params = cascade_params or default_cascade_params()

    exchange = make_exchange(**exchange_params)
    traders = make_traders(exchange, n_traders, **trader_params)
    sim = Simulator(exchange=exchange, traders=traders, events=events, **cascade_params)
    sim.simulate(n_iter, silent=True)
    return sim


def run_local_cash_shock_sim(
    n_traders: int,
    n_iter: int,
    seed: int,
    center_pos: int,
    width: int,
    cash_change: float,
    start_it: int,
    step: int,
    n_shocks: int,
    cascade_params: Dict = None,
    exchange_params: Dict = None,
    trader_params: Dict = None,
) -> Simulator:
    events = [
        CascadingLocalCashShock(
            start_it=start_it,
            step=step,
            n_shocks=n_shocks,
            center_pos=center_pos,
            width=width,
            cash_change=cash_change,
        )
    ]
    return build_simulator(
        n_traders=n_traders,
        seed=seed,
        n_iter=n_iter,
        events=events,
        cascade_params=cascade_params,
        exchange_params=exchange_params,
        trader_params=trader_params,
    )


def shock_times(start_it: int, step: int, n_shocks: int) -> List[int]:
    return [start_it + k * step for k in range(n_shocks)]


def shock_interval(center_pos: int, width: int, n_traders: int) -> List[int]:
    half = width // 2
    lo = max(0, center_pos - half)
    hi = min(n_traders - 1, center_pos + half)
    return list(range(lo, hi + 1))


def positions_by_id(traders: Sequence) -> Dict[int, int]:
    return {tr.id: int(getattr(tr, "position", 0)) for tr in traders}


def ordered_ids_by_position(traders: Sequence) -> List[int]:
    return [tr.id for tr in sorted(traders, key=lambda t: int(getattr(t, "position", 0)))]


def series_matrix(series: List[Dict], id_order: Sequence[int], default_value=0.0) -> np.ndarray:
    mat = np.zeros((len(series), len(id_order)), dtype=float)
    for t, state in enumerate(series):
        mat[t, :] = [state.get(tid, default_value) for tid in id_order]
    return mat


def failure_fraction_series(info) -> List[float]:
    out = []
    for state in info.failed:
        if not state:
            out.append(0.0)
            continue
        out.append(sum(1 for v in state.values() if v) / len(state))
    return out


def mean_stress_series(info) -> List[float]:
    out = []
    for state in info.stresses:
        if not state:
            out.append(0.0)
            continue
        out.append(float(np.mean(list(state.values()))))
    return out


def cascade_indicator_series(info, pos_by_id: Dict[int, int], center_pos: int, width: int, n_traders: int) -> List[bool]:
    s0 = set(shock_interval(center_pos, width, n_traders))
    out = []
    for state in info.failed:
        flag = False
        for tid, failed in state.items():
            if failed and pos_by_id.get(tid) not in s0:
                flag = True
                break
        out.append(flag)
    return out


def cascade_metrics(sim: Simulator, center_pos: int, width: int) -> Dict[str, float]:
    n_traders = len(sim.traders)
    s0 = set(shock_interval(center_pos, width, n_traders))

    failed_positions = [int(tr.position) for tr in sim.traders if getattr(tr, "failed", False)]
    c_size = len(failed_positions) / n_traders if n_traders else 0.0
    l_extent = max([abs(p - center_pos) for p in failed_positions], default=0)
    cascade = any(p not in s0 for p in failed_positions)

    return {
        "C": c_size,
        "L": l_extent,
        "cascade": cascade,
        "failed_positions": failed_positions,
    }


def cascade_duration(info, pos_by_id: Dict[int, int], center_pos: int, width: int, n_traders: int) -> int:
    c_series = failure_fraction_series(info)
    if not c_series:
        return 0
    changes = [i for i in range(1, len(c_series)) if c_series[i] > c_series[i - 1]]
    if not changes:
        return 0
    cascade_series = cascade_indicator_series(info, pos_by_id, center_pos, width, n_traders)
    if not any(cascade_series):
        return 0
    return changes[-1] - changes[0] + 1
