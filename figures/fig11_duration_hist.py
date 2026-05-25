import argparse

import numpy as np

from cascade_utils import (
    add_common_args,
    cascade_duration,
    cascade_params_from_args,
    ensure_out_path,
    parse_csv_list,
    positions_by_id,
    run_local_cash_shock_sim,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Figure 11: Cascade duration histogram.")
    add_common_args(parser)
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5,6,7,8")
    parser.add_argument("--out", type=str, default="outputs/fig11_duration_hist.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    center = args.center_pos if args.center_pos is not None else args.n_traders // 2
    seeds = parse_csv_list(args.seeds, int)

    trader_params = {"cash": args.cash}
    durations = []

    for seed in seeds:
        cascade_params = cascade_params_from_args(args)
        sim = run_local_cash_shock_sim(
            n_traders=args.n_traders,
            n_iter=args.n_iter,
            seed=seed,
            center_pos=center,
            width=args.width,
            cash_change=args.cash_change,
            start_it=args.start_it,
            step=args.step,
            n_shocks=args.n_shocks,
            cascade_params=cascade_params,
            trader_params=trader_params,
        )
        pos_map = positions_by_id(sim.traders)
        durations.append(cascade_duration(sim.info, pos_map, center, args.width, args.n_traders))

    plt.figure(figsize=(6, 4))
    plt.hist(durations, bins=10, color="gray", edgecolor="black")
    plt.xlabel("duration (time steps)")
    plt.ylabel("frequency")
    plt.title("Cascade duration histogram")
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
