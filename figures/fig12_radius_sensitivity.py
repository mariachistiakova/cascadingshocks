import argparse

import numpy as np

from cascade_utils import (
    add_common_args,
    cascade_metrics,
    cascade_params_from_args,
    ensure_out_path,
    parse_csv_list,
    run_local_cash_shock_sim,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Figure 12: Sensitivity to interaction radius.")
    add_common_args(parser)
    parser.add_argument("--radii", type=str, default="0,1,2,3,4")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--metric", type=str, default="C", choices=["C", "prob"])
    parser.add_argument("--out", type=str, default="outputs/fig12_radius_sensitivity.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    center = args.center_pos if args.center_pos is not None else args.n_traders // 2
    radii = parse_csv_list(args.radii, int)
    seeds = parse_csv_list(args.seeds, int)

    trader_params = {"cash": args.cash}

    means = []
    stds = []
    for radius in radii:
        vals = []
        for seed in seeds:
            cascade_params = cascade_params_from_args(args)
            cascade_params["interaction_radius"] = radius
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
            m = cascade_metrics(sim, center, args.width)
            vals.append(m["C"] if args.metric == "C" else (1.0 if m["cascade"] else 0.0))
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))

    plt.errorbar(radii, means, yerr=stds, marker="o")
    plt.xlabel("interaction radius")
    plt.ylabel(args.metric)
    plt.title("Cascade sensitivity to interaction radius")
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
