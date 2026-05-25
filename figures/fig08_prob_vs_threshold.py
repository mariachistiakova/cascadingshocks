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
    parser = argparse.ArgumentParser(description="Figure 8: Cascade probability vs threshold mean.")
    add_common_args(parser)
    parser.add_argument("--mus", type=str, default="0.10,0.15,0.20,0.25,0.30")
    parser.add_argument("--sigmas", type=str, default="0.03,0.05,0.08")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--out", type=str, default="outputs/fig08_prob_vs_threshold.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    center = args.center_pos if args.center_pos is not None else args.n_traders // 2
    mus = parse_csv_list(args.mus, float)
    sigmas = parse_csv_list(args.sigmas, float)
    seeds = parse_csv_list(args.seeds, int)

    trader_params = {"cash": args.cash}

    for sigma in sigmas:
        probs = []
        for mu in mus:
            flags = []
            for seed in seeds:
                cascade_params = cascade_params_from_args(args)
                cascade_params["threshold_mu"] = mu
                cascade_params["threshold_sigma"] = sigma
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
                flags.append(1.0 if cascade_metrics(sim, center, args.width)["cascade"] else 0.0)
            probs.append(float(np.mean(flags)))
        plt.plot(mus, probs, marker="o", label=f"sigma={sigma}")

    plt.xlabel("threshold mean (mu)")
    plt.ylabel("cascade probability")
    plt.title("Cascade probability vs threshold mean")
    plt.legend()
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
