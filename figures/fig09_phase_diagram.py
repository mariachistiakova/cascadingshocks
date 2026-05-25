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
    parser = argparse.ArgumentParser(description="Figure 9: Phase diagram over beta and shock amplitude.")
    add_common_args(parser)
    parser.add_argument("--deltas", type=str, default="-50,-100,-150,-200")
    parser.add_argument("--betas", type=str, default="0.0,0.2,0.4,0.6")
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--metric", type=str, default="C", choices=["C", "prob"])
    parser.add_argument("--out", type=str, default="outputs/fig09_phase_diagram.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    center = args.center_pos if args.center_pos is not None else args.n_traders // 2
    deltas = parse_csv_list(args.deltas, float)
    betas = parse_csv_list(args.betas, float)
    seeds = parse_csv_list(args.seeds, int)

    trader_params = {"cash": args.cash}

    grid = np.zeros((len(betas), len(deltas)), dtype=float)

    for i, beta in enumerate(betas):
        for j, dc in enumerate(deltas):
            vals = []
            for seed in seeds:
                cascade_params = cascade_params_from_args(args)
                cascade_params["contagion_beta"] = beta
                sim = run_local_cash_shock_sim(
                    n_traders=args.n_traders,
                    n_iter=args.n_iter,
                    seed=seed,
                    center_pos=center,
                    width=args.width,
                    cash_change=dc,
                    start_it=args.start_it,
                    step=args.step,
                    n_shocks=args.n_shocks,
                    cascade_params=cascade_params,
                    trader_params=trader_params,
                )
                m = cascade_metrics(sim, center, args.width)
                vals.append(m["C"] if args.metric == "C" else (1.0 if m["cascade"] else 0.0))
            grid[i, j] = float(np.mean(vals))

    plt.figure(figsize=(6, 4))
    plt.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
    plt.xticks(ticks=range(len(deltas)), labels=[str(d) for d in deltas])
    plt.yticks(ticks=range(len(betas)), labels=[str(b) for b in betas])
    plt.xlabel("cash change per shock")
    plt.ylabel("contagion beta")
    plt.title(f"Phase diagram ({args.metric})")
    plt.colorbar(label=args.metric)
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
