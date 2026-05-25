import argparse

from cascade_utils import (
    add_common_args,
    cascade_params_from_args,
    ensure_out_path,
    failure_fraction_series,
    run_local_cash_shock_sim,
    shock_times,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Figure 10: Multi-shock vs single-shot benchmark.")
    add_common_args(parser)
    parser.add_argument("--out", type=str, default="outputs/fig10_multishock_vs_single.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    center = args.center_pos if args.center_pos is not None else args.n_traders // 2
    cascade_params = cascade_params_from_args(args)
    trader_params = {"cash": args.cash}

    sim_multi = run_local_cash_shock_sim(
        n_traders=args.n_traders,
        n_iter=args.n_iter,
        seed=args.seed,
        center_pos=center,
        width=args.width,
        cash_change=args.cash_change,
        start_it=args.start_it,
        step=args.step,
        n_shocks=args.n_shocks,
        cascade_params=cascade_params,
        trader_params=trader_params,
    )

    sim_single = run_local_cash_shock_sim(
        n_traders=args.n_traders,
        n_iter=args.n_iter,
        seed=args.seed,
        center_pos=center,
        width=args.width,
        cash_change=args.cash_change * args.n_shocks,
        start_it=args.start_it,
        step=args.step,
        n_shocks=1,
        cascade_params=cascade_params,
        trader_params=trader_params,
    )

    c_multi = failure_fraction_series(sim_multi.info)
    c_single = failure_fraction_series(sim_single.info)

    plt.figure(figsize=(8, 4))
    plt.plot(c_multi, label="multi-shock")
    plt.plot(c_single, label="single-shot (same total)")
    for t in shock_times(args.start_it, args.step, args.n_shocks):
        plt.axvline(t, color="red", linestyle="--", alpha=0.4)

    plt.xlabel("iteration t")
    plt.ylabel("fraction failed")
    plt.title("Multi-shock vs single-shot benchmark")
    plt.legend()
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
