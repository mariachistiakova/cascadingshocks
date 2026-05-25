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
    parser = argparse.ArgumentParser(description="Figure 1: C(t) with shock markers.")
    add_common_args(parser)
    parser.add_argument("--out", type=str, default="outputs/fig01_ct.png")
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

    sim = run_local_cash_shock_sim(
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

    c_series = failure_fraction_series(sim.info)

    plt.figure(figsize=(8, 4))
    plt.plot(c_series, color="black", label="C(t) fraction failed")
    for t in shock_times(args.start_it, args.step, args.n_shocks):
        plt.axvline(t, color="red", linestyle="--", alpha=0.5)
    plt.xlabel("iteration t")
    plt.ylabel("fraction failed")
    plt.title("Cascade trajectory C(t)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(ensure_out_path(args.out), dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
