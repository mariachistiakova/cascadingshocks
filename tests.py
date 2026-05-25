import random
import numpy as np

from AgentBasedModel import (
    ExchangeAgent, Random, Simulator,
    MarketPriceShock, CascadingMarketPriceShock,
)

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

def make_world(n_traders: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)

    exchange = ExchangeAgent(volume=1000)
    traders = [Random(exchange, cash=1_000) for _ in range(n_traders)]
    return exchange, traders

def main():
    N = 50
    T = 300
    seed = 1

    # --- Cascading shock: K shocks every DeltaT steps
    K = 5
    DeltaT = 20
    dp = -5
    t0 = 100

    exchange1, traders1 = make_world(N, seed)
    sim_cascade = Simulator(
        exchange=exchange1,
        traders=traders1,
        events=[CascadingMarketPriceShock(start_it=t0, step=DeltaT, n_shocks=K, price_change=dp)],
        cascade_layer=True,
        interaction_radius=1,
        contagion_beta=0.5,
        enable_liquidation=True,
        boundary="open",
    )
    sim_cascade.simulate(T, silent=True)

    # --- Benchmark: one shock with same total magnitude
    exchange2, traders2 = make_world(N, seed)
    sim_bench = Simulator(
        exchange=exchange2,
        traders=traders2,
        events=[MarketPriceShock(it=t0, price_change=K * dp)],
        cascade_layer=True,
        interaction_radius=1,
        contagion_beta=0.5,
        enable_liquidation=True,
        boundary="open",
    )
    sim_bench.simulate(T, silent=True)

    # --- Final cascade size from the *actual* trader states
    C_cascade = sum(1 for tr in sim_cascade.traders if getattr(tr, "failed", False)) / len(sim_cascade.traders)
    C_bench = sum(1 for tr in sim_bench.traders if getattr(tr, "failed", False)) / len(sim_bench.traders)

    print("Cascade size (cascading shocks):", C_cascade)
    print("Cascade size (benchmark):       ", C_bench)

    if plt is None:
        return

    # --- Plot price trajectories
    plt.figure()
    plt.plot(sim_cascade.info.prices, label="cascading shocks")
    plt.plot(sim_bench.info.prices, label="benchmark (single shock)")
    plt.xlabel("iteration t")
    plt.ylabel("price")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
