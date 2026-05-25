import unittest

import pandas as pd

from AgentBasedModel import ExchangeAgent, RelativeCascadingMarketPriceShock, RelativeMarketPriceShock, Simulator
from AgentBasedModel.utils import Order, OrderList
from run_resonance_scan import ResonanceConfig, find_critical_frequency


def make_book(order_type, levels):
    book = OrderList(order_type)
    for price, qty in levels:
        book.append(Order(price, qty, order_type))
    return book


def make_exchange():
    exchange = ExchangeAgent(volume=0)
    exchange.order_book["bid"] = make_book("bid", [(99.0, 4), (98.0, 6)])
    exchange.order_book["ask"] = make_book("ask", [(101.0, 5), (102.0, 4)])
    return exchange


class RelativePriceShockTest(unittest.TestCase):
    def test_order_iterator_is_a_valid_python_iterator(self):
        book = make_book("bid", [(99.0, 4), (98.0, 6)])
        iterator = iter(book)

        self.assertIs(iter(iterator), iterator)
        self.assertEqual([(order.price, order.qty) for order in iterator], [(99.0, 4), (98.0, 6)])

    def test_relative_market_price_shock_uses_current_midprice(self):
        exchange = make_exchange()
        sim = Simulator(
            exchange=exchange,
            traders=[],
            events=[RelativeMarketPriceShock(it=0, pct_change=-0.10)],
        )

        sim.simulate(1, silent=True)

        self.assertEqual(sim.info.prices[0], 90.0)
        self.assertEqual(exchange.spread(), {"bid": 89.0, "ask": 91.0})

    def test_relative_cascading_market_price_shock_recomputes_midprice_each_time(self):
        exchange = make_exchange()
        sim = Simulator(
            exchange=exchange,
            traders=[],
            events=[RelativeCascadingMarketPriceShock(start_it=0, step=1, n_shocks=2, pct_change=-0.10)],
        )

        sim.simulate(2, silent=True)

        self.assertEqual(sim.info.prices, [90.0, 81.0])
        self.assertEqual(exchange.spread(), {"bid": 80.0, "ask": 82.0})

    def test_find_critical_frequency_keeps_non_monotone_islands(self):
        summary_df = pd.DataFrame(
            [
                {
                    "scenario_kind": "benchmark",
                    "scenario_label": "benchmark",
                    "amplitude_pct": 20.0,
                    "step": None,
                    "frequency": None,
                    "max_drawdown_pct_mean": 20.0,
                    "peak_failed_fraction_mean": 0.20,
                },
                {
                    "scenario_kind": "repeated",
                    "scenario_label": "a1_s1",
                    "amplitude_pct": 1.0,
                    "step": 1,
                    "frequency": 1.0,
                    "max_drawdown_pct_mean": 21.0,
                    "peak_failed_fraction_mean": 0.05,
                },
                {
                    "scenario_kind": "repeated",
                    "scenario_label": "a1_s2",
                    "amplitude_pct": 1.0,
                    "step": 2,
                    "frequency": 0.5,
                    "max_drawdown_pct_mean": 17.0,
                    "peak_failed_fraction_mean": 0.05,
                },
                {
                    "scenario_kind": "repeated",
                    "scenario_label": "a1_s5",
                    "amplitude_pct": 1.0,
                    "step": 5,
                    "frequency": 0.2,
                    "max_drawdown_pct_mean": 20.5,
                    "peak_failed_fraction_mean": 0.05,
                },
                {
                    "scenario_kind": "repeated",
                    "scenario_label": "a1_s10",
                    "amplitude_pct": 1.0,
                    "step": 10,
                    "frequency": 0.1,
                    "max_drawdown_pct_mean": 10.0,
                    "peak_failed_fraction_mean": 0.05,
                },
            ]
        )
        config = ResonanceConfig(
            repeated_amplitudes_pct=(1.0,),
            steps=(1, 2, 5, 10),
            benchmark_like_rule="drawdown_only",
            benchmark_like_tolerance_drawdown_pct=1.0,
        )

        critical_df = find_critical_frequency(summary_df, config)

        self.assertTrue(pd.isna(critical_df.loc[0, "critical_step"]))
        self.assertFalse(bool(critical_df.loc[0, "monotone_prefix"]))
        self.assertEqual(critical_df.loc[0, "islands"], "1;5")


if __name__ == "__main__":
    unittest.main()
