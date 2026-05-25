import unittest

from AgentBasedModel import ExchangeAgent, Simulator
from AgentBasedModel.utils import Order, OrderList


def make_book(order_type, levels):
    book = OrderList(order_type)
    for price, qty in levels:
        book.append(Order(price, qty, order_type))
    return book


class LiquidityMetricsTest(unittest.TestCase):
    def make_exchange(self):
        exchange = ExchangeAgent(volume=0)
        exchange.order_book['bid'] = make_book('bid', [(99, 4), (98, 6)])
        exchange.order_book['ask'] = make_book('ask', [(101, 5), (102, 4)])
        return exchange

    def test_exchange_computes_book_volume_and_fixed_volume_spread(self):
        exchange = self.make_exchange()

        self.assertEqual(exchange.book_volume(), {'bid': 10, 'ask': 9})

        fixed = exchange.fixed_volume_spread(7)
        self.assertAlmostEqual(fixed['bid'], (99 * 4 + 98 * 3) / 7)
        self.assertAlmostEqual(fixed['ask'], (101 * 5 + 102 * 2) / 7)
        self.assertAlmostEqual(fixed['spread'], ((101 * 5 + 102 * 2) - (99 * 4 + 98 * 3)) / 7)

    def test_fixed_volume_spread_is_none_when_book_depth_is_insufficient(self):
        exchange = self.make_exchange()

        fixed = exchange.fixed_volume_spread(10)

        self.assertAlmostEqual(fixed['bid'], (99 * 4 + 98 * 6) / 10)
        self.assertIsNone(fixed['ask'])
        self.assertIsNone(fixed['spread'])

    def test_simulator_capture_persists_new_liquidity_metrics(self):
        exchange = self.make_exchange()
        sim = Simulator(exchange=exchange, traders=[], events=[], liquidity_volume=7)

        sim.simulate(1, silent=True)

        self.assertEqual(sim.info.spreads[-1], {'bid': 99, 'ask': 101})
        self.assertEqual(sim.info.spread_sizes[-1], 2)
        self.assertEqual(sim.info.book_volumes[-1], {'bid': 10, 'ask': 9})
        self.assertEqual(sim.info.fixed_volume_spreads[-1]['volume'], 7)
        self.assertAlmostEqual(sim.info.fixed_volume_spreads[-1]['spread'], 19 / 7)
        self.assertEqual(sim.info.orders[-1]['volume'], {'bid': 10, 'ask': 9})
        self.assertEqual(sim.info.orders[-1]['spread']['absolute'], 2)

    def test_exchange_price_falls_back_to_last_known_midprice_when_book_is_empty(self):
        exchange = self.make_exchange()

        self.assertEqual(exchange.price(), 100.0)

        exchange.order_book['bid'] = make_book('bid', [])
        exchange.order_book['ask'] = make_book('ask', [])

        self.assertEqual(exchange.price(), 100.0)


if __name__ == '__main__':
    unittest.main()
