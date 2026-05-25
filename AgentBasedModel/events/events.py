from AgentBasedModel.simulator import Simulator
from AgentBasedModel.agents import Trader, Universalist, Fundamentalist, MarketMaker
from AgentBasedModel.utils.orders import Order
from itertools import chain


def _shift_book_prices(exchange, price_delta: float) -> None:
    for order in chain(*exchange.order_book.values()):
        order.price += round(price_delta, 1)


class Event:
    def __init__(self, it: int):
        self.it = it  # Activation it
        self.simulator = None

    def __repr__(self):
        return f'empty (it={self.it})'

    def call(self, it: int):
        if self.simulator is None:
            raise Exception('No simulator link found')
        if it != self.it:
            return True
        return False

    def link(self, simulator: Simulator):
        self.simulator = simulator
        return self


class FundamentalPriceShock(Event):
    def __init__(self, it: int, price_change: float):
        super().__init__(it)
        self.dp = price_change

    def __repr__(self):
        return f'fundamental price shock (it={self.it}, dp={self.dp})'

    def call(self, it: int):
        if super().call(it):
            return
        divs = self.simulator.exchange.dividend_book  # link to dividend book
        r = self.simulator.exchange.risk_free  # risk-free rate

        self.simulator.exchange.dividend_book = [div + self.dp * r for div in divs]


class MarketPriceShock(Event):
    def __init__(self, it: int, price_change: float):
        super().__init__(it)
        self.dp = round(price_change)

    def __repr__(self):
        return f'market price shock (it={self.it}, dp={self.dp})'

    def call(self, it: int):
        if super().call(it):
            return
        _shift_book_prices(self.simulator.exchange, self.dp)


class RelativeMarketPriceShock(Event):
    """Shift all resting orders by a percentage of the current midprice."""

    def __init__(self, it: int, pct_change: float):
        super().__init__(it)
        self.pct_change = float(pct_change)

    def __repr__(self):
        return f'relative market price shock (it={self.it}, pct={self.pct_change})'

    def call(self, it: int):
        if super().call(it):
            return
        try:
            midprice = self.simulator.exchange.price()
        except Exception:
            return
        _shift_book_prices(self.simulator.exchange, midprice * self.pct_change)


class LiquidityShock(Event):
    def __init__(self, it: int, volume_change: float):
        super().__init__(it)
        self.dv = round(volume_change)

    def __repr__(self):
        return f'liquidity shock (it={self.it}, dv={self.dv})'

    def call(self, it: int):
        if super().call(it):
            return
        exchange = self.simulator.exchange
        pseudo_trader = Trader(exchange, 1e6, int(1e4))
        if self.dv < 0:  # buy
            order = Order(exchange.order_book['ask'].last.price, abs(self.dv), 'bid', pseudo_trader)
        else:  # sell
            order = Order(exchange.order_book['bid'].last.price, abs(self.dv), 'ask', pseudo_trader)
        exchange.market_order(order)


class InformationShock(Event):
    def __init__(self, it, access: int):
        super().__init__(it)
        self.access = access

    def __repr__(self):
        return f'information shock (it={self.it}, access={self.access})'

    def call(self, it: int):
        if super().call(it):
            return
        for trader in self.simulator.traders:
            if type(trader) in (Universalist, Fundamentalist):
                trader.access = self.access


class MarketMakerIn(Event):
    def __init__(self, it, cash: float = 10**3, assets: int = 0, softlimit: int = 100):
        super().__init__(it)
        self.cash = cash
        self.assets = assets
        self.softlimit = softlimit

    def __repr__(self):
        return f'mm in (it={self.it}, softlimit={self.softlimit})'

    def call(self, it: int):
        if super().call(it):
            return

        maker = MarketMaker(self.simulator.exchange, self.cash, self.assets, self.softlimit)
        self.simulator.traders.append(maker)


class MarketMakerOut(Event):
    def __init__(self, it):
        super().__init__(it)

    def __repr__(self):
        return f'mm out (it={self.it})'

    def call(self, it: int):
        if super().call(it):
            return

        self.simulator.traders = [tr for tr in self.simulator.traders if type(tr) != MarketMaker]


class TransactionCost(Event):
    def __init__(self, it, cost):
        super().__init__(it)
        self.cost = cost

    def __repr__(self):
        return f'transaction cost (it={self.it}, cost={self.cost}%)'

    def call(self, it: int):
        if super().call(it):
            return

        self.simulator.exchange.transaction_cost = self.cost


# ---------------------------
# Cascading / multi-shock events (for term project: cascading shocks)
# ---------------------------

class MultiEvent(Event):
    """Event that can be triggered multiple times (schedule of iterations)."""

    def __init__(self, it_list):
        if not it_list:
            raise ValueError("it_list must be non-empty")
        self.its = sorted(set(int(x) for x in it_list))
        super().__init__(self.its[0])

    def __repr__(self):
        return f'multi-event (its={self.its})'

    def call(self, it: int):
        if self.simulator is None:
            raise Exception('No simulator link found')
        if it not in self.its:
            return
        self.apply(it)

    def apply(self, it: int):
        """Override in subclasses."""
        return


class CascadingMarketPriceShock(MultiEvent):
    """Applies a sequence of market price shocks at fixed (or user-defined) iterations.

    Parameters
    ----------
    start_it : int
        First iteration to apply shock.
    step : int
        Spacing between shocks.
    n_shocks : int
        Number of shocks.
    price_change : float
        Price shift (dp) applied to *each* shock.
    """

    def __init__(self, start_it: int, step: int, n_shocks: int, price_change: float):
        self.start_it = int(start_it)
        self.step = int(step)
        self.n_shocks = int(n_shocks)
        self.dp = round(price_change, 1)
        its = [self.start_it + k * self.step for k in range(self.n_shocks)]
        super().__init__(its)

    def __repr__(self):
        return f'cascading market price shock (start={self.start_it}, step={self.step}, n={self.n_shocks}, dp={self.dp})'

    def apply(self, it: int):
        # Same logic as MarketPriceShock, but repeated by schedule.
        _shift_book_prices(self.simulator.exchange, self.dp)


class RelativeCascadingMarketPriceShock(MultiEvent):
    """Repeated relative price shocks based on the current pre-shock midprice."""

    def __init__(self, start_it: int, step: int, n_shocks: int, pct_change: float):
        self.start_it = int(start_it)
        self.step = int(step)
        self.n_shocks = int(n_shocks)
        self.pct_change = float(pct_change)
        its = [self.start_it + k * self.step for k in range(self.n_shocks)]
        super().__init__(its)

    def __repr__(self):
        return (
            f'relative cascading market price shock '
            f'(start={self.start_it}, step={self.step}, n={self.n_shocks}, pct={self.pct_change})'
        )

    def apply(self, it: int):
        try:
            midprice = self.simulator.exchange.price()
        except Exception:
            return
        _shift_book_prices(self.simulator.exchange, midprice * self.pct_change)


class CascadingLiquidityShock(MultiEvent):
    """Applies a sequence of liquidity shocks (market order from pseudo-trader) at fixed iterations."""

    def __init__(self, start_it: int, step: int, n_shocks: int, volume_change: float):
        self.start_it = int(start_it)
        self.step = int(step)
        self.n_shocks = int(n_shocks)
        self.dv = round(volume_change)
        its = [self.start_it + k * self.step for k in range(self.n_shocks)]
        super().__init__(its)

    def __repr__(self):
        return f'cascading liquidity shock (start={self.start_it}, step={self.step}, n={self.n_shocks}, dv={self.dv})'

    def apply(self, it: int):
        exchange = self.simulator.exchange
        pseudo_trader = Trader(exchange, 1e6, int(1e4))
        if self.dv < 0:  # buy (take liquidity from ask side)
            order = Order(exchange.order_book['ask'].last.price, abs(self.dv), 'bid', pseudo_trader)
        else:  # sell (take liquidity from bid side)
            order = Order(exchange.order_book['bid'].last.price, abs(self.dv), 'ask', pseudo_trader)
        exchange.market_order(order)


class CascadingLocalCashShock(MultiEvent):
    """Localized exogenous shock: subtracts cash from traders in a 1D interval (center/width).

    This is a 'micro-shock' analogue aligned with the proposal: it affects only a contiguous group
    of traders with positions around `center_pos` with interval width `width`.
    """

    def __init__(self, start_it: int, step: int, n_shocks: int,
                 center_pos: int, width: int, cash_change: float):
        self.start_it = int(start_it)
        self.step = int(step)
        self.n_shocks = int(n_shocks)
        self.center_pos = int(center_pos)
        self.width = int(width)
        self.dc = float(cash_change)
        its = [self.start_it + k * self.step for k in range(self.n_shocks)]
        super().__init__(its)

    def __repr__(self):
        return f'cascading local cash shock (start={self.start_it}, step={self.step}, n={self.n_shocks}, center={self.center_pos}, w={self.width}, dc={self.dc})'

    def apply(self, it: int):
        if not hasattr(self.simulator, 'position_index'):
            return
        half = self.width // 2
        lo = self.center_pos - half
        hi = self.center_pos + half
        for pos in range(lo, hi + 1):
            tr = self.simulator.position_index.get(pos)
            if tr is None:
                continue
            tr.cash += self.dc  # dc can be negative -> loss
