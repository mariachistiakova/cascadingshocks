from AgentBasedModel.agents import ExchangeAgent, Universalist, Chartist, Fundamentalist
from AgentBasedModel.utils.math import mean, std, difference, rolling
import random
try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, **kwargs):
        return iterable


class Simulator:
    """
    Simulator is responsible for launching agents' actions and executing scenarios
    """
    def __init__(self, exchange: ExchangeAgent = None, traders: list = None, events: list = None,
                 cascade_layer: bool = False,
                 interaction_radius: int = 0,
                 threshold_mu: float = 0.20,
                 threshold_sigma: float = 0.05,
                 threshold_min: float = 0.05,
                 threshold_max: float = 0.80,
                 contagion_beta: float = 0.0,
                 enable_liquidation: bool = True,
                 boundary: str = 'open',
                 liquidity_volume: float = 1000):
        self.exchange = exchange
        self.events = [event.link(self) for event in events] if events else None  # link all events to simulator
        self.traders = traders
        self.liquidity_volume = float(liquidity_volume)
        self.info = SimulatorInfo(
            self.exchange,
            self.traders,
            liquidity_volume=self.liquidity_volume,
        )  # links to existing objects

        # Cascading layer (1D positions + local contagion via thresholds)
        self.cascade_layer = cascade_layer
        self.interaction_radius = int(interaction_radius)
        self.threshold_mu = float(threshold_mu)
        self.threshold_sigma = float(threshold_sigma)
        self.threshold_min = float(threshold_min)
        self.threshold_max = float(threshold_max)
        self.contagion_beta = float(contagion_beta)
        self.enable_liquidation = bool(enable_liquidation)
        self.boundary = str(boundary)
        self.position_index = {}

        if self.cascade_layer:
            self._init_cascade_layer()


    # ---------- Cascading layer helpers ----------

    def _init_cascade_layer(self):
        """Assign 1D positions, thresholds, neighbor lists, and initialize stress/failure state."""
        if self.traders is None:
            return
        # Assign positions (0..N-1) if not provided
        for pos, tr in enumerate(self.traders):
            if not hasattr(tr, 'position') or getattr(tr, 'position') is None:
                tr.position = pos
            # Base threshold (drawdown / stress tolerance)
            if not hasattr(tr, 'threshold') or getattr(tr, 'threshold') is None:
                # Truncated normal
                th = random.gauss(self.threshold_mu, self.threshold_sigma)
                th = max(self.threshold_min, min(self.threshold_max, th))
                tr.threshold = th
            tr.effective_threshold = tr.threshold
            tr.failed = False
            tr.fail_it = None
            tr.stress = 0.0
            # Store initial equity (for drawdown-based stress)
            try:
                tr.initial_equity = tr.equity()
            except Exception:
                tr.initial_equity = tr.cash
            # Index for localized shocks
            self.position_index[int(tr.position)] = tr

        # Build neighbor lists
        self._build_neighbors()

    def _build_neighbors(self):
        if not self.traders:
            return
        N = len(self.traders)
        R = max(0, int(self.interaction_radius))
        for tr in self.traders:
            pos = int(getattr(tr, 'position', 0))
            neigh = []
            if R == 0:
                tr.neighbors = neigh
                continue
            for d in range(1, R + 1):
                left = pos - d
                right = pos + d
                if self.boundary == 'periodic':
                    left %= N
                    right %= N
                if 0 <= left < N:
                    neigh.append(self.position_index[left])
                if 0 <= right < N:
                    neigh.append(self.position_index[right])
            tr.neighbors = neigh

    @staticmethod
    def _relative_drawdown(initial_equity: float, equity: float) -> float:
        if initial_equity is None or initial_equity == 0:
            return 0.0
        return max(0.0, (initial_equity - equity) / initial_equity)

    def _local_failed_fraction(self, tr) -> float:
        neigh = getattr(tr, 'neighbors', [])
        if not neigh:
            return 0.0
        return sum(1 for n in neigh if getattr(n, 'failed', False)) / len(neigh)

    def _close_position(self, tr):
        """Forced liquidation / position closing (market order) for a failed agent."""
        # Cancel outstanding orders (best-effort)
        if hasattr(tr, 'orders') and tr.orders:
            for o in tr.orders[:]:
                try:
                    tr._cancel_order(o)
                except Exception:
                    pass
        # Close inventory via market order
        try:
            if tr.assets > 0:
                tr._sell_market(abs(tr.assets))
            elif tr.assets < 0:
                tr._buy_market(abs(tr.assets))
        except Exception:
            pass

    def _cascade_update(self, it: int, max_rounds: int = 10):
        """Iteratively apply threshold-based failures until no new failures occur."""
        if not self.cascade_layer:
            return

        for _ in range(max_rounds):
            # Current price (mid)
            try:
                price = self.exchange.price()
            except Exception:
                price = None

            to_fail = []
            for tr in self.traders:
                if getattr(tr, 'failed', False):
                    continue

                eq = tr.equity() if price is None else (tr.cash + tr.assets * price)
                tr.stress = self._relative_drawdown(getattr(tr, 'initial_equity', eq), eq)

                frac_failed = self._local_failed_fraction(tr)
                tr.effective_threshold = max(self.threshold_min, tr.threshold * (1.0 - self.contagion_beta * frac_failed))

                if tr.stress >= tr.effective_threshold:
                    to_fail.append(tr)

            if not to_fail:
                break

            for tr in to_fail:
                tr.failed = True
                tr.fail_it = it
                if self.enable_liquidation:
                    self._close_position(tr)
        return


    def _payments(self):
        for trader in self.traders:
            # Dividend payments
            trader.cash += trader.assets * self.exchange.dividend()  # allow negative dividends
            # Interest payment
            trader.cash += trader.cash * self.exchange.risk_free  # allow risk-free loan

    def simulate(self, n_iter: int, silent=False) -> object:
        for it in tqdm(range(n_iter), desc='Simulation', disable=silent):
            # Call scenario
            if self.events:
                for event in self.events:
                    event.call(it)

            # Capture current info
            self.info.capture()

            # Change behaviour
            for trader in self.traders:
                if type(trader) == Universalist:
                    trader.change_strategy(self.info)
                elif type(trader) == Chartist:
                    trader.change_sentiment(self.info)

            # Call Traders
            random.shuffle(self.traders)
            for trader in self.traders:
                if getattr(trader, 'failed', False):
                    continue
                trader.call()

            # Payments and dividends
            self._payments()  # pay dividends
            self.exchange.generate_dividend()  # generate next dividends

            # Cascading layer: update stress/failures after trades & payments
            if self.cascade_layer:
                self._cascade_update(it)

        return self


class SimulatorInfo:
    """
    SimulatorInfo is responsible for capturing data during simulating
    """

    def __init__(self, exchange: ExchangeAgent = None, traders: list = None, liquidity_volume: float = 1000):
        self.exchange = exchange
        self.traders = {t.id: t for t in traders}
        self.liquidity_volume = float(liquidity_volume)
        if self.liquidity_volume <= 0:
            raise ValueError('liquidity_volume must be positive')

        # Market Statistics
        self.prices = list()  # price at the end of iteration
        self.spreads = list()  # bid-ask spreads
        self.spread_sizes = list()  # absolute bid-ask spread size
        self.dividends = list()  # dividend paid at each iteration
        self.orders = list()  # order book statistics
        self.book_volumes = list()  # resting volume on each side of the book
        self.fixed_volume_spreads = list()  # executable spread for a fixed volume

        # Agent statistics
        self.equities = list()  # agent: equity
        self.cash = list()  # agent: cash
        self.assets = list()  # agent: number of assets
        self.types = list()  # agent: current type
        self.sentiments = list()  # agent: current sentiment
        self.returns = [{tr_id: 0 for tr_id in self.traders.keys()}]  # agent: iteration return

        # Cascading layer statistics (optional)
        self.stresses = list()  # agent: stress (drawdown)
        self.failed = list()  # agent: failure state
        self.effective_thresholds = list()  # agent: dynamic threshold

        """
        # Market Statistics
        self.prices = list()  # price at the end of iteration
        self.spreads = list()  # bid-ask spreads
        self.spread_sizes = list()  # bid-ask spread sizes
        self.dividends = list()
        self.orders_quantities = list()  # list -> (bid, ask)
        self.orders_volumes = list()  # list -> (bid, ask) -> (sum, mean, q1, q3, std)
        self.orders_prices = list()  # list -> (bid, ask) -> (mean, q1, q3, std)

        # Agent Statistics
        self.equity = list()  # sum of equity of agents
        self.cash = list()  # sum of cash of agents
        self.assets_qty = list()  # sum of number of assets of agents
        self.assets_value = list()  # sum of value of assets of agents
        """

    def capture(self):
        """
        Method called at the end of each iteration to capture basic info on simulation.

        **Attributes:**

        *Market Statistics*

        - :class:`list[float]` **prices** --> stock prices on each iteration
        - :class:`list[dict]` **spreads** --> order book spreads on each iteration
        - :class:`list[float]` **spread_sizes** --> bid-ask spread sizes on each iteration
        - :class:`list[float]` **dividends** --> dividend paid on each iteration
        - :class:`list[dict[dict]]` **orders** --> order book price, volume, quantity stats on each iteration
        - :class:`list[dict]` **book_volumes** --> total resting volume on bid/ask on each iteration
        - :class:`list[dict]` **fixed_volume_spreads** --> executable spread stats for `liquidity_volume`

        *Traders Statistics*

        - :class:`list[dict]` **equities** --> each agent's equity on each iteration
        - :class:`list[dict]` **cash** --> each agent's cash on each iteration
        - :class:`list[dict]` **assets** --> each agent's number of stocks on each iteration
        - :class:`list[dict]` **types** --> each agent's type on each iteration
        """
        # Market Statistics
        spread = self.exchange.spread()
        spread_size = None if spread is None else spread['ask'] - spread['bid']
        book_volume = self.exchange.book_volume()
        fixed_volume_spread = self.exchange.fixed_volume_spread(self.liquidity_volume)

        self.prices.append(self.exchange.price())
        self.spreads.append(spread)
        self.spread_sizes.append(spread_size)
        self.dividends.append(self.exchange.dividend())
        self.book_volumes.append(book_volume)
        self.fixed_volume_spreads.append(fixed_volume_spread)
        self.orders.append({
            'quantity': {'bid': len(self.exchange.order_book['bid']), 'ask': len(self.exchange.order_book['ask'])},
            'volume': book_volume,
            'spread': {
                'bid': None if spread is None else spread['bid'],
                'ask': None if spread is None else spread['ask'],
                'absolute': spread_size,
                'fixed_volume': fixed_volume_spread,
            },
            # 'price mean': {
            #     'bid': mean([order.price for order in self.exchange.order_book['bid']]),
            #     'ask': mean([order.price for order in self.exchange.order_book['ask']])},
            # 'price std': {
            #     'bid': std([order.price for order in self.exchange.order_book['bid']]),
            #     'ask': std([order.price for order in self.exchange.order_book['ask']])},
            # 'volume sum': {
            #     'bid': sum([order.qty for order in self.exchange.order_book['bid']]),
            #     'ask': sum([order.qty for order in self.exchange.order_book['ask']])},
            # 'volume mean': {
            #     'bid': mean([order.qty for order in self.exchange.order_book['bid']]),
            #     'ask': mean([order.qty for order in self.exchange.order_book['ask']])},
            # 'volume std': {
            #     'bid': std([order.qty for order in self.exchange.order_book['bid']]),
            #     'ask': std([order.qty for order in self.exchange.order_book['ask']])}
        })

        # Trader Statistics
        self.equities.append({t_id: t.equity() for t_id, t in self.traders.items()})
        self.cash.append({t_id: t.cash for t_id, t in self.traders.items()})
        self.assets.append({t_id: t.assets for t_id, t in self.traders.items()})
        self.types.append({t_id: t.type for t_id, t in self.traders.items()})
        self.sentiments.append({t_id: t.sentiment for t_id, t in self.traders.items() if t.type == 'Chartist'})
        self.stresses.append({t_id: getattr(t, 'stress', 0.0) for t_id, t in self.traders.items()})
        self.failed.append({t_id: getattr(t, 'failed', False) for t_id, t in self.traders.items()})
        self.effective_thresholds.append({t_id: getattr(t, 'effective_threshold', getattr(t, 'threshold', None))
                                         for t_id, t in self.traders.items()})
        self.returns.append({tr_id: (self.equities[-1][tr_id] - self.equities[-2][tr_id]) / self.equities[-2][tr_id]
                             for tr_id in self.traders.keys()}) if len(self.equities) > 1 else None

    def fundamental_value(self, access: int = 1) -> list:
        divs = self.dividends.copy()
        n = len(divs)  # number of iterations
        divs.extend(self.exchange.dividend(access)[1:access])  # add not recorded future divs
        r = self.exchange.risk_free

        return [Fundamentalist.evaluate(divs[i:i+access], r) for i in range(n)]

    def stock_returns(self, roll: int = None) -> list or float:
        p = self.prices
        div = self.dividends
        r = [(p[i+1] - p[i]) / p[i] + div[i] / p[i] for i in range(len(p) - 1)]
        return rolling(r, roll) if roll else mean(r)

    def abnormal_returns(self, roll: int = None) -> list:
        rf = self.exchange.risk_free
        r = [r - rf for r in self.stock_returns()]
        return rolling(r, roll) if roll else r

    def return_volatility(self, window: int = None) -> list or float:
        if window is None:
            return std(self.stock_returns())
        n = len(self.stock_returns(1))
        return [std(self.stock_returns(1)[i:i+window]) for i in range(n - window)]

    def price_volatility(self, window: int = None) -> list or float:
        if window is None:
            return std(self.prices)
        return [std(self.prices[i:i+window]) for i in range(len(self.prices) - window)]

    def liquidity(self, roll: int = None) -> list or float:
        n = len(self.prices)
        spreads = self.spread_sizes
        prices = self.prices
        liq = [spreads[i] / prices[i] for i in range(n)]
        return rolling(liq, roll) if roll else mean(liq)
