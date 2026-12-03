"""Equity total return swap and total return future (index TRS / Eurex TRF)."""

import datetime
from typing import List, Optional, Sequence

from .product import Product
from ..markethandles.utils import Currency, SwapType
from ..timehandles.daycounter import DayCounter, DayCounterConvention

__all__ = ["TotalReturnSwap", "TotalReturnFuture"]


class TotalReturnSwap(Product):
    """Equity total return swap on a fixed number of units of an underlying (index "baskets").

    Periods from ``start_date`` to each date of ``reset_dates`` (the last one is the maturity). Over period ``i``
    (``t_{i-1}`` to ``t_i``), paid at ``payment_dates[i]``:

    - equity leg: ``units (S_i - S_{i-1} + dividend_factor sum D)``, the dividends with ex-date in the period
      (``dividend_factor`` 1: gross, e.g. 0.85: net of a 15% withholding tax);
    - funding leg: ``units S_{i-1} (L_i + funding_margin) tau_i``, ``L_i`` the rate of the funding curve over the
      period, ``tau_i`` its year fraction (``funding_day_count``, ACT/360 by default).

    The notional ``units S_{i-1}`` resets to the level of the underlying at each period (fixed units, as the index
    TRS of the market).

    Sides: ``SwapType.Receiver`` receives the total return and pays the funding (the buyer, the default),
    ``SwapType.Payer`` the other way.

    Args:
        ccy: Currency of the underlying and of the payments.
        underlying: Ticker of the underlying.
        units: Number of units (index baskets): the notional is ``units`` times the level.
        start_date: Start of the first period (the trade's effective date).
        reset_dates: Ends of the periods, ascending (the last one is the maturity).
        payment_dates: Payment date of each period (default: its end).
        funding_curve: Ticker of the curve of the funding rate in ``ccy`` (``"ESTR"``, ``"6M"``).
        funding_margin: Spread over the funding rate, basis points.
        funding_day_count: Day count of the funding periods (ACT/360 by default).
        dividend_factor: Share of the dividends paid by the equity leg (1: gross).
        side: :class:`SwapType` (Receiver: receives the total return).
        initial_level: Level of the underlying at ``start_date`` when the swap is already struck (default: the
            fixing of the market on that date, or the spot when it is today).
        fixings: ``{date: level}`` of the underlying on past reset dates (default: the market's fixings).

    Raises:
        ValueError: If the reset dates are not after the start and ascending, the payment dates do not match them,
            or ``side`` is not a :class:`SwapType`.
    """

    def __init__(self, ccy: Currency, underlying: str, units: float, start_date: datetime.date,
                 reset_dates: Sequence[datetime.date], payment_dates: Optional[Sequence[datetime.date]] = None,
                 funding_curve: str = "ESTR", funding_margin: float = 0.0,
                 funding_day_count: Optional[DayCounter] = None, dividend_factor: float = 1.0,
                 side: SwapType = SwapType.Receiver, initial_level: Optional[float] = None,
                 fixings: Optional[dict] = None) -> None:
        ends = list(reset_dates)
        if not ends or ends[0] <= start_date or any(b <= a for a, b in zip(ends, ends[1:])):
            raise ValueError("reset dates must be ascending and after the start date")
        pays = list(payment_dates) if payment_dates is not None else list(ends)
        if len(pays) != len(ends) or any(p < e for p, e in zip(pays, ends)):
            raise ValueError("one payment date per period, on or after its end")
        if not isinstance(side, SwapType):
            raise ValueError(f"side must be a SwapType (Receiver: receives the total return), got {side!r}")
        super().__init__(ccy=ccy, start_date=start_date, end_date=ends[-1])
        self.underlying = underlying
        self.units = float(units)
        self.funding_curve = str(funding_curve)
        self.funding_margin = float(funding_margin)
        self.funding_day_count = funding_day_count or DayCounter(DayCounterConvention.Actual360)
        self.dividend_factor = float(dividend_factor)
        self.side = side
        self.initial_level = None if initial_level is None else float(initial_level)
        self.fixings = dict(fixings) if fixings else {}
        self.period_starts: List[datetime.date] = [start_date] + ends[:-1]
        self.period_ends: List[datetime.date] = ends
        self.payment_dates: List[datetime.date] = pays
        self.accruals: List[float] = [self.funding_day_count.year_fraction(s, e)
                                      for s, e in zip(self.period_starts, self.period_ends)]

    @property
    def side_sign(self) -> float:
        """+1 for the receiver of the total return, -1 for the payer."""
        return 1.0 if self.side == SwapType.Receiver else -1.0


class TotalReturnFuture(Product):
    """Index total return future (Eurex TRF): one period from the trade to the expiry, the total return of the index
    (price plus gross distributions) against the overnight rate compounded (``funding_curve``, ESTR for EUR) plus the
    traded spread; daily margined, so its value is not discounted.

    A long position (``contracts > 0``) receives the total return and pays the funding and the spread. The future is
    quoted by its spread (basis points a year, ACT/360): the position traded at ``traded_spread`` is worth
    ``contracts multiplier S tau (s* - traded_spread)`` on the remaining period, ``s*`` the fair spread of the market.

    Args:
        ccy: Currency of the index.
        underlying: Ticker of the index.
        expiry: Expiry of the future (its final settlement).
        contracts: Number of contracts, negative for a short position.
        traded_spread: Spread the position was traded at, basis points.
        multiplier: Currency per index point of one contract (10 for the EURO STOXX 50 TRF).
        funding_curve: Ticker of the overnight curve of the funding (``"ESTR"``).
        trade_date: Date of the trade (default: the expiry is reached from the evaluation date).
        dividend_factor: Share of the dividends in the total return (1: gross, as the Eurex distribution index).
    """

    def __init__(self, ccy: Currency, underlying: str, expiry: datetime.date, contracts: float = 1.0,
                 traded_spread: float = 0.0, multiplier: float = 10.0, funding_curve: str = "ESTR",
                 trade_date: Optional[datetime.date] = None, dividend_factor: float = 1.0) -> None:
        super().__init__(ccy=ccy, start_date=trade_date or expiry, end_date=expiry)
        self.underlying = underlying
        self.expiry = expiry
        self.contracts = float(contracts)
        self.traded_spread = float(traded_spread)
        self.multiplier = float(multiplier)
        self.funding_curve = str(funding_curve)
        self.dividend_factor = float(dividend_factor)
        self.funding_day_count = DayCounter(DayCounterConvention.Actual360)
