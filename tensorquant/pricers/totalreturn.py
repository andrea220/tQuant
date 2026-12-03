"""Pricers of the equity total return swap and total return future: deterministic (rates and carry from the market,
payoffs linear in the underlying), differentiable w.r.t. the spot, the dividends, the repo and the curves."""

from datetime import date

import tensorflow as tf

from .pricer import Pricer
from ..instruments.totalreturn import TotalReturnFuture, TotalReturnSwap
from ..markethandles.marketenvironment import MarketEnvironment
from ..numericalhandles.dtypes import DTYPE
from ..timehandles.utils import Settings

__all__ = ["TotalReturnSwapPricer", "TotalReturnFuturePricer"]


def _discount(curve, d: date) -> tf.Tensor:
    return tf.cast(curve.discount(d), DTYPE)


def _known_level(product, market_env, eq, d: date, eval_date: date) -> tf.Tensor:
    """Level of the underlying fixed on *d* (on or before the evaluation date): the trade's fixing, the initial
    level on the start date, the market's fixing, or the spot on the evaluation date."""
    if d in getattr(product, "fixings", {}):
        return tf.constant(float(product.fixings[d]), DTYPE)
    if d == product.start_date and getattr(product, "initial_level", None) is not None:
        return tf.constant(float(product.initial_level), DTYPE)
    fixings = market_env.get_eq_fixings(eq.ticker, eq.currency)
    if fixings is not None and fixings.get(d) is not None:
        return tf.constant(float(fixings.get(d)), DTYPE)
    if d == eval_date:
        return tf.cast(eq.spot, DTYPE)
    return tf.constant(market_env.get_eq_fixing(eq.ticker, d, eq.currency), DTYPE)      # raises: no fixing


def _dividends(eq, start: date, end: date, factor: float, level_start, level_end, years: float) -> tf.Tensor:
    """Dividends of the period ``(start, end]`` paid by the equity leg (undiscounted, at the end of the period):
    the discrete amounts with ex-date in it, or the continuous yield on the average level of the period."""
    if eq.dividends is not None:
        amounts = eq.dividends.variables[0]
        index = [k for k, ex in enumerate(eq.dividends.ex_dates) if start < ex <= end]
        if not index:
            return tf.constant(0.0, DTYPE)
        return factor * tf.reduce_sum(tf.gather(tf.cast(amounts, DTYPE), index))
    if eq.div_yield is not None:
        return factor * tf.cast(eq.div_yield, DTYPE) * years * 0.5 * (level_start + level_end)
    return tf.constant(0.0, DTYPE)


class TotalReturnSwapPricer(Pricer):
    """:class:`TotalReturnSwap` at the market forwards.

    Period ``i`` (``t_{i-1}`` to ``t_i``, paid at ``p_i``), rates deterministic: the value at 0 of ``S_{t}`` paid at
    ``p_i`` is ``F(t) P(0, p_i)`` (the fixing when ``t`` is past), so

    - equity leg: ``units P(0, p_i) (F(t_i) - F(t_{i-1}) + dividend_factor sum D)``;
    - funding leg: ``units F(t_{i-1}) (L_i + margin) tau_i P(0, p_i)``, ``L_i`` the forward of the funding curve
      over the period (from the evaluation date for the current period: no rate fixings in the market yet).

    Discounted on the currency's default curve. After pricing: ``product.equity_leg_pv``, ``product.funding_leg_pv``
    (the receiver's legs, currency), ``product.fair_spread`` (bp: the margin that makes the swap worth zero) and
    ``product.annuity`` (value of 1 of margin a year, per unit of spread). Periods paid before the evaluation date are
    settled.
    """

    def calculate_price(self, product: TotalReturnSwap, market_env: MarketEnvironment) -> tf.Tensor:
        if not isinstance(product, TotalReturnSwap):
            raise TypeError("TotalReturnSwapPricer prices a TotalReturnSwap")
        eval_date = Settings.evaluation_date
        eq = market_env.get_equity(product.underlying, ccy=product.ccy)
        discount = market_env.get_ir_curve(product.ccy)
        projection = market_env.get_ir_curve(product.ccy, ticker=product.funding_curve)
        dc = product.funding_day_count
        units = product.units

        def level(d: date) -> tf.Tensor:                 # value of S_d paid with the period: fixing or forward
            return _known_level(product, market_env, eq, d, eval_date) if d <= eval_date else tf.cast(eq.forward(d), DTYPE)

        equity = funding_float = annuity = tf.constant(0.0, DTYPE)
        for start, end, pay, tau in zip(product.period_starts, product.period_ends, product.payment_dates,
                                        product.accruals):
            if pay < eval_date:
                continue
            df = _discount(discount, pay)
            s0, s1 = level(start), level(end)
            divs = _dividends(eq, start, end, product.dividend_factor, s0, s1, eq.year_fraction(end) - eq.year_fraction(start))
            first = start if start >= eval_date or end <= eval_date else eval_date
            tau_fwd = dc.year_fraction(first, end)
            rate = ((_discount(projection, first) / _discount(projection, end) - 1.0) / tau_fwd
                    if tau_fwd > 0 else tf.constant(0.0, DTYPE))
            equity = equity + units * df * (s1 - s0 + divs)
            funding_float = funding_float + units * s0 * rate * tau * df
            annuity = annuity + units * s0 * tau * df
        margin = product.funding_margin / 1e4
        funding = funding_float + margin * annuity
        product.equity_leg_pv = equity
        product.funding_leg_pv = funding
        product.annuity = annuity
        product.fair_spread = 1e4 * (equity - funding_float) / annuity if float(annuity) != 0.0 else tf.constant(0.0, DTYPE)
        return product.side_sign * (equity - funding)


class TotalReturnFuturePricer(Pricer):
    """:class:`TotalReturnFuture` at the market forward: the one-period total return to the expiry,
    ``F(T) + dividend_factor sum D - S (1 + L tau)`` with ``L`` the overnight rate compounded to the expiry
    (``(1 / P_ON(T) - 1) / tau``, ``tau`` ACT/360), gives the fair spread
    ``s* = (F(T) + sum D - S (1 + L tau)) / (S tau)`` (minus the implied repo, simple ACT/360). The position traded at
    ``s`` is worth ``contracts multiplier S tau (s* - s)``, not discounted (daily margining). After pricing:
    ``product.fair_spread`` (bp), ``product.notional`` (``contracts multiplier S``)."""

    def calculate_price(self, product: TotalReturnFuture, market_env: MarketEnvironment) -> tf.Tensor:
        if not isinstance(product, TotalReturnFuture):
            raise TypeError("TotalReturnFuturePricer prices a TotalReturnFuture")
        eval_date = Settings.evaluation_date
        if product.expiry <= eval_date:
            raise ValueError(f"the future expired on {product.expiry}")
        eq = market_env.get_equity(product.underlying, ccy=product.ccy)
        overnight = market_env.get_ir_curve(product.ccy, ticker=product.funding_curve)
        spot = tf.cast(eq.spot, DTYPE)
        forward = tf.cast(eq.forward(product.expiry), DTYPE)
        tau = product.funding_day_count.year_fraction(eval_date, product.expiry)
        growth = 1.0 / _discount(overnight, product.expiry)               # 1 + L tau
        divs = _dividends(eq, eval_date, product.expiry, product.dividend_factor, spot, forward,
                          eq.year_fraction(product.expiry))
        fair = (forward + divs - spot * growth) / (spot * tau)
        product.fair_spread = 1e4 * fair
        product.notional = product.contracts * product.multiplier * spot
        return product.notional * tau * (fair - product.traded_spread / 1e4)
