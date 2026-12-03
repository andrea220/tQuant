"""Equity total return swap and total return future: fair spread = minus the repo (closed form, one curve), gross
dividends hardly move it and net ones lower it by the tax on the yield, zero value at the fair spread, payer = -receiver,
a struck swap on its fixing, the future = the one-period swap undiscounted, AAD greeks vs bumps."""

import unittest
from datetime import date

import numpy as np
import tensorflow as tf

import tensorquant as tq
from tensorquant.markethandles.dividendcurve import DividendCurve
from tensorquant.markethandles.fixings import Fixings
from tensorquant.markethandles.marketenvironment import MarketEnvironment
from tensorquant.timehandles.daycounter import DayCounter, DayCounterConvention

EVAL_DATE = date(2026, 5, 15)
S0, R, Q = 100.0, 0.02, 0.01
A360 = DayCounter(DayCounterConvention.Actual360)
A365 = DayCounter(DayCounterConvention.Actual365)
QUARTERS = [date(2026, 8, 15), date(2026, 11, 15), date(2027, 2, 15), date(2027, 5, 15)]


def flat_curve(rate):
    return tq.RateCurve(EVAL_DATE, [0.5, 1.0, 2.0, 5.0], [rate] * 4, "LINEAR", DayCounterConvention.Actual365)


def market(dividends=None, repo=Q, fixings=None, euribor_spread=0.0):
    """EUR, flat ESTR at R and a 6M curve R + spread, one equity X: spot S0, repo, optional dividends / fixings."""
    m = {"IR:EUR:ESTR:SPOT": flat_curve(R), "IR:EUR:6M:SPOT": flat_curve(R + euribor_spread),
         "EQ:EUR:X:SPOT": S0, "EQ:EUR:X:REPO": repo}
    if dividends is not None:
        m["EQ:EUR:X:DIV"] = DividendCurve(EVAL_DATE, [d for d, _ in dividends], [a for _, a in dividends],
                                          tq.Currency.EUR)
    if fixings is not None:
        m["EQ:EUR:X:FIXINGS"] = Fixings(list(fixings), list(fixings.values()))
    return MarketEnvironment(market=m)


def trs(**kwargs):
    args = {"ccy": tq.Currency.EUR, "underlying": "X", "units": 10.0, "start_date": EVAL_DATE,
            "reset_dates": QUARTERS, "funding_curve": "ESTR"}
    args.update(kwargs)
    return tq.TotalReturnSwap(**args)


def price(product, mkt, autodiff=False):
    pricer = tq.PricerAssignment.create(product)
    pricer.price(product, mkt, autodiff=autodiff)
    return pricer


class TestTotalReturnSwap(unittest.TestCase):

    def setUp(self):
        tq.Settings.evaluation_date = EVAL_DATE

    def test_fair_spread_is_minus_the_repo(self):
        """One curve, no dividends: the legs telescope, equity - funding at zero margin =
        units S0 (exp(-q T) - 1), and the fair spread = that over the annuity sum F(t_{i-1}) tau_i P(t_i): about
        minus the repo."""
        mkt = market()
        p = trs()
        price(p, mkt)
        starts = [EVAL_DATE] + QUARTERS[:-1]
        P = lambda d: np.exp(-R * A365.year_fraction(EVAL_DATE, d))
        F = lambda d: S0 * np.exp(-Q * A365.year_fraction(EVAL_DATE, d)) / P(d)
        annuity = sum(F(s) * A360.year_fraction(s, e) * P(e) for s, e in zip(starts, QUARTERS))
        expected = 1e4 * S0 * (np.exp(-Q * A365.year_fraction(EVAL_DATE, QUARTERS[-1])) - 1.0) / annuity
        self.assertAlmostEqual(float(p.fair_spread), expected, places=8)
        self.assertAlmostEqual(float(p.fair_spread), -1e4 * Q * 360 / 365, delta=1.5)          # about -repo, ACT/360

    def test_zero_at_the_fair_spread_and_sides(self):
        mkt = market()
        p = trs()
        price(p, mkt)
        fair = float(p.fair_spread)
        at_fair = trs(funding_margin=fair)
        price(at_fair, mkt)
        self.assertAlmostEqual(float(at_fair.price), 0.0, delta=1e-9)
        receiver, payer = trs(funding_margin=-50.0), trs(funding_margin=-50.0, side=tq.SwapType.Payer)
        price(receiver, mkt), price(payer, mkt)
        self.assertAlmostEqual(float(payer.price), -float(receiver.price), delta=1e-12)
        self.assertAlmostEqual(float(receiver.price), 1e-4 * (fair + 50.0) * float(receiver.annuity), delta=1e-9)

    def test_dividends_gross_and_net(self):
        """Gross dividends (factor 1) paid at the end of their period hardly move the fair spread (the forward
        drops by them, the leg pays them back: within 1.5 bp, the repo accruing on a level that drops at the ex-dates
        while the notional of the period does not); net ones (0.85) pay 15% less of them, so the fair spread is lower by
        about 15% of the dividend yield (a net index: a lower spread than a gross one)."""
        divs = [(date(2026, 6, 20), 1.0), (date(2026, 9, 20), 1.0), (date(2027, 3, 20), 1.0)]
        mkt0, mkt1 = market(), market(dividends=divs)
        base, gross, net = trs(), trs(), trs(dividend_factor=0.85)
        price(base, mkt0), price(gross, mkt1), price(net, mkt1)
        self.assertAlmostEqual(float(gross.fair_spread), float(base.fair_spread), delta=1.5)
        yield_bp = 1e4 * 3.0 / S0                                                    # 3 a year on 100
        self.assertAlmostEqual(float(net.fair_spread) - float(gross.fair_spread), -0.15 * yield_bp, delta=1.0)

    def test_struck_swap_uses_its_fixing(self):
        """A swap started a month ago: the first period starts from its fixing; one more point of fixing changes the
        receiver's value by -units P(t_1) (1 + (L + m) tau_1)."""
        start = date(2026, 4, 15)
        resets = [date(2026, 7, 15), date(2026, 10, 15)]
        values = []
        for fixing in (98.0, 99.0):
            mkt = market(fixings={start: fixing})
            p = trs(start_date=start, reset_dates=resets, funding_margin=10.0)
            price(p, mkt)
            values.append(float(p.price))
        tau1 = A360.year_fraction(start, resets[0])
        rate = (np.exp(R * A365.year_fraction(EVAL_DATE, resets[0])) - 1.0) / A360.year_fraction(EVAL_DATE, resets[0])
        expected = -10.0 * np.exp(-R * A365.year_fraction(EVAL_DATE, resets[0])) * (1.0 + (rate + 1e-3) * tau1)
        self.assertAlmostEqual(values[1] - values[0], expected, delta=1e-9)
        with self.assertRaises(ValueError):                                         # no fixing: refused
            price(trs(start_date=start, reset_dates=resets), market())

    def test_validation(self):
        with self.assertRaises(ValueError):
            trs(reset_dates=[EVAL_DATE])
        with self.assertRaises(ValueError):
            trs(side="Payer")
        self.assertIsInstance(tq.PricerAssignment.create(trs()), tq.TotalReturnSwapPricer)

    def test_greeks_vs_bumps(self):
        """AAD delta, repo, dividend amounts and a pillar of the funding and discount curve = central bumps."""
        divs = [(date(2026, 6, 20), 1.0), (date(2026, 9, 20), 1.0)]
        mkt = market(dividends=divs, euribor_spread=0.002)
        p = trs(funding_curve="6M", funding_margin=-20.0, dividend_factor=0.85)
        pricer = price(p, mkt, autodiff=True)
        factors = mkt.risk_factors()
        keys = ["EQ:EUR:X:SPOT", "EQ:EUR:X:REPO", "EQ:EUR:X:DIV", "IR:EUR:6M:SPOT", "IR:EUR:ESTR:SPOT"]
        grads = pricer.tape.gradient(p.price, {k: factors[k] for k in keys})

        def bumped(var, h, index=None):
            base = var.numpy().copy()
            shift = np.zeros_like(base)
            if index is None:
                shift = shift + h
            else:
                shift[index] = h
            var.assign(base + shift)
            try:
                q = trs(funding_curve="6M", funding_margin=-20.0, dividend_factor=0.85)
                price(q, mkt)
                return float(q.price)
            finally:
                var.assign(base)

        for key in keys:
            for j, var in enumerate(factors[key]):
                if grads[key][j] is None:                       # not reached by the price
                    continue
                g = np.asarray(grads[key][j])
                index = None if g.ndim == 0 else int(np.argmax(np.abs(g)))
                aad = float(g) if index is None else float(g[index])
                if abs(aad) < 1e-12:
                    continue
                h = 1e-5
                fd = (bumped(var, h, index) - bumped(var, -h, index)) / (2 * h)
                self.assertAlmostEqual(aad / fd, 1.0, delta=1e-5, msg=f"{key}[{j}]")


class TestTotalReturnFuture(unittest.TestCase):

    def setUp(self):
        tq.Settings.evaluation_date = EVAL_DATE

    def test_fair_spread_closed_form(self):
        """No dividends: s* = (exp(-q T) - 1) / (P(T) tau_360), about minus the repo."""
        f = tq.TotalReturnFuture(tq.Currency.EUR, "X", date(2027, 3, 19))
        price(f, market())
        t, tau = A365.year_fraction(EVAL_DATE, f.expiry), A360.year_fraction(EVAL_DATE, f.expiry)
        expected = 1e4 * (np.exp(-Q * t) - 1.0) / (np.exp(-R * t) * tau)
        self.assertAlmostEqual(float(f.fair_spread), expected, places=8)

    def test_future_is_the_one_period_swap_undiscounted(self):
        """With ESTR funding and gross dividends: TRS(today -> T) = P(0, T) x TRF value, at any traded spread."""
        divs = [(date(2026, 6, 20), 1.2), (date(2026, 12, 20), 0.8)]
        mkt = market(dividends=divs)
        expiry = date(2027, 3, 19)
        f = tq.TotalReturnFuture(tq.Currency.EUR, "X", expiry, contracts=2.0, traded_spread=-60.0, multiplier=10.0)
        s = trs(units=20.0, reset_dates=[expiry], funding_margin=-60.0)
        price(f, mkt), price(s, mkt)
        df = np.exp(-R * A365.year_fraction(EVAL_DATE, expiry))
        self.assertAlmostEqual(float(s.price), df * float(f.price), delta=1e-9)
        self.assertAlmostEqual(float(s.fair_spread), float(f.fair_spread), delta=1e-9)

    def test_long_gains_when_the_repo_falls(self):
        """A long future traded at the fair spread gains when the repo falls (the spread it would pay rises); AAD
        sensitivity to the repo = bump."""
        mkt = market()
        f0 = tq.TotalReturnFuture(tq.Currency.EUR, "X", date(2027, 3, 19))
        price(f0, mkt)
        f = tq.TotalReturnFuture(tq.Currency.EUR, "X", date(2027, 3, 19), traded_spread=float(f0.fair_spread))
        pricer = price(f, mkt, autodiff=True)
        self.assertAlmostEqual(float(f.price), 0.0, delta=1e-9)
        repo = mkt.risk_factors()["EQ:EUR:X:REPO"][0]
        g = float(pricer.tape.gradient(f.price, repo))
        self.assertLess(g, 0.0)
        base = float(repo.numpy())
        vals = []
        for h in (1e-5, -1e-5):
            repo.assign(base + h)
            q = tq.TotalReturnFuture(tq.Currency.EUR, "X", date(2027, 3, 19), traded_spread=float(f0.fair_spread))
            price(q, mkt)
            vals.append(float(q.price))
        repo.assign(base)
        self.assertAlmostEqual(g / ((vals[0] - vals[1]) / 2e-5), 1.0, delta=1e-5)

    def test_expired(self):
        with self.assertRaises(ValueError):
            price(tq.TotalReturnFuture(tq.Currency.EUR, "X", EVAL_DATE), market())


if __name__ == "__main__":
    unittest.main()
