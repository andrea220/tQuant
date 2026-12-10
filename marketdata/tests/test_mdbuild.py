"""mdbuild with an in-memory source (no Bloomberg): universe parsing, incremental history, correlations, snapshot
tables in the ``MarketEnvironment.from_folder`` layout. Run from ``marketdata``: ``python -m unittest discover -s tests``."""

import json
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mdbuild.history import (correlations, equity_fixings, historical_fx_vols, nearest_correlation, read_history,  # noqa: E402
                            rolling_correlations,
                             update_history)
from mdbuild.options import chain_overrides, detect_roots, parse_chain                  # noqa: E402
from mdbuild.snapshot import build_tables, curve_quotes, dividend_futures, run             # noqa: E402
from mdbuild.universe import (Curve, convert_universe, instrument, load_curves, load_dividend_futures,  # noqa: E402
                              load_implied_spot,
                              load_option_roots, load_universe, parse, read_entries, write_entries)

TODAY = date(2026, 11, 12)
FIELDS = {"price": "PX_LAST", "currency": "CRNCY", "name": "NAME", "last_update": "LAST_UPDATE_DT",
          "dividends": "BDVD_ALL_PROJECTIONS", "declared_dividends": "DVD_HIST_ALL",
          "curve_rates": "CURVE_TENOR_RATES"}
TICKERS = ["AAA IM Equity", "BBB US Equity", "EURUSD Curncy", "ESTRON Index"]
TARGET = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, -0.2], [0.3, -0.2, 1.0]])


class FakeSource:
    """Business-day prices from correlated log returns (TARGET), fixed reference data and dividends; records the
    history requests."""

    def __init__(self):
        dates = pd.bdate_range("2014-01-01", TODAY.isoformat())
        rng = np.random.default_rng(0)
        returns = rng.standard_normal((len(dates), 3)) @ np.linalg.cholesky(TARGET).T * 0.01
        prices = np.exp(np.cumsum(returns, axis=0)) * np.array([20.0, 300.0, 1.1])
        self.prices = {t: pd.Series(prices[:, k], index=dates) for k, t in enumerate(TICKERS[:3])}
        self.calls = []

    def reference(self, tickers, fields):
        data = {"AAA IM Equity": [25.4, "EUR", "AAA SPA", "2026-11-12"],
                "BBB US Equity": [355.6, "USD", "BBB INC", "2026-11-12"],
                "EURUSD Curncy": [1.1092, "USD", "EUR-USD X-RATE", "2026-11-12"],
                "ESTRON Index": [2.439, "EUR", "ESTR", "2026-11-11"]}
        return pd.DataFrame({t: data[t] for t in tickers}, index=fields).T

    def bulk(self, ticker, field):
        if field == "CURVE_TENOR_RATES":
            members = {"YCSW0514 Index": [("1W", "EESWE1Z BGN Curncy", 2.445), ("1Y", "EESWE1 BGN Curncy", 2.912),
                                          ("10Y", "EESWE10 BGN Curncy", 3.13)],
                       "YCSW0045 Index": [("6M", "EUR006M Index", 3.023), ("7M", "EUFR0AG BGN Curncy", 3.13),
                                          ("18M", "EUFR011F BGN Curncy", 3.398), ("2Y", "EUSA2 BGN Curncy", 3.357)]}
            return pd.DataFrame([{"Tenor": t, "Tenor Ticker": k, "Ask Yield": q + 0.002, "Mid Yield": q,
                                  "Bid Yield": q - 0.002, "Last Update": "2026-11-12"} for t, k, q in members[ticker]])
        if ticker != "AAA IM Equity":
            return pd.DataFrame()
        if field == "DVD_HIST_ALL":                   # declared: the next one (future ex-date) and past ones
            return pd.DataFrame({"Declared Date": ["2026-11-03", "2026-02-02", "2026-08-01", "2026-11-03",
                                                   "2026-11-20"],
                                 "Ex-Date": ["2026-12-09", "2026-05-18", "2027-01-20", "2026-12-21", "2027-06-14"],
                                 "Payable Date": ["2026-12-11", "2026-05-20", "2027-01-20", "2026-12-23",
                                                  "2027-06-16"],
                                 "Dividend Amount": [0.52, 0.19, 1.0, 0.4, 0.9],
                                 "Dividend Type": ["Interim", "Final", "Stock Split", "Special Cash", "Special Cash"]})
        # projections: a special one announced (2027-06-15, as the declared special: dropped), a regular one ten days
        # after it (kept), one typed special (dropped)
        return pd.DataFrame({"Ex-Date": ["2026-10-01", "2026-12-07", "2027-03-22", "", "2027-06-15", "2027-06-25",
                                         "2027-09-20"],
                             "Amount Per Share": [0.5, 0.46, 0.28, 0.3, 0.9, 0.29, 0.6],
                             "Dividend Type": ["", "", "", "", "", "", "Special Cash"]})

    def history(self, tickers, field, start, end):
        self.calls.append((tuple(tickers), start, end))
        rows = []
        for t in tickers:
            s = self.prices[t]
            s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
            rows += [{"date": d, "ticker": t, "value": v} for d, v in s.items()]
        return pd.DataFrame(rows, columns=["date", "ticker", "value"])


class TestUniverse(unittest.TestCase):
    def test_parse(self):
        self.assertEqual((parse("ENI IM Equity").kind, parse("ENI IM Equity").code), ("equity", "ENI_IM"))
        fx = parse("EURUSD Curncy")
        self.assertEqual((fx.kind, fx.code, fx.fx_base, fx.fx_quote), ("fx", "EURUSD", "EUR", "USD"))
        self.assertEqual(parse("SONIO/N Index").code, "SONION")
        for bad in ("ENI IM", "EURUS Curncy", "X Govt"):
            with self.assertRaises(ValueError):
                parse(bad)


FORMER = """tickers:
  # Italy
  - ENI IM Equity
  # - UCG IM Equity
  - EURUSD Curncy
  - ESTRON Index
equity_indices:
  - SPX Index
  # - SX5E Index
implied_spot:
  - SPX Index
option_roots:
  UCG IM Equity: UCG IM
curves:
  EUR ESTR: YCSW0514 Index
"""


class TestUniverseFormat(unittest.TestCase):
    """The universe file: instruments with an active flag and attributes; the former format read and converted."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "universe.yaml"
        self.path.write_text(FORMER, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_former_format_and_conversion(self):
        """Commented tickers are inactive; the conversion keeps every instrument, flag and attribute."""
        before = read_entries(self.path)
        self.assertEqual([(e["ticker"], e["active"]) for e in before[0]],
                         [("ENI IM Equity", True), ("UCG IM Equity", False), ("EURUSD Curncy", True),
                          ("ESTRON Index", True), ("SPX Index", True), ("SX5E Index", False)])
        self.assertTrue(convert_universe(self.path))
        self.assertFalse(convert_universe(self.path))                 # already converted
        self.assertEqual(read_entries(self.path), before)
        self.assertEqual([i.bbg for i in load_universe(self.path)],
                         ["ENI IM Equity", "EURUSD Curncy", "ESTRON Index", "SPX Index"])
        self.assertEqual(load_option_roots(self.path), {"UCG IM Equity": "UCG IM"})
        self.assertEqual(load_implied_spot(self.path), ["SPX Index"])
        self.assertEqual(instrument(before[0][5]), parse("SX5E Index").__class__("SX5E Index", "equity", "SX5E"))

    def test_selection_and_flags(self):
        """A selection takes any instrument or curve of the universe, active or not; the flag is written back."""
        convert_universe(self.path)
        self.assertEqual([i.bbg for i in load_universe(self.path, select=["ucg im equity", "SX5E Index"])],
                         ["UCG IM Equity", "SX5E Index"])
        self.assertEqual([c.label for c in load_curves(self.path, select=["EUR ESTR"])], ["EUR ESTR"])
        self.assertEqual(load_curves(self.path, select=[]), [])
        entries, curves = read_entries(self.path)
        entries[1]["active"] = True
        entries[0]["models"] = {"Heston": False}
        write_entries(self.path, entries, curves)
        again = read_entries(self.path)[0]
        self.assertTrue(again[1]["active"])
        self.assertEqual(again[0]["models"], {"Heston": False})
        self.path.write_text("instruments:\n  - {ticker: ENI IM Equity}\n  - {ticker: ENI IM Equity}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_entries(self.path)


class TestCurves(unittest.TestCase):
    def test_curves_in_the_universe(self):
        curves = load_curves(Path(__file__).resolve().parents[1] / "config" / "universe.yaml")
        self.assertEqual([(c.ccy, c.name, c.kind) for c in curves],
                         [("EUR", "ESTR", "ois"), ("EUR", "6M", "ibor"), ("USD", "SOFR", "ois"), ("GBP", "SONIA", "ois")])

    def test_quotes_of_the_members(self):
        quotes = curve_quotes(FakeSource(), [Curve("EUR", "ESTR", "YCSW0514 Index"), Curve("EUR", "6M", "YCSW0045 Index")],
                              "CURVE_TENOR_RATES")
        self.assertEqual(list(quotes.columns), ["ccy", "curve", "tenor", "instrument", "quote", "bloomberg", "last_update"])
        self.assertEqual(quotes["instrument"].tolist(), ["ois", "ois", "ois", "fixing", "fra", "fra", "swap"])
        self.assertAlmostEqual(quotes.loc[quotes.bloomberg == "EUSA2 BGN Curncy", "quote"].item(), 0.03357)   # mid, decimal


class TestHistory(unittest.TestCase):
    def test_incremental_update(self):
        src = FakeSource()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prices.parquet"
            first = update_history(path, src, TICKERS[:2], "PX_LAST", 10, date(2026, 6, 30))
            self.assertEqual(len(src.calls), 1)
            self.assertEqual(src.calls[0][1], date(2016, 6, 30))          # ten years back
            full = update_history(path, src, TICKERS[:3], "PX_LAST", 10, TODAY)
            # the new ticker over the whole window, the stored ones only after their last date
            starts = {c[0]: c[1] for c in src.calls[1:]}
            self.assertEqual(starts[("EURUSD Curncy",)], date(2016, 11, 12))
            self.assertEqual(starts[("AAA IM Equity", "BBB US Equity")], date(2026, 7, 1))
            self.assertFalse(full.duplicated(["date", "ticker"]).any())
            pd.testing.assert_frame_equal(read_history(path).reset_index(drop=True), full[["date", "ticker", "value"]]
                                          .reset_index(drop=True))
            # the window moves with today: the oldest days of the first download are trimmed
            self.assertEqual(len(full[full.ticker == "AAA IM Equity"]), len(pd.bdate_range("2016-11-12", TODAY)))
            self.assertLess(full["date"].min(), first["date"].max())

    def test_rolling_percentile_correlations(self):
        """Weekly log returns (Friday closes), 13-week windows along the history; per pair the 90th percentile
        between equities and the median for the pairs with an FX rate: equal to a direct loop over the windows
        (np.corrcoef, np.percentile); the equity pair above its full-sample correlation."""
        src = FakeSource()
        hist = src.history(TICKERS[:3], "PX_LAST", date(2016, 1, 1), TODAY)
        names = {"AAA IM Equity": "EQ:EUR:AAA_IM", "BBB US Equity": "EQ:USD:BBB_US", "EURUSD Curncy": "FX:USD:EURUSD"}
        out = rolling_correlations(hist, names, "W-FRI", 13, 90.0)
        self.assertEqual(list(out.columns), ["factor_1", "factor_2", "corr"])
        wide = hist.pivot(index="date", columns="ticker", values="value").resample("W-FRI").last()
        rets = np.log(wide).diff()
        for row in out.itertuples():
            a = next(t for t, n in names.items() if n == row.factor_1)
            b = next(t for t, n in names.items() if n == row.factor_2)
            pair = rets[[a, b]].dropna().to_numpy()
            windows = [np.corrcoef(pair[k - 13:k].T)[0, 1] for k in range(13, len(pair) + 1)]
            fx = row.factor_1.startswith("FX:") or row.factor_2.startswith("FX:")
            with self.subTest(pair=(a, b)):
                self.assertAlmostEqual(row.corr, float(np.percentile(windows, 50 if fx else 90)), delta=1e-10)
                if not fx:
                    self.assertGreater(row.corr, np.corrcoef(pair.T)[0, 1])
        self.assertGreaterEqual(out.attrs["min_eigenvalue"], 0.0)          # a valid matrix: nothing repaired
        self.assertEqual(out.attrs["max_repair"], 0.0)
        self.assertEqual((out.attrs["window"], out.attrs["percentile"], out.attrs["fx_percentile"]), (13, 90.0, 50.0))

    def test_historical_fx_vols(self):
        """Flat surface per pair: the vol of the last 52 weekly log returns (Friday closes) up to today, annualised
        (sqrt(52)); expiries 1M-10Y from today, strikes 50%-200% of the spot."""
        src = FakeSource()
        hist = src.history(TICKERS[:3], "PX_LAST", date(2016, 1, 1), TODAY)
        out = historical_fx_vols(hist, {"EURUSD Curncy": ("EUR", "USD", 1.1)}, TODAY)
        closes = hist[hist.ticker == "EURUSD Curncy"].set_index("date")["value"].resample("W-FRI").last().dropna()
        rets = np.log(closes).diff().dropna().iloc[-52:]
        expected = float(rets.std(ddof=1) * np.sqrt(52))
        self.assertEqual(list(out.columns), ["base", "quote", "expiry", "strike", "vol"])
        np.testing.assert_allclose(out["vol"], expected, rtol=1e-12)
        self.assertEqual(out["expiry"].nunique(), 9)
        self.assertEqual(sorted(out["strike"].unique().round(6)), sorted(round(1.1 * m, 6) for m in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)))
        self.assertEqual(out["expiry"].min(), (pd.Timestamp(TODAY) + pd.DateOffset(months=1)).date().isoformat())
        self.assertAlmostEqual(out.attrs["vols"]["EURUSD"], expected, places=12)

    def test_equity_fixings(self):
        """The closes of the equities before today (today's close is not known at the snapshot), by code and
        currency; FX and other tickers left out."""
        src = FakeSource()
        hist = src.history(TICKERS[:3], "PX_LAST", date(2016, 1, 1), TODAY)
        equity = TICKERS[0]
        out = equity_fixings(hist, {equity: ("CODE", "EUR")}, TODAY)
        own = hist[(hist.ticker == equity) & (pd.to_datetime(hist.date) < pd.Timestamp(TODAY))].sort_values("date")
        self.assertEqual(list(out.columns), ["ticker", "ccy", "date", "value"])
        self.assertEqual(set(out["ticker"]), {"CODE"})
        self.assertEqual(len(out), len(own))
        np.testing.assert_allclose(out["value"], own["value"].to_numpy(float), rtol=0)
        self.assertLess(out["date"].max(), TODAY.isoformat())

    def test_regime_and_short_history(self):
        """Two regimes (correlation 0.2 then 0.8): the 90th percentile reads the high one; a ticker with a short
        history does not shorten the windows of the other pair."""
        rng = np.random.default_rng(3)
        days = pd.bdate_range("2016-01-01", "2025-12-31")
        half = len(days) // 2
        z = rng.standard_normal((len(days), 3))
        rho = np.where(np.arange(len(days)) < half, 0.2, 0.8)
        r_b = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
        series = {"A": z[:, 0], "B": r_b, "C": z[:, 2]}
        rows = []
        for t, r in series.items():
            prices = 100 * np.exp(np.cumsum(0.01 * r))
            keep = slice(len(days) - 260, None) if t == "C" else slice(None)       # C: one year only
            rows += [{"date": d, "ticker": t, "value": p} for d, p in zip(days[keep], prices[keep])]
        hist = pd.DataFrame(rows)
        out = rolling_correlations(hist, {"A": "A", "B": "B", "C": "C"})
        got = {(r.factor_1, r.factor_2): r.corr for r in out.itertuples()}
        self.assertGreater(got[("A", "B")], 0.75)                             # the high regime
        self.assertLess(got[("A", "B")], 0.95)
        pairs_ab = len(pd.Series(1, index=days).resample("W-FRI").last()) - 1 - 13 + 1
        self.assertLess(out.attrs["min_windows"], 60)                         # the pairs with C: one year
        full = rolling_correlations(hist[hist["ticker"] != "C"], {"A": "A", "B": "B"})
        self.assertEqual(full.attrs["min_windows"], pairs_ab)                 # A-B on its whole history
        self.assertAlmostEqual(full["corr"].iloc[0], got[("A", "B")], delta=1e-12)

    def test_nearest_correlation(self):
        valid = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
        out, low = nearest_correlation(valid)
        np.testing.assert_allclose(out, valid, atol=1e-15)
        self.assertGreater(low, 0.0)
        broken = np.array([[1.0, 0.95, -0.9], [0.95, 1.0, 0.9], [-0.9, 0.9, 1.0]])   # percentiles: not a correlation
        out, low = nearest_correlation(broken)
        self.assertLess(low, 0.0)
        np.testing.assert_allclose(np.diag(out), 1.0, atol=1e-15)
        np.testing.assert_allclose(out, out.T, atol=1e-15)
        self.assertGreaterEqual(np.linalg.eigvalsh(out).min(), -1e-12)
        out, _ = nearest_correlation(broken, 1e-4)                 # the floor of the snapshots: positive definite
        self.assertGreater(np.linalg.eigvalsh(out).min(), 0.0)
        np.linalg.cholesky(out)
        self.assertTrue((np.abs(out) <= 1.0 + 1e-12).all())

    def test_correlations_of_log_returns(self):
        src = FakeSource()
        hist = src.history(TICKERS[:3], "PX_LAST", date(2016, 1, 1), TODAY)
        names = {"AAA IM Equity": "EQ:EUR:AAA_IM", "BBB US Equity": "EQ:USD:BBB_US", "EURUSD Curncy": "FX:USD:EURUSD"}
        out = correlations(hist, names, 2500)
        self.assertEqual(list(out.columns), ["factor_1", "factor_2", "corr"])
        self.assertEqual(len(out), 3)
        got = {(r.factor_1, r.factor_2): r.corr for r in out.itertuples()}
        self.assertAlmostEqual(got[("EQ:EUR:AAA_IM", "EQ:USD:BBB_US")], 0.6, delta=0.05)
        self.assertAlmostEqual(got[("EQ:USD:BBB_US", "FX:USD:EURUSD")], -0.2, delta=0.05)
        matrix = np.eye(3)
        idx = {n: k for k, n in enumerate(names.values())}
        for (a, b), c in got.items():
            matrix[idx[a], idx[b]] = matrix[idx[b], idx[a]] = c
        self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0.0)


class TestIndexDividends(unittest.TestCase):
    def test_weekly_points(self):
        """Weekly projected index points (zero weeks and past dates dropped), requested with the weekly
        periodicity from today to the horizon."""
        class Source:
            def bulk(self, ticker, field, overrides=None):
                self.call = (ticker, field, overrides)
                return pd.DataFrame({"Month/Year": ["2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27"],
                                     "Dividend (In Index Points)": [3.0, 0.0, 0.582, 11.911]})

        from mdbuild.snapshot import index_dividends
        src = Source()
        out = index_dividends(src, "SX5E Index", "BDVD_PROJ_DIV_INDX_PTS", TODAY, 6.2)
        self.assertEqual(out, [(date(2026, 11, 20), 0.582), (date(2026, 11, 27), 11.911)])
        self.assertEqual(src.call[2], {"PERIODICITY_OVERRIDE": "W", "START_DATE_OVERRIDE": "20261112",
                                       "END_DATE_OVERRIDE": "20330124"})


class FuturesSource:
    """A dividend futures chain: quarterly and December contracts, one expired, the paid dividends index."""

    def bulk(self, ticker, field):
        assert (ticker, field) == ("DEDZ8 Index", "FUT_CHAIN")
        return pd.DataFrame({"Security Description": ["DEDZ5 Index", "DEDZ6 Index", "DEDH7 Index", "DEDZ7 Index",
                                                      "DEDZ8 Index"]})

    def reference(self, tickers, fields):
        if tickers == ["SX5ED Index"]:
            return pd.DataFrame({"PX_LAST": [174.58]}, index=tickers)
        data = {"DEDZ5 Index": ["2025-12-19", 160.0, 160.2, 160.1, 0.0, 100.0],
                "DEDZ6 Index": ["2026-12-18", 174.9, 175.0, 175.0, 182317.0, 100.0],
                "DEDH7 Index": ["2027-03-19", 17.6, 18.9, 18.4, 1.0, 100.0],
                "DEDZ7 Index": ["2027-12-17", 188.5, 188.6, 188.7, 138400.0, 100.0],
                "DEDZ8 Index": ["2028-12-15", np.nan, np.nan, 199.8, 110298.0, 100.0]}
        return pd.DataFrame({t: data[t] for t in tickers}, index=fields).T


class TestDividendFutures(unittest.TestCase):
    def test_december_contracts_and_periods(self):
        """December contracts after today only, each on the year from the previous December expiry (third Friday);
        the paid dividends on the current period only; prices as downloaded."""
        rows = dividend_futures(FuturesSource(), "SX5E", "EUR", "DEDZ8 Index", "SX5ED Index", TODAY)
        self.assertEqual([r["contract"] for r in rows], ["DEDZ6 Index", "DEDZ7 Index", "DEDZ8 Index"])
        self.assertEqual([(r["period_start"], r["period_end"]) for r in rows],
                         [("2025-12-19", "2026-12-18"), ("2026-12-18", "2027-12-17"), ("2027-12-17", "2028-12-15")])
        self.assertEqual([r["realized"] for r in rows], [174.58, None, None])
        self.assertEqual((rows[2]["bid"], rows[2]["settle"], rows[2]["multiplier"]), (None, 199.8, 100.0))

    def test_universe_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "universe.yaml"
            write_entries(path, [{"ticker": "SX5E Index", "active": True, "equity_index": True,
                                  "dividend_futures": {"chain": "DEDZ8  Index", "realized": "SX5ED Index"}},
                                 {"ticker": "ENI IM Equity", "active": True}], [])
            self.assertEqual(load_dividend_futures(path),
                             {"SX5E Index": {"chain": "DEDZ8 Index", "realized": "SX5ED Index"}})


class TestOptionRoots(unittest.TestCase):
    """Main and weekly roots read from the chain; adjusted contracts requested too."""

    def chain(self, *rows):
        return parse_chain([f"{r} {e} C{k} Equity" for r, e, k in rows])

    def test_ticker_root(self):
        c = self.chain(("2ENI IM", "12/11/26", 20), ("ENI IM", "12/18/26", 20), ("ENI IM", "03/19/27", 23.555))
        self.assertEqual(detect_roots(c, "ENI IM Equity"), ("ENI", ["2ENI"]))

    def test_root_not_the_ticker(self):
        c = self.chain(("2GA FP", "12/11/26", 25), ("GA1 FP", "12/18/26", 25), ("GA1 FP", "01/15/27", 25))
        self.assertEqual(detect_roots(c, "ENGI FP Equity"), ("GA1", ["2GA"]))

    def test_other_contract_with_monthlies_left_out(self):
        c = parse_chain(["SPX US 12/18/26 C5000 Index", "SPXW US 12/18/26 C5000 Index",
                         "SPXW US 12/23/26 C5000 Index", "XSP US 12/18/26 C500 Index"])
        self.assertEqual(detect_roots(c, "SPX Index"), ("SPX", ["SPXW"]))

    def test_override(self):
        c = self.chain(("GA1 FP", "12/18/26", 25), ("2GA FP", "12/11/26", 25))
        self.assertEqual(detect_roots(c, "ENGI FP Equity", {"ENGI FP Equity": "GA1 FP"}), ("GA1", ["2GA"]))
        self.assertEqual(detect_roots(parse_chain([]), "ENGI FP Equity"), ("ENGI", []))

    def test_adjusted_contracts_requested(self):
        self.assertNotIn("CHAIN_ADJ_CONTRACT_OVRD", chain_overrides("ENI IM Equity", "20270319", "C", "40%-200%"))


class TestSnapshot(unittest.TestCase):
    def test_tables_in_the_market_layout(self):
        src = FakeSource()
        universe = [parse(t) for t in TICKERS]
        hist = src.history(TICKERS[:3], "PX_LAST", date(2016, 1, 1), TODAY)
        tables = build_tables(src, universe, FIELDS, TODAY, hist, 252)
        self.assertEqual(list(tables["eq_spot.csv"].columns), ["ticker", "ccy", "spot", "repo", "div_yield"])
        self.assertEqual(tables["eq_spot.csv"]["ticker"].tolist(), ["AAA_IM", "BBB_US"])
        div = tables["eq_dividends.csv"]
        # declared 2026-12-09 (0.52, paid 12-11) replaces the projection of 2026-12-07; past, blank, split and
        # special (options adjusted) dropped, with the projection of the declared special (2027-06-15) and a
        # projection typed special; a regular projection ten days after the special one kept
        self.assertEqual(div["ex_date"].tolist(), ["2026-12-09", "2027-03-22", "2027-06-25"])
        self.assertEqual(div["amount"].tolist(), [0.52, 0.28, 0.29])
        self.assertEqual(div["pay_date"].tolist(), ["2026-12-11", "2027-03-22", "2027-06-25"])  # projections: pay = ex
        paid = tables["eq_dividends_history.csv"]                     # paid in the last 400 days, cash only
        self.assertEqual(paid[["ex_date", "pay_date", "amount"]].values.tolist(), [["2026-05-18", "2026-05-20", 0.19]])
        fx = tables["fx_spot.csv"].iloc[0]
        self.assertEqual((fx.base, fx.quote, fx.spot), ("EUR", "USD", 1.1092))
        fix = tables["ir_fixings.csv"].iloc[0]
        self.assertEqual((fix["index"], fix["fixing_date"]), ("ESTRON", "2026-11-11"))
        self.assertAlmostEqual(fix["value"], 0.02439)
        self.assertEqual(len(tables["correlations.csv"]), 3)

    def test_run_writes_a_snapshot(self):
        settings = {"fields": FIELDS, "history": {"years": 10},
                    "correlation": {"frequency": "W-FRI", "window": 13, "percentile": 90},
                    "output": {"snapshots": "live", "history": "history"}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = run(FakeSource(), [parse(t) for t in TICKERS], settings, Path(tmp), datetime(2026, 11, 12, 17, 30),
                         [Curve("EUR", "ESTR", "YCSW0514 Index")])
            self.assertEqual(folder, Path(tmp) / "live" / "20261112" / "1730")
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["correlations.csv", "eq_dividends.csv", "eq_dividends_history.csv", "eq_fixings.csv",
                              "eq_spot.csv", "fx_spot.csv", "fx_vol.csv",
                              "ir_fixings.csv",
                              "ir_quotes.csv", "snapshot_info.json"])
            self.assertTrue((Path(tmp) / "history" / "prices.parquet").is_file())
            self.assertIsNone(json.loads((folder / "snapshot_info.json").read_text(encoding="utf-8"))["selected"])

    def test_selected_download(self):
        """A selected download: a complete snapshot of its own with the selection recorded."""
        settings = {"fields": FIELDS, "history": {"years": 10},
                    "correlation": {"frequency": "W-FRI", "window": 13, "percentile": 90},
                    "output": {"snapshots": "live", "history": "history"}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = run(FakeSource(), [parse(t) for t in TICKERS], settings, Path(tmp),
                         datetime(2026, 11, 12, 17, 30), [Curve("EUR", "ESTR", "YCSW0514 Index")],
                         selected=["AAA IM Equity"])
            info = json.loads((folder / "snapshot_info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["selected"], ["AAA IM Equity"])
            self.assertEqual(info["curves"], {"EUR ESTR": "YCSW0514 Index"})



if __name__ == "__main__":
    unittest.main()
