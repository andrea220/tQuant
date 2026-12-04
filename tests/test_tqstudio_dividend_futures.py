"""tqstudio Market Data: the dividend futures popup of an index (``dividend_futures_view``)."""

import json
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorquant as tq  # noqa: E402
from tensorquant.markethandles.dividendcurve import DividendCurve  # noqa: E402
from tensorquant.markethandles.ircurve import FlatCurve  # noqa: E402
from tensorquant.markethandles.utils import Currency  # noqa: E402
from tensorquant.timehandles.daycounter import DayCounterConvention  # noqa: E402
from tqstudio.views.market import dividend_futures_view  # noqa: E402

EVAL = date(2026, 12, 3)


class TestDividendFuturesView(unittest.TestCase):
    def setUp(self):
        tq.Settings.evaluation_date = EVAL
        ex = [date(2026, 12, 10), date(2027, 5, 14), date(2027, 11, 12), date(2028, 5, 12), date(2028, 11, 10),
              date(2029, 5, 11), date(2029, 11, 9)]
        amounts = [0.4, 150.0, 38.5, 158.0, 40.9, 155.0, 40.0]
        curve = FlatCurve(EVAL, 0.02, DayCounterConvention.Actual365)
        mkt = tq.MarketEnvironment(market={
            "IR:EUR:ESTR:SPOT": curve, "EQ:EUR:X:SPOT": 5000.0, "EQ:EUR:X:REPO": 0.0,
            "EQ:EUR:X:DIV": DividendCurve(reference_date=EVAL, ex_dates=ex, amounts=amounts, currency=Currency.EUR,
                                          daycounter_convention=DayCounterConvention.Actual365)})
        self.eq = mkt.get_equity("X")
        self.periods = [("2025-12-19", "2026-12-18"), ("2026-12-18", "2027-12-17"), ("2027-12-17", "2028-12-15")]

    def write(self, folder, report=True):
        rows = [{"ticker": "X", "ccy": "EUR", "contract": f"F{n}", "period_start": s, "period_end": e, "bid": 1.0,
                 "ask": 1.1, "settle": 1.0, "open_interest": 0.0 if n == 2 else 100.0, "multiplier": 100.0,
                 "realized": 170.0 if n == 0 else None} for n, (s, e) in enumerate(self.periods)]
        pd.DataFrame(rows).to_csv(folder / "eq_dividend_futures.csv", index=False)
        if report:
            used = [{"contract": "F0", "price": 170.4, "price_source": "mid", "points": 0.4, "projected": 0.5},
                    {"contract": "F1", "price": 188.5, "price_source": "settle", "points": 188.5, "projected": 185.0}]
            pd.DataFrame([{"ticker": "X", "div_futures": json.dumps(used), "div_futures_to": "2027-12-17"}]).to_csv(
                folder / "eq_vol_calibration.csv", index=False)

    def test_contracts_points_and_beyond(self):
        """Every contract listed (the unused one flagged), the points of each period from the market dividends, the
        price used from the report, yearly periods beyond the futures to the last dividend."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write(folder)
            v = dividend_futures_view(folder, "X", self.eq)
        self.assertEqual([c["contract"] for c in v["contracts"]], ["F0", "F1", "F2"])
        self.assertEqual([c["used"] for c in v["contracts"]], [True, True, False])
        self.assertAlmostEqual(v["contracts"][0]["points"], 0.4)
        self.assertAlmostEqual(v["contracts"][1]["points"], 188.5)
        self.assertEqual((v["contracts"][1]["price"], v["contracts"][1]["price_source"]), (188.5, "settle"))
        self.assertEqual(v["contracts"][0]["realized"], 170.0)
        self.assertIsNone(v["contracts"][2]["price"])
        self.assertEqual(v["futures_to"], "2027-12-17")
        self.assertEqual([b["period_end"] for b in v["beyond"]], ["2028-12-17", "2029-12-17"])
        self.assertAlmostEqual(v["beyond"][0]["points"], 198.9)

    def test_none_without_futures(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(dividend_futures_view(Path(tmp), "X", self.eq))           # no file
            self.write(Path(tmp), report=False)
            self.assertIsNone(dividend_futures_view(Path(tmp), "Y", self.eq))           # not this ticker
            v = dividend_futures_view(Path(tmp), "X", self.eq)                          # no report: none used
            self.assertFalse(any(c["used"] for c in v["contracts"]))
            self.assertEqual(v["beyond"], [])


if __name__ == "__main__":
    unittest.main()
