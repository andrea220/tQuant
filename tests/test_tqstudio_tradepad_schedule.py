"""tqstudio Tradepad, autocallable built with "Build trade": the schedule table edited by hand (dates, coupon,
coupon barrier, autocall barrier per row) is the trade the pricer reads."""

import os
import sys
import unittest
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorquant as tq  # noqa: E402
from tqstudio.views.tradepad import (GBM_DEBUG, ModelCache, _autocallable, _fields, catalog,  # noqa: E402
                                     describe_trade, price_trade)
from test_quanto import EVAL_DATE as TODAY, market  # noqa: E402  (USD UND)

KEYS = ("fixing_date", "payment_date", "coupon_barrier", "coupon_amount", "autocall_barrier")


class TestEditedSchedule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tq.Settings.evaluation_date = TODAY
        cls.mkt = market()
        cls.mkt.evaluation_date = TODAY                 # as a loaded snapshot (the Tradepad reads it)

    def setUp(self):
        tq.Settings.evaluation_date = TODAY

    def request(self, schedule=None):
        spec = catalog(self.mkt)["asset_classes"]["Exotics"]["Autocallable"]
        fields = {f["name"]: f.get("default") for f in spec["fields"] if "name" in f}
        fields.update({"ticker": "UND", "strike_date": TODAY.isoformat(), "side": "Receiver (client)"})
        return {"asset_class": "Exotics", "product": "Autocallable", "fields": fields, "model": GBM_DEBUG,
                "schedule": schedule}

    def table(self) -> list:
        """The generated schedule as the page sends it back (the editable columns)."""
        return [{k: r[k] for k in KEYS} for r in describe_trade(self.mkt, self.request())["schedule"]]

    def product(self, schedule):
        return _autocallable(self.mkt, _fields(self.mkt, self.request(schedule))[1])

    def price(self, schedule):
        out = price_trade(self.mkt, ModelCache(), self.request(schedule), n_paths=2_000)
        return {h[0]: h[1] for h in out["headline"]}["Price"]

    def test_unedited_table_is_the_generated_trade(self):
        gen, edited = self.product(None), self.product(self.table())
        for attr in ("coupon_fixing_dates", "coupon_payment_dates", "coupon_rates", "coupon_barriers",
                     "autocall_fixing_dates", "autocall_payment_dates", "autocall_barrier"):
            self.assertEqual(getattr(edited, attr), getattr(gen, attr), attr)
        self.assertAlmostEqual(self.price(self.table()), self.price(None), places=10)

    def test_first_coupon_edited(self):
        """A higher first coupon: only that period changes and the price for the client goes up (same paths)."""
        rows = self.table()
        first = next(i for i, r in enumerate(rows) if r["coupon_amount"] is not None)
        base = rows[first]["coupon_amount"]
        rows[first]["coupon_amount"] = base + 10.0
        p = self.product(rows)
        self.assertEqual(p.coupon_rates[0], base + 10.0)
        self.assertEqual(p.coupon_rates[1:], self.product(None).coupon_rates[1:])
        self.assertGreater(self.price(rows), self.price(None))
        summary = dict((s[0], s[1]) for s in describe_trade(self.mkt, self.request(rows))["summary"])
        self.assertIn("schedule edited", summary["Coupons / autocall dates"])

    def test_dates_and_levels_per_row(self):
        """A payment date moved, an autocall observation removed, a lower coupon barrier on one row."""
        rows = self.table()
        autocall_rows = [i for i, r in enumerate(rows) if r["autocall_barrier"] is not None]
        rows[autocall_rows[0]]["autocall_barrier"] = None
        last = len(rows) - 1
        late = date.fromisoformat(rows[last]["payment_date"]).replace(day=1)
        moved = (late if late >= date.fromisoformat(rows[last]["fixing_date"])
                 else date.fromisoformat(rows[last]["payment_date"])).isoformat()
        rows[last]["payment_date"] = moved
        rows[last]["coupon_barrier"] = 50.0
        p, gen = self.product(rows), self.product(None)
        self.assertEqual(len(p.autocall_fixing_dates), len(gen.autocall_fixing_dates) - 1)
        self.assertEqual(p.coupon_payment_dates[-1].isoformat(), moved)
        self.assertEqual(p.coupon_barriers[-1], 50.0)

    def test_invalid_tables(self):
        cases = {
            "before the fixing": lambda r: r[0].update(payment_date="2000-01-03"),
            "go together": lambda r: r[0].update(coupon_barrier=None, coupon_amount=5.0),
            "at least one autocall": lambda r: [x.update(autocall_barrier=None) for x in r],
            "after the maturity": lambda r: r[-1].update(fixing_date="2099-01-02", payment_date="2099-01-05"),
            "twice": lambda r: r[1].update(fixing_date=r[0]["fixing_date"]),
            "yyyy-mm-dd": lambda r: r[0].update(fixing_date="01/02/27"),
        }
        for message, change in cases.items():
            rows = self.table()
            change(rows)
            with self.assertRaisesRegex(ValueError, message):
                self.product(rows)


if __name__ == "__main__":
    unittest.main()
