"""tqstudio Market Data, Interpolate surface: maturities pasted from MX (dd/mm/yy, one per line), the grid of strikes
(reference, strikes per side, spread), the vols from the stored smiles (a flat 20% smile gives 20.00 everywhere,
the maturities after the last expiry flagged), the input errors."""

import os
import sys
import unittest
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import tensorquant as tq  # noqa: E402
from tensorquant.calibration.equityvol import LognormalMixture  # noqa: E402
from tqstudio.views.market import interpolate_view, parse_maturities  # noqa: E402

TODAY = date(2026, 5, 15)


class TestInterpolateSurface(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tq.Settings.evaluation_date = TODAY
        cls.mkt = tq.generate_market(TODAY, seed=3, tickers_per_currency=(("EUR", 1), ("GBP", 1), ("USD", 1)))
        ticker = next(k.split(":")[2] for k in cls.mkt.risk_factors() if k.startswith("EQ:EUR:") and k.endswith(":VOL"))
        eq = cls.mkt.get_equity(ticker)
        times = [0.5, 1.0]                                 # two expiries of one lognormal at 20%: a flat smile
        mixtures = [LognormalMixture([1.0], [1.0], [0.2 * np.sqrt(t)]) for t in times]
        cls.smiles = tq.SmileSurface(eq, times, mixtures, [-0.3, -0.3], [0.3, 0.3], [0.2, 0.2])
        cls.spot = float(eq.spot)

    def setUp(self):
        tq.Settings.evaluation_date = TODAY

    def test_maturities(self):
        """dd/mm/yy (and dd/mm/yyyy), blank lines and spaces ignored, the order kept; errors with the line."""
        self.assertEqual(parse_maturities(" 18/12/26\n\n19/03/2027\r\n17/12/27 \n", TODAY),
                         [date(2026, 12, 18), date(2027, 3, 19), date(2027, 12, 17)])
        for text in ("18/12/26\n31/02/27", "2026-12-18", "", "01/01/26"):
            with self.assertRaises(ValueError):
                parse_maturities(text, TODAY)

    def test_grid_and_vols(self):
        """Reference +- n strikes of the spread (2n + 1), the vols of the flat smile in % with 2 decimals, the
        maturities after the last expiry flagged; a strike <= 0 or bad numbers raise."""
        request = {"maturities": "15/11/26\n15/05/27\n15/05/30", "reference": round(self.spot), "strikes_per_side": 5,
                   "spread": round(0.05 * self.spot)}
        out = interpolate_view(self.mkt, self.smiles, request)
        self.assertEqual(out["maturities"], ["15/11/26", "15/05/27", "15/05/30"])
        self.assertEqual(len(out["strikes"]), 11)
        self.assertAlmostEqual(out["strikes"][5], request["reference"])
        self.assertAlmostEqual(out["strikes"][1] - out["strikes"][0], request["spread"])
        np.testing.assert_allclose(np.array(out["vols"], dtype=float), 20.0, atol=0.01)
        self.assertEqual(out["extrapolated"], [False, False, True])
        for bad in ({**request, "spread": 0}, {**request, "strikes_per_side": "x"},
                    {**request, "reference": request["spread"], "strikes_per_side": 5}):
            with self.assertRaises(ValueError):
                interpolate_view(self.mkt, self.smiles, bad)


if __name__ == "__main__":
    unittest.main()
