import csv
from datetime import datetime, timezone
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data_loader import derivatives_loader
from research_factory import fetch_derivatives


class TestDerivativesAndPerpBasis(unittest.TestCase):
    def test_format_bar_key_supports_1d_4h_1h(self):
        # 2026-06-15 07:30:00 UTC
        ts_ms = int(datetime(2026, 6, 15, 7, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(fetch_derivatives.format_bar_key(ts_ms, "1d"), "20260615")
        self.assertEqual(fetch_derivatives.format_bar_key(ts_ms, "4h"), "2026061504")
        self.assertEqual(fetch_derivatives.format_bar_key(ts_ms, "1h"), "2026061507")

    def test_aggregate_symbol_derivatives_merges_funding_oi_and_premium_index_klines(self):
        t0 = int(datetime(2026, 6, 15, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        t8 = int(datetime(2026, 6, 15, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        fr_rows = [
            {"fundingTime": t0, "fundingRate": "0.00010000"},
            {"fundingTime": t8, "fundingRate": "0.00025000"},
        ]
        oi_rows = [{"timestamp": t0, "sumOpenInterestValue": "125000000.50"}]
        basis_rows = [
            [t0, "0.0005", "0.0018", "-0.0004", "0.0012", "0", t0 + 86_399_999],
        ]

        agg = fetch_derivatives.aggregate_symbol_derivatives("1d", fr_rows, oi_rows, basis_rows)
        self.assertIn("20260615", agg)
        fr, oi, b_c, b_h, b_l = agg["20260615"]
        self.assertAlmostEqual(fr, 0.00035, places=7)
        self.assertAlmostEqual(oi, 125000000.50, places=2)
        self.assertAlmostEqual(b_c, 0.0012, places=6)
        self.assertAlmostEqual(b_h, 0.0018, places=6)
        self.assertAlmostEqual(b_l, -0.0004, places=6)

    def test_date_value_to_keys_handles_both_daily_yyyymmdd_and_intraday_epoch_ms(self):
        self.assertEqual(derivatives_loader.date_value_to_keys(20260615, "1d"), ("20260615", "20260615"))

        ts_1h = int(datetime(2026, 6, 15, 9, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(derivatives_loader.date_value_to_keys(ts_1h, "1h"), ("20260615", "2026061509"))
        self.assertEqual(derivatives_loader.date_value_to_keys(ts_1h, "4h"), ("20260615", "2026061508"))

    def test_derivatives_loader_loads_intraday_epoch_ms_and_legacy_csv_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            deriv_dir = os.path.join(tmpdir, "deriv_1h")
            cache_dir = os.path.join(tmpdir, "cache")
            os.makedirs(deriv_dir, exist_ok=True)

            # Day 1: new 7-column CSV with perp_basis
            with open(os.path.join(deriv_dir, "20260615.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(fetch_derivatives.CSV_HEADER)
                w.writerow(["BTCUSDT", "2026061508", "0.00010000", "500000000.00", "0.00080000", "0.00150000", "-0.00020000"])
                w.writerow(["BTCUSDT", "2026061509", "", "505000000.00", "-0.00110000", "0.00010000", "-0.00200000"])

            # Day 2: legacy 4-column CSV (no perp_basis column) -> must still load funding_rate & fill basis with NaN
            with open(os.path.join(deriv_dir, "20260616.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["symbol", "bar_key", "funding_rate", "open_interest_usdt"])
                w.writerow(["BTCUSDT", "2026061600", "0.00020000", "510000000.00"])

            ts_list = [
                int(datetime(2026, 6, 15, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
                int(datetime(2026, 6, 15, 9, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
                int(datetime(2026, 6, 16, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
            ]
            global_data = {
                "data_dir": cache_dir,
                "id_set": set(),
                "data_version": 777,
                "bar_interval": "1h",
                "dates": ts_list,
                "tickers": ["BTCUSDT", "SPOTONLYUSDT"],
            }
            node = ET.fromstring(f'<Data id="Derivatives" data_path="{deriv_dir}"/>')
            derivatives_loader.build_data(node, global_data)

            self.assertAlmostEqual(float(global_data["funding_rate"][0, 0]), 0.0001, places=6)
            self.assertAlmostEqual(float(global_data["perp_basis"][0, 0]), 0.0008, places=6)
            self.assertAlmostEqual(float(global_data["perp_basis_high"][0, 0]), 0.0015, places=6)
            self.assertAlmostEqual(float(global_data["perp_basis_low"][0, 0]), -0.0002, places=6)

            self.assertAlmostEqual(float(global_data["perp_basis"][1, 0]), -0.0011, places=6)
            self.assertAlmostEqual(float(global_data["funding_rate"][2, 0]), 0.0002, places=6)
            self.assertTrue(np.isnan(global_data["perp_basis"][2, 0]))
            # Spot-only coin with no Perp -> NaN without crashing
            self.assertTrue(np.isnan(global_data["perp_basis"][0, 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
