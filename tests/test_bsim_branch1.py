import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np

BQSIM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BQSIM_ROOT not in sys.path:
    sys.path.insert(0, BQSIM_ROOT)

import BUtils
import sim_scan
from data_loader import dl_return, intraday_base_data_loader, top_liquid_univ
from trade import save_combo_weights, tradesimple
from transformers import alpha_long_only

_pnl_summary_spec = importlib.util.spec_from_file_location(
    "pnl_summary", os.path.join(BQSIM_ROOT, "alpha-tools", "pnl_summary.py")
)
pnl_summary = importlib.util.module_from_spec(_pnl_summary_spec)
_pnl_summary_spec.loader.exec_module(pnl_summary)

_combo_spec = importlib.util.spec_from_file_location(
    "alpha_combo_basic", os.path.join(BQSIM_ROOT, "alphas", "alpha_combo_basic.py")
)
alpha_combo_basic = importlib.util.module_from_spec(_combo_spec)
_combo_spec.loader.exec_module(alpha_combo_basic)


class TestBranch1CoreFixes(unittest.TestCase):
    def test_valid_spot_usdt_symbol_filter(self):
        self.assertTrue(BUtils.is_valid_spot_usdt_symbol("BTCUSDT"))
        self.assertTrue(BUtils.is_valid_spot_usdt_symbol("ZECUSDT"))
        self.assertTrue(BUtils.is_valid_spot_usdt_symbol("JUPUSDT"))
        self.assertTrue(BUtils.is_valid_spot_usdt_symbol("BCHUSDT"))
        self.assertFalse(BUtils.is_valid_spot_usdt_symbol("USDTTRY"))
        self.assertFalse(BUtils.is_valid_spot_usdt_symbol("USDTBRL"))
        self.assertFalse(BUtils.is_valid_spot_usdt_symbol("USDTARS"))
        for sym in ("FDUSDUSDT", "USDCUSDT", "TUSDUSDT", "USDEUSDT", "BUSDUSDT", "EURUSDT"):
            self.assertFalse(BUtils.is_valid_spot_usdt_symbol(sym, exclude_stablecoins=True))
            self.assertTrue(BUtils.is_valid_spot_usdt_symbol(sym, exclude_stablecoins=False))

    def test_time_to_seconds_fixed(self):
        self.assertEqual(BUtils.time_to_seconds(0), 0)
        self.assertEqual(BUtils.time_to_seconds(80000), 8 * 3600)
        self.assertEqual(BUtils.time_to_seconds(123045), 12 * 3600 + 30 * 60 + 45)

    def test_top_liquid_univ_exact_20_days_no_stablecoin_and_size_in_meta(self):
        tmpdir = tempfile.mkdtemp(prefix="bqsim_univ_")
        try:
            gd = BUtils.BDict()
            gd["id_set"] = set()
            gd["data_dir"] = tmpdir
            gd["data_version"] = 12345
            gd["dates"] = [20250101 + i for i in range(25)]
            gd["tickers"] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "FDUSDUSDT"]
            gd["bars_per_day"] = 1
            qv = np.zeros((25, 4), dtype=np.float32)
            qv[:, 0] = 5e6
            qv[:, 1] = 3e6
            qv[:, 2] = 2e6
            qv[:, 3] = 100e6
            qv[:19, 2] = 0.5e6
            qv[19, 2] = 12.0e6
            gd["quote_volume"] = qv

            node_top2 = ET.fromstring('<Data id="TOP2" days="20" size="2" min_adv="1e6"/>')
            top_liquid_univ.build_data(node_top2, gd)

            self.assertTrue(gd["TOP2"][20][0])
            self.assertTrue(gd["TOP2"][20][1])
            self.assertFalse(gd["TOP2"][20][2])
            self.assertFalse(gd["TOP2"][20][3])

            gd2 = BUtils.BDict()
            gd2["id_set"] = set()
            gd2["data_dir"] = tmpdir
            gd2["data_version"] = 12345
            gd2["dates"] = gd["dates"]
            gd2["tickers"] = gd["tickers"]
            gd2["bars_per_day"] = 1
            gd2["quote_volume"] = qv

            node_top3 = ET.fromstring('<Data id="TOP2" days="20" size="3" min_adv="1e6"/>')
            top_liquid_univ.build_data(node_top3, gd2)
            self.assertTrue(gd2["TOP2"][20][0])
            self.assertTrue(gd2["TOP2"][20][1])
            self.assertTrue(gd2["TOP2"][20][2])
            self.assertFalse(gd2["TOP2"][20][3])
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_dl_return_allows_crypto_breakouts_up_to_max_abs_return(self):
        tmpdir = tempfile.mkdtemp(prefix="bqsim_ret_")
        try:
            gd = BUtils.BDict()
            gd["id_set"] = set()
            gd["data_dir"] = tmpdir
            gd["data_version"] = 1
            gd["dates"] = [20250101, 20250102]
            gd["tickers"] = ["ALTUSDT"]
            gd["close"] = np.array([[10.0], [25.0]], dtype=np.float32)

            node = ET.fromstring('<Data id="Return" days="1"/>')
            dl_return.build_data(node, gd)
            self.assertAlmostEqual(float(gd["return"][1][0]), 1.5, places=5)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_alpha_long_only_and_max_weight_cap(self):
        t = alpha_long_only.Transform()
        t.create({}, ET.fromstring('<Transform max_weight="0.40"/>'))

        alpha = np.array([10.0, 2.0, 2.0, -5.0, float("nan")], dtype=np.float32)
        t.transform(alpha)

        self.assertEqual(float(alpha[3]), 0.0)
        self.assertEqual(float(alpha[4]), 0.0)
        self.assertAlmostEqual(float(np.sum(alpha)), 1.0, places=5)
        self.assertLessEqual(float(np.max(alpha)), 0.40 + 1e-5)
        self.assertAlmostEqual(float(alpha[0]), 0.40, places=5)
        self.assertAlmostEqual(float(alpha[1]), 0.30, places=5)
        self.assertAlmostEqual(float(alpha[2]), 0.30, places=5)

    def test_tradesimple_fee_bps_and_zero_booksize_safety(self):
        tmpdir = tempfile.mkdtemp(prefix="bqsim_trade_")
        try:
            gd = BUtils.BDict()
            gd["dates"] = [20250101, 20250102]
            gd["return"] = np.array([[0.0], [0.02]], dtype=np.float32)
            gd["periods_per_year"] = 365

            tr = tradesimple.Trade()
            tr.create(gd, ET.fromstring(f'<Trade output_dir="{tmpdir}" fee_bps="15"/>'))

            alp = SimpleNamespace(
                id="spot_test",
                alpha=np.array([0.0], dtype=np.float32),
                prev_alpha=np.array([0.0], dtype=np.float32),
            )
            tr.calculate(0, alp)
            self.assertEqual(tr.total_pnl, 0.0)

            alp.alpha = np.array([1_000_000.0], dtype=np.float32)
            tr.calculate(1, alp)
            self.assertAlmostEqual(tr.total_fee_cost, 1500.0, places=3)
            self.assertAlmostEqual(tr.total_pnl, -1500.0, places=3)

            passed, _, _, _, _ = sim_scan.check_alpha_pass(
                tr, min_ir=0.0, min_return=0.0, min_margin=0.0, allow_reverse=False
            )
            self.assertFalse(passed)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_pnl_summary_uses_365_days(self):
        st = pnl_summary.Stats()
        pnl_summary.reset_stats(st)
        pnl_summary.add_daily([20250101, 1000.0, 0.0, 1, 0, 1000.0, 10.0], st)
        pnl_summary.add_daily([20250102, 1000.0, 0.0, 1, 0, 0.0, 10.0], st)
        m = pnl_summary.compute_summary_metrics(st, periods_per_year=365.0)
        self.assertAlmostEqual(m["ret"], 3.65, places=6)

    def test_alpha_combo_basic_manual_equal_dynamic_and_save_weights(self):
        tmpdir = tempfile.mkdtemp(prefix="bqsim_combo_")
        try:
            gd = BUtils.BDict()
            gd["dates"] = [20250101 + i for i in range(10)]
            gd["tickers"] = ["BTCUSDT", "ETHUSDT"]
            gd["return"] = np.full((10, 2), 0.01, dtype=np.float32)
            gd["ALL"] = np.ones((10, 2), dtype=bool)

            alpha_db = BUtils.BDict()
            alpha_db["1"] = (0, [np.array([1_000_000.0, 0.0], dtype=np.float32) for _ in range(10)])
            alpha_db["2"] = (0, [np.array([0.0, 1_000_000.0], dtype=np.float32) for _ in range(10)])
            gd["AlphaDatabase"] = alpha_db

            combo = alpha_combo_basic.Alpha()
            combo.id = "combo_manual"
            combo.alpha = np.zeros((2,), dtype=np.float32)
            combo.create(gd, ET.fromstring('<Alpha id="combo_manual" alpha_ids="1=30 2=70" mode="0"/>'))
            combo.generate(0)
            self.assertAlmostEqual(float(combo.alpha[0]), 0.30, places=5)
            self.assertAlmostEqual(float(combo.alpha[1]), 0.70, places=5)

            saver = save_combo_weights.Trade()
            saver.alpha_id = "combo_manual"
            saver.create(gd, ET.fromstring(f'<Trade output_dir="{tmpdir}"/>'))
            saver.calculate(0, combo)
            saver.finish()
            with open(os.path.join(tmpdir, "combo_manual")) as f:
                line = f.read().strip()
            self.assertEqual(line, "20250101,1=0.3,2=0.7")

            combo_eq = alpha_combo_basic.Alpha()
            combo_eq.alpha = np.zeros((2,), dtype=np.float32)
            combo_eq.create(gd, ET.fromstring('<Alpha id="combo_eq" alpha_ids="1 2" mode="0"/>'))
            combo_eq.generate(0)
            self.assertAlmostEqual(float(combo_eq.alpha[0]), 0.50, places=5)
            self.assertAlmostEqual(float(combo_eq.alpha[1]), 0.50, places=5)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_intraday_base_data_loader_1h_csv_and_annualization(self):
        tmpdir = tempfile.mkdtemp(prefix="bqsim_intraday_")
        try:
            csv_dir = os.path.join(tmpdir, "csv_1h")
            cache_dir = os.path.join(tmpdir, "cache")
            os.makedirs(csv_dir, exist_ok=True)

            base_ms = BUtils.get_date_timestamp(20250101) * 1000
            rows = [
                "Symbol,Open time,Open,High,Low,Close,Volume,Close time,Quote asset volume,Number of trades,Taker buy base,Taker buy quote,Ignore,Date"
            ]
            for h in range(4):
                ts = base_ms + h * 3600_000
                rows.append(f"BTCUSDT,{ts},90000,90500,89500,{90000 + h*100},10,{ts + 3599999},900000,100,5,450000,0,20250101")
                rows.append(f"FDUSDUSDT,{ts},1.0,1.0,1.0,1.0,5000000,{ts + 3599999},5000000,100,2500000,2500000,0,20250101")
                rows.append(f"USDTTRY,{ts},35.0,35.1,34.9,35.0,100000,{ts + 3599999},3500000,100,50000,1750000,0,20250101")

            with open(os.path.join(csv_dir, "20250101.csv"), "w") as f:
                f.write("\n".join(rows) + "\n")

            gd = BUtils.BDict()
            gd["id_set"] = set()
            gd["data_dir"] = cache_dir
            gd["start_date"] = 20250101
            gd["end_date"] = 20250101
            gd["back_days"] = 0

            node = ET.fromstring(
                f'<Data id="BaseData" bar_interval="1h" data_path="{csv_dir}" exclude_stablecoins="true"/>'
            )
            intraday_base_data_loader.build_data(node, gd)

            self.assertEqual(gd["tickers"], ["BTCUSDT"])
            self.assertEqual(len(gd["dates"]), 4)
            self.assertEqual(gd["bars_per_day"], 24)
            self.assertEqual(gd["periods_per_year"], 365 * 24)
            self.assertAlmostEqual(float(gd["close"][3][0]), 90300.0, places=2)
            self.assertAlmostEqual(float(gd["quote_volume"][0][0]), 900000.0, places=2)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_pnl_summary_intraday_period_year_splitting(self):
        import io
        from contextlib import redirect_stdout

        ts_2025_a = BUtils.get_date_timestamp(20250101) * 1000
        ts_2025_b = ts_2025_a + 3600_000
        ts_2026_a = BUtils.get_date_timestamp(20260101) * 1000

        self.assertEqual(pnl_summary._get_period_year(20251231), 2025)
        self.assertEqual(pnl_summary._get_period_year(ts_2025_a), 2025)
        self.assertEqual(pnl_summary._get_period_year(ts_2026_a), 2026)

        series = [
            [ts_2025_a, 1000.0, 0.0, 1, 0, 1000.0, 10.0],
            [ts_2025_b, 1000.0, 0.0, 1, 0, 0.0, 20.0],
            [ts_2026_a, 1000.0, 0.0, 1, 0, 0.0, 5.0],
        ]
        buf = io.StringIO()
        with redirect_stdout(buf):
            pnl_summary.summarize_series(series, alpha_id="intraday_1h", periods_per_year=8760.0)
        lines = [ln for ln in buf.getvalue().splitlines() if "intraday_1h" in ln]
        # 2 yearly periods (2025 grouped, 2026) + 1 total summary = 3 lines
        self.assertEqual(len(lines), 3)

    def test_tradesimple_save_load_state_roundtrip_and_legacy(self):
        import io
        import pickle

        tmpdir = tempfile.mkdtemp(prefix="bqsim_state_")
        try:
            gd = BUtils.BDict()
            gd["dates"] = [20250101]
            gd["return"] = np.array([[0.05]], dtype=np.float32)

            tr = tradesimple.Trade()
            tr.create(gd, ET.fromstring(f'<Trade output_dir="{tmpdir}" fee_bps="15"/>'))
            tr.num_days = 10
            tr.total_pnl = 850.0
            tr.total_gross_pnl = 1000.0
            tr.total_fee_cost = 150.0

            buf = io.BytesIO()
            tr.save_object_state(buf)
            buf.seek(0)

            tr2 = tradesimple.Trade()
            tr2.create(gd, ET.fromstring(f'<Trade output_dir="{tmpdir}" fee_bps="15"/>'))
            tr2.load_object_state(buf)
            self.assertEqual(tr2.num_days, 10)
            self.assertAlmostEqual(tr2.total_gross_pnl, 1000.0)
            self.assertAlmostEqual(tr2.total_fee_cost, 150.0)

            legacy_buf = io.BytesIO()
            pickle.dump((5, 500.0, 50000.0, 1000.0, 5000.0, 5000.0, 0.0), legacy_buf)
            legacy_buf.seek(0)
            tr2.load_object_state(legacy_buf)
            self.assertEqual(tr2.num_days, 5)
            self.assertAlmostEqual(tr2.total_gross_pnl, 500.0)
            self.assertAlmostEqual(tr2.total_fee_cost, 0.0)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
