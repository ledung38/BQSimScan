import os
import tempfile
import unittest

import numpy as np

from research_factory import evaluator
from research_factory.brief_builder import build_context_brief


class TestResearchFactory(unittest.TestCase):
    def test_compute_metrics_and_max_dd(self):
        # 5 bars, booksize 1e6, pnl: +10k, -5k, -15k, +20k, +10k -> cum: 10, 5, -10, 10, 20 -> max_dd = 20k = 2.0%
        rows = [
            (20250101, 1e6, 0.0, 2e5, 10000.0),
            (20250102, 1e6, 0.0, 2e5, -5000.0),
            (20250103, 1e6, 0.0, 2e5, -15000.0),
            (20250104, 1e6, 0.0, 2e5, 20000.0),
            (20250105, 1e6, 0.0, 2e5, 10000.0),
        ]
        m = evaluator.compute_metrics(rows, periods_per_year=365, booksize=1e6)
        self.assertEqual(m["bars"], 5)
        self.assertAlmostEqual(m["max_dd_pct"], 2.0, places=2)
        self.assertAlmostEqual(m["active_ratio"], 1.0, places=4)
        self.assertGreater(m["sharpe"], 0.0)
        self.assertGreater(m["ret_pct"], 0.0)

    def test_compute_metrics_consistent_denominator_with_low_active_ratio(self):
        # 10 bars, only 2 active (active_ratio=0.2), total pnl = +100k on booksize=1e6
        # avg_pnl = 10k -> ret_pct on full booksize = (10k/1e6)*365*100 = 365%, NOT 1825%
        rows = [(20250101 + i, 1e6 if i < 2 else 0.0, 0.0, 1e5 if i < 2 else 0.0, 50000.0 if i < 2 else 0.0) for i in range(10)]
        m = evaluator.compute_metrics(rows, periods_per_year=365, booksize=1e6)
        self.assertAlmostEqual(m["active_ratio"], 0.2, places=4)
        self.assertAlmostEqual(m["ret_pct"], 365.0, places=2)
        self.assertAlmostEqual(m["ret_on_invested_pct"], 1825.0, places=2)

    def test_compute_recent_year_metrics(self):
        # 2025 strong positive, 2026 negative -> latest calendar year (2026) must report negative ret & sharpe
        rows_2025 = [(20250601 + i, 1e6, 0.0, 1e5, 5000.0 + (i % 3) * 100.0) for i in range(40)]
        rows_2026 = [(20260101 + i, 1e6, 0.0, 1e5, -2000.0 - (i % 3) * 100.0) for i in range(35)]
        m = evaluator.compute_recent_year_metrics(rows_2025 + rows_2026, periods_per_year=365, booksize=1e6, min_bars=30)
        self.assertEqual(m["label"], "2026")
        self.assertEqual(m["bars"], 35)
        self.assertLess(m["ret_pct"], 0.0)
        self.assertLess(m["sharpe"], 0.0)

        # Fallback when latest year has fewer than min_bars rows
        rows_short = rows_2025 + rows_2026[:5]
        m_fb = evaluator.compute_recent_year_metrics(rows_short, periods_per_year=365, booksize=1e6, min_bars=30)
        self.assertTrue(m_fb["label"].startswith("tail_"))
        self.assertGreaterEqual(m_fb["bars"], 30)

    def test_pnl_correlation_alignment(self):
        rows_a = [(20250100 + i, 1e6, 0.0, 0.0, float(i * 100)) for i in range(1, 20)]
        rows_b = [(20250100 + i, 1e6, 0.0, 0.0, float(i * 200 + 50)) for i in range(1, 20)]
        rows_c = [(20250100 + i, 1e6, 0.0, 0.0, float(-i * 100)) for i in range(1, 20)]
        self.assertAlmostEqual(evaluator.compute_pnl_correlation(rows_a, rows_b), 1.0, places=3)
        self.assertAlmostEqual(evaluator.compute_pnl_correlation(rows_a, rows_c), -1.0, places=3)

    def test_is_oos_windows_computation(self):
        avail = [20200101, 20261109]
        w = evaluator.compute_is_oos_windows(avail, back_days=200, is_days=1277, oos_days=548)
        self.assertLess(w["is_start"], w["is_end"])
        self.assertLess(w["is_end"], w["oos_start"])
        self.assertLess(w["oos_start"], w["oos_end"])
        self.assertEqual(w["oos_end"], 20261109)

        w3 = evaluator.compute_is_oos_windows(avail, back_days=200, is_days=1277, oos_days=548, holdout_days=180)
        self.assertLess(w3["is_start"], w3["is_end"])
        self.assertLess(w3["is_end"], w3["oos_start"])
        self.assertLess(w3["oos_start"], w3["oos_end"])
        self.assertLess(w3["oos_end"], w3["holdout_start"])
        self.assertLess(w3["holdout_start"], w3["holdout_end"])
        self.assertEqual(w3["holdout_end"], 20261109)

    def test_anti_lookahead_catches_cheating_alpha_on_real_daily_data(self):
        # Verify Layer 0 catches an alpha that reads close[di] instead of <= di - delay
        cheating_code = """
import numpy as np
class Alpha:
    def create(self, global_data, xml_node):
        self.close = global_data["close"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]
        self.delay = int(xml_node.get("delay", 1))
    def generate(self, di):
        # Deliberate look-ahead bug: uses close[di + 1]
        for ii in range(len(self.alpha)):
            if not self.valid[di][ii]:
                continue
            self.alpha[ii] = float(self.close[di + 1][ii] - self.close[di - self.delay][ii])
"""
        clean_code = """
import numpy as np
class Alpha:
    def create(self, global_data, xml_node):
        self.close = global_data["close"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]
        self.delay = int(xml_node.get("delay", 1))
    def generate(self, di):
        d = di - self.delay
        for ii in range(len(self.alpha)):
            if not self.valid[di][ii]:
                continue
            c0 = self.close[d][ii]
            c1 = self.close[d - 10][ii]
            if np.isfinite(c0) and np.isfinite(c1) and c1 > 0:
                self.alpha[ii] = float(c0 / c1 - 1.0)
"""
        cfg = evaluator.load_config()
        icfg = cfg["intervals"]["1d"]
        spot = cfg["spot_constraints"]
        template_path = os.path.join(evaluator.REPO_ROOT, icfg["template"])
        cache_dir = os.path.join(evaluator.FACTORY_DIR, "cache", "1d_test").replace("\\", "/")

        with tempfile.TemporaryDirectory(prefix="rf_test_la_") as tmpdir:
            cheat_path = os.path.join(tmpdir, "cheat_alpha.py")
            clean_path = os.path.join(tmpdir, "clean_alpha.py")
            with open(cheat_path, "w", encoding="utf-8") as f:
                f.write(cheating_code)
            with open(clean_path, "w", encoding="utf-8") as f:
                f.write(clean_code)

            def make_xml(alpha_path, aid):
                xp = os.path.join(tmpdir, f"{aid}.xml")
                xml_text = evaluator.render_xml(
                    template_path,
                    {
                        "cache_dir": cache_dir,
                        "start_date": 20260801,
                        "end_date": 20261001,
                        "back_days": 40,
                        "delay": spot["delay"],
                        "data_path": icfg["data_path"],
                        "bar_interval": "1d",
                        "univ_days": spot["univ_days"],
                        "min_adv": spot["min_adv"],
                        "fee_bps": spot["fee_bps"],
                        "max_weight": spot["max_weight"],
                        "alpha_id": aid,
                        "alpha_processor": alpha_path.replace("\\", "/"),
                        "universe": "TOP30",
                        "booksize": spot["booksize"],
                        "extra_alpha_attrs": "",
                        "pnl_dir": tmpdir.replace("\\", "/"),
                        "extra_trade_modules": "",
                    },
                )
                with open(xp, "w", encoding="utf-8") as f:
                    f.write(xml_text)
                return xp

            ok_cheat, msg_cheat = evaluator.check_lookahead_in_process(
                make_xml(cheat_path, "cheat"), cheat_path, "cheat", "TOP30", "", delay=1
            )
            self.assertFalse(ok_cheat, f"Expected cheating alpha to fail look-ahead check, got: {msg_cheat}")

            ok_clean, msg_clean = evaluator.check_lookahead_in_process(
                make_xml(clean_path, "clean"), clean_path, "clean", "TOP30", "", delay=1
            )
            self.assertTrue(ok_clean, f"Expected clean alpha to pass look-ahead check, got: {msg_clean}")

            univ_cheat_code = """
import numpy as np
class Alpha:
    def create(self, global_data, xml_node):
        self.close = global_data["close"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]
        self.delay = int(xml_node.get("delay", 1))
    def generate(self, di):
        d = di - self.delay
        for ii in range(len(self.alpha)):
            # Deliberate look-ahead on future universe mask valid[di + 1]
            if not self.valid[di + 1][ii]:
                continue
            c0 = self.close[d][ii]
            c1 = self.close[d - 10][ii]
            if np.isfinite(c0) and np.isfinite(c1) and c1 > 0:
                self.alpha[ii] = float(c0 / c1 - 1.0)
"""
            univ_cheat_path = os.path.join(tmpdir, "univ_cheat_alpha.py")
            with open(univ_cheat_path, "w", encoding="utf-8") as f:
                f.write(univ_cheat_code)
            ok_ucheat, msg_ucheat = evaluator.check_lookahead_in_process(
                make_xml(univ_cheat_path, "ucheat"), univ_cheat_path, "ucheat", "TOP30", "", delay=1
            )
            self.assertFalse(ok_ucheat, f"Expected universe look-ahead alpha to fail, got: {msg_ucheat}")

    def test_brief_builder_token_limit(self):
        info = build_context_brief(interval="1d")
        self.assertTrue(os.path.isfile(info["brief_path"]))
        self.assertLessEqual(info["est_tokens"], 900)
        with open(info["brief_path"], "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("Gap-Targeted Discovery", txt)
        self.assertIn("Target Cell #1", txt)
        self.assertIn("Target Cell #2", txt)
        self.assertNotIn("dnrng30", txt.split("Negative Constraints")[0])
        if "FundingRate" in txt.split("Negative Constraints")[-1]:
            self.assertNotIn("`[DERIV]`", txt.split("Negative Constraints")[0])

    def test_pool_weaknesses_analyzer(self):
        from research_factory.portfolio_combiner import _find_worst_drawdown_windows
        ts = np.array([20250101, 20250102, 20250103, 20250104, 20250105, 20250106])
        pnls = np.array([10000.0, -30000.0, -20000.0, 60000.0, -10000.0, 5000.0])
        dds = _find_worst_drawdown_windows(ts, pnls, booksize=1_000_000.0, top_k=2)
        self.assertEqual(len(dds), 2)
        self.assertEqual(dds[0]["start"], 20250102)
        self.assertEqual(dds[0]["end"], 20250103)
        self.assertAlmostEqual(dds[0]["dd_pct"], 5.0, places=2)


if __name__ == "__main__":
    unittest.main()
