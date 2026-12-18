import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data_loader import binance_base_data_loader_v3 as base_v3
from data_loader import dl_residual_return
from data_loader import intraday_base_data_loader as intraday_loader


class TestOrderFlowAndResidualReturn(unittest.TestCase):
    def test_parse_field_map_auto_includes_taker_buy_columns(self):
        fields_daily = base_v3.parse_field_map("open=2 high=3 low=4 close=5 volume=6")
        names_daily = {f[0]: f[1] for f in fields_daily}
        self.assertEqual(names_daily["quote_volume"], 8)
        self.assertEqual(names_daily["taker_buy_volume"], 10)
        self.assertEqual(names_daily["taker_buy_quote_volume"], 11)

        fields_intraday = intraday_loader.parse_field_map("open=2 high=3 low=4 close=5 volume=6")
        names_intraday = dict(fields_intraday)
        self.assertEqual(names_intraday["quote_volume"], 8)
        self.assertEqual(names_intraday["taker_buy_volume"], 10)
        self.assertEqual(names_intraday["taker_buy_quote_volume"], 11)

    def test_compute_order_flow_imbalance_math_fallback_and_clipping(self):
        gd = {
            "quote_volume": np.array([[1000.0, 0.0, 100.0]], dtype=np.float32),
            "taker_buy_quote_volume": np.array([[750.0, np.nan, 120.0]], dtype=np.float32),
            "volume": np.array([[10.0, 50.0, 1.0]], dtype=np.float32),
            "taker_buy_volume": np.array([[7.5, 10.0, 1.2]], dtype=np.float32),
        }
        ofi = base_v3.compute_order_flow_imbalance(gd)
        # Col 0: (2*750 - 1000)/1000 = +0.5
        self.assertAlmostEqual(float(ofi[0, 0]), 0.5, places=5)
        # Col 1: quote_volume=0 -> fallback base volume: (2*10 - 50)/50 = -0.6
        self.assertAlmostEqual(float(ofi[0, 1]), -0.6, places=5)
        # Col 2: (2*120 - 100)/100 = +1.4 -> clipped to +1.0
        self.assertAlmostEqual(float(ofi[0, 2]), 1.0, places=5)

    def test_causal_btc_beta_and_idiosyncratic_return_exact_math_and_no_lookahead(self):
        rng = np.random.default_rng(42)
        T = 40
        r_btc = rng.normal(0.002, 0.03, size=T)
        # Alt 1: exact beta=2.0 + constant alpha +0.01
        r_alt1 = 2.0 * r_btc + 0.01
        # Alt 2: exact beta=0.5 - 0.005
        r_alt2 = 0.5 * r_btc - 0.005
        # Alt 3: extreme beta=10.0 -> must clip to beta_max=4.0
        r_alt3 = 10.0 * r_btc

        returns = np.column_stack([r_btc, r_alt1, r_alt2, r_alt3])
        beta, idio, excess = dl_residual_return.compute_residual_arrays(
            returns=returns,
            btc_idx=0,
            window=20,
            min_obs=10,
            beta_min=-2.0,
            beta_max=4.0,
        )

        # At bar 25, causal beta from bars [5..25) must recover exact betas
        self.assertAlmostEqual(float(beta[25, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(beta[25, 1]), 2.0, places=4)
        self.assertAlmostEqual(float(beta[25, 2]), 0.5, places=4)
        self.assertAlmostEqual(float(beta[25, 3]), 4.0, places=5)  # clipped

        # Idiosyncratic return at bar 25: BTC=0, Alt1=+0.01, Alt2=-0.005
        self.assertAlmostEqual(float(idio[25, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(idio[25, 1]), 0.01, places=4)
        self.assertAlmostEqual(float(idio[25, 2]), -0.005, places=4)

        # Market excess return at bar 25 = row - median(row)
        expected_med = float(np.median(returns[25]))
        self.assertAlmostEqual(float(excess[25, 1]), float(returns[25, 1] - expected_med), places=5)

        # STRICT NO-LOOKAHEAD PROOF:
        # 1) Mutating bar 25 itself must NOT change btc_beta[25]
        # 2) Mutating bar 26 (future) must NOT change beta[25], idio[25], or excess[25]
        returns_mut = returns.copy()
        returns_mut[25, 1] = -0.99
        returns_mut[26, :] = 0.50
        beta_m, idio_m, excess_m = dl_residual_return.compute_residual_arrays(
            returns=returns_mut, btc_idx=0, window=20, min_obs=10, beta_min=-2.0, beta_max=4.0
        )
        np.testing.assert_allclose(beta[25], beta_m[25], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(idio[24], idio_m[24], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(excess[24], excess_m[24], rtol=1e-6, atol=1e-6)

    def test_dl_residual_return_build_data_registers_and_caches_arrays(self):
        rng = np.random.default_rng(7)
        T, K = 35, 3
        r_btc = rng.normal(0.0, 0.02, size=T)
        ret = np.column_stack([r_btc, 1.5 * r_btc + 0.005, -0.5 * r_btc]).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            global_data = {
                "data_dir": tmpdir,
                "id_set": set(),
                "data_version": 12345,
                "dates": [20260101 + i for i in range(T)],
                "tickers": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                "ticker_map": {"BTCUSDT": 0, "ETHUSDT": 1, "SOLUSDT": 2},
                "bars_per_day": 1,
                "return": ret,
                "TOP30": np.ones((T, K), dtype=bool),
                "ALL": np.ones((T, K), dtype=bool),
            }
            node = ET.fromstring('<Data id="ResidualReturn" days="20" min_obs="10" universe="TOP30"/>')
            dl_residual_return.build_data(node, global_data)

            self.assertIn("btc_beta", global_data)
            self.assertIn("idiosyncratic_return", global_data)
            self.assertIn("market_excess_return", global_data)
            self.assertAlmostEqual(float(global_data["btc_beta"][30, 1]), 1.5, places=3)
            self.assertAlmostEqual(float(global_data["idiosyncratic_return"][30, 1]), 0.005, places=4)

            # Second run should reuse cached binary arrays cleanly
            gd2 = dict(global_data)
            gd2["id_set"] = set()
            for k in ("btc_beta", "idiosyncratic_return", "market_excess_return"):
                del gd2[k]
            dl_residual_return.build_data(node, gd2)
            np.testing.assert_allclose(global_data["idiosyncratic_return"], gd2["idiosyncratic_return"], equal_nan=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
