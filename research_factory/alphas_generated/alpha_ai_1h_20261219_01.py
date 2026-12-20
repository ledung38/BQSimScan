"""
Alpha AI 1h 20261219_01: [LEAD_LAG] BTCDom_EW30_1h_Stepped
Economic mechanism:
  1h BTC dominance dispersion spread with 12h-stepped stateless rebalancing to control
  15bps hourly fee-drag. Computes the risk-adjusted return spread (t-stat) of BTC
  minus equal-weighted TOP30 over dom_hrs (336h = 14d) at 12h grid boundaries.
  When BTC persistently outperforms the broad altcoin market (t-stat > dom_th)
  while above its macro_hrs (720h = 30d) SMA, holds BTC Spot.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 12))
        self.dom_hrs = int(xml_node.get("dom_hrs", 336))
        self.dom_th = float(xml_node.get("dom_th", 0.50))
        self.macro_hrs = int(xml_node.get("macro_hrs", 720))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.dom_hrs, self.macro_hrs) + 2
        if d < min_req or self.btc_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_hrs + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.dom_hrs + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(r_btc)):
            return

        r_win = self.ret[d - self.dom_hrs + 1 : d + 1, :]
        v_win = self.valid30[d - self.dom_hrs + 1 : d + 1, :]
        mask = v_win & np.isfinite(r_win)
        cnt = np.sum(mask, axis=1)
        if np.any(cnt < 5):
            return
        ew_r = np.sum(np.where(mask, r_win, 0.0), axis=1) / cnt

        spread = r_btc - ew_r
        sd = max(float(np.std(spread)), 1e-6)
        tstat = (float(np.mean(spread)) / sd) * math.sqrt(float(self.dom_hrs))
        if np.isfinite(tstat) and tstat > self.dom_th:
            self.alpha[self.btc_idx] = 1.0
