"""
Alpha AI 1D 20261218_43: [LEAD_LAG] BTCDom_EW30_Tstat_BTC
Economic mechanism:
  BTC dominance / capital-flight dispersion spread: computes the 35-day risk-adjusted
  return spread (t-stat) of BTC minus the equal-weighted TOP30 altcoin universe.
  When BTC persistently outperforms the broad market (t-stat > th) while above its
  100-day macro SMA, holds BTC Spot. Captures BTC-led dominance regimes when altcoin
  baskets are idle or lagging.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.dom_days = int(xml_node.get("dom_days", 35))
        self.dom_th = float(xml_node.get("dom_th", 0.40))
        self.macro_days = int(xml_node.get("macro_days", 100))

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
        d = di - self.delay
        min_req = max(self.dom_days, self.macro_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        c_now = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.dom_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(r_btc)):
            return

        r_win = self.ret[d - self.dom_days + 1 : d + 1, :]
        v_win = self.valid30[d - self.dom_days + 1 : d + 1, :]
        mask = v_win & np.isfinite(r_win)
        cnt = np.sum(mask, axis=1)
        if np.any(cnt < 5):
            return
        ew_r = np.sum(np.where(mask, r_win, 0.0), axis=1) / cnt

        spread = r_btc - ew_r
        sd = max(float(np.std(spread)), 1e-6)
        tstat = (float(np.mean(spread)) / sd) * math.sqrt(float(self.dom_days))

        if tstat > self.dom_th:
            self.alpha[self.btc_idx] = 1.0
