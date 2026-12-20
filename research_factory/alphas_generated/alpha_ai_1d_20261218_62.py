"""
Alpha AI 1D 20261218_62: [LEAD_LAG] BTCSortino30_ExchangeBeta_BNB (refinement of 61)
Economic mechanism:
  Asymmetric downside-risk-adjusted exchange-volume lead-lag: replaces symmetric
  return t-stat with 30-day BTC Sortino ratio (mean_r / downside_semidev * sqrt(30)
  > sortino_th) while BTC is above its 100-day macro SMA. Captures clean, low-downside-vol
  BTC bull phases where exchange trading volume expands and accrues value to BNB Spot.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sort_days = int(xml_node.get("sort_days", 30))
        self.sort_th = float(xml_node.get("sort_th", 1.60))
        self.macro_days = int(xml_node.get("macro_days", 100))

        self.close = global_data["close"]
        self.ret = global_data["return"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.bnb_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "BNBUSDT":
                self.bnb_idx = i

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sort_days, self.macro_days) + 2
        if d < min_req or self.btc_idx is None or self.bnb_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.sort_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(r_btc)):
            return
        dn = np.where(r_btc < 0.0, r_btc * r_btc, 0.0)
        dn_vol = max(float(np.sqrt(np.mean(dn))), 1e-6)
        sortino = (float(np.mean(r_btc)) / dn_vol) * math.sqrt(float(self.sort_days))
        if not np.isfinite(sortino) or sortino <= self.sort_th:
            return

        c_bnb = float(self.close[d, self.bnb_idx])
        if np.isfinite(c_bnb) and c_bnb > 0.0:
            self.alpha[self.bnb_idx] = 1.0
