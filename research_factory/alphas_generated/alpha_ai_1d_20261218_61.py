"""
Alpha AI 1D 20261218_61: [LEAD_LAG] BTCTstat30_ExchangeBeta_BNB
Economic mechanism:
  Exchange-volume beta lead-lag: when BTC enters a statistically clean 30-day uptrend
  (return t-stat > tstat_th) while above its 100-day macro SMA, exchange trading volume
  and ecosystem activity expand, directly driving BNB Spot demand. Holds BNB Spot with
  low turnover (~21% IS) and low correlation to broad alt baskets and BTC-only dominance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.tstat_days = int(xml_node.get("tstat_days", 30))
        self.tstat_th = float(xml_node.get("tstat_th", 0.80))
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
        min_req = max(self.tstat_days, self.macro_days) + 2
        if d < min_req or self.btc_idx is None or self.bnb_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.tstat_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(r_btc)):
            return
        sd = max(float(np.std(r_btc)), 1e-6)
        ts = (float(np.mean(r_btc)) / sd) * math.sqrt(float(self.tstat_days))
        if not np.isfinite(ts) or ts <= self.tstat_th:
            return

        c_bnb = float(self.close[d, self.bnb_idx])
        if np.isfinite(c_bnb) and c_bnb > 0.0:
            self.alpha[self.bnb_idx] = 1.0
