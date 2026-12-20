"""
Alpha AI 1D 20261218_46: [LEAD_LAG] PairDom_BTCETH_Tstat_BTC
Economic mechanism:
  BTC-vs-ETH leadership spread: computes the 25-day risk-adjusted return spread
  (t-stat) of BTC minus ETH. When BTC persistently outperforms ETH (t-stat > spread_th)
  while BTC is above its 100-day macro SMA, holds BTC Spot. Captures BTC/ETH ratio
  expansion regimes orthogonal to broad altcoin baskets.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.spread_days = int(xml_node.get("spread_days", 25))
        self.spread_th = float(xml_node.get("spread_th", 0.50))
        self.macro_days = int(xml_node.get("macro_days", 100))

        self.close = global_data["close"]
        self.ret = global_data["return"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.eth_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "ETHUSDT":
                self.eth_idx = i

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.spread_days, self.macro_days) + 2
        if d < min_req or self.btc_idx is None or self.eth_idx is None:
            return

        c_now = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.spread_days + 1 : d + 1, self.btc_idx]
        r_eth = self.ret[d - self.spread_days + 1 : d + 1, self.eth_idx]
        if not (np.all(np.isfinite(r_btc)) and np.all(np.isfinite(r_eth))):
            return

        spread = r_btc - r_eth
        sd = max(float(np.std(spread)), 1e-6)
        tstat = (float(np.mean(spread)) / sd) * math.sqrt(float(self.spread_days))

        if tstat > self.spread_th:
            self.alpha[self.btc_idx] = 1.0
