"""
Alpha AI 4h 20261219_02: [DERIV_BREADTH] OI84Breadth_Macro300_T10_s36
Economic mechanism:
  New-generation Open Interest breadth alpha (from Binance Data Vision):
  Measures the fraction of TOP20 perpetual futures contracts expanding their 14-day (84-bar)
  USDT Open Interest (oi[d] / oi[d - oi_bars] - 1 > oi_th). When broad new-capital inflow
  exceeds breadth_th (0.70) AND BTC is above its 300-bar (50-day) SMA macro filter,
  allocates across TOP10 active spot coins weighted by inverse squared 60-bar downside vol
  on a low-turnover 36-bar (6-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 36))
        self.macro_bars = int(xml_node.get("macro_bars", 300))
        self.oi_bars = int(xml_node.get("oi_bars", 84))
        self.oi_th = float(xml_node.get("oi_th", 0.0))
        self.breadth_th = float(xml_node.get("breadth_th", 0.70))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.oi = global_data["open_interest"]
        self.valid10 = global_data["TOP10"]
        self.valid20 = global_data["TOP20"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.macro_bars, self.oi_bars, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        # 1. BTC Macro Trend Filter (50-day SMA on 4h bars)
        btc_c = float(self.close[d, self.btc_idx])
        btc_win = self.close[d - self.macro_bars + 1 : d + 1, self.btc_idx]
        btc_fin = btc_win[np.isfinite(btc_win)]
        if not (math.isfinite(btc_c) and btc_c > 0.0) or len(btc_fin) < max(1, self.macro_bars // 4):
            return
        if btc_c <= float(np.mean(btc_fin)):
            return

        # 2. Cross-Sectional TOP20 14-day Open Interest Expansion Breadth
        top20 = self.valid20[d]
        oi_now = self.oi[d]
        oi_old = self.oi[d - self.oi_bars]
        n = len(self.alpha)
        n_valid = 0
        n_pos = 0
        for i in range(n):
            if not top20[i]:
                continue
            v1 = float(oi_now[i])
            v0 = float(oi_old[i])
            if math.isfinite(v1) and math.isfinite(v0) and v0 > 0.0 and v1 > 0.0:
                n_valid += 1
                if (v1 / v0 - 1.0) > self.oi_th:
                    n_pos += 1
        if n_valid < 5 or (float(n_pos) / float(n_valid)) < self.breadth_th:
            return

        # 3. Allocate across TOP10 weighted by 1 / dnv60^2
        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        min_v_obs = max(1, self.vol_bars // 4)
        raw_w = np.zeros(n, dtype=np.float64)
        cnt = 0
        for i in range(n):
            if not top10[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue
            r_col = ret_win[:, i]
            r_fin = r_col[np.isfinite(r_col)]
            if len(r_fin) < min_v_obs:
                continue
            rm = float(np.mean(r_fin))
            rv = float(np.mean(r_fin * r_fin)) - rm * rm
            if math.sqrt(max(rv, 0.0)) <= self.vol_floor:
                continue
            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = 1.0 / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
