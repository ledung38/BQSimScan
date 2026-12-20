"""
Alpha AI 4h 20261219_17: [VOL_SQZ] BTC_DD88_VolSqz88_SMA120_PBZ_T20_s24
Economic mechanism:
  Volatility-Squeeze Trend Breakout alpha (ZERO top_ls_ratio, ZERO FundingRate, ZERO OI):
  Protected by a 60-day BTC Drawdown Shield (btc_c / btc_hi350 >= dd_th = 0.88).
  Selects TOP20 active spot coins experiencing volatility compression (24-bar vol / 180-bar vol
  < v_th = 0.88) WHILE trading above their 120-bar (20-day) SMA AND showing improving 18-bar
  perp_basis Z-score (pb_z > 0.0). Weighted by volatility compression strength over squared
  60-bar downside vol on a 24-bar (4-day) stateless grid (IS F1=+1.31, F2=+2.09, MaxCorr_IS=0.556).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 24))
        self.dd_bars = int(xml_node.get("dd_bars", 350))
        self.dd_th = float(xml_node.get("dd_th", 0.88))
        self.vol_short = int(xml_node.get("vol_short", 24))
        self.vol_long = int(xml_node.get("vol_long", 180))
        self.v_th = float(xml_node.get("v_th", 0.88))
        self.sma_bars = int(xml_node.get("sma_bars", 120))
        self.pb_short = int(xml_node.get("pb_short", 18))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.ret = global_data["return"]
        self.pb = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def _std_col(self, arr, d, w):
        fin = arr[d - w + 1 : d + 1]
        fin = fin[np.isfinite(fin)]
        if len(fin) < max(1, w // 4):
            return float("nan")
        m = float(np.mean(fin))
        v = float(np.mean(fin * fin)) - m * m
        return math.sqrt(max(v, 0.0))

    def _zscore_col(self, arr, d, sw, lw):
        s_fin = arr[d - sw + 1 : d + 1]
        s_fin = s_fin[np.isfinite(s_fin)]
        l_fin = arr[d - lw + 1 : d + 1]
        l_fin = l_fin[np.isfinite(l_fin)]
        if len(s_fin) < max(1, sw // 4) or len(l_fin) < max(1, lw // 4):
            return float("nan")
        ms = float(np.mean(s_fin))
        ml = float(np.mean(l_fin))
        vl = float(np.mean(l_fin * l_fin)) - ml * ml
        sdl = math.sqrt(max(vl, 0.0))
        if sdl <= 1e-8:
            return float("nan")
        return (ms - ml) / sdl

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.dd_bars, self.vol_long, self.sma_bars, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        btc_c = float(self.close[d, self.btc_idx])
        btc_h_win = self.high[d - self.dd_bars + 1 : d + 1, self.btc_idx]
        btc_h_fin = btc_h_win[np.isfinite(btc_h_win)]
        if not (math.isfinite(btc_c) and btc_c > 0.0) or len(btc_h_fin) == 0:
            return
        btc_hi = float(np.max(btc_h_fin))
        if btc_hi <= 0.0 or (btc_c / btc_hi) < self.dd_th:
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        sma_win = self.close[d - self.sma_bars + 1 : d + 1]
        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)
        min_s_obs = max(1, self.sma_bars // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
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

            s_col = sma_win[:, i]
            s_fin = s_col[np.isfinite(s_col)]
            if len(s_fin) < min_s_obs or c_now <= float(np.mean(s_fin)):
                continue

            vs = self._std_col(self.ret[:, i], d, self.vol_short)
            vl = self._std_col(self.ret[:, i], d, self.vol_long)
            if not (math.isfinite(vs) and math.isfinite(vl) and vl > 1e-6):
                continue
            vrat = vs / vl
            if vrat >= self.v_th:
                continue

            pbz = self._zscore_col(self.pb[:, i], d, self.pb_short, self.vol_long)
            if not (math.isfinite(pbz) and pbz > self.pb_z_th):
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (self.v_th + 0.1 - vrat) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
