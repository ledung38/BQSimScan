"""
Alpha AI 4h 20261219_15: [SM_DIV_Z] BTC_DD92_WhaleRetailDivZ_OIZ_T10_s42
Economic mechanism:
  Stationary Whale-vs-Retail Positioning Divergence + Open Interest alpha protected by
  the 60-day BTC Drawdown Regime Shield (ZERO perp_basis, ZERO FundingRate, TOP10 on 42-bar grid):
  Only enters when BTC trades within 8% of its 350-bar high (btc_c / btc_hi350 >= dd_th = 0.92).
  Selects TOP10 active spot coins where 18-bar top_ls_ratio Z-score exceeds global_ls_ratio
  Z-score by more than div_th (0.8) relative to 30d (180-bar) norms AND 18-bar log(open_interest)
  Z-score is expanding (oi_z > 0.0). Weighted by (div_z + 0.3) over squared 60-bar downside vol
  on a 42-bar (7-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 42))
        self.dd_bars = int(xml_node.get("dd_bars", 350))
        self.dd_th = float(xml_node.get("dd_th", 0.92))
        self.short_bars = int(xml_node.get("short_bars", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.div_th = float(xml_node.get("div_th", 0.8))
        self.oi_z_th = float(xml_node.get("oi_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.ret = global_data["return"]
        self.top_ls = global_data["top_ls_ratio"]
        self.glob_ls = global_data["global_ls_ratio"]
        self.oi = global_data["open_interest"]
        self.valid10 = global_data["TOP10"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def _zscore_col(self, arr, d, sw, lw, use_log=False):
        s_col = arr[d - sw + 1 : d + 1]
        l_col = arr[d - lw + 1 : d + 1]
        if use_log:
            s_fin = np.log(s_col[np.isfinite(s_col) & (s_col > 0.0)])
            l_fin = np.log(l_col[np.isfinite(l_col) & (l_col > 0.0)])
        else:
            s_fin = s_col[np.isfinite(s_col)]
            l_fin = l_col[np.isfinite(l_col)]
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
        min_req = max(self.dd_bars, self.z_long, self.vol_bars) + 2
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

        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)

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

            tlsz = self._zscore_col(self.top_ls[:, i], d, self.short_bars, self.z_long)
            glsz = self._zscore_col(self.glob_ls[:, i], d, self.short_bars, self.z_long)
            if not (math.isfinite(tlsz) and math.isfinite(glsz)):
                continue
            div = tlsz - glsz
            if div <= self.div_th:
                continue

            oiz = self._zscore_col(self.oi[:, i], d, self.short_bars, self.z_long, use_log=True)
            if not (math.isfinite(oiz) and oiz > self.oi_z_th):
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (div + 0.3) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
