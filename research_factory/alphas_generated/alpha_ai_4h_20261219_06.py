"""
Alpha AI 4h 20261219_06: [OI_Z] OI_ZScore_PBZ_Macro300_T20_s36
Economic mechanism:
  Stationary new-generation Open Interest alpha (from Binance Data Vision):
  Computes the 30-day (180-bar) rolling Z-score of 12-bar log(open_interest) and
  18-bar perp_basis so thresholds never drift across bull/bear regimes.
  When BTC is above its 300-bar (50-day) SMA, selects TOP20 active spot coins with
  expanding Open Interest relative to their own 30d distribution (oi_z > oi_z_th = 0.3)
  AND improving perp_basis (pb_z > pb_z_th = 0.0), weighted by excess OI Z-score
  over squared 60-bar downside vol on a 36-bar (6-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 36))
        self.macro_bars = int(xml_node.get("macro_bars", 300))
        self.oi_short = int(xml_node.get("oi_short", 12))
        self.pb_short = int(xml_node.get("pb_short", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.oi_z_th = float(xml_node.get("oi_z_th", 0.3))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.oi = global_data["open_interest"]
        self.pb = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def _zscore_col(self, arr, d, sw, lw, use_log=False):
        s_col = arr[d - sw + 1 : d + 1]
        l_col = arr[d - lw + 1 : d + 1]
        if use_log:
            s_fin = np.log(np.maximum(s_col[np.isfinite(s_col) & (s_col > 0.0)], 1.0))
            l_fin = np.log(np.maximum(l_col[np.isfinite(l_col) & (l_col > 0.0)], 1.0))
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
        min_req = max(self.macro_bars, self.z_long, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        btc_c = float(self.close[d, self.btc_idx])
        btc_win = self.close[d - self.macro_bars + 1 : d + 1, self.btc_idx]
        btc_fin = btc_win[np.isfinite(btc_win)]
        if not (math.isfinite(btc_c) and btc_c > 0.0) or len(btc_fin) < max(1, self.macro_bars // 4):
            return
        if btc_c <= float(np.mean(btc_fin)):
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)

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

            oiz = self._zscore_col(self.oi[:, i], d, self.oi_short, self.z_long, use_log=True)
            if not (math.isfinite(oiz) and oiz > self.oi_z_th):
                continue
            pbz = self._zscore_col(self.pb[:, i], d, self.pb_short, self.z_long, use_log=False)
            if not (math.isfinite(pbz) and pbz > self.pb_z_th):
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (oiz - self.oi_z_th + 0.3) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
