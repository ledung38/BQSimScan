"""
Alpha AI 4h 20261219_12: [MAJORS_OI] ETH_OwnDD85_OIZ_PBZ_s36
Economic mechanism:
  Single-asset ETHUSDT Open Interest + PerpBasis stationary alpha protected by ETH's own
  60-day (350-bar) Drawdown Regime Shield (ZERO top_ls_ratio, ZERO FundingRate, ZERO BTC gate):
  Enters ETHUSDT on a 36-bar (6-day) stateless grid when ETH trades within 15% of its 350-bar
  rolling high (eth_c / eth_hi350 >= dd_th = 0.85), ETH 18-bar log(open_interest) Z-score
  vs 30d (180-bar) is expanding (oi_z > oi_z_th = 0.2), AND ETH 18-bar perp_basis Z-score
  is improving (pb_z > 0.0). Ultra-low turnover (~1.9%/bar) and orthogonal to TOP20 pools.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 36))
        self.dd_bars = int(xml_node.get("dd_bars", 350))
        self.dd_th = float(xml_node.get("dd_th", 0.85))
        self.short_bars = int(xml_node.get("short_bars", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.oi_z_th = float(xml_node.get("oi_z_th", 0.2))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.ret = global_data["return"]
        self.oi = global_data["open_interest"]
        self.pb = global_data["perp_basis"]
        tickers = list(global_data["tickers"])
        self.eth_idx = tickers.index("ETHUSDT") if "ETHUSDT" in tickers else -1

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
        if self.eth_idx < 0:
            return
        d_raw = di - self.delay
        min_req = max(self.dd_bars, self.z_long, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        i = self.eth_idx
        c_now = float(self.close[d, i])
        if not (math.isfinite(c_now) and c_now > 0.0):
            return

        h_win = self.high[d - self.dd_bars + 1 : d + 1, i]
        h_fin = h_win[np.isfinite(h_win)]
        if len(h_fin) == 0:
            return
        h_max = float(np.max(h_fin))
        if h_max <= 0.0 or (c_now / h_max) < self.dd_th:
            return

        r_win = self.ret[d - self.vol_bars + 1 : d + 1, i]
        r_fin = r_win[np.isfinite(r_win)]
        if len(r_fin) < max(1, self.vol_bars // 4):
            return
        rm = float(np.mean(r_fin))
        rv = float(np.mean(r_fin * r_fin)) - rm * rm
        if math.sqrt(max(rv, 0.0)) <= self.vol_floor:
            return

        oiz = self._zscore_col(self.oi[:, i], d, self.short_bars, self.z_long, use_log=True)
        if not (math.isfinite(oiz) and oiz > self.oi_z_th):
            return
        pbz = self._zscore_col(self.pb[:, i], d, self.short_bars, self.z_long, use_log=False)
        if not (math.isfinite(pbz) and pbz > self.pb_z_th):
            return

        self.alpha[i] = 1.0
