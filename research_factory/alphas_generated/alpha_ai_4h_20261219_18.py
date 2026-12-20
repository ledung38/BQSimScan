"""
Alpha AI 4h 20261219_18: [TREND_QUAL] Omega180_PBZ_T20_s24
Economic mechanism:
  30-day (180-bar) Omega Ratio trend-quality alpha paired with stationary PerpBasis Z-score
  (ZERO BTC DD gate, ZERO top_ls_ratio, ZERO FundingRate):
  Selects TOP20 active spot coins whose 180-bar gain-to-loss ratio (mean(max(ret,0)) /
  mean(max(-ret,0))) exceeds omega_th (1.35) AND 18-bar perp_basis Z-score vs 30d is
  improving (pb_z > 0.0). Weighted by (omega - 1.0) over squared 60-bar downside vol on a
  24-bar (4-day) stateless grid (MaxCorr_IS = 0.570 vs alpha_4h_11).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 24))
        self.omega_bars = int(xml_node.get("omega_bars", 180))
        self.omega_th = float(xml_node.get("omega_th", 1.35))
        self.pb_short = int(xml_node.get("pb_short", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.pb = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]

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
        min_req = max(self.omega_bars, self.z_long, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_vol_win = self.ret[d - self.vol_bars + 1 : d + 1]
        ret_om_win = self.ret[d - self.omega_bars + 1 : d + 1]
        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)
        min_o_obs = max(1, self.omega_bars // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue

            rv_col = ret_vol_win[:, i]
            rv_fin = rv_col[np.isfinite(rv_col)]
            if len(rv_fin) < min_v_obs:
                continue
            rm = float(np.mean(rv_fin))
            rv = float(np.mean(rv_fin * rv_fin)) - rm * rm
            if math.sqrt(max(rv, 0.0)) <= self.vol_floor:
                continue

            om_col = ret_om_win[:, i]
            om_fin = om_col[np.isfinite(om_col)]
            if len(om_fin) < min_o_obs:
                continue
            gains = float(np.mean(np.maximum(om_fin, 0.0)))
            losses = max(float(np.mean(np.maximum(-om_fin, 0.0))), 1e-6)
            omega = gains / losses
            if omega <= self.omega_th:
                continue

            pbz = self._zscore_col(self.pb[:, i], d, self.pb_short, self.z_long)
            if not (math.isfinite(pbz) and pbz > self.pb_z_th):
                continue

            neg_r = np.minimum(rv_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (omega - 1.0) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
