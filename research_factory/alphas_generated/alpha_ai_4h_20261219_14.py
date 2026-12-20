"""
Alpha AI 4h 20261219_14: [DERIV_BREADTH] DualFR_OIZ_Breadth_OFI42_T10_s24
Economic mechanism:
  Market-wide Dual Derivatives Breadth alpha (100% orthogonal to alpha_4h_11 — ZERO BTC DD gate,
  ZERO top_ls_ratio, ZERO perp_basis):
  Measures two cross-sectional TOP20 breadths:
    1) Fraction of TOP20 perpetuals with positive 42-bar (7-day) funding_rate > fr_th (0.00003)
    2) Fraction of TOP20 perpetuals with expanding 18-bar log(open_interest) vs 30d (180-bar) norm (oi_z > 0)
  When BOTH breadths >= breadth_th (0.50), allocates across TOP10 active spot coins with positive
  42-bar spot OFI (> ofi_th = 0.0), weighted by (ofi42 + 0.05) over squared 60-bar downside vol
  on a 24-bar (4-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 24))
        self.fr_bars = int(xml_node.get("fr_bars", 42))
        self.fr_th = float(xml_node.get("fr_th", 0.00003))
        self.oi_short = int(xml_node.get("oi_short", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.breadth_th = float(xml_node.get("breadth_th", 0.50))
        self.ofi_bars = int(xml_node.get("ofi_bars", 42))
        self.ofi_th = float(xml_node.get("ofi_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
        self.oi = global_data["open_interest"]
        self.valid10 = global_data["TOP10"]
        self.valid20 = global_data["TOP20"]

    def _oi_z_col(self, arr, d, sw, lw):
        s_col = arr[d - sw + 1 : d + 1]
        l_col = arr[d - lw + 1 : d + 1]
        s_fin = np.log(s_col[np.isfinite(s_col) & (s_col > 0.0)])
        l_fin = np.log(l_col[np.isfinite(l_col) & (l_col > 0.0)])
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
        min_req = max(self.z_long, self.vol_bars, self.fr_bars, self.ofi_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        # 1. Dual TOP20 Derivatives Breadth (Funding + Open Interest Z-Score)
        top20 = self.valid20[d]
        fr_win = self.fr[d - self.fr_bars + 1 : d + 1]
        n = len(self.alpha)
        min_f_obs = max(1, self.fr_bars // 4)
        n_fr_val = 0
        n_fr_pos = 0
        n_oi_val = 0
        n_oi_pos = 0

        for i in range(n):
            if not top20[i]:
                continue
            f_col = fr_win[:, i]
            f_fin = f_col[np.isfinite(f_col)]
            if len(f_fin) >= min_f_obs:
                n_fr_val += 1
                if float(np.mean(f_fin)) > self.fr_th:
                    n_fr_pos += 1
            oiz = self._oi_z_col(self.oi[:, i], d, self.oi_short, self.z_long)
            if math.isfinite(oiz):
                n_oi_val += 1
                if oiz > 0.0:
                    n_oi_pos += 1

        if n_fr_val < 5 or n_oi_val < 5:
            return
        if (float(n_fr_pos) / float(n_fr_val)) < self.breadth_th:
            return
        if (float(n_oi_pos) / float(n_oi_val)) < self.breadth_th:
            return

        # 2. Allocate across TOP10 with positive 42-bar Spot OFI
        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        ofi_win = self.ofi[d - self.ofi_bars + 1 : d + 1]
        min_v_obs = max(1, self.vol_bars // 4)
        min_o_obs = max(1, self.ofi_bars // 4)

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

            o_col = ofi_win[:, i]
            o_fin = o_col[np.isfinite(o_col)]
            if len(o_fin) < min_o_obs:
                continue
            o_mean = float(np.mean(o_fin))
            if o_mean <= self.ofi_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (o_mean + 0.05) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
