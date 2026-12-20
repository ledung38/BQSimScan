"""
Alpha AI 4h 20261219_09: [SM_DIV_Z] WhaleRetailDivZ_PBZ_OIZ_T10_s48
Economic mechanism:
  Stationary triple-signal new-generation alpha (100% Binance Data Vision + PerpBasis,
  ZERO FundingRate, ZERO BTC SMA gate):
  Computes 30-day (180-bar) rolling Z-scores of 18-bar top_ls_ratio, global_ls_ratio,
  perp_basis, and log(open_interest). Selects TOP10 active spot coins where whales are
  accumulating faster than retail (tls_z - gls_z > div_th = 0.5), perp_basis is improving
  (pb_z > 0.0), AND Open Interest is expanding above its 30d norm (oi_z > 0.0).
  Weighted by excess divergence over squared 60-bar downside vol on a low-turnover 48-bar
  (8-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 48))
        self.short_bars = int(xml_node.get("short_bars", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.div_th = float(xml_node.get("div_th", 0.5))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.oi_z_th = float(xml_node.get("oi_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.top_ls = global_data["top_ls_ratio"]
        self.glob_ls = global_data["global_ls_ratio"]
        self.pb = global_data["perp_basis"]
        self.oi = global_data["open_interest"]
        self.valid10 = global_data["TOP10"]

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
        min_req = max(self.z_long, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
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

            pbz = self._zscore_col(self.pb[:, i], d, self.short_bars, self.z_long)
            if not (math.isfinite(pbz) and pbz > self.pb_z_th):
                continue

            oiz = self._zscore_col(self.oi[:, i], d, self.short_bars, self.z_long, use_log=True)
            if not (math.isfinite(oiz) and oiz > self.oi_z_th):
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (div - self.div_th + 0.3) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
