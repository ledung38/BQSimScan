"""
Alpha AI 4h 20261219_05: [POSITIONING] ContrarianGLS84_PBFloor_FR_T10_s30
Economic mechanism:
  New-generation positioning + derivatives-shield alpha (from Binance Data Vision):
  Selects TOP10 active spot coins where 14-day (84-bar) retail global long/short ratio
  is NOT overcrowded (< gls_th = 2.6), 7-day (42-bar) perp_basis is above pb_floor (-0.0004,
  avoiding deep bear backwardation), AND 7-day (42-bar) funding_rate is positive (> fr_th = 0.00001).
  Weighted by contrarian positioning headroom over squared 60-bar downside vol on a 30-bar (5-day)
  stateless grid. No redundant BTC SMA gate -> higher OOS activity while retaining the derivatives shield.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 30))
        self.gls_bars = int(xml_node.get("gls_bars", 84))
        self.gls_th = float(xml_node.get("gls_th", 2.6))
        self.pb_bars = int(xml_node.get("pb_bars", 42))
        self.pb_floor = float(xml_node.get("pb_floor", -0.0004))
        self.fr_bars = int(xml_node.get("fr_bars", 42))
        self.fr_th = float(xml_node.get("fr_th", 0.00001))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.glob_ls = global_data["global_ls_ratio"]
        self.pb = global_data["perp_basis"]
        self.fr = global_data["funding_rate"]
        self.valid10 = global_data["TOP10"]

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.gls_bars, self.pb_bars, self.fr_bars, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        gls_win = self.glob_ls[d - self.gls_bars + 1 : d + 1]
        pb_win = self.pb[d - self.pb_bars + 1 : d + 1]
        fr_win = self.fr[d - self.fr_bars + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)
        min_g_obs = max(1, self.gls_bars // 4)
        min_p_obs = max(1, self.pb_bars // 4)
        min_f_obs = max(1, self.fr_bars // 4)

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

            g_col = gls_win[:, i]
            g_fin = g_col[np.isfinite(g_col)]
            if len(g_fin) < min_g_obs:
                continue
            g_mean = float(np.mean(g_fin))
            if g_mean >= self.gls_th:
                continue

            p_col = pb_win[:, i]
            p_fin = p_col[np.isfinite(p_col)]
            if len(p_fin) < min_p_obs:
                continue
            if float(np.mean(p_fin)) <= self.pb_floor:
                continue

            f_col = fr_win[:, i]
            f_fin = f_col[np.isfinite(f_col)]
            if len(f_fin) < min_f_obs:
                continue
            if float(np.mean(f_fin)) <= self.fr_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (self.gls_th + 0.3 - g_mean) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
