"""
Alpha AI 1h 20261219_25: [BREAKOUT] NearHigh336_PerpBasisFloor72_T20_s72
Economic mechanism:
  Lower-turnover 72h-stepped refinement of near-miss alpha_23 (OOS=0.79, WF=4/4):
  selects TOP20 spot coins trading within 7% of their 14-day (336h) rolling high
  (close / max_high_336h >= 0.93) AND 72h mean perp_basis > -0.0004,
  requiring at least 3 coins passing simultaneously, weighted by breakout proximity
  over squared 168h downside volatility. Zero FundingRate, zero OFI.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.hi_hrs = int(xml_node.get("hi_hrs", 336))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.pb_hrs = int(xml_node.get("pb_hrs", 72))
        self.hi_ratio_th = float(xml_node.get("hi_ratio_th", 0.93))
        self.pb_floor = float(xml_node.get("pb_floor", -0.0004))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.ret = global_data["return"]
        self.perp_basis = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.hi_hrs, self.vol_hrs, self.pb_hrs) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_hrs)
        if d < min_req:
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        hi_win = self.high[d - self.hi_hrs + 1 : d + 1]
        ret_win = self.ret[d - self.vol_hrs + 1 : d + 1]
        pb_win = self.perp_basis[d - self.pb_hrs + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_pb_obs = max(1, self.pb_hrs // 4)
        min_ret_obs = max(1, self.vol_hrs // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue

            h_col = hi_win[:, i]
            h_fin = h_col[np.isfinite(h_col)]
            if len(h_fin) == 0:
                continue
            h_max = float(np.max(h_fin))
            if h_max <= 0.0:
                continue
            ratio = c_now / h_max
            if ratio < self.hi_ratio_th:
                continue

            r_col = ret_win[:, i]
            r_fin = r_col[np.isfinite(r_col)]
            if len(r_fin) < min_ret_obs:
                continue
            r_mean = float(np.mean(r_fin))
            r_var = float(np.mean(r_fin * r_fin)) - r_mean * r_mean
            vol = math.sqrt(max(r_var, 0.0))
            if vol <= self.vol_floor:
                continue

            pb_col = pb_win[:, i]
            pb_fin = pb_col[np.isfinite(pb_col)]
            if len(pb_fin) < min_pb_obs:
                continue
            pb_m = float(np.mean(pb_fin))
            if pb_m <= self.pb_floor:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (ratio - self.hi_ratio_th + 0.02) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
