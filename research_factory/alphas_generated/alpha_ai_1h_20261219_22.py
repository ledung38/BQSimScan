"""
Alpha AI 1h 20261219_22: [CS_MOM] RiskAdjMom168_PerpBasisFloor_T20_s48
Economic mechanism:
  48h-stepped TOP20 spot coins with 168h risk-adjusted momentum (ret168 / (vol168 * sqrt(168))) > z_th
  AND 48h mean perp_basis > pb_floor (avoiding deep perp backwardation / crash regimes),
  requiring at least min_coins passing simultaneously, weighted by excess risk-adjusted momentum
  divided by squared 168h downside volatility. Zero FundingRate, zero OFI.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.mom_hrs = int(xml_node.get("mom_hrs", 168))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.pb_hrs = int(xml_node.get("pb_hrs", 48))
        self.z_th = float(xml_node.get("z_th", 0.50))
        self.pb_floor = float(xml_node.get("pb_floor", -0.0005))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.perp_basis = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.mom_hrs, self.vol_hrs, self.pb_hrs) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_hrs)
        if d < min_req:
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        close_prev = self.close[d - self.mom_hrs]
        ret_win = self.ret[d - self.vol_hrs + 1 : d + 1]
        pb_win = self.perp_basis[d - self.pb_hrs + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        sqrt_vol_hrs = math.sqrt(float(self.vol_hrs))
        min_pb_obs = max(1, self.pb_hrs // 4)
        min_ret_obs = max(1, self.vol_hrs // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
                continue
            c_now = float(close_d[i])
            c_old = float(close_prev[i])
            if not (math.isfinite(c_now) and math.isfinite(c_old) and c_now > 0.0 and c_old > 0.0):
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

            ret_mom = c_now / c_old - 1.0
            rar = ret_mom / max(vol * sqrt_vol_hrs, 1e-4)
            if rar <= self.z_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (rar - self.z_th + 0.1) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
