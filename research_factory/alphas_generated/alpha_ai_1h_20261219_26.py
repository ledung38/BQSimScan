"""
Alpha AI 1h 20261219_26: [MICROSTRUCT] BasisSpreadComp_OFI48_T10_s72
Economic mechanism:
  72h-stepped TOP10 spot coins with calm/compressing intraday perpetual-spot basis range
  (mean48(perp_basis_high - perp_basis_low) / mean168(perp_basis_high - perp_basis_low) < spr_th),
  positive 48h order-flow imbalance (ofi48 > 0), AND 48h mean perp_basis > pb_floor (-0.0006),
  requiring at least min_coins (3) passing simultaneously, weighted by basis-spread compression
  over squared 168h downside volatility. Zero FundingRate.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.short_hrs = int(xml_node.get("short_hrs", 48))
        self.long_hrs = int(xml_node.get("long_hrs", 168))
        self.spr_th = float(xml_node.get("spr_th", 1.05))
        self.ofi_th = float(xml_node.get("ofi_th", 0.0))
        self.pb_floor = float(xml_node.get("pb_floor", -0.0006))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.pb = global_data["perp_basis"]
        self.pb_hi = global_data["perp_basis_high"]
        self.pb_lo = global_data["perp_basis_low"]
        self.valid10 = global_data["TOP10"]

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.short_hrs, self.long_hrs) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_hrs)
        if d < min_req:
            return

        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.long_hrs + 1 : d + 1]
        ofi_win = self.ofi[d - self.short_hrs + 1 : d + 1]
        pb_win = self.pb[d - self.short_hrs + 1 : d + 1]
        spr_s_win = self.pb_hi[d - self.short_hrs + 1 : d + 1] - self.pb_lo[d - self.short_hrs + 1 : d + 1]
        spr_l_win = self.pb_hi[d - self.long_hrs + 1 : d + 1] - self.pb_lo[d - self.long_hrs + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_s_obs = max(1, self.short_hrs // 4)
        min_l_obs = max(1, self.long_hrs // 4)

        cnt = 0
        for i in range(n):
            if not top10[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue

            r_col = ret_win[:, i]
            r_fin = r_col[np.isfinite(r_col)]
            if len(r_fin) < min_l_obs:
                continue
            r_mean = float(np.mean(r_fin))
            r_var = float(np.mean(r_fin * r_fin)) - r_mean * r_mean
            vol = math.sqrt(max(r_var, 0.0))
            if vol <= self.vol_floor:
                continue

            o_col = ofi_win[:, i]
            o_fin = o_col[np.isfinite(o_col)]
            if len(o_fin) < min_s_obs:
                continue
            if float(np.mean(o_fin)) <= self.ofi_th:
                continue

            pb_col = pb_win[:, i]
            pb_fin = pb_col[np.isfinite(pb_col)]
            if len(pb_fin) < min_s_obs:
                continue
            if float(np.mean(pb_fin)) <= self.pb_floor:
                continue

            ss_col = spr_s_win[:, i]
            ss_fin = ss_col[np.isfinite(ss_col)]
            sl_col = spr_l_win[:, i]
            sl_fin = sl_col[np.isfinite(sl_col)]
            if len(ss_fin) < min_s_obs or len(sl_fin) < min_l_obs:
                continue
            spr_s = float(np.mean(ss_fin))
            spr_l = max(float(np.mean(sl_fin)), 1e-6)
            spr_rat = spr_s / spr_l
            if spr_rat >= self.spr_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (self.spr_th + 0.1 - spr_rat) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
