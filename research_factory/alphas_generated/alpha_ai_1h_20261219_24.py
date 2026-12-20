"""
Alpha AI 1h 20261219_24: [SESSION] EU_SessionTStat168_PerpBasisFloor_T20_s48
Economic mechanism:
  48h-stepped TOP20 spot coins with positive European-session (07:00-14:00 UTC)
  168h hourly return t-stat (mean_eu_ret / std_eu_ret > tstat_th) AND 48h mean
  perp_basis > pb_floor (-0.0004), requiring at least min_coins (3) passing
  simultaneously, weighted by excess session t-stat over squared 168h downside vol.
  Zero FundingRate, zero OFI.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.sess_hrs = int(xml_node.get("sess_hrs", 168))
        self.hr_start = int(xml_node.get("hr_start", 7))
        self.hr_end = int(xml_node.get("hr_end", 14))
        self.tstat_th = float(xml_node.get("tstat_th", 0.05))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.pb_hrs = int(xml_node.get("pb_hrs", 48))
        self.pb_floor = float(xml_node.get("pb_floor", -0.0004))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.dates = global_data["dates"]
        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.perp_basis = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.sess_hrs, self.vol_hrs, self.pb_hrs) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_hrs)
        if d < min_req:
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_hrs + 1 : d + 1]
        sess_ret_win = self.ret[d - self.sess_hrs + 1 : d + 1]
        sess_ts = self.dates[d - self.sess_hrs + 1 : d + 1]
        sess_hours = (np.asarray(sess_ts, dtype=np.int64) // 3600000) % 24
        eu_mask = (sess_hours >= self.hr_start) & (sess_hours <= self.hr_end)
        pb_win = self.perp_basis[d - self.pb_hrs + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_pb_obs = max(1, self.pb_hrs // 4)
        min_ret_obs = max(1, self.vol_hrs // 4)
        min_sess_obs = max(1, self.sess_hrs // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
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

            sr_col = sess_ret_win[eu_mask, i]
            sr_fin = sr_col[np.isfinite(sr_col)]
            if len(sr_fin) < min_sess_obs:
                continue
            sm = float(np.mean(sr_fin))
            sv = float(np.mean(sr_fin * sr_fin)) - sm * sm
            ssd = math.sqrt(max(sv, 0.0))
            tstat = sm / max(ssd, 1e-4)
            if tstat <= self.tstat_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (tstat - self.tstat_th + 0.05) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
