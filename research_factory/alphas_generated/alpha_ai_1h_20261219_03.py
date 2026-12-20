"""
Alpha AI 1h 20261219_03: [CS_MOM] BreadthTS168_InvDnV_T10_s48
Economic mechanism:
  Cross-sectional breadth-gated momentum quality on TOP10 (NO single-coin gate):
  selects TOP10 active crypto assets (hourly vol168 > vol_floor) whose 168-hour
  (7-day) return t-statistic exceeds ts_th. Only invests when at least min_coins
  (5) assets pass simultaneously (staying in cash during broad bear flushes and
  preventing single-coin concentration). Weighted by inverse squared 168h downside
  semivariance, rebalanced on a 48h stateless grid to minimize 15bps fee-drag.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.ts_hrs = int(xml_node.get("ts_hrs", 168))
        self.ts_th = float(xml_node.get("ts_th", 0.30))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 5))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.valid10 = global_data["TOP10"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.ts_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue

            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2):
                continue
            vol = float(np.std(rv_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            r_ts = self.ret[d - self.ts_hrs + 1 : d + 1, ii]
            rt_fin = r_ts[np.isfinite(r_ts)]
            if len(rt_fin) < max(24, self.ts_hrs // 2):
                continue
            sd = max(float(np.std(rt_fin)), 1e-6)
            ts = (float(np.mean(rt_fin)) / sd) * math.sqrt(float(self.ts_hrs))
            if not np.isfinite(ts) or ts <= self.ts_th:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = 1.0 / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
