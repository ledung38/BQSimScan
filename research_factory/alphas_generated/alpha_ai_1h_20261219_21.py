"""
Alpha AI 1h 20261219_21: [OFI_FLOW] HourlyOFIWinRate168_MID20_s72
Economic mechanism:
  Persistent 7-day hourly spot buying consistency on mid-cap crypto (TOP30 ex TOP10,
  NO FundingRate): computes the fraction of hourly bars over 168h with positive OFI.
  Selects mid-cap coins (ranks 11-30) with win-rate > wr_th (0.56), requiring at
  least min_coins (3) passing simultaneously on a 72h stateless grid (completely
  disjoint coin universe from pool alpha 13's TOP10).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.wr_hrs = int(xml_node.get("wr_hrs", 168))
        self.wr_th = float(xml_node.get("wr_th", 0.56))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid10 = global_data["TOP10"]
        self.valid30 = global_data["TOP30"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.wr_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        v30 = self.valid30[d]
        v10 = self.valid10[d]
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not v30[ii] or v10[ii]:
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

            o_w = self.ofi[d - self.wr_hrs + 1 : d + 1, ii]
            o_fin = o_w[np.isfinite(o_w)]
            if len(o_fin) < max(48, self.wr_hrs // 2):
                continue
            wr = float(np.mean(o_fin > 0.0))
            if not np.isfinite(wr) or wr <= self.wr_th:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = max(wr - 0.45, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
