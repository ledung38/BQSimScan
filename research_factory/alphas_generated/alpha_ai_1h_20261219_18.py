"""
Alpha AI 1h 20261219_18: [OFI_FLOW] HourlyOFIWinRate72_T20_s48
Economic mechanism:
  Persistent hourly spot buying consistency (NO FundingRate): computes the fraction
  of hourly bars over the past 72h with positive Order Flow Imbalance (ofi > 0).
  Unlike mean OFI (skewed by single-bar spikes), win-rate persistence > wr_th (0.56)
  captures steady multi-day accumulation. Requires at least min_coins (4) TOP20
  active coins passing simultaneously, weighted by (wr - 0.45) / dnvol168^2 on a
  48h stateless grid (MaxCorr ~0.30 vs pool alpha 13).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.wr_hrs = int(xml_node.get("wr_hrs", 72))
        self.wr_th = float(xml_node.get("wr_th", 0.56))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 4))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.wr_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        v20 = self.valid20[d]
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not v20[ii]:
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
            if len(o_fin) < max(24, self.wr_hrs // 2):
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
