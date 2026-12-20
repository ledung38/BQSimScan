"""
Alpha AI 1h 20261219_05: [DERIV] PosFunding72_OFI48_T20_s48
Economic mechanism:
  Healthy derivatives carry confirmed by spot order flow: selects TOP20 active
  crypto assets with positive 72h average funding_rate (> fr_th, indicating
  institutional perp long demand rather than bear backwardation) AND healthy 48h
  spot OFI (> ofi_floor). Requires at least min_coins (4) passing simultaneously,
  weighted by (ofi48 + 0.05) / squared 168h downside semivariance on a 48h grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.fr_hrs = int(xml_node.get("fr_hrs", 72))
        self.fr_th = float(xml_node.get("fr_th", 0.00003))
        self.ofi_hrs = int(xml_node.get("ofi_hrs", 48))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.005))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 4))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.fr_hrs, self.ofi_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        valid_row = self.valid20[d]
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

            fr_w = self.fr[d - self.fr_hrs + 1 : d + 1, ii]
            fr_fin = fr_w[np.isfinite(fr_w)]
            if len(fr_fin) < 4:
                continue
            if float(np.mean(fr_fin)) <= self.fr_th:
                continue

            o_w = self.ofi[d - self.ofi_hrs + 1 : d + 1, ii]
            o_fin = o_w[np.isfinite(o_w)]
            if len(o_fin) < max(12, self.ofi_hrs // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if not np.isfinite(o_mean) or o_mean <= self.ofi_floor:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
