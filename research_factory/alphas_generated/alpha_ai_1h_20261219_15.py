"""
Alpha AI 1h 20261219_15: [DERIV] PureFundingCarry120_T10_s72
Economic mechanism:
  Pure derivatives carry-demand weighting (NO OFI): selects TOP10 active crypto
  assets with 120h (5-day) positive funding_rate (> fr_th), requiring at least
  min_coins (5) passing simultaneously. Weighted by funding_rate / squared 168h
  downside semivariance on a 72h stateless grid (ultra-low TVR ~1.19%/bar).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.fr_hrs = int(xml_node.get("fr_hrs", 120))
        self.fr_th = float(xml_node.get("fr_th", 0.00003))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 5))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.fr = global_data["funding_rate"]
        self.valid10 = global_data["TOP10"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.fr_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        v10 = self.valid10[d]
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not v10[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue
            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2) or float(np.std(rv_fin)) <= self.vol_floor:
                continue
            fr_w = self.fr[d - self.fr_hrs + 1 : d + 1, ii]
            fr_fin = fr_w[np.isfinite(fr_w)]
            if len(fr_fin) < 8:
                continue
            fr_mu = float(np.mean(fr_fin))
            if not np.isfinite(fr_mu) or fr_mu <= self.fr_th:
                continue
            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = fr_mu / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
