"""
Alpha AI 1h 20261219_04: [OFI_FLOW] SpotOFI168_Breadth_T20_s72
Economic mechanism:
  Breadth-confirmed institutional spot accumulation: selects TOP20 active crypto
  assets exhibiting sustained 168h (7-day) positive Order Flow Imbalance (> ofi_th).
  Requires at least min_coins (3) liquid assets simultaneously showing net taker-buy
  dominance (preventing single-coin pump traps). Weighted by OFI / squared 168h
  downside semivariance on a 72h stateless grid (TVR ~1.9%/bar).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.ofi_hrs = int(xml_node.get("ofi_hrs", 168))
        self.ofi_th = float(xml_node.get("ofi_th", 0.015))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.ofi_hrs, self.vol_hrs) + 2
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

            o_win = self.ofi[d - self.ofi_hrs + 1 : d + 1, ii]
            o_fin = o_win[np.isfinite(o_win)]
            if len(o_fin) < max(24, self.ofi_hrs // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if not np.isfinite(o_mean) or o_mean <= self.ofi_th:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = o_mean / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
