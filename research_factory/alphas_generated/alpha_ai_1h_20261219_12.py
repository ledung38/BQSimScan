"""
Alpha AI 1h 20261219_12: [VOL_SQZ] UpDnVolRatio168_T10_s48
Economic mechanism:
  Asymmetric upside-vs-downside volatility regime: computes 168h upside semideviation
  divided by 168h downside semideviation (upvol168 / dnvol168 > udr_th) across TOP10
  active crypto assets. Only invests when at least min_coins (5) TOP10 coins exhibit
  asymmetric upside volatility dominance simultaneously, weighted by udr / dnvol168^2
  on a 48h stateless grid (ultra-low TVR ~1.9%/bar, IS DD 9.8%).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.udr_th = float(xml_node.get("udr_th", 1.15))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 5))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.valid10 = global_data["TOP10"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = self.vol_hrs + 2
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

            up = np.where(rv_fin > 0.0, rv_fin * rv_fin, 0.0)
            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            up_vol = float(np.sqrt(np.mean(up)))
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            udr = up_vol / dn_vol
            if not np.isfinite(udr) or udr <= self.udr_th:
                continue

            w = udr / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
