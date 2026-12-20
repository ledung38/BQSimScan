"""
Alpha AI 1h 20261219_06: [LEAD_LAG] Idio168_OFI48_T20_s48
Economic mechanism:
  BTC-orthogonal idiosyncratic leadership confirmed by spot order flow: selects
  TOP20 active crypto assets with positive 168h idiosyncratic_return t-stat (> idio_th,
  causal BTC-beta residual) AND positive 48h spot OFI (> 0). Requires at least
  min_coins (4) passing simultaneously, weighted by idio_ts * (ofi48 + 0.05) / dnvol168^2
  on a 48h stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.idio_hrs = int(xml_node.get("idio_hrs", 168))
        self.idio_th = float(xml_node.get("idio_th", 0.30))
        self.ofi_hrs = int(xml_node.get("ofi_hrs", 48))
        self.ofi_floor = float(xml_node.get("ofi_floor", 0.0))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 4))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.idio_hrs, self.ofi_hrs, self.vol_hrs) + 2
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

            id_w = self.idio[d - self.idio_hrs + 1 : d + 1, ii]
            id_fin = id_w[np.isfinite(id_w)]
            if len(id_fin) < max(24, self.idio_hrs // 2):
                continue
            sd_id = max(float(np.std(id_fin)), 1e-6)
            id_ts = (float(np.mean(id_fin)) / sd_id) * math.sqrt(float(self.idio_hrs))
            if not np.isfinite(id_ts) or id_ts <= self.idio_th:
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
            w = id_ts * max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
