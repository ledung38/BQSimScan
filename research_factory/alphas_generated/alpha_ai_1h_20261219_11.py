"""
Alpha AI 1h 20261219_11: [OFI_FLOW] DollarOFI72_SMA168_T20_s72
Economic mechanism:
  Whale dollar-volume order-flow surge aligned with 7-day trend: computes
  mean(ofi * quote_volume, 72h) / mean(quote_volume, 168h) so high-liquidity
  institutional sessions dominate over thin drift hours. Selects TOP20 active
  coins trading above their 168h SMA with Dollar-OFI > dof_th, requiring at
  least min_coins (4) passing simultaneously on a 72h stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.dof_hrs = int(xml_node.get("dof_hrs", 72))
        self.dof_th = float(xml_node.get("dof_th", 0.01))
        self.sma_hrs = int(xml_node.get("sma_hrs", 168))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 4))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.qvol = global_data["quote_volume"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.dof_hrs, self.sma_hrs, self.vol_hrs) + 2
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
            c_sma = self.close[d - self.sma_hrs + 1 : d + 1, ii]
            if not np.all(np.isfinite(c_sma)) or c_now <= float(np.mean(c_sma)):
                continue

            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2):
                continue
            vol = float(np.std(rv_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            qv_base = self.qvol[d - self.vol_hrs + 1 : d + 1, ii]
            qvb_fin = qv_base[np.isfinite(qv_base)]
            if len(qvb_fin) < max(24, self.vol_hrs // 2):
                continue
            q_mean = float(np.mean(qvb_fin))
            if q_mean <= 1.0:
                continue

            o_w = self.ofi[d - self.dof_hrs + 1 : d + 1, ii]
            q_w = self.qvol[d - self.dof_hrs + 1 : d + 1, ii]
            ok = np.isfinite(o_w) & np.isfinite(q_w)
            if int(np.sum(ok)) < max(12, self.dof_hrs // 2):
                continue
            dof = float(np.mean(o_w[ok] * q_w[ok])) / q_mean
            if not np.isfinite(dof) or dof <= self.dof_th:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = dof / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
