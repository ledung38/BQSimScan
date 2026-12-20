"""
Alpha AI 1h 20261219_19: [OFI_FLOW] OFIAccel_PerpBasisFloor_T20_s72
Economic mechanism:
  Order-flow acceleration filtered by derivatives non-backwardation (NO FundingRate):
  selects TOP20 active crypto assets where 24h OFI accelerates above its 168h mean
  (> acc_th), 48h OFI is positive (> 0), AND 48h perp_basis is above basis_floor
  (-0.0006, avoiding deeply backwardated bear traps). Requires at least min_coins (4)
  passing simultaneously on a 72h stateless grid (MaxCorr ~0.18 vs pool alpha 13).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.ofi_short = int(xml_node.get("ofi_short", 24))
        self.ofi_mid = int(xml_node.get("ofi_mid", 48))
        self.ofi_long = int(xml_node.get("ofi_long", 168))
        self.acc_th = float(xml_node.get("acc_th", 0.015))
        self.basis_hrs = int(xml_node.get("basis_hrs", 48))
        self.basis_floor = float(xml_node.get("basis_floor", -0.0006))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 4))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.ofi_long, self.basis_hrs, self.vol_hrs) + 2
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

            b_w = self.perp_basis[d - self.basis_hrs + 1 : d + 1, ii]
            b_fin = b_w[np.isfinite(b_w)]
            if len(b_fin) < max(8, self.basis_hrs // 3):
                continue
            if float(np.mean(b_fin)) <= self.basis_floor:
                continue

            ol_w = self.ofi[d - self.ofi_long + 1 : d + 1, ii]
            om_w = ol_w[-self.ofi_mid :]
            os_w = ol_w[-self.ofi_short :]
            ol_f = ol_w[np.isfinite(ol_w)]
            om_f = om_w[np.isfinite(om_w)]
            os_f = os_w[np.isfinite(os_w)]
            if len(ol_f) < max(24, self.ofi_long // 2) or len(om_f) < max(12, self.ofi_mid // 2) or len(os_f) < max(6, self.ofi_short // 2):
                continue
            if float(np.mean(om_f)) <= 0.0:
                continue
            acc = float(np.mean(os_f)) - float(np.mean(ol_f))
            if not np.isfinite(acc) or acc <= self.acc_th:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = acc / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
