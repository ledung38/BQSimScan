"""
Alpha AI 1D 20261218_13: [DERIV] PerpBasis_Shift_OFI_InvVol
Economic mechanism:
  Combines derivatives positioning improvement (5d perp_basis > 30d perp_basis and not
  in deep backwardation, NaN-safe for early IS) with sustained spot order-flow imbalance
  (12d mean ofi > ofi_th) and medium-term trend confirmation (close > 30d SMA).
  Positions are weighted by OFI strength divided by 20d realized volatility.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.basis_long = int(xml_node.get("basis_long", 30))
        self.ofi_days = int(xml_node.get("ofi_days", 12))
        self.basis_short = int(xml_node.get("basis_short", 5))
        self.sma_days = int(xml_node.get("sma_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_th = float(xml_node.get("ofi_th", 0.025))
        self.basis_floor = float(xml_node.get("basis_floor", -0.0005))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.basis_long, self.ofi_days, self.sma_days, self.vol_days) + 2
        if d < min_req:
            return

        valid_row = self.valid30[d]
        n_insts = len(self.alpha)

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            c_win = self.close[d - self.sma_days + 1 : d + 1, ii]
            if not np.all(np.isfinite(c_win)):
                continue
            sma_val = float(np.mean(c_win))
            if sma_val <= 0.0 or c_now <= sma_val:
                continue

            ofi_win = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            if len(ofi_fin) < max(3, self.ofi_days // 2):
                continue
            ofi_mean = float(np.mean(ofi_fin))
            if ofi_mean <= self.ofi_th:
                continue

            # NaN-safe perp_basis shift confirmation
            b_long = self.perp_basis[d - self.basis_long + 1 : d + 1, ii]
            b_short = b_long[-self.basis_short :]
            bl_fin = b_long[np.isfinite(b_long)]
            bs_fin = b_short[np.isfinite(b_short)]
            if len(bl_fin) >= max(5, self.basis_long // 2) and len(bs_fin) >= max(2, self.basis_short // 2):
                bm_s = float(np.mean(bs_fin))
                bm_l = float(np.mean(bl_fin))
                if not (bm_s > bm_l and bm_s > self.basis_floor):
                    continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = max(float(np.std(r_fin)), 0.01)

            w = ofi_mean / vol
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
