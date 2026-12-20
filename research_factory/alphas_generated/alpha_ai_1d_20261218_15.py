"""
Alpha AI 1D 20261218_15: [RESIDUAL] IdioBreak_OFI_InvVol2
Economic mechanism:
  Selects TOP30 coins generating strong positive idiosyncratic_return (causal BTC-beta
  residual z-score > idio_z_th over idio_days) confirmed by sustained spot buying
  pressure (10d ofi > ofi_s_th and 30d ofi > 0) above 30d SMA, sized by OFI x residual
  strength divided by squared 20d realized volatility.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ofi_short = int(xml_node.get("ofi_short", 10))
        self.idio_days = int(xml_node.get("idio_days", 20))
        self.ofi_long = int(xml_node.get("ofi_long", 30))
        self.sma_days = int(xml_node.get("sma_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_s_th = float(xml_node.get("ofi_s_th", 0.025))
        self.idio_z_th = float(xml_node.get("idio_z_th", 0.30))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.valid30 = global_data["TOP30"]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.idio_days, self.ofi_long, self.sma_days, self.vol_days) + 2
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
            c_fin = c_win[np.isfinite(c_win)]
            if len(c_fin) < max(5, self.sma_days // 2) or c_now <= float(np.mean(c_fin)):
                continue

            os_win = self.ofi[d - self.ofi_short + 1 : d + 1, ii]
            os_fin = os_win[np.isfinite(os_win)]
            if len(os_fin) < max(3, self.ofi_short // 2):
                continue
            os_mean = float(np.mean(os_fin))
            if os_mean <= self.ofi_s_th:
                continue

            ol_win = self.ofi[d - self.ofi_long + 1 : d + 1, ii]
            ol_fin = ol_win[np.isfinite(ol_win)]
            if len(ol_fin) < max(5, self.ofi_long // 2) or float(np.mean(ol_fin)) <= 0.0:
                continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = max(float(np.std(r_fin)), 0.01)

            id_win = self.idio_ret[d - self.idio_days + 1 : d + 1, ii]
            id_fin = id_win[np.isfinite(id_win)]
            if len(id_fin) < max(5, self.idio_days // 2):
                continue
            idio_z = float(np.sum(id_fin)) / (vol * math.sqrt(float(self.idio_days)))
            if idio_z <= self.idio_z_th:
                continue

            w = os_mean * (1.0 + idio_z) / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
