"""
Alpha AI 1D 20261218_20: [VOL_SQZ] BBZ_OFI_ActiveCrypto
Economic mechanism:
  Bollinger volatility expansion breakout (close > sma + bz_th * std over bb_days)
  on active crypto TOP30 coins (20d realized vol > vol_floor) confirmed by sustained
  positive Order Flow Imbalance (10d ofi > ofi_s_th and 30d ofi > 0). Sized by OFI
  divided by squared 20d realized volatility.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ofi_short = int(xml_node.get("ofi_short", 10))
        self.bb_days = int(xml_node.get("bb_days", 30))
        self.ofi_long = int(xml_node.get("ofi_long", 30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.bz_th = float(xml_node.get("bz_th", 1.6))
        self.ofi_s_th = float(xml_node.get("ofi_s_th", 0.022))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.bb_days, self.ofi_long, self.ofi_short, self.vol_days) + 2
        if d < min_req:
            return

        valid_row = self.valid30[d]
        n_insts = len(self.alpha)

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            c_win = self.close[d - self.bb_days + 1 : d + 1, ii]
            c_fin = c_win[np.isfinite(c_win)]
            if len(c_fin) < max(5, self.bb_days // 2):
                continue
            c_mu = float(np.mean(c_fin))
            c_sd = float(np.std(c_fin))
            if c_sd <= 1e-9 or (c_now - c_mu) / c_sd <= self.bz_th:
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

            w = os_mean / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
