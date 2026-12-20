"""
Alpha AI 1D 20261218_14: [OFI_FLOW] OFI_NearHigh_InvVol2
Economic mechanism:
  Captures institutional spot accumulation near structural 90-day highs: selects TOP30
  coins with sustained positive Order Flow Imbalance (10d mean ofi > ofi_s_th and 30d
  mean ofi > ofi_l_th) trading near their 90d high (close > hi_ratio * max_high_90d),
  sized by OFI strength divided by squared 20d realized volatility.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ofi_short = int(xml_node.get("ofi_short", 10))
        self.hi_days = int(xml_node.get("hi_days", 90))
        self.ofi_long = int(xml_node.get("ofi_long", 30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_s_th = float(xml_node.get("ofi_s_th", 0.024))
        self.ofi_l_th = float(xml_node.get("ofi_l_th", 0.0))
        self.hi_ratio = float(xml_node.get("hi_ratio", 0.85))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.hi_days, self.ofi_long, self.ofi_short, self.vol_days) + 2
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

            h_win = self.high[d - self.hi_days + 1 : d + 1, ii]
            h_fin = h_win[np.isfinite(h_win)]
            if len(h_fin) < max(10, self.hi_days // 2):
                continue
            hi_val = float(np.max(h_fin))
            if hi_val <= 0.0 or c_now <= self.hi_ratio * hi_val:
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
            if len(ol_fin) < max(5, self.ofi_long // 2):
                continue
            if float(np.mean(ol_fin)) <= self.ofi_l_th:
                continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = max(float(np.std(r_fin)), 0.01)

            w = os_mean / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
