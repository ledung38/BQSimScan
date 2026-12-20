"""
Alpha AI 1D 20261218_57: [OFI_FLOW] BTC_DollarVolTstat35_BtcBnb
Economic mechanism:
  Dollar-volume-weighted momentum quality: weights daily BTC returns by log(1 + quote_volume)
  so high-participation institutional sessions dominate over thin drift days, and computes
  the 35-day t-statistic. When above dv_th while BTC is above its 100-day macro SMA,
  allocates across the mega-cap {BTC, BNB} core pair weighted by inverse squared 20d
  downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.dv_days = int(xml_node.get("dv_days", 35))
        self.dv_th = float(xml_node.get("dv_th", 1.00))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.qvol = global_data["quote_volume"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.target_idxs = []
        target_set = {"BTCUSDT", "BNBUSDT"}
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in target_set:
                self.target_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.dv_days, self.macro_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None or not self.target_idxs:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.dv_days + 1 : d + 1, self.btc_idx]
        qv_btc = self.qvol[d - self.dv_days + 1 : d + 1, self.btc_idx]
        if not (np.all(np.isfinite(r_btc)) and np.all(np.isfinite(qv_btc))):
            return
        dvr = r_btc * np.log1p(np.maximum(qv_btc, 0.0))
        sd = max(float(np.std(dvr)), 1e-6)
        ts = (float(np.mean(dvr)) / sd) * math.sqrt(float(self.dv_days))
        if not np.isfinite(ts) or ts <= self.dv_th:
            return

        for ii in self.target_idxs:
            c_i = float(self.close[d, ii])
            if not np.isfinite(c_i) or c_i <= 0.0:
                continue
            r_i = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_i[np.isfinite(r_i)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            wt = 1.0 / (dn_vol * dn_vol)
            if np.isfinite(wt) and wt > 0.0:
                self.alpha[ii] = wt
