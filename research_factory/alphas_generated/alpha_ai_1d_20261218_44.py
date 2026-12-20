"""
Alpha AI 1D 20261218_44: [LEAD_LAG] BTCDom_SolBnb_OFI20
Economic mechanism:
  BTC leadership rotation into high-beta/exchange leaders: when BTC outperforms the
  equal-weighted TOP30 universe over 25 days (spread t-stat > dom_th) while BTC is
  above its 150-day macro SMA, allocates across the {SOL, BNB} pair weighted by
  20-day Order Flow Imbalance (OFI) divided by squared 20-day downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.dom_days = int(xml_node.get("dom_days", 25))
        self.dom_th = float(xml_node.get("dom_th", 0.30))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.ofi_days = int(xml_node.get("ofi_days", 20))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.target_idxs = []
        target_set = {"SOLUSDT", "BNBUSDT"}
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in target_set:
                self.target_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.dom_days, self.macro_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None or not self.target_idxs:
            return

        c_now = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.dom_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(r_btc)):
            return

        r_win = self.ret[d - self.dom_days + 1 : d + 1, :]
        v_win = self.valid30[d - self.dom_days + 1 : d + 1, :]
        mask = v_win & np.isfinite(r_win)
        cnt = np.sum(mask, axis=1)
        if np.any(cnt < 5):
            return
        ew_r = np.sum(np.where(mask, r_win, 0.0), axis=1) / cnt

        spread = r_btc - ew_r
        sd = max(float(np.std(spread)), 1e-6)
        tstat = (float(np.mean(spread)) / sd) * math.sqrt(float(self.dom_days))
        if tstat <= self.dom_th:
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
            o_i = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_i[np.isfinite(o_i)]
            o_mean = float(np.mean(o_fin)) if len(o_fin) >= 5 else 0.0
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
