"""
Alpha AI 1D 20261218_37: [VOL_SQZ] BTCFastSortino14_OFI_L1
Economic mechanism:
  Fast-horizon downside-risk burst regime: BTC 14d rolling Sortino ratio > sortino_th
  above 150d SMA (captures short multi-week momentum bursts with fast downside-vol exit,
  decorrelated from slower 30d/60d trend systems). Allocates to L1 ecosystem leaders with
  healthy 14d OFI, weighted by OFI strength / squared 20d downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sortino_days = int(xml_node.get("sortino_days", 14))
        self.sortino_th = float(xml_node.get("sortino_th", 1.50))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        l1_set = {
            "SOLUSDT", "AVAXUSDT", "ADAUSDT", "NEARUSDT", "SUIUSDT",
            "TONUSDT", "ATOMUSDT", "DOTUSDT", "TRXUSDT", "BNBUSDT",
        }
        self.btc_idx = None
        self.l1_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in l1_set:
                self.l1_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.sortino_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        b_idx = self.btc_idx
        c_btc = float(self.close[d, b_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return

        c_mac = self.close[d - self.macro_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.sortino_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(r_btc)):
            return
        mu = float(np.mean(r_btc))
        dn = np.where(r_btc < 0.0, r_btc * r_btc, 0.0)
        ds = max(float(np.sqrt(np.mean(dn))), 1e-6)
        sortino = (mu / ds) * math.sqrt(float(self.sortino_days))
        if sortino <= self.sortino_th:
            return

        valid_row = self.valid30[d]
        for ii in self.l1_idxs:
            if not valid_row[ii]:
                continue
            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            o_win = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_win[np.isfinite(o_win)]
            if len(o_fin) < max(3, self.ofi_days // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if o_mean <= self.ofi_floor:
                continue

            dn_c = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn_c))), 0.005)
            w = max(o_mean + 0.04, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
