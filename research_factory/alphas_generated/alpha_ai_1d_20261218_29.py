"""
Alpha AI 1D 20261218_29: [VOL_SQZ] EW20Sortino_OFI_SolBnb
Economic mechanism:
  Cross-sectional TOP20 Equal-Weight Index downside-risk regime (30d Sortino ratio
  > sortino_th above 100d EW20 SMA — NO single-coin gate). Allocates across high-growth
  L1/Exchange ecosystem leaders (SOL, BNB, TRX, AVAX, NEAR, SUI, TON) with healthy
  14d OFI, sized by OFI strength / cubed 20d realized volatility.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sortino_days = int(xml_node.get("sortino_days", 30))
        self.sortino_th = float(xml_node.get("sortino_th", 1.40))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]
        self.valid20 = global_data["TOP20"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        basket_set = {"SOLUSDT", "BNBUSDT", "TRXUSDT", "AVAXUSDT", "NEARUSDT", "SUIUSDT", "TONUSDT"}
        self.basket_idxs = [i for i, tk in enumerate(tickers) if str(tk).upper() in basket_set]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.sortino_days, self.ofi_days, self.vol_days) + 2
        if d < min_req:
            return

        start = d - self.macro_days + 1
        ew_r = np.zeros(self.macro_days, dtype=np.float64)
        ew_log = np.zeros(self.macro_days, dtype=np.float64)
        acc = 0.0
        for k in range(self.macro_days):
            t = start + k
            mask = self.valid20[t].astype(bool)
            r_row = self.ret[t, mask]
            fin = r_row[np.isfinite(r_row)]
            if len(fin) >= 3:
                mr = float(np.mean(np.clip(fin, -0.5, 1.0)))
                ew_r[k] = mr
                acc += math.log1p(max(mr, -0.95))
            ew_log[k] = acc

        ew_idx = np.exp(ew_log)
        if float(ew_idx[-1]) <= float(np.mean(ew_idx)):
            return

        r_sub = ew_r[-self.sortino_days :]
        mu = float(np.mean(r_sub))
        dn = np.where(r_sub < 0.0, r_sub * r_sub, 0.0)
        ds = max(float(np.sqrt(np.mean(dn))), 1e-6)
        sortino = (mu / ds) * math.sqrt(float(self.sortino_days))
        if sortino <= self.sortino_th:
            return

        valid_row = self.valid30[d]
        for ii in self.basket_idxs:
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

            w = max(o_mean + 0.04, 0.01) / (vol * vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
