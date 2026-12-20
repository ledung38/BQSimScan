"""
Alpha AI 1D 20261218_35: [LEAD_LAG] TRXBTC_Tstat_OFIv3_ALT6 (Attempt #2 at IS optimal tstat_th=1.08)
Economic mechanism:
  Dual-anchor liquidity regime combining BTC (institutional crypto beta) and TRX
  (USDT settlement liquidity): equal-weight BTC+TRX 30d return t-statistic > 1.08
  above its 100d SMA. Allocates across non-BTC liquid majors (BNB, SOL, TRX, LINK,
  AVAX, XRP) with healthy 14d OFI, sized by OFI strength / cubed 20d realized vol.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.tstat_days = int(xml_node.get("tstat_days", 30))
        self.tstat_th = float(xml_node.get("tstat_th", 1.08))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        alt_set = {"BNBUSDT", "SOLUSDT", "TRXUSDT", "LINKUSDT", "AVAXUSDT", "XRPUSDT"}
        self.anchor_idxs = []
        self.alt_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u in ("BTCUSDT", "TRXUSDT"):
                self.anchor_idxs.append(i)
            if u in alt_set:
                self.alt_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.tstat_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or len(self.anchor_idxs) < 2:
            return

        start = d - self.macro_days + 1
        duo_r = np.zeros(self.macro_days, dtype=np.float64)
        duo_log = np.zeros(self.macro_days, dtype=np.float64)
        acc = 0.0
        for k in range(self.macro_days):
            t = start + k
            vals = []
            for ii in self.anchor_idxs:
                rv = float(self.ret[t, ii])
                if np.isfinite(rv):
                    vals.append(max(min(rv, 1.0), -0.5))
            if vals:
                mr = float(np.mean(vals))
                duo_r[k] = mr
                acc += math.log1p(max(mr, -0.95))
            duo_log[k] = acc

        duo_idx = np.exp(duo_log)
        if float(duo_idx[-1]) <= float(np.mean(duo_idx)):
            return

        r_sub = duo_r[-self.tstat_days :]
        sd = max(float(np.std(r_sub)), 1e-6)
        tstat = (float(np.mean(r_sub)) / sd) * math.sqrt(float(self.tstat_days))
        if tstat <= self.tstat_th:
            return

        valid_row = self.valid30[d]
        for ii in self.alt_idxs:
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
