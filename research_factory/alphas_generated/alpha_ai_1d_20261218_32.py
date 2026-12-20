"""
Alpha AI 1D 20261218_32: [VOL_SQZ] FastL1_SelfSortino_OFI
Economic mechanism:
  Self-gated High-Throughput L1 ecosystem strategy (SOL, AVAX, NEAR, SUI, APT):
  computes the sector's own causal equal-weight index 25d rolling Sortino ratio
  (> sortino_th) above its 100d SMA (zero BTC gate, zero broad-market gate).
  Allocates within the L1 basket to coins with healthy 14d OFI, weighted by OFI
  strength divided by squared 20d downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sortino_days = int(xml_node.get("sortino_days", 25))
        self.sortino_th = float(xml_node.get("sortino_th", 1.2))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.025))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        l1_set = {"SOLUSDT", "AVAXUSDT", "NEARUSDT", "SUIUSDT", "APTUSDT"}
        self.l1_idxs = [i for i, tk in enumerate(tickers) if str(tk).upper() in l1_set]

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.sortino_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or not self.l1_idxs:
            return

        # Causal self-gated Fast-L1 equal-weight return & log-index over macro_days
        start = d - self.macro_days + 1
        sec_r = np.zeros(self.macro_days, dtype=np.float64)
        sec_log = np.zeros(self.macro_days, dtype=np.float64)
        acc = 0.0
        for k in range(self.macro_days):
            t = start + k
            vrow = self.valid30[t]
            vals = []
            for ii in self.l1_idxs:
                if vrow[ii]:
                    rv = float(self.ret[t, ii])
                    if np.isfinite(rv):
                        vals.append(max(min(rv, 1.0), -0.5))
            if vals:
                mr = float(np.mean(vals))
                sec_r[k] = mr
                acc += math.log1p(max(mr, -0.95))
            sec_log[k] = acc

        sec_idx = np.exp(sec_log)
        if float(sec_idx[-1]) <= float(np.mean(sec_idx)):
            return

        r_sub = sec_r[-self.sortino_days :]
        mu = float(np.mean(r_sub))
        dn = np.where(r_sub < 0.0, r_sub * r_sub, 0.0)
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
            w = max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
