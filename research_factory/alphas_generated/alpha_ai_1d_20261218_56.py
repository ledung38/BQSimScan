"""
Alpha AI 1D 20261218_56: [LEAD_LAG] BTCDom35_LowBeta_T10
Economic mechanism:
  Low-beta defensive rotation during BTC dominance: when BTC outperforms the
  equal-weighted TOP30 universe over 35 days (spread t-stat > dom_th) while above
  its 100-day macro SMA, dynamically allocates across low-BTC-beta TOP10 coins
  (0.05 < 14d btc_beta < beta_max) weighted by (1.2 - btc_beta) / dnvol20^2.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.dom_days = int(xml_node.get("dom_days", 35))
        self.dom_th = float(xml_node.get("dom_th", 0.50))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.beta_days = int(xml_node.get("beta_days", 14))
        self.beta_max = float(xml_node.get("beta_max", 1.10))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.beta = global_data["btc_beta"]
        self.valid10 = global_data["TOP10"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.dom_days, self.macro_days, self.beta_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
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

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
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
            b_i = self.beta[d - self.beta_days + 1 : d + 1, ii]
            b_fin = b_i[np.isfinite(b_i)]
            if len(b_fin) < max(5, self.beta_days // 2):
                continue
            b_mu = float(np.mean(b_fin))
            if not (0.05 < b_mu < self.beta_max):
                continue
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            wt = max(1.20 - b_mu, 0.05) / (dn_vol * dn_vol)
            if np.isfinite(wt) and wt > 0.0:
                self.alpha[ii] = wt
