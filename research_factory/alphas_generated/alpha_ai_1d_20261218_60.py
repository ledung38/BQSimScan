"""
Alpha AI 1D 20261218_60: [LEAD_LAG] DualBTCTRX_Tstat40_LowBetaOFI_T10NB
Economic mechanism:
  Dual-anchor risk-adjusted trend regime (BTC or TRX 40d return t-stat > tstat_th
  while above 100d SMA) paired with low-BTC-beta defensive order-flow selection:
  allocates across non-BTC TOP10 coins with 0.05 < 14d btc_beta < beta_max and
  healthy 14d OFI (> ofi_floor), weighted by (1.3 - btc_beta) * (ofi14 + 0.05) / dnvol20^2.
  Combining low-beta tilt with spot taker-buy flow cuts drawdown and decorrelates
  from high-beta alt baskets.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.tstat_days = int(xml_node.get("tstat_days", 40))
        self.tstat_th = float(xml_node.get("tstat_th", 1.20))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.beta_days = int(xml_node.get("beta_days", 14))
        self.beta_max = float(xml_node.get("beta_max", 1.20))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.beta = global_data["btc_beta"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.trx_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "TRXUSDT":
                self.trx_idx = i

    def _anchor_active(self, d, idx):
        if idx is None:
            return False
        c_now = float(self.close[d, idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return False
        c_mac = self.close[d - self.macro_days + 1 : d + 1, idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return False
        r_w = self.ret[d - self.tstat_days + 1 : d + 1, idx]
        if not np.all(np.isfinite(r_w)):
            return False
        sd = max(float(np.std(r_w)), 1e-6)
        ts = (float(np.mean(r_w)) / sd) * math.sqrt(float(self.tstat_days))
        return bool(np.isfinite(ts) and ts > self.tstat_th)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.tstat_days, self.beta_days, self.ofi_days, self.vol_days) + 2
        if d < min_req:
            return

        if not (self._anchor_active(d, self.btc_idx) or self._anchor_active(d, self.trx_idx)):
            return

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        for ii in range(n_insts):
            if ii == self.btc_idx or not valid_row[ii]:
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

            o_i = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_i[np.isfinite(o_i)]
            if len(o_fin) < max(5, self.ofi_days // 2):
                continue
            o_mu = float(np.mean(o_fin))
            if o_mu <= self.ofi_floor:
                continue

            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = max(1.30 - b_mu, 0.10) * max(o_mu + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
