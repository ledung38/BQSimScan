"""
Alpha AI 1D 20261218_51: [OFI_FLOW] DualBTCBNB_CMF21_OFI20_T10NB
Economic mechanism:
  Dual-anchor intraday accumulation flow regime: enters when EITHER BTC OR BNB
  exhibits strong 21-day Chaikin Money Flow (CMF > cmf_th) while above its 100-day
  macro SMA. Allocates across non-BTC TOP10 coins with healthy 20-day OFI (> ofi_min),
  weighted by (OFI + 0.05) / squared 20-day downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.cmf_days = int(xml_node.get("cmf_days", 21))
        self.cmf_th = float(xml_node.get("cmf_th", 0.18))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.ofi_days = int(xml_node.get("ofi_days", 20))
        self.ofi_min = float(xml_node.get("ofi_min", -0.01))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.qvol = global_data["quote_volume"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.bnb_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "BNBUSDT":
                self.bnb_idx = i

    def _anchor_ok(self, d, ii):
        if ii is None:
            return False
        c_now = float(self.close[d, ii])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return False
        c_mac = self.close[d - self.macro_days + 1 : d + 1, ii]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return False
        c = self.close[d - self.cmf_days + 1 : d + 1, ii]
        h = self.high[d - self.cmf_days + 1 : d + 1, ii]
        l = self.low[d - self.cmf_days + 1 : d + 1, ii]
        qv = self.qvol[d - self.cmf_days + 1 : d + 1, ii]
        hl = h - l
        ok = np.isfinite(c) & np.isfinite(h) & np.isfinite(l) & np.isfinite(qv) & (hl > 1e-12) & (qv > 0.0)
        if int(np.sum(ok)) < max(7, self.cmf_days // 2):
            return False
        clv = (2.0 * c[ok] - h[ok] - l[ok]) / hl[ok]
        denom = float(np.sum(qv[ok]))
        if denom <= 1.0:
            return False
        return (float(np.sum(clv * qv[ok])) / denom) > self.cmf_th

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.cmf_days, self.macro_days, self.ofi_days, self.vol_days) + 2
        if d < min_req:
            return

        if not (self._anchor_ok(d, self.btc_idx) or self._anchor_ok(d, self.bnb_idx)):
            return

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        for ii in range(n_insts):
            if ii == self.btc_idx or not valid_row[ii]:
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
            if len(o_fin) < 7:
                continue
            o_mean = float(np.mean(o_fin))
            if o_mean <= self.ofi_min:
                continue
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
