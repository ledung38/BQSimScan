"""
Alpha AI 1D 20261218_49: [OFI_FLOW] BTC_CMF21_T10NB
Economic mechanism:
  Intraday accumulation flow regime (Chaikin Money Flow): measures 21-day dollar-volume
  weighted Close Location Value (CLV = (2*close - high - low)/(high - low)). When BTC
  exhibits sustained accumulation (CMF > cmf_th) above its 100d macro SMA, allocates
  across non-BTC TOP10 coins with positive 21d CMF, weighted by (CMF + 0.10) / dnvol20^2.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.cmf_days = int(xml_node.get("cmf_days", 21))
        self.cmf_th = float(xml_node.get("cmf_th", 0.12))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.qvol = global_data["quote_volume"]
        self.ret = global_data["return"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def _cmf(self, d, ii):
        c = self.close[d - self.cmf_days + 1 : d + 1, ii]
        h = self.high[d - self.cmf_days + 1 : d + 1, ii]
        l = self.low[d - self.cmf_days + 1 : d + 1, ii]
        qv = self.qvol[d - self.cmf_days + 1 : d + 1, ii]
        hl = h - l
        ok = np.isfinite(c) & np.isfinite(h) & np.isfinite(l) & np.isfinite(qv) & (hl > 1e-12) & (qv > 0.0)
        if int(np.sum(ok)) < max(5, self.cmf_days // 2):
            return np.nan
        clv = (2.0 * c[ok] - h[ok] - l[ok]) / hl[ok]
        denom = float(np.sum(qv[ok]))
        if denom <= 1.0:
            return np.nan
        return float(np.sum(clv * qv[ok])) / denom

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.cmf_days, self.macro_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        btc_cmf = self._cmf(d, self.btc_idx)
        if not np.isfinite(btc_cmf) or btc_cmf <= self.cmf_th:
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
            cmf_i = self._cmf(d, ii)
            if not np.isfinite(cmf_i) or cmf_i <= 0.0:
                continue
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = max(cmf_i + 0.10, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
