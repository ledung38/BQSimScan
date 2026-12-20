"""
Alpha AI 1D 20261218_50: [VOL_SQZ] BTC_Donchian30_OFI20_T10NB
Economic mechanism:
  Range-breakout regime: enters when BTC closes near the top of its 30-day high-low
  Donchian channel ((close - low30)/(high30 - low30) > pos_th) while above its 100-day
  macro SMA. Allocates across non-BTC TOP10 coins with positive 20-day OFI (> ofi_min),
  weighted by (OFI + 0.05) / squared 20-day downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.range_days = int(xml_node.get("range_days", 30))
        self.pos_th = float(xml_node.get("pos_th", 0.85))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.ofi_days = int(xml_node.get("ofi_days", 20))
        self.ofi_min = float(xml_node.get("ofi_min", -0.01))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.range_days, self.macro_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        h_win = self.high[d - self.range_days + 1 : d + 1, self.btc_idx]
        l_win = self.low[d - self.range_days + 1 : d + 1, self.btc_idx]
        if not (np.all(np.isfinite(h_win)) and np.all(np.isfinite(l_win))):
            return
        hi = float(np.max(h_win))
        lo = float(np.min(l_win))
        if hi <= lo:
            return
        dpos = (c_btc - lo) / (hi - lo)
        if dpos <= self.pos_th:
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
