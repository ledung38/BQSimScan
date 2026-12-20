"""
Alpha AI 1D 20261218_45: [OFI_FLOW] EW20WinRate_OFI20_AltL1
Economic mechanism:
  Market persistence / breadth win-rate regime: enters when the equal-weighted TOP20
  market exhibits persistent positive-day win rate (> wr_th over wr_days) while BTC
  is above its 150-day macro SMA. Allocates across alternative L1 smart-contract
  platforms filtered by positive 20-day OFI (> ofi_min) and weighted by 20-day OFI
  divided by squared 20-day downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.wr_days = int(xml_node.get("wr_days", 18))
        self.wr_th = float(xml_node.get("wr_th", 0.58))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.ofi_days = int(xml_node.get("ofi_days", 20))
        self.ofi_min = float(xml_node.get("ofi_min", -0.01))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid20 = global_data["TOP20"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.target_idxs = []
        target_set = {"SOLUSDT", "AVAXUSDT", "NEARUSDT", "SUIUSDT", "TONUSDT", "DOTUSDT", "ATOMUSDT", "APTUSDT", "ADAUSDT"}
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in target_set:
                self.target_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.wr_days, self.macro_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None or not self.target_idxs:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_win = self.ret[d - self.wr_days + 1 : d + 1, :]
        v_win = self.valid20[d - self.wr_days + 1 : d + 1, :]
        mask = v_win & np.isfinite(r_win)
        cnt = np.sum(mask, axis=1)
        if np.any(cnt < 4):
            return
        ew20_r = np.sum(np.where(mask, r_win, 0.0), axis=1) / cnt
        win_rate = float(np.mean(ew20_r > 0.0))
        if win_rate <= self.wr_th:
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
