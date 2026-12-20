"""
Alpha AI 1D 20261218_24: [TREND_QUAL] BTCLinRegR2_Macro_OFI_ALT6 (Refinement #1 of near-miss 21)
Economic mechanism:
  Refines near-miss alpha 21 (OOS=0.71, 2026=+28.1%, WF=4/4): keeps BTC 30d log-price
  linear regression slope & R^2 trend quality above 150d SMA, and adds per-coin 30d SMA
  trend confirmation + downside semivariance weighting across non-BTC majors (BNB, SOL,
  TRX, LINK, AVAX, XRP) with healthy 14d OFI.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.reg_days = int(xml_node.get("reg_days", 30))
        self.r2_th = float(xml_node.get("r2_th", 0.38))
        self.slope_th = float(xml_node.get("slope_th", 0.002))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.sma_days = int(xml_node.get("sma_days", 30))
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
        self.btc_idx = None
        self.alt_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in alt_set:
                self.alt_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.reg_days, self.sma_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        b_idx = self.btc_idx
        c_btc = float(self.close[d, b_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return

        c_mac = self.close[d - self.macro_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        c_reg = self.close[d - self.reg_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(c_reg)) or np.any(c_reg <= 0.0):
            return
        y = np.log(c_reg.astype(np.float64))
        x = np.arange(self.reg_days, dtype=np.float64)
        xm = x - float(np.mean(x))
        ym = y - float(np.mean(y))
        x_ss = float(np.sum(xm * xm))
        y_ss = float(np.sum(ym * ym))
        if x_ss <= 1e-12 or y_ss <= 1e-12:
            return
        cov = float(np.sum(xm * ym))
        slope = cov / x_ss
        r2 = (cov * cov) / (x_ss * y_ss)
        if slope <= self.slope_th or r2 <= self.r2_th:
            return

        valid_row = self.valid30[d]
        for ii in self.alt_idxs:
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue
            c_win = self.close[d - self.sma_days + 1 : d + 1, ii]
            c_fin = c_win[np.isfinite(c_win)]
            if len(c_fin) < max(5, self.sma_days // 2) or c_now <= float(np.mean(c_fin)):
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

            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = max(o_mean + 0.04, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
