"""
Alpha AI 1D 20261218_55: [TREND_QUAL] BTC_OLSLogTstat30_BnbTrx_InvDnV
Economic mechanism:
  Path-dependent OLS log-price trend smoothness: fits an OLS linear regression of
  log(BTC close) against time over 30 days and computes the slope t-statistic.
  When BTC exhibits a statistically smooth linear uptrend (ols_tstat > ols_th)
  while above its 100-day macro SMA, allocates across the defensive {BNB, TRX} pair
  weighted by inverse squared 20-day downside semivariance (1 / dnvol20^2).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ols_days = int(xml_node.get("ols_days", 30))
        self.ols_th = float(xml_node.get("ols_th", 3.0))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.target_idxs = []
        target_set = {"BNBUSDT", "TRXUSDT"}
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in target_set:
                self.target_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.ols_days, self.macro_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None or not self.target_idxs:
            return

        c_btc = float(self.close[d, self.btc_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return
        c_mac = self.close[d - self.macro_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        c_win = self.close[d - self.ols_days + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0.0):
            return
        y = np.log(c_win)
        w = len(y)
        x = np.arange(w, dtype=np.float64)
        xm = x - float(np.mean(x))
        ym = y - float(np.mean(y))
        sxx = float(np.sum(xm * xm))
        if sxx <= 1e-12:
            return
        b = float(np.sum(xm * ym)) / sxx
        resid = ym - b * xm
        s2 = float(np.sum(resid * resid)) / max(w - 2, 1)
        se = math.sqrt(max(s2 / sxx, 1e-16))
        ols_ts = b / se
        if not np.isfinite(ols_ts) or ols_ts <= self.ols_th:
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
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            wt = 1.0 / (dn_vol * dn_vol)
            if np.isfinite(wt) and wt > 0.0:
                self.alpha[ii] = wt
