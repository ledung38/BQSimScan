"""
Alpha AI 4h 20261219_03: [POSITIONING] ContrarianGLS42_TStat120_Macro300_T10_s36
Economic mechanism:
  New-generation positioning + trend-quality alpha (from Binance Data Vision):
  When BTC is above its 300-bar (50-day) SMA macro filter, selects TOP10 active spot coins
  with strong 20-day risk-adjusted trend quality (120-bar return t-stat > tstat_th)
  WHERE retail futures accounts are NOT overcrowded long (42-bar mean global_ls_ratio < gls_th)
  — capturing clean institutional trends before retail FOMO peaks. Weighted by contrarian
  headroom over squared 60-bar downside vol on a low-turnover 36-bar (6-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 36))
        self.macro_bars = int(xml_node.get("macro_bars", 300))
        self.gls_bars = int(xml_node.get("gls_bars", 42))
        self.gls_th = float(xml_node.get("gls_th", 2.0))
        self.tstat_bars = int(xml_node.get("tstat_bars", 120))
        self.tstat_th = float(xml_node.get("tstat_th", 0.8))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.glob_ls = global_data["global_ls_ratio"]
        self.valid10 = global_data["TOP10"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.macro_bars, self.gls_bars, self.tstat_bars, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        # 1. BTC Macro Trend Filter (50-day SMA on 4h bars)
        btc_c = float(self.close[d, self.btc_idx])
        btc_win = self.close[d - self.macro_bars + 1 : d + 1, self.btc_idx]
        btc_fin = btc_win[np.isfinite(btc_win)]
        if not (math.isfinite(btc_c) and btc_c > 0.0) or len(btc_fin) < max(1, self.macro_bars // 4):
            return
        if btc_c <= float(np.mean(btc_fin)):
            return

        # 2. TOP10 Contrarian Global L/S + 20-day Return T-Stat
        top10 = self.valid10[d]
        close_d = self.close[d]
        ret_vol_win = self.ret[d - self.vol_bars + 1 : d + 1]
        ret_ts_win = self.ret[d - self.tstat_bars + 1 : d + 1]
        gls_win = self.glob_ls[d - self.gls_bars + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)
        min_ts_obs = max(1, self.tstat_bars // 4)
        min_g_obs = max(1, self.gls_bars // 4)
        sqrt_ts = math.sqrt(float(self.tstat_bars))

        cnt = 0
        for i in range(n):
            if not top10[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue

            rv_col = ret_vol_win[:, i]
            rv_fin = rv_col[np.isfinite(rv_col)]
            if len(rv_fin) < min_v_obs:
                continue
            rvm = float(np.mean(rv_fin))
            rvv = float(np.mean(rv_fin * rv_fin)) - rvm * rvm
            if math.sqrt(max(rvv, 0.0)) <= self.vol_floor:
                continue

            g_col = gls_win[:, i]
            g_fin = g_col[np.isfinite(g_col)]
            if len(g_fin) < min_g_obs:
                continue
            g_mean = float(np.mean(g_fin))
            if g_mean >= self.gls_th:
                continue

            ts_col = ret_ts_win[:, i]
            ts_fin = ts_col[np.isfinite(ts_col)]
            if len(ts_fin) < min_ts_obs:
                continue
            tm = float(np.mean(ts_fin))
            tv = float(np.mean(ts_fin * ts_fin)) - tm * tm
            tstat = tm / max(math.sqrt(max(tv, 0.0)), 1e-4) * sqrt_ts
            if tstat <= self.tstat_th:
                continue

            neg_r = np.minimum(rv_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (self.gls_th + 0.3 - g_mean) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
