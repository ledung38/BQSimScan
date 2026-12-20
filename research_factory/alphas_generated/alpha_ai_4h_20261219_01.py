"""
Alpha AI 4h 20261219_01: [POSITIONING] ContrarianRetailLS_OFI42_Macro300_T20_s18
Economic mechanism:
  New-generation positioning alpha using Binance Futures Global Long/Short Account Ratio
  (from Binance Data Vision) combined with Spot Order Flow Imbalance and BTC macro regime:
  When BTC is above its 300-bar (50-day) SMA macro filter, selects TOP20 active coins
  where retail futures positioning is NOT overcrowded long (24-bar mean global_ls_ratio < gls_th)
  AND 42-bar (7-day) spot OFI is net positive (> ofi_th) — capturing institutional spot
  accumulation while retail traders remain skeptical/short. Weighted by contrarian
  positioning headroom over squared 42-bar downside vol on an 18-bar (3-day) stateless grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 18))
        self.macro_bars = int(xml_node.get("macro_bars", 300))
        self.gls_bars = int(xml_node.get("gls_bars", 24))
        self.gls_th = float(xml_node.get("gls_th", 2.2))
        self.ofi_bars = int(xml_node.get("ofi_bars", 42))
        self.ofi_th = float(xml_node.get("ofi_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 42))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.glob_ls = global_data["global_ls_ratio"]
        self.valid20 = global_data["TOP20"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.macro_bars, self.gls_bars, self.ofi_bars, self.vol_bars) + 2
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

        # 2. Contrarian Retail L/S + Positive Spot OFI across TOP20
        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        ofi_win = self.ofi[d - self.ofi_bars + 1 : d + 1]
        gls_win = self.glob_ls[d - self.gls_bars + 1 : d + 1]

        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)
        min_o_obs = max(1, self.ofi_bars // 4)
        min_g_obs = max(1, self.gls_bars // 4)

        cnt = 0
        for i in range(n):
            if not top20[i]:
                continue
            c_now = float(close_d[i])
            if not (math.isfinite(c_now) and c_now > 0.0):
                continue

            r_col = ret_win[:, i]
            r_fin = r_col[np.isfinite(r_col)]
            if len(r_fin) < min_v_obs:
                continue
            rm = float(np.mean(r_fin))
            rv = float(np.mean(r_fin * r_fin)) - rm * rm
            if math.sqrt(max(rv, 0.0)) <= self.vol_floor:
                continue

            g_col = gls_win[:, i]
            g_fin = g_col[np.isfinite(g_col)]
            if len(g_fin) < min_g_obs:
                continue
            g_mean = float(np.mean(g_fin))
            if g_mean >= self.gls_th:
                continue

            o_col = ofi_win[:, i]
            o_fin = o_col[np.isfinite(o_col)]
            if len(o_fin) < min_o_obs:
                continue
            if float(np.mean(o_fin)) <= self.ofi_th:
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (self.gls_th + 0.3 - g_mean) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
