"""
Alpha AI 4h 20261219_07: [TLS_Z] TopTraderLS_ZScore_PBZ_Macro300_T20_s36
Economic mechanism:
  Stationary new-generation smart-money positioning alpha (from Binance Data Vision):
  Computes 30-day (180-bar) rolling Z-scores of 18-bar top_ls_ratio (whale/top-trader
  long/short position ratio) and 18-bar perp_basis. When BTC is above its 300-bar SMA,
  selects TOP20 active spot coins where top traders are expanding net long exposure
  above their 30d norm (tls_z > tls_z_th = 0.5) AND perp_basis is improving (pb_z > 0.0),
  weighted by excess top-trader Z-score over squared 60-bar downside vol on a 36-bar grid.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_bars = int(xml_node.get("step_bars", 36))
        self.macro_bars = int(xml_node.get("macro_bars", 300))
        self.short_bars = int(xml_node.get("short_bars", 18))
        self.z_long = int(xml_node.get("z_long", 180))
        self.tls_z_th = float(xml_node.get("tls_z_th", 0.5))
        self.pb_z_th = float(xml_node.get("pb_z_th", 0.0))
        self.vol_bars = int(xml_node.get("vol_bars", 60))
        self.vol_floor = float(xml_node.get("vol_floor", 0.006))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.top_ls = global_data["top_ls_ratio"]
        self.pb = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]
        tickers = list(global_data["tickers"])
        self.btc_idx = tickers.index("BTCUSDT") if "BTCUSDT" in tickers else 0

    def _zscore_col(self, arr, d, sw, lw):
        s_fin = arr[d - sw + 1 : d + 1]
        s_fin = s_fin[np.isfinite(s_fin)]
        l_fin = arr[d - lw + 1 : d + 1]
        l_fin = l_fin[np.isfinite(l_fin)]
        if len(s_fin) < max(1, sw // 4) or len(l_fin) < max(1, lw // 4):
            return float("nan")
        ms = float(np.mean(s_fin))
        ml = float(np.mean(l_fin))
        vl = float(np.mean(l_fin * l_fin)) - ml * ml
        sdl = math.sqrt(max(vl, 0.0))
        if sdl <= 1e-8:
            return float("nan")
        return (ms - ml) / sdl

    def generate(self, di):
        d_raw = di - self.delay
        min_req = max(self.macro_bars, self.z_long, self.vol_bars) + 2
        if d_raw < min_req:
            return
        d = d_raw - (d_raw % self.step_bars)
        if d < min_req:
            return

        btc_c = float(self.close[d, self.btc_idx])
        btc_win = self.close[d - self.macro_bars + 1 : d + 1, self.btc_idx]
        btc_fin = btc_win[np.isfinite(btc_win)]
        if not (math.isfinite(btc_c) and btc_c > 0.0) or len(btc_fin) < max(1, self.macro_bars // 4):
            return
        if btc_c <= float(np.mean(btc_fin)):
            return

        top20 = self.valid20[d]
        close_d = self.close[d]
        ret_win = self.ret[d - self.vol_bars + 1 : d + 1]
        n = len(self.alpha)
        raw_w = np.zeros(n, dtype=np.float64)
        min_v_obs = max(1, self.vol_bars // 4)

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

            tlsz = self._zscore_col(self.top_ls[:, i], d, self.short_bars, self.z_long)
            if not (math.isfinite(tlsz) and tlsz > self.tls_z_th):
                continue
            pbz = self._zscore_col(self.pb[:, i], d, self.short_bars, self.z_long)
            if not (math.isfinite(pbz) and pbz > self.pb_z_th):
                continue

            neg_r = np.minimum(r_fin, 0.0)
            dnv2 = max(float(np.mean(neg_r * neg_r)), 1e-6)
            raw_w[i] = (tlsz - self.tls_z_th + 0.3) / dnv2
            cnt += 1

        if cnt >= self.min_coins:
            self.alpha[:] = raw_w
