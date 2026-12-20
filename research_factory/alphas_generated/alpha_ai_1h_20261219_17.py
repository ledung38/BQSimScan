"""
Alpha AI 1h 20261219_17: [TREND_QUAL] BreadthTS168_OFI72_T20NB_s48
Economic mechanism:
  Cross-sectional trend quality confirmed by 3-day spot order flow on non-BTC TOP20
  (Target Cell #1, NO FundingRate): selects non-BTC TOP20 active crypto assets with
  168h return t-stat > ts_th AND healthy 72h spot OFI (> ofi_floor), requiring at
  least min_coins (6) coins passing simultaneously. Weighted by (ofi72 + 0.05) /
  squared 168h downside semivariance on a 48h stateless grid (MaxCorr ~0.27 vs 13).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.ts_hrs = int(xml_node.get("ts_hrs", 168))
        self.ts_th = float(xml_node.get("ts_th", 0.20))
        self.ofi_hrs = int(xml_node.get("ofi_hrs", 72))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.01))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 6))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.valid20 = global_data["TOP20"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.ts_hrs, self.ofi_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        v20 = self.valid20[d]
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if ii == self.btc_idx or not v20[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue

            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2):
                continue
            vol = float(np.std(rv_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            r_ts = self.ret[d - self.ts_hrs + 1 : d + 1, ii]
            rt_fin = r_ts[np.isfinite(r_ts)]
            if len(rt_fin) < max(24, self.ts_hrs // 2):
                continue
            sd = max(float(np.std(rt_fin)), 1e-6)
            ts = (float(np.mean(rt_fin)) / sd) * math.sqrt(float(self.ts_hrs))
            if not np.isfinite(ts) or ts <= self.ts_th:
                continue

            o_w = self.ofi[d - self.ofi_hrs + 1 : d + 1, ii]
            o_fin = o_w[np.isfinite(o_w)]
            if len(o_fin) < max(12, self.ofi_hrs // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if not np.isfinite(o_mean) or o_mean <= self.ofi_floor:
                continue

            dn = np.where(rv_fin < 0.0, rv_fin * rv_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.001)
            w = max(o_mean + 0.05, 0.01) / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
