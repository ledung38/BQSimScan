"""
Alpha AI Deriv 06: [DERIV_HYBRID] FRZ60_Macro50_LowCrowd — Cross-Sectional Funding Z-Score confirmed by Leader > SMA50.
Fixes bear-trap bottom-fishing by requiring macro uptrend (Leader > SMA50) alongside Funding Z-score >= 1.15 (7d hold).
Selects TOP10 lowest-funding coins (inv-dnrng30, 7d smooth).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.fast_days = int(xml_node.get("fast_days", 5))
        self.z_days = int(xml_node.get("z_days", 60))
        self.z_th = float(xml_node.get("z_th", 1.15))
        self.macro_sma = int(xml_node.get("macro_sma", 50))
        self.hold_days = int(xml_node.get("hold_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.rng_days = int(xml_node.get("rng_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.funding_rate = global_data["funding_rate"]
        self.valid30 = global_data["TOP30"]
        self.valid10 = global_data["TOP10"]

    def _find_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii, best_qv = -1, -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            q = self.quote_volume[d - self.leader_liq_days + 1 : d + 1, ii]
            if np.all(np.isfinite(q)):
                mq = float(np.median(q))
                if mq > best_qv:
                    best_qv, best_ii = mq, ii
        return best_ii

    def _cs_med_fr(self, t, valid_row):
        n_insts = len(self.alpha)
        vals = []
        for ii in range(n_insts):
            if valid_row[ii]:
                fv = float(self.funding_rate[t, ii])
                if np.isfinite(fv) and abs(fv) > 1e-9:
                    vals.append(fv * 1e4)
        return float(np.median(vals)) if len(vals) >= 8 else np.nan

    def _trigger(self, t, leader):
        c_l = self.close[t - self.macro_sma + 1 : t + 1, leader]
        if not np.all(np.isfinite(c_l)) or float(c_l[-1]) <= float(np.mean(c_l)):
            return False
        ser = []
        for k in range(self.z_days):
            tk = t - self.z_days + 1 + k
            v = self._cs_med_fr(tk, self.valid30[tk + 1])
            if np.isfinite(v):
                ser.append(v)
        if len(ser) < self.z_days // 2:
            return False
        arr = np.array(ser, dtype=np.float64)
        sd = float(np.std(arr))
        if sd <= 1e-6:
            return False
        return ((float(np.mean(arr[-self.fast_days :])) - float(np.mean(arr))) / sd) >= self.z_th

    def _day_basket(self, t, valid10_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = self.rng_days + 1
        for ii in range(n_insts):
            if not valid10_row[ii]:
                continue
            c = self.close[t - win_len + 1 : t + 1, ii]
            h = self.high[t - self.rng_days + 1 : t + 1, ii]
            l = self.low[t - self.rng_days + 1 : t + 1, ii]
            fr7 = self.funding_rate[t - 6 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
                continue
            if np.any(c <= 0) or float(c[-1]) < self.min_price or not np.any(np.abs(fr7) > 1e-9):
                continue
            rets = np.diff(c) / np.maximum(c[:-1], 1e-12)
            hl = (h - l) / np.maximum(c[1:], 1e-9)
            dnrng = float(np.mean(np.where(rets < 0.0, hl, 0.0)))
            if not np.isfinite(dnrng) or dnrng <= 1e-6:
                continue
            q30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(q30) or q30 <= 0:
                continue
            lq = math.log1p(q30 / 1e6)
            mfr7 = float(np.mean(fr7)) * 1e4
            cands.append(((-mfr7) + 0.5 * lq, ii, 1.0 / max(dnrng, 0.003)))
        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0], reverse=True)
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.z_days + self.hold_days, self.leader_liq_days, self.rng_days + self.smooth_days) + 5
        if d < min_req:
            return

        leader = self._find_leader(d, self.valid30[di])
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            if self._trigger(d - k, leader):
                regime_on = True
                break
        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            tb = d - s
            b = self._day_basket(tb, self.valid10[tb + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
