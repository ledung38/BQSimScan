"""
Alpha AI 20261212_200: NEW BASE F98 — Leader 16d Hull-MA Slope / ATR (>= 0.461) & TOP30 Breadth(>SMA30) >= 0.65 (9d hold) + Ex-Leader Sortino 1/rng30^2 k6 sm10.
Pairs F98 HMA16+Breadth with our orthogonal Ex-Leader Downside-Range Sortino 1/rng30^2 basket.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.hma_n = int(xml_node.get("hma_n", 16))
        self.th = float(xml_node.get("th", 0.461))
        self.br_th = float(xml_node.get("br_th", 0.65))
        self.hold_days = int(xml_node.get("hold_days", 9))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.rng_days = int(xml_node.get("rng_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 10))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]

    def _find_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii, best_qv = -1, -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            q = self.quote_volume[d - self.leader_liq_days + 1 : d + 1, ii]
            if np.all(np.isfinite(q)):
                mq = float(np.median(q))
                if mq > best_qv:
                    best_qv, best_ii = mq, ii
        return best_ii

    @staticmethod
    def _wma(arr):
        n = len(arr)
        w = np.arange(1, n + 1, dtype=np.float64)
        return float(np.dot(arr, w) / np.sum(w))

    def _breadth30(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, ab = 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - 29 : t + 1, ii]
            if np.all(np.isfinite(c)) and np.all(c > 0) and float(c[-1]) >= self.min_price:
                cnt += 1
                if float(c[-1]) > float(np.mean(c)):
                    ab += 1
        return (ab / cnt) if cnt >= 10 else 0.0

    def _trigger(self, t, leader, valid_row):
        n = self.hma_n
        half = max(n // 2, 2)
        sq = max(int(math.sqrt(n)), 2)
        need = n + sq + 2
        c = self.close[t - need + 1 : t + 1, leader]
        h = self.high[t - n + 1 : t + 1, leader]
        l = self.low[t - n + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return False
        atr = float(np.mean(h - l))
        if atr <= 1e-9:
            return False
        raw = []
        for k in range(sq + 1):
            end = len(c) - k
            raw.append(2.0 * self._wma(c[end - half : end]) - self._wma(c[end - n : end]))
        raw = raw[::-1]
        h_now = self._wma(np.array(raw[1:]))
        h_prev = self._wma(np.array(raw[:-1]))
        if ((h_now - h_prev) / atr) < self.th:
            return False
        return self._breadth30(t, valid_row) >= self.br_th

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.rng_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c = self.close[t - win_len + 1 : t + 1, ii]
            h = self.high[t - self.rng_days + 1 : t + 1, ii]
            l = self.low[t - self.rng_days + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
                continue
            if np.any(c <= 0) or float(c[-1]) < self.min_price:
                continue
            if float(c[-1]) <= float(np.mean(c[-self.coin_sma_days :])):
                continue
            c_r = c[-(self.rng_days + 1) :]
            r30 = float(c_r[-1] / c_r[0] - 1.0)
            if r30 <= 0.0:
                continue
            rets = np.diff(c_r) / np.maximum(c_r[:-1], 1e-12)
            hl = (h - l) / np.maximum(c_r[1:], 1e-9)
            rng30 = float(np.mean(hl))
            dnrng = float(np.mean(np.where(rets < 0.0, hl, 0.0)))
            if not np.isfinite(dnrng) or dnrng <= 1e-6 or not np.isfinite(rng30) or rng30 <= 1e-6:
                continue
            q30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(q30) or q30 <= 0:
                continue
            ir = 1.0 / max(rng30, 0.005)
            cands.append((np.log1p(q30 / 1e6) * r30 / dnrng, ii, ir * ir))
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
        min_req = max(35 + self.hold_days, self.leader_liq_days, self.rng_days + self.smooth_days) + 5
        if d < min_req:
            return

        leader = self._find_leader(d, self.valid30[di])
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t_r = d - k
            if self._trigger(t_r, leader, self.valid30[t_r + 1]):
                regime_on = True
                break
        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            t_b = d - s
            b = self._day_basket(t_b, leader, self.valid30[t_b + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
