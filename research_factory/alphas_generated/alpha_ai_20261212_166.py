"""
Alpha AI 20261212_166: NEW BASE F87 — Leader 14d Chandelier Rally-From-Trough ((Close - min14(Low))/ATR14 >= 4.043, 12d hold) + Ex-Leader Sortino 1/rng30^2 k6 sm10.
Combines F87 14d Chandelier 12d hold (IS MaxCorr ~0.573) with our strong 2026 Downside-Range Sortino 1/rng30^2 basket.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ch_days = int(xml_node.get("ch_days", 14))
        self.th = float(xml_node.get("th", 4.043))
        self.hold_days = int(xml_node.get("hold_days", 12))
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

    def _chand(self, t, leader):
        w = self.ch_days
        c = self.close[t - w + 1 : t + 1, leader]
        h = self.high[t - w + 1 : t + 1, leader]
        l = self.low[t - w + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return 0.0
        atr = float(np.mean(h - l))
        return (float(c[-1]) - float(np.min(l))) / atr if atr > 1e-9 else 0.0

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
        min_req = max(self.ch_days + self.hold_days, self.leader_liq_days, self.rng_days + self.smooth_days) + 5
        if d < min_req:
            return

        leader = self._find_leader(d, self.valid30[di])
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            if self._chand(d - k, leader) >= self.th:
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
