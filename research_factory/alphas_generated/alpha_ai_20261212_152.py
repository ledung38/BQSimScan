"""
Alpha AI 20261212_152: NEW BASE F77 — Fast 7d Leader Up-Volume Share Impulse (UV7 >= 0.728, 3d hold) + Ex-Leader Sortino 1/rng30^2 k6 sm10.
Archetype B: Very-short-term 7-day volume-buying impulse with 3-day hold paired with our strong Downside-Range Sortino 1/rng30^2 basket.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.uv_days = int(xml_node.get("uv_days", 7))
        self.th = float(xml_node.get("th", 0.728))
        self.hold_days = int(xml_node.get("hold_days", 3))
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

    def _upvol_share(self, t, leader):
        w = self.uv_days + 1
        c = self.close[t - w + 1 : t + 1, leader]
        q = self.quote_volume[t - w + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(q))):
            return 0.5
        r = np.diff(c)
        up = float(np.sum(np.where(r > 0.0, q[1:], 0.0)))
        tot = float(np.sum(q[1:]))
        return (up / tot) if tot > 1e-12 else 0.5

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
        min_req = max(self.uv_days + self.hold_days, self.leader_liq_days, self.rng_days + self.smooth_days) + 5
        if d < min_req:
            return

        leader = self._find_leader(d, self.valid30[di])
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            if self._upvol_share(d - k, leader) >= self.th:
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
