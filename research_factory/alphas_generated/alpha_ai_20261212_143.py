"""
Alpha AI 20261212_143: NEW BASE F70 — TOP30 90d Near-High Breadth (>= 0.429, 5d hold) + Ex-Leader Pure Risk-Adjusted Momentum (ret20/dnrng30).
Zero BTC-MFI/Omega. Measures fraction of TOP30 within 10% of 90d high; pairs with pure momentum/downside-range basket (no log(qv)) for maximum orthogonality.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.nh_days = int(xml_node.get("nh_days", 90))
        self.near_pct = float(xml_node.get("near_pct", 0.90))
        self.th = float(xml_node.get("th", 0.429))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.mom_days = int(xml_node.get("mom_days", 20))
        self.rng_days = int(xml_node.get("rng_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.top_k = int(xml_node.get("top_k", 5))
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

    def _near_high_breadth(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, near = 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - self.nh_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c)) or np.any(c <= 0) or float(c[-1]) < self.min_price:
                continue
            cnt += 1
            if float(c[-1]) >= self.near_pct * float(np.max(c)):
                near += 1
        return (near / cnt) if cnt >= 10 else 0.0

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.rng_days + 1, self.coin_sma_days, self.mom_days + 1)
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
            r_mom = float(c[-1] / c[-(self.mom_days + 1)] - 1.0)
            if r_mom <= 0.0:
                continue
            c_r = c[-(self.rng_days + 1) :]
            rets = np.diff(c_r) / np.maximum(c_r[:-1], 1e-12)
            hl = (h - l) / np.maximum(c_r[1:], 1e-9)
            dnrng = float(np.mean(np.where(rets < 0.0, hl, 0.0)))
            if not np.isfinite(dnrng) or dnrng <= 1e-6:
                continue
            cands.append((r_mom / dnrng, ii, 1.0 / max(dnrng, 0.003)))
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
        min_req = max(self.nh_days + self.hold_days, self.leader_liq_days, self.rng_days + self.smooth_days) + 5
        if d < min_req:
            return

        regime_on = False
        for k in range(self.hold_days):
            t_r = d - k
            if self._near_high_breadth(t_r, self.valid30[t_r + 1]) >= self.th:
                regime_on = True
                break
        if not regime_on:
            return

        leader = self._find_leader(d, self.valid30[di])
        if leader < 0:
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
