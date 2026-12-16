"""
Alpha AI 20261212_117: NEW BASE F20 — 120d NH-NL Breadth (>= 0.25, 15d Hold) + Non-Leader TOP30 Sortino 1/rng30^2 Top-6.
Combines 120d New-High minus New-Low breadth (ZERO BTC-MFI/Omega) with our orthogonal Downside-Range Sortino basket
(log(qv30)*ret30/dnrng30 weighted by 1/rng30^2, 7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.nh_days = int(xml_node.get("nh_days", 120))
        self.nhnl_th = float(xml_node.get("nhnl_th", 0.25))
        self.hold_days = int(xml_node.get("hold_days", 15))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.range_days = int(xml_node.get("range_days", 30))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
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

    def _nhnl(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, nh, nl = 0, 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - self.nh_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c)) or np.any(c <= 0) or float(c[-1]) < self.min_price:
                continue
            cnt += 1
            c_now = float(c[-1])
            if c_now >= float(np.max(c)):
                nh += 1
            if c_now <= float(np.min(c)):
                nl += 1
        return ((nh - nl) / cnt) if cnt >= 10 else 0.0

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.range_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c = self.close[t - win_len + 1 : t + 1, ii]
            if not np.all(np.isfinite(c)) or np.any(c <= 0):
                continue
            c_now = float(c[-1])
            if c_now < self.min_price or c_now <= float(np.mean(c[-self.coin_sma_days :])):
                continue
            c_r = c[-(self.range_days + 1) :]
            ret_w = (c_now / float(c_r[0])) - 1.0
            if ret_w <= 0.0:
                continue
            h_w = self.high[t - self.range_days + 1 : t + 1, ii]
            l_w = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_w)) or not np.all(np.isfinite(l_w)):
                continue
            rets = np.diff(c_r) / np.maximum(c_r[:-1], 1e-12)
            hl_r = (h_w - l_w) / np.maximum(c_r[1:], 1e-9)
            rng30 = float(np.mean(hl_r))
            dn_rng = float(np.mean(np.where(rets < 0.0, hl_r, 0.0)))
            if not np.isfinite(dn_rng) or dn_rng <= 1e-6 or not np.isfinite(rng30) or rng30 <= 1e-6:
                continue
            q30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(q30) or q30 <= 0:
                continue
            inv_r = 1.0 / max(rng30, 0.005)
            cands.append((np.log1p(q30 / 1e6) * (ret_w / dn_rng), ii, inv_r * inv_r))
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
        min_req = max(self.nh_days + self.hold_days, self.leader_liq_days, self.range_days + self.smooth_days) + 5
        if d < min_req:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            if self._nhnl(t, self.valid30[t + 1]) >= self.nhnl_th:
                regime_on = True
                break

        if not regime_on:
            return

        leader = self._find_leader(d, self.valid30[di])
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
