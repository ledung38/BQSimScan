"""
Alpha AI 20261212_121: NEW BASE F28 — Intraday Buying-Pressure Breadth (CMF30 >= 0.08 on >= 60% of TOP30, 7d Hold) + TOP10 dnrng30.
Pure intraday microstructure breadth: computes 30d Chaikin Money Flow (volume-weighted Close Location Value) for every
coin in TOP30. When >= 60% of TOP30 show institutional accumulation (CMF30 >= 0.08, held 7d), invests in top-4
uptrending TOP10 coins (close > 15d SMA) ranked by log(qv30)/dnrng30 (7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _cmf(h, l, c, qv):
    hl = h - l
    mfm = np.where(hl > 1e-12, ((c - l) - (h - c)) / np.maximum(hl, 1e-12), 0.0)
    tq = float(np.sum(qv))
    return float(np.sum(mfm * qv)) / tq if tq > 1e-12 else 0.0


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.cmf_days = int(xml_node.get("cmf_days", 30))
        self.cmf_th = float(xml_node.get("cmf_th", 0.08))
        self.br_th = float(xml_node.get("br_th", 0.60))
        self.hold_days = int(xml_node.get("hold_days", 7))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 15))
        self.range_days = int(xml_node.get("range_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]
        self.valid10 = global_data["TOP10"]

    def _cmf_breadth(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, ok = 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - self.cmf_days + 1 : t + 1, ii]
            h = self.high[t - self.cmf_days + 1 : t + 1, ii]
            l = self.low[t - self.cmf_days + 1 : t + 1, ii]
            q = self.quote_volume[t - self.cmf_days + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(c > 0) and float(c[-1]) >= self.min_price and np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(q))):
                continue
            cnt += 1
            if _cmf(h, l, c, q) >= self.cmf_th:
                ok += 1
        return (ok / cnt) if cnt >= 10 else 0.0

    def _day_basket(self, t, valid10_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.range_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if not valid10_row[ii]:
                continue
            c = self.close[t - win_len + 1 : t + 1, ii]
            if not np.all(np.isfinite(c)) or np.any(c <= 0):
                continue
            c_now = float(c[-1])
            if c_now < self.min_price or c_now <= float(np.mean(c[-self.coin_sma_days :])):
                continue
            h_w = self.high[t - self.range_days + 1 : t + 1, ii]
            l_w = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_w)) or not np.all(np.isfinite(l_w)):
                continue
            c_r = c[-(self.range_days + 1) :]
            rets = np.diff(c_r) / np.maximum(c_r[:-1], 1e-12)
            hl_r = (h_w - l_w) / np.maximum(c_r[1:], 1e-9)
            dn_rng = float(np.mean(np.where(rets < 0.0, hl_r, 0.0)))
            if not np.isfinite(dn_rng) or dn_rng <= 1e-6:
                continue
            q30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(q30) or q30 <= 0:
                continue
            cands.append((np.log1p(q30 / 1e6) / dn_rng, ii, 1.0 / max(dn_rng, 0.003)))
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
        min_req = max(self.cmf_days + self.hold_days, self.range_days + self.smooth_days) + 5
        if d < min_req:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            if self._cmf_breadth(t, self.valid30[t + 1]) >= self.br_th:
                regime_on = True
                break

        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            t_b = d - s
            b = self._day_basket(t_b, self.valid10[t_b + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
