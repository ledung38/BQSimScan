"""
Alpha AI 1h 20261214_03: [VOL_SQZ] SqueezeBreak72h — Fixes 1h fee-drag via 12h-stepped rebalance + 72h hold.
Enters when Leader 24h ATR compresses (<0.85 * 168h ATR) within last 24h and breaks out to a 72h high.
Holds TOP10 coins above 168h SMA ranked by log(qv168)/dvol168 (top-4, 48h smooth on 12h grid).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 12))
        self.brk_hrs = int(xml_node.get("brk_hrs", 72))
        self.base_hrs = int(xml_node.get("base_hrs", 168))
        self.sqz_ratio = float(xml_node.get("sqz_ratio", 0.85))
        self.hold_hrs = int(xml_node.get("hold_hrs", 72))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]
        self.valid10 = global_data["TOP10"]

    def _find_leader(self, t, valid_row):
        n_insts = len(self.alpha)
        best_ii, best_qv = -1, -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            q = self.quote_volume[t - self.base_hrs + 1 : t + 1, ii]
            if np.all(np.isfinite(q)):
                mq = float(np.median(q))
                if mq > best_qv:
                    best_qv, best_ii = mq, ii
        return best_ii

    def _trigger(self, t, leader):
        c = self.close[t - self.base_hrs + 1 : t + 1, leader]
        h = self.high[t - self.base_hrs + 1 : t + 1, leader]
        l = self.low[t - self.base_hrs + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return False
        if float(c[-1]) < float(np.max(c[-self.brk_hrs :])):
            return False
        hl = (h - l) / np.maximum(c, 1e-9)
        atr_base = float(np.mean(hl[:-1]))
        atr_short = float(np.mean(hl[-25:-1]))
        return atr_base > 1e-9 and (atr_short <= self.sqz_ratio * atr_base)

    def _grid_basket(self, t, valid10_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid10_row[ii]:
                continue
            c = self.close[t - self.base_hrs : t + 1, ii]
            q = self.quote_volume[t - self.base_hrs + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(q))):
                continue
            if float(c[-1]) < self.min_price or float(c[-1]) <= float(np.mean(c[1:])):
                continue
            rets = np.diff(c) / np.maximum(c[:-1], 1e-12)
            dn = np.minimum(rets, 0.0)
            dvol = float(np.sqrt(np.mean(dn * dn)))
            mq = float(np.mean(q))
            if not np.isfinite(dvol) or dvol <= 1e-5 or mq <= 0:
                continue
            cands.append((np.log1p(mq / 1e5) / dvol, ii, 1.0 / max(dvol, 0.002)))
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
        t_anchor = d - (d % self.step_hrs)
        min_req = self.base_hrs + self.hold_hrs + 4 * self.step_hrs + 5
        if t_anchor < min_req:
            return

        leader = self._find_leader(t_anchor, self.valid30[t_anchor + 1])
        if leader < 0:
            return

        regime_on = False
        for k in range(0, self.hold_hrs, 6):
            if self._trigger(t_anchor - k, leader):
                regime_on = True
                break
        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(4):
            tb = t_anchor - s * self.step_hrs
            b = self._grid_basket(tb, self.valid10[tb + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
