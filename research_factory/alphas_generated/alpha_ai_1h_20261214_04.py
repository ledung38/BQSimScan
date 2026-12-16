"""
Alpha AI 1h 20261214_04: [BREADTH] NHNL168h_Stepped — Fixes 1h fee-drag via 12h-stepped rebalance + 96h hold (ZERO BTC leader).
Enters when TOP30 168h (7-day) New-High minus New-Low breadth >= 0.20, holding 96h.
Coin selection: TOP20 coins above 72h SMA ranked by ret_72h / rng_168h (top-5, inv-range, 48h smooth on 12h grid).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 12))
        self.nh_hrs = int(xml_node.get("nh_hrs", 168))
        self.th = float(xml_node.get("th", 0.20))
        self.hold_hrs = int(xml_node.get("hold_hrs", 96))
        self.mom_hrs = int(xml_node.get("mom_hrs", 72))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.valid30 = global_data["TOP30"]
        self.valid20 = global_data["TOP20"]

    def _nhnl_breadth(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, nh, nl = 0, 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - self.nh_hrs + 1 : t + 1, ii]
            if not np.all(np.isfinite(c)) or np.any(c <= 0) or float(c[-1]) < self.min_price:
                continue
            cnt += 1
            c_now = float(c[-1])
            if c_now >= float(np.max(c)):
                nh += 1
            if c_now <= float(np.min(c)):
                nl += 1
        return ((nh - nl) / cnt) if cnt >= 10 else 0.0

    def _grid_basket(self, t, valid20_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid20_row[ii]:
                continue
            c = self.close[t - self.nh_hrs + 1 : t + 1, ii]
            h = self.high[t - self.nh_hrs + 1 : t + 1, ii]
            l = self.low[t - self.nh_hrs + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
                continue
            c_now = float(c[-1])
            if c_now < self.min_price or c_now <= float(np.mean(c[-self.mom_hrs :])):
                continue
            r_mom = float(c_now / c[-self.mom_hrs] - 1.0)
            if r_mom <= 0.0:
                continue
            rng = float(np.mean((h - l) / np.maximum(c, 1e-9)))
            if not np.isfinite(rng) or rng <= 1e-5:
                continue
            cands.append((r_mom / rng, ii, 1.0 / max(rng, 0.002)))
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
        min_req = self.nh_hrs + self.hold_hrs + 4 * self.step_hrs + 5
        if t_anchor < min_req:
            return

        regime_on = False
        for k in range(0, self.hold_hrs, 6):
            tr = t_anchor - k
            if self._nhnl_breadth(tr, self.valid30[tr + 1]) >= self.th:
                regime_on = True
                break
        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(4):
            tb = t_anchor - s * self.step_hrs
            b = self._grid_basket(tb, self.valid20[tb + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
