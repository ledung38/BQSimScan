"""
Alpha AI 1h 20261214_02: [MEAN_REV] FlushReversal — Intraday Cross-Sectional Capitulation Flush & Rebound.
Completely orthogonal to trend-following: enters for 18h after >=45% of TOP30 drop <=-4% over 12h (within last 6h)
and >=60% of TOP30 bounce green over last 2h. Buys top-5 most oversold liquid TOP20 coins inverse-vol weighted (4h smooth).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.flush_hrs = int(xml_node.get("flush_hrs", 12))
        self.flush_ret = float(xml_node.get("flush_ret", -0.04))
        self.flush_frac = float(xml_node.get("flush_frac", 0.45))
        self.flush_lookback = int(xml_node.get("flush_lookback", 6))
        self.reb_frac = float(xml_node.get("reb_frac", 0.60))
        self.hold_hrs = int(xml_node.get("hold_hrs", 18))
        self.vol_hrs = int(xml_node.get("vol_hrs", 72))
        self.smooth_hrs = int(xml_node.get("smooth_hrs", 4))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]
        self.valid20 = global_data["TOP20"]

    def _flush_fraction(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, fl = 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_prev = float(self.close[t - self.flush_hrs, ii])
            if np.isfinite(c_now) and np.isfinite(c_prev) and c_prev > 0 and c_now >= self.min_price:
                cnt += 1
                if (c_now / c_prev - 1.0) <= self.flush_ret:
                    fl += 1
        return (fl / cnt) if cnt >= 10 else 0.0

    def _rebound_fraction(self, t, valid_row):
        n_insts = len(self.alpha)
        cnt, grn = 0, 0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_prev = float(self.close[t - 2, ii])
            if np.isfinite(c_now) and np.isfinite(c_prev) and c_prev > 0 and c_now >= self.min_price:
                cnt += 1
                if c_now > c_prev:
                    grn += 1
        return (grn / cnt) if cnt >= 10 else 0.0

    def _trigger(self, t):
        if self._rebound_fraction(t, self.valid30[t + 1]) < self.reb_frac:
            return False
        for k in range(1, self.flush_lookback + 1):
            t_f = t - k
            if self._flush_fraction(t_f, self.valid30[t_f + 1]) >= self.flush_frac:
                return True
        return False

    def _hour_basket(self, t, valid20_row):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if not valid20_row[ii]:
                continue
            c = self.close[t - self.vol_hrs : t + 1, ii]
            q = self.quote_volume[t - self.vol_hrs + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(c > 0) and np.all(np.isfinite(q))):
                continue
            if float(c[-1]) < self.min_price:
                continue
            r24 = float(c[-1] / c[-25] - 1.0)
            rets = np.diff(c) / np.maximum(c[:-1], 1e-12)
            vol = float(np.std(rets))
            mq = float(np.mean(q))
            if not np.isfinite(vol) or vol <= 1e-5 or mq <= 0:
                continue
            score = (-r24) * np.log1p(mq / 1e5)
            cands.append((score, ii, 1.0 / max(vol, 0.002)))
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
        min_req = max(self.vol_hrs + self.smooth_hrs, self.hold_hrs + self.flush_lookback + self.flush_hrs) + 5
        if d < min_req:
            return

        regime_on = False
        for k in range(self.hold_hrs):
            if self._trigger(d - k):
                regime_on = True
                break
        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_hrs):
            t_b = d - s
            b = self._hour_basket(t_b, self.valid20[t_b + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
