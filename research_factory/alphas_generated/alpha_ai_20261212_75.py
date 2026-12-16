"""
Alpha AI 20261212_75: Dual-Leader (Top-2 Liquid) 14d MFI (>= 66, 5d Hold) + Equal-Weighted dnrng30 Top-4.
Fast 14d Money Flow Index averaged across top-2 structural leaders (180d median qv). When >= 66 (5d hold),
rotates into equal-weighted top-4 non-leader uptrending TOP30 coins ranked by log(qv30)/dnrng30 (7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _mfi(h, l, c, qv):
    tp = (h + l + c) / 3.0
    pos = 0.0
    neg = 0.0
    for i in range(1, len(tp)):
        mf = float(qv[i])
        if tp[i] > tp[i - 1]:
            pos += mf
        elif tp[i] < tp[i - 1]:
            neg += mf
    tot = pos + neg
    return 100.0 * pos / tot if tot > 1e-12 else 50.0


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.mfi_days = int(xml_node.get("mfi_days", 14))
        self.mfi_thresh = float(xml_node.get("mfi_thresh", 66.0))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.range_days = int(xml_node.get("range_days", 30))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _find_top2_leaders(self, d, valid_row):
        n_insts = len(self.alpha)
        meds = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            qv_win = self.quote_volume[d - self.leader_liq_days + 1 : d + 1, ii]
            if not np.all(np.isfinite(qv_win)):
                continue
            meds.append((float(np.median(qv_win)), ii))
        meds.sort(key=lambda x: x[0], reverse=True)
        l1 = meds[0][1] if len(meds) >= 1 else -1
        l2 = meds[1][1] if len(meds) >= 2 else -1
        return l1, l2

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.range_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - win_len + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            h_win = self.high[t - self.range_days + 1 : t + 1, ii]
            l_win = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_win)) or not np.all(np.isfinite(l_win)):
                continue
            c_r = c_win[-(self.range_days + 1) :]
            rets = np.diff(c_r) / np.maximum(c_r[:-1], 1e-12)
            hl_r = (h_win - l_win) / np.maximum(c_r[1:], 1e-9)
            dn_rng = float(np.mean(np.where(rets < 0.0, hl_r, 0.0)))
            if not np.isfinite(dn_rng) or dn_rng <= 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / dn_rng
            cands.append((score, ii))

        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0], reverse=True)
        picked = cands[: self.top_k]
        w = 1.0 / len(picked)
        return {ii: w for _, ii in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.mfi_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.range_days + 1, self.coin_sma_days) + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        l1, l2 = self._find_top2_leaders(d, valid_row)
        if l1 < 0 or l2 < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            vals = []
            for li in (l1, l2):
                c_l = self.close[t - self.mfi_days : t + 1, li]
                h_l = self.high[t - self.mfi_days : t + 1, li]
                l_l = self.low[t - self.mfi_days : t + 1, li]
                q_l = self.quote_volume[t - self.mfi_days : t + 1, li]
                if np.all(np.isfinite(c_l)) and np.all(c_l > 0) and np.all(np.isfinite(h_l)) and np.all(np.isfinite(l_l)) and np.all(np.isfinite(q_l)):
                    vals.append(_mfi(h_l, l_l, c_l, q_l))
            if len(vals) == 2 and 0.5 * (vals[0] + vals[1]) >= self.mfi_thresh:
                regime_on = True
                break

        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            b = self._day_basket(d - s, l1, valid_row)
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
