"""
Alpha AI 20261212_71: Dual-Leader (Top-2 Liquid) 30d Up-Volume Ratio (>= 0.61, 6d Hold) + 30d Downside Semi-Vol Top-4.
Computes 30d Up-Volume Ratio on the top-2 structural market leaders (by 180d median quote_volume) and averages them.
When >= 0.61 (held 6d), rotates into top-4 non-leader uptrending TOP30 coins (close > 30d SMA) ranked by log(qv30)/dvol30
and weighted by 1/dvol30 (7d smoothed). Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _up_vol_ratio(c_arr, qv_arr):
    rets = np.diff(c_arr)
    up = float(np.sum(np.where(rets > 0.0, qv_arr[1:], 0.0)))
    tot = float(np.sum(qv_arr[1:]))
    return up / tot if tot > 1e-12 else 0.5


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.uv_days = int(xml_node.get("uv_days", 30))
        self.uv_thresh = float(xml_node.get("uv_thresh", 0.61))
        self.hold_days = int(xml_node.get("hold_days", 6))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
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
        win_len = max(self.vol_days + 1, self.coin_sma_days)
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

            c_v = c_win[-(self.vol_days + 1) :]
            rets = np.diff(c_v) / np.maximum(c_v[:-1], 1e-12)
            dn = np.minimum(rets, 0.0)
            dvol = float(np.sqrt(np.mean(dn * dn)))
            if not np.isfinite(dvol) or dvol <= 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / dvol
            cands.append((score, ii, 1.0 / max(dvol, 0.005)))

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
        min_req = max(
            self.uv_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.vol_days + 1, self.coin_sma_days) + self.smooth_days,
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
                c_l = self.close[t - self.uv_days : t + 1, li]
                q_l = self.quote_volume[t - self.uv_days : t + 1, li]
                if np.all(np.isfinite(c_l)) and np.all(c_l > 0) and np.all(np.isfinite(q_l)):
                    vals.append(_up_vol_ratio(c_l, q_l))
            if len(vals) == 2 and 0.5 * (vals[0] + vals[1]) >= self.uv_thresh:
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
