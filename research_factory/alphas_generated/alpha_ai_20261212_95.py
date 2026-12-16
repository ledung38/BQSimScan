"""
Alpha AI 20261212_95: 30d MFI (>= 63, 5d Hold) + Log-Liq Downside-Range Sortino Top-6, 1/dvol60 Weight, 10d Smooth.
Ranks uptrending non-leader TOP30 coins by log1p(qv30/1e6) * (ret30 / dnrng30) and weights top-6 by 1/dvol60, 10d smooth.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _mfi(h, l, c, qv):
    tp = (h + l + c) / 3.0
    pos, neg = 0.0, 0.0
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
        self.mfi_days = int(xml_node.get("mfi_days", 30))
        self.mfi_thresh = float(xml_node.get("mfi_thresh", 63.0))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 10))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.range_days = int(xml_node.get("range_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 60))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _find_structural_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii, best_qv = -1, -1.0
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            qv_win = self.quote_volume[d - self.leader_liq_days + 1 : d + 1, ii]
            if not np.all(np.isfinite(qv_win)):
                continue
            med_qv = float(np.median(qv_win))
            if med_qv > best_qv:
                best_qv, best_ii = med_qv, ii
        return best_ii

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.vol_days + 1, self.range_days + 1, self.coin_sma_days)
        for ii in range(n_insts):
            if ii == leader or not valid_row[ii]:
                continue
            c_win = self.close[t - win_len + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price or c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            c_r = c_win[-(self.range_days + 1) :]
            ret_w = (c_now / float(c_r[0])) - 1.0
            if ret_w <= 0.0:
                continue

            c_v = c_win[-(self.vol_days + 1) :]
            rets_v = np.diff(c_v) / np.maximum(c_v[:-1], 1e-12)
            dn_v = np.minimum(rets_v, 0.0)
            dvol60 = float(np.sqrt(np.mean(dn_v * dn_v)))
            if not np.isfinite(dvol60) or dvol60 <= 1e-6:
                continue

            h_win = self.high[t - self.range_days + 1 : t + 1, ii]
            l_win = self.low[t - self.range_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(h_win)) or not np.all(np.isfinite(l_win)):
                continue
            rets_r = rets_v[-self.range_days :]
            hl_r = (h_win - l_win) / np.maximum(c_r[1:], 1e-9)
            dn_rng = float(np.mean(np.where(rets_r < 0.0, hl_r, 0.0)))
            if not np.isfinite(dn_rng) or dn_rng <= 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) * (ret_w / dn_rng)
            cands.append((score, ii, 1.0 / max(dvol60, 0.005)))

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
            self.mfi_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.vol_days + 1, self.range_days + 1, self.coin_sma_days) + self.smooth_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        regime_on = False
        for k in range(self.hold_days):
            t = d - k
            c_l = self.close[t - self.mfi_days : t + 1, leader]
            h_l = self.high[t - self.mfi_days : t + 1, leader]
            l_l = self.low[t - self.mfi_days : t + 1, leader]
            q_l = self.quote_volume[t - self.mfi_days : t + 1, leader]
            if np.all(np.isfinite(c_l)) and np.all(c_l > 0) and np.all(np.isfinite(h_l)) and np.all(np.isfinite(l_l)) and np.all(np.isfinite(q_l)):
                if _mfi(h_l, l_l, c_l, q_l) >= self.mfi_thresh:
                    regime_on = True
                    break

        if not regime_on:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            b = self._day_basket(d - s, leader, valid_row)
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
