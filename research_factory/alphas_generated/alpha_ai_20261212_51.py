"""
Alpha AI 20261212_51: 30-Day Up-Volume Ratio (>= 0.615, 6d Hold) + Amihud Illiquidity Top-4 Rotation.
Uses institutional up-volume dominance on the structural market leader, rotating into top-4 non-leader
uptrending TOP30 coins (close > 30d SMA) with the lowest 30d Amihud illiquidity (|ret|/quote_volume_M),
weighted by 1 / sqrt(amihud) and smoothed over 7 days.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _up_volume_ratio(closes, qvols):
    rets = np.diff(closes) / np.maximum(closes[:-1], 1e-12)
    qv = qvols[1:]
    tot = float(np.sum(qv))
    if tot <= 1e-12:
        return 0.5
    return float(np.sum(qv[rets > 0.0])) / tot


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.upv_days = int(xml_node.get("upv_days", 30))
        self.upv_thresh = float(xml_node.get("upv_thresh", 0.615))
        self.hold_days = int(xml_node.get("hold_days", 6))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.ami_days = int(xml_node.get("ami_days", 30))
        self.top_k = int(xml_node.get("top_k", 4))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.quote_volume = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _find_structural_leader(self, d, valid_row):
        n_insts = len(self.alpha)
        best_ii = -1
        best_qv = -1.0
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
                best_qv = med_qv
                best_ii = ii
        return best_ii

    def _day_basket(self, t, leader, valid_row):
        n_insts = len(self.alpha)
        cands = []
        win_len = max(self.ami_days + 1, self.coin_sma_days)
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

            q_win = self.quote_volume[t - self.ami_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(q_win)) or np.any(q_win <= 0):
                continue
            c_ami = c_win[-(self.ami_days + 1) :]
            rets = np.abs(np.diff(c_ami) / np.maximum(c_ami[:-1], 1e-12))
            ami = float(np.mean(rets / np.maximum(q_win / 1e6, 1e-6)))
            if not np.isfinite(ami) or ami <= 1e-12:
                continue

            cands.append((ami, ii, 1.0 / np.sqrt(max(ami, 1e-8))))

        if len(cands) < 2:
            return {}
        cands.sort(key=lambda x: x[0])
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.upv_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.ami_days + 1, self.coin_sma_days) + self.smooth_days,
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
            c_ldr = self.close[t - self.upv_days : t + 1, leader]
            q_ldr = self.quote_volume[t - self.upv_days : t + 1, leader]
            if np.all(np.isfinite(c_ldr)) and np.all(np.isfinite(q_ldr)) and np.all(c_ldr > 0):
                if _up_volume_ratio(c_ldr, q_ldr) >= self.upv_thresh:
                    regime_on = True
                    break

        if not regime_on:
            return

        agg = {}
        for k in range(self.smooth_days):
            dw = self._day_basket(d - k, leader, valid_row)
            for ii, val in dw.items():
                agg[ii] = agg.get(ii, 0.0) + val

        if not agg:
            return

        for ii, val in agg.items():
            self.alpha[ii] = float(val / self.smooth_days)
