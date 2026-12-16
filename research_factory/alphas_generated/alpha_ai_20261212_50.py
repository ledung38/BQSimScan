"""
Alpha AI 20261212_50: Dual Volume-Flow Breakout (30d Up-Volume Ratio >= 0.615 OR 20d MFI >= 70, 5d Hold)
with Liquidity/30d-Range-Vol Top-3 Rotation.
Combines institutional up-volume dominance with fast 20d volume-weighted Money Flow surges on the structural
market leader, rotating into top-3 non-leader uptrending TOP30 coins (close > 30d SMA) ranked by
log(qv30)/rng30 and weighted by 1/rng30 (7d smoothed).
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


def _money_flow_index(highs, lows, closes, qvols):
    tp = (highs + lows + closes) / 3.0
    dtp = np.diff(tp)
    mf = qvols[1:]
    pos_mf = float(np.sum(mf[dtp > 0.0]))
    neg_mf = float(np.sum(mf[dtp < 0.0]))
    tot = pos_mf + neg_mf
    if tot <= 1e-12:
        return 50.0
    return 100.0 * pos_mf / tot


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.upv_days = int(xml_node.get("upv_days", 30))
        self.upv_thresh = float(xml_node.get("upv_thresh", 0.615))
        self.mfi_days = int(xml_node.get("mfi_days", 20))
        self.mfi_thresh = float(xml_node.get("mfi_thresh", 70.0))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.range_days = int(xml_node.get("range_days", 30))
        self.top_k = int(xml_node.get("top_k", 3))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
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
        win_len = max(self.range_days, self.coin_sma_days)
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
            c_rng = c_win[-self.range_days :]
            rng = float(np.mean((h_win - l_win) / np.maximum(c_rng, 1e-9)))
            if not np.isfinite(rng) or rng <= 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / rng
            cands.append((score, ii, 1.0 / max(rng, 0.005)))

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
            max(self.upv_days, self.mfi_days) + self.hold_days + 2,
            self.leader_liq_days,
            max(self.range_days, self.coin_sma_days) + self.smooth_days,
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
            c_u = self.close[t - self.upv_days : t + 1, leader]
            q_u = self.quote_volume[t - self.upv_days : t + 1, leader]
            if np.all(np.isfinite(c_u)) and np.all(np.isfinite(q_u)) and np.all(c_u > 0):
                if _up_volume_ratio(c_u, q_u) >= self.upv_thresh:
                    regime_on = True
                    break
            h_m = self.high[t - self.mfi_days : t + 1, leader]
            l_m = self.low[t - self.mfi_days : t + 1, leader]
            c_m = self.close[t - self.mfi_days : t + 1, leader]
            q_m = self.quote_volume[t - self.mfi_days : t + 1, leader]
            if (
                np.all(np.isfinite(h_m))
                and np.all(np.isfinite(l_m))
                and np.all(np.isfinite(c_m))
                and np.all(np.isfinite(q_m))
                and np.all(c_m > 0)
            ):
                if _money_flow_index(h_m, l_m, c_m, q_m) >= self.mfi_thresh:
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
