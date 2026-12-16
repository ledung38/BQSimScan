"""
Alpha AI 20261212_65: 35-Day Money Flow Index (MFI >= 63, 5d Hold) + 30d Downside-Range Volatility Top-4.
Pairs slower 35d volume-weighted Money Flow Index with 30d downside-range risk (mean (H-L)/C on down days),
selecting top-4 non-leader uptrending TOP30 coins ranked by log(qv30)/dnrng30 (7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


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
        self.mfi_days = int(xml_node.get("mfi_days", 35))
        self.mfi_thresh = float(xml_node.get("mfi_thresh", 63.0))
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
            cands.append((score, ii, 1.0 / max(dn_rng, 0.003)))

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
            max(self.range_days + 1, self.coin_sma_days) + self.smooth_days,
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
            h_ldr = self.high[t - self.mfi_days : t + 1, leader]
            l_ldr = self.low[t - self.mfi_days : t + 1, leader]
            c_ldr = self.close[t - self.mfi_days : t + 1, leader]
            q_ldr = self.quote_volume[t - self.mfi_days : t + 1, leader]
            if (
                np.all(np.isfinite(h_ldr))
                and np.all(np.isfinite(l_ldr))
                and np.all(np.isfinite(c_ldr))
                and np.all(np.isfinite(q_ldr))
                and np.all(c_ldr > 0)
            ):
                if _money_flow_index(h_ldr, l_ldr, c_ldr, q_ldr) >= self.mfi_thresh:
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
