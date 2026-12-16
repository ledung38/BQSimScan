"""
Alpha AI 20261212_27: Fast 14-Day Money Flow Index (MFI >= 70, 5d Hold) Ex-Top-2 Defensive Rotation.
Uses fast 14d volume-weighted typical-price buying pressure on the structural market leader to capture
short-horizon institutional inflows, rotating into top-4 defensive liquid uptrending coins outside the
top-2 highest-liquidity coins (ex-BTC/ETH), weighted by inverse downside volatility and smoothed over 7 days.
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
        self.mfi_days = int(xml_node.get("mfi_days", 14))
        self.mfi_thresh = float(xml_node.get("mfi_thresh", 70.0))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.ex_top_n = int(xml_node.get("ex_top_n", 2))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.coin_vol_days = int(xml_node.get("coin_vol_days", 60))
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

    def _day_basket(self, t, valid_row):
        n_insts = len(self.alpha)
        liq_rank = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t][ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue
            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if np.isfinite(qv_30) and qv_30 > 0:
                liq_rank.append((qv_30, ii))

        if len(liq_rank) < self.ex_top_n + 3:
            return {}
        liq_rank.sort(key=lambda x: x[0], reverse=True)
        excl = {ii for _, ii in liq_rank[: self.ex_top_n]}

        cands = []
        for qv_30, ii in liq_rank:
            if ii in excl:
                continue
            c_win = self.close[t - self.coin_vol_days : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            dvol = float(np.std(np.minimum(rets, 0.0)))
            if not np.isfinite(dvol) or dvol < 1e-6:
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
            self.mfi_days + self.hold_days + 2,
            self.leader_liq_days,
            self.coin_vol_days + self.smooth_days,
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
            dw = self._day_basket(d - k, valid_row)
            for ii, val in dw.items():
                agg[ii] = agg.get(ii, 0.0) + val

        if not agg:
            return

        for ii, val in agg.items():
            self.alpha[ii] = float(val / self.smooth_days)
