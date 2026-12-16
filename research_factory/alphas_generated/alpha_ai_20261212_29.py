"""
Alpha AI 20261212_29: Dual-Regime Scale-Invariant ATR-MACD Breakout + Capitulation Rebound.
Combines two complementary, 100% scale-invariant market-leader regimes:
  1. Trend Breakout: ATR-normalized MACD (EMA12 - EMA26) / ATR26 >= 1.40 (10d hold) -> top-4 non-leader
     liquid low-downside-vol uptrending coins (7d smoothed).
  2. Oversold Capitulation Bounce: 14d vol-normalized drawdown < -1.1 sigma with 3d rebound > 0.4 sigma
     (10d hold) -> top-4 liquid low-downside-vol defensive coins (5d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _ema_last(arr, span):
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for x in arr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.macd_thresh = float(xml_node.get("macd_thresh", 1.40))
        self.hold_macd = int(xml_node.get("hold_macd", 10))
        self.hold_bounce = int(xml_node.get("hold_bounce", 10))
        self.ov_z_thresh = float(xml_node.get("ov_z_thresh", -1.1))
        self.reb_z_thresh = float(xml_node.get("reb_z_thresh", 0.4))
        self.smooth_up = int(xml_node.get("smooth_up", 7))
        self.smooth_ov = int(xml_node.get("smooth_ov", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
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

    def _macd_z(self, t, leader):
        win = 100
        c = self.close[t - win + 1 : t + 1, leader]
        h = self.high[t - win + 1 : t + 1, leader]
        l = self.low[t - win + 1 : t + 1, leader]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(c > 0)):
            return -999.0
        e12 = _ema_last(c, 12)
        e26 = _ema_last(c, 26)
        atr26 = _ema_last(h - l, 26)
        if atr26 <= 1e-12:
            return -999.0
        return (e12 - e26) / atr26

    def _is_oversold_bounce(self, t, leader):
        c_win = self.close[t - 60 : t + 1, leader]
        if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
            return False
        rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
        vol60 = float(np.std(rets))
        if not np.isfinite(vol60) or vol60 < 1e-6:
            return False
        r14 = float(c_win[-1]) / float(c_win[-15]) - 1.0
        r3 = float(c_win[-1]) / float(c_win[-4]) - 1.0
        return (r14 < self.ov_z_thresh * vol60 * np.sqrt(14.0)) and (r3 > self.reb_z_thresh * vol60)

    def _day_basket(self, t, leader, valid_row, require_uptrend=True, exclude_leader=True):
        n_insts = len(self.alpha)
        cands = []
        for ii in range(n_insts):
            if exclude_leader and ii == leader:
                continue
            if not valid_row[ii]:
                continue
            c_win = self.close[t - self.coin_vol_days : t + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if require_uptrend and c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            dvol = float(np.std(np.minimum(rets, 0.0)))
            if not np.isfinite(dvol) or dvol < 1e-6:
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
        min_req = max(100 + self.hold_macd, self.leader_liq_days, self.coin_vol_days + self.smooth_up) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        # Regime 1: ATR-normalized MACD trend breakout
        macd_on = any(self._macd_z(d - k, leader) >= self.macd_thresh for k in range(self.hold_macd))
        if macd_on:
            agg = {}
            for k in range(self.smooth_up):
                dw = self._day_basket(d - k, leader, valid_row, require_uptrend=True, exclude_leader=True)
                for ii, val in dw.items():
                    agg[ii] = agg.get(ii, 0.0) + val
            if agg:
                for ii, val in agg.items():
                    self.alpha[ii] = float(val / self.smooth_up)
            return

        # Regime 2: Volatility-normalized oversold capitulation bounce
        ov_on = any(self._is_oversold_bounce(d - k, leader) for k in range(self.hold_bounce))
        if ov_on:
            agg = {}
            for k in range(self.smooth_ov):
                dw = self._day_basket(d - k, leader, valid_row, require_uptrend=False, exclude_leader=False)
                for ii, val in dw.items():
                    agg[ii] = agg.get(ii, 0.0) + val
            if agg:
                for ii, val in agg.items():
                    self.alpha[ii] = float(val / self.smooth_ov)
