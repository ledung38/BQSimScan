"""
Alpha AI 20261212_10: Dual-Trigger Bull Regime (Signed 30d Kaufman ER >= 0.30 with 5d Hold OR
Volatility-Confirmed 30d Expansion) allocating to a 5d-rebalanced Liquidity/Downside-Volatility Uptrend Basket.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _efficiency_ratio(arr):
    path = float(np.sum(np.abs(np.diff(arr))))
    if path <= 1e-12:
        return 0.0
    return float(arr[-1] - arr[0]) / path


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.er_days = int(xml_node.get("er_days", 30))
        self.er_thresh = float(xml_node.get("er_thresh", 0.30))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.exp_mom_days = int(xml_node.get("exp_mom_days", 30))
        self.exp_vol_days = int(xml_node.get("exp_vol_days", 20))
        self.min_exp_ret = float(xml_node.get("min_exp_ret", 0.05))
        self.min_exp_vol = float(xml_node.get("min_exp_vol", 0.023))
        self.rebal_days = int(xml_node.get("rebal_days", 5))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.coin_vol_days = int(xml_node.get("coin_vol_days", 60))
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

    def generate(self, di):
        d = di - self.delay
        min_req = max(
            self.er_days + self.hold_days,
            self.leader_liq_days,
            self.coin_vol_days + self.rebal_days,
            self.exp_mom_days,
            self.exp_vol_days,
        ) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Structural market leader dual-trigger bull regime
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        # Trigger A: High-efficiency directional trend within trailing hold_days
        er_ok = False
        for k in range(self.hold_days):
            t = d - k
            c_ldr = self.close[t - self.er_days : t + 1, leader]
            if np.all(np.isfinite(c_ldr)) and np.all(c_ldr > 0):
                if _efficiency_ratio(c_ldr) >= self.er_thresh:
                    er_ok = True
                    break

        # Trigger B: Active volatility-confirmed positive 30d expansion
        exp_ok = False
        if not er_ok:
            c_now = float(self.close[d][leader])
            c_past = float(self.close[d - self.exp_mom_days][leader])
            c_vol = self.close[d - self.exp_vol_days : d + 1, leader]
            if (
                np.isfinite(c_now)
                and np.isfinite(c_past)
                and c_past > 0
                and np.all(np.isfinite(c_vol))
                and np.all(c_vol > 0)
            ):
                r_exp = c_now / c_past - 1.0
                v_exp = float(np.std(np.diff(c_vol) / np.maximum(c_vol[:-1], 1e-12)))
                if r_exp > self.min_exp_ret and v_exp > self.min_exp_vol:
                    exp_ok = True

        if not (er_ok or exp_ok):
            return

        # 2. Periodic 5d basket rebalance selecting liquid, low-downside-vol uptrending coins
        d_eff = d - (d % self.rebal_days)
        n_insts = len(self.alpha)
        candidates = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d_eff - self.coin_vol_days : d_eff + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c_win[-self.coin_sma_days :])):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            dvol = float(np.std(np.minimum(rets, 0.0)))
            if not np.isfinite(dvol) or dvol < 1e-6:
                continue

            qv_30 = float(np.nanmean(self.quote_volume[d_eff - 29 : d_eff + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            quality_score = np.log1p(qv_30 / 1e6) / dvol
            candidates.append((quality_score, ii, 1.0 / max(dvol, 0.005)))

        if len(candidates) < 2:
            return

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, ii, inv_dvol in candidates[: self.top_k]:
            self.alpha[ii] = float(inv_dvol)
