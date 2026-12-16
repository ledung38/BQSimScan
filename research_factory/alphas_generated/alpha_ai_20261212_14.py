"""
Alpha AI 20261212_14: Structural Market Leader Pure Kaufman Efficiency Ratio (30d ER >= 0.30, 5d Hold).
Concentrates 100% in the structural market leader (180d median quote volume, i.e., BTC) exclusively during
high-efficiency directional uptrends, eliminating altcoin bleed and basket turnover drag.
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
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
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
        min_req = max(self.er_days + self.hold_days, self.leader_liq_days) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        for k in range(self.hold_days):
            t = d - k
            c_ldr = self.close[t - self.er_days : t + 1, leader]
            if np.all(np.isfinite(c_ldr)) and np.all(c_ldr > 0):
                if _efficiency_ratio(c_ldr) >= self.er_thresh:
                    self.alpha[leader] = 1.0
                    return

