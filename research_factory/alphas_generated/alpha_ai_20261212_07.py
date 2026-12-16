"""
Alpha AI 20261212_07: Signed Kaufman Efficiency Ratio (30d Market-Leader Trend Efficiency) + Low-Volatility Uptrend Basket.
Activates only when the market leader exhibits a clean, directional positive trend (high net-move / path-length ratio),
avoiding both bear markets and noisy sideways chop, and allocates to the lowest-volatility uptrending coins in TOP30.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.er_days = int(xml_node.get("er_days", 30))
        self.er_thresh = float(xml_node.get("er_thresh", 0.27))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_mom_days = int(xml_node.get("coin_mom_days", 30))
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
        min_req = max(self.er_days, self.leader_liq_days, self.coin_mom_days, self.coin_vol_days) + 3
        if d < min_req:
            return

        valid_row = self.valid[di]

        # 1. Structural market leader (180d median liquidity) signed Kaufman Efficiency Ratio
        leader = self._find_structural_leader(d, valid_row)
        if leader < 0:
            return

        c_ldr = self.close[d - self.er_days : d + 1, leader]
        if not np.all(np.isfinite(c_ldr)) or np.any(c_ldr <= 0):
            return

        net_move = float(c_ldr[-1] - c_ldr[0])
        path_len = float(np.sum(np.abs(np.diff(c_ldr))))
        if path_len <= 1e-12:
            return
        er = net_move / path_len
        if er < self.er_thresh:
            return

        # 2. Select lowest-volatility uptrending coins in TOP30
        n_insts = len(self.alpha)
        candidates = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_win = self.close[d - self.coin_vol_days : d + 1, ii]
            if not np.all(np.isfinite(c_win)) or np.any(c_win <= 0):
                continue
            c_now = float(c_win[-1])
            if c_now < self.min_price:
                continue
            if c_now <= float(c_win[-(self.coin_mom_days + 1)]):
                continue

            rets = np.diff(c_win) / np.maximum(c_win[:-1], 1e-12)
            vol = float(np.std(rets))
            if not np.isfinite(vol) or vol < 1e-6:
                continue

            candidates.append((vol, ii))

        if len(candidates) < 2:
            return

        candidates.sort(key=lambda x: x[0])
        for vol, ii in candidates[: self.top_k]:
            self.alpha[ii] = float(1.0 / max(vol, 0.01))
