"""
Alpha AI 20261214_02: Cross-Sectional Up-Volume Dominance Thrust Gate + Inverse-Ulcer-Index Rotation.
Orthogonal to single-asset BTC MFI/Omega/Chandelier and 120d NH-NL by measuring TOP30 capital-flow
breadth (share of quote_volume in coins with positive 7d return >= thresh) and ranking by log(qv)/UlcerIndex.
Spot Long-Only, strictly stateless & no look-ahead (index <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.ret_days = int(xml_node.get("ret_days", 7))
        self.upvol_thresh = float(xml_node.get("upvol_thresh", 0.80))
        self.hold_days = int(xml_node.get("hold_days", 6))
        self.smooth_days = int(xml_node.get("smooth_days", 6))
        self.ulcer_days = int(xml_node.get("ulcer_days", 30))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 25))
        self.top_k = int(xml_node.get("top_k", 4))

        self.close = global_data["close"]
        self.qv = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]

    def _is_upvol_thrust(self, t, valid_row):
        if t < self.ret_days + 2:
            return False
        c_now = self.close[t]
        c_prev = self.close[t - self.ret_days]
        q_now = self.qv[t]

        up_qv = 0.0
        tot_qv = 0.0
        for ii in range(len(valid_row)):
            if not valid_row[ii]:
                continue
            cn = float(c_now[ii])
            cp = float(c_prev[ii])
            qv = float(q_now[ii])
            if not (np.isfinite(cn) and np.isfinite(cp) and np.isfinite(qv)) or cp <= 0 or qv <= 0:
                continue
            tot_qv += qv
            if cn > cp * 1.01:
                up_qv += qv

        return tot_qv > 0 and (up_qv / tot_qv) >= self.upvol_thresh

    def _gate_on(self, d, valid_row):
        for lag in range(self.hold_days):
            if self._is_upvol_thrust(d - lag, valid_row):
                return True
        return False

    def _raw_weights_at(self, d, valid_row):
        n_insts = len(valid_row)
        out = np.zeros((n_insts,), dtype=np.float64)
        if not self._gate_on(d, valid_row):
            return out

        min_req = max(self.ulcer_days, self.coin_sma_days) + 2
        if d < min_req:
            return out

        c_ulc = self.close[d - self.ulcer_days + 1 : d + 1]
        c_sma = self.close[d - self.coin_sma_days + 1 : d + 1]
        q_win = self.qv[d - self.ulcer_days + 1 : d + 1]

        scored = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            cw = c_sma[:, ii]
            if not np.all(np.isfinite(cw)):
                continue
            c_now = float(cw[-1])
            if c_now <= 0 or c_now <= float(np.mean(cw)):
                continue

            cu = c_ulc[:, ii]
            qu = q_win[:, ii]
            if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(qu))):
                continue

            running_max = np.maximum.accumulate(cu)
            dd_pct = (cu - running_max) / np.maximum(running_max, 1e-12)
            ulcer = float(np.sqrt(np.mean(dd_pct * dd_pct)))
            mean_qv = float(np.mean(qu))
            if mean_qv <= 1.0:
                continue

            score = float(np.log(mean_qv)) / (ulcer + 0.01)
            scored.append((ii, score))

        if not scored:
            return out

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[: self.top_k]
        total_sc = sum(sc for _, sc in top)
        if total_sc > 0:
            for ii, sc in top:
                out[ii] = sc / total_sc
        return out

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.ulcer_days, self.coin_sma_days, self.ret_days) + self.hold_days + self.smooth_days + 2
        if d < min_req:
            return

        valid_row = self.valid[di]
        acc = np.zeros((len(self.alpha),), dtype=np.float64)
        for lag in range(self.smooth_days):
            acc += self._raw_weights_at(d - lag, valid_row)
        acc /= float(self.smooth_days)

        for ii in range(len(self.alpha)):
            if valid_row[ii] and acc[ii] > 1e-6:
                self.alpha[ii] = float(acc[ii])
