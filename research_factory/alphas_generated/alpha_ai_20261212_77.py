"""
Alpha AI 20261212_77: 14d Volume-Weighted Omega Ratio (>= 3.30, 5d Hold) + Low-Beta Downside Semi-Vol Top-4.
Volume-Weighted Omega on structural leader (>= 3.30, 5d hold), rotating into top-4 non-leader uptrending TOP30 coins
(close > 30d SMA) ranked by log(qv30)/(dvol60 * sqrt(max(beta60, 0.25))) and weighted by 1/dvol60 (7d smoothed).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


def _vw_omega(c_arr, qv_arr):
    r = np.diff(c_arr) / np.maximum(c_arr[:-1], 1e-12)
    q = qv_arr[1:]
    g = float(np.sum(q * np.maximum(r, 0.0)))
    ls = float(np.sum(q * np.maximum(-r, 0.0)))
    if ls <= 1e-12:
        return 10.0 if g > 0.0 else 0.0
    return g / ls


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.vw_days = int(xml_node.get("vw_days", 14))
        self.vw_thresh = float(xml_node.get("vw_thresh", 3.30))
        self.hold_days = int(xml_node.get("hold_days", 5))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.leader_liq_days = int(xml_node.get("leader_liq_days", 180))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 60))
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
        c_ldr = self.close[t - self.vol_days : t + 1, leader]
        if not np.all(np.isfinite(c_ldr)) or np.any(c_ldr <= 0):
            return {}
        r_ldr = np.diff(c_ldr) / np.maximum(c_ldr[:-1], 1e-12)
        var_ldr = float(np.var(r_ldr))
        if var_ldr <= 1e-12:
            return {}

        cands = []
        win_len = max(self.vol_days + 1, self.coin_sma_days)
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

            c_v = c_win[-(self.vol_days + 1) :]
            rets = np.diff(c_v) / np.maximum(c_v[:-1], 1e-12)
            dn = np.minimum(rets, 0.0)
            dvol = float(np.sqrt(np.mean(dn * dn)))
            if not np.isfinite(dvol) or dvol <= 1e-6:
                continue

            cov = float(np.cov(rets, r_ldr)[0, 1])
            beta = max(cov / var_ldr, 0.25)

            qv_30 = float(np.nanmean(self.quote_volume[t - 29 : t + 1, ii]))
            if not np.isfinite(qv_30) or qv_30 <= 0:
                continue

            score = np.log1p(qv_30 / 1e6) / (dvol * np.sqrt(beta))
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
            self.vw_days + self.hold_days + 2,
            self.leader_liq_days,
            max(self.vol_days + 1, self.coin_sma_days) + self.smooth_days,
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
            c_l = self.close[t - self.vw_days : t + 1, leader]
            q_l = self.quote_volume[t - self.vw_days : t + 1, leader]
            if np.all(np.isfinite(c_l)) and np.all(c_l > 0) and np.all(np.isfinite(q_l)):
                if _vw_omega(c_l, q_l) >= self.vw_thresh:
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
