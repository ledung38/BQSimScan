"""
Alpha AI 1h 20261214_01: [VOL_MICRO] VWAP_BuyPress — Pure bottom-up 1h Volume-Weighted Buying Pressure & Volume Expansion.
Zero BTC leader dependence. Selects TOP30 coins trading above 48h VWAP & 72h SMA with strong 24h volume-weighted buying pressure (>=0.56)
and volume expansion (>=1.10x 10d avg), ranked by BuyingPressure / ATR48h, smoothed 12h to control 15bps fee drag.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.vwap_hrs = int(xml_node.get("vwap_hrs", 48))
        self.sma_hrs = int(xml_node.get("sma_hrs", 72))
        self.bp_hrs = int(xml_node.get("bp_hrs", 24))
        self.vol_base_hrs = int(xml_node.get("vol_base_hrs", 240))
        self.bp_th = float(xml_node.get("bp_th", 0.56))
        self.vol_exp_th = float(xml_node.get("vol_exp_th", 1.10))
        self.min_cands = int(xml_node.get("min_cands", 3))
        self.smooth_hrs = int(xml_node.get("smooth_hrs", 12))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.05))
        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]

    def _hour_basket(self, t, valid_row):
        n_insts = len(self.alpha)
        cands = []
        need = max(self.vol_base_hrs, self.sma_hrs, self.vwap_hrs, self.bp_hrs)
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c = self.close[t - need + 1 : t + 1, ii]
            h = self.high[t - self.vwap_hrs + 1 : t + 1, ii]
            l = self.low[t - self.vwap_hrs + 1 : t + 1, ii]
            q = self.quote_volume[t - self.vol_base_hrs + 1 : t + 1, ii]
            if not (np.all(np.isfinite(c)) and np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(q))):
                continue
            c_now = float(c[-1])
            if np.any(c <= 0) or c_now < self.min_price:
                continue
            if c_now <= float(np.mean(c[-self.sma_hrs :])):
                continue

            q_vw = q[-self.vwap_hrs :]
            sq_vw = float(np.sum(q_vw))
            if sq_vw <= 1e-9:
                continue
            vwap48 = float(np.sum(c[-self.vwap_hrs :] * q_vw)) / sq_vw
            if c_now <= vwap48:
                continue

            q_bp = q[-self.bp_hrs :]
            q_base = float(np.mean(q)) * self.bp_hrs
            if q_base <= 1e-9 or float(np.sum(q_bp)) < self.vol_exp_th * q_base:
                continue

            h_bp, l_bp, c_bp = h[-self.bp_hrs :], l[-self.bp_hrs :], c[-self.bp_hrs :]
            rng_bp = np.maximum(h_bp - l_bp, 1e-12)
            bp_num = float(np.sum(np.maximum(c_bp - l_bp, 0.0) * q_bp))
            bp_den = float(np.sum(rng_bp * q_bp))
            bp = (bp_num / bp_den) if bp_den > 1e-12 else 0.5
            if bp < self.bp_th:
                continue

            atr_pct = float(np.mean((h - l) / np.maximum(c[-self.vwap_hrs :], 1e-9)))
            if not np.isfinite(atr_pct) or atr_pct <= 1e-5:
                continue
            cands.append((bp / atr_pct, ii, 1.0 / max(atr_pct, 0.002)))

        if len(cands) < self.min_cands:
            return {}
        cands.sort(key=lambda x: x[0], reverse=True)
        picked = cands[: self.top_k]
        tot = sum(x[2] for x in picked)
        if tot <= 1e-12:
            return {}
        return {ii: iv / tot for _, ii, iv in picked}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.vol_base_hrs, self.sma_hrs) + self.smooth_hrs + 5
        if d < min_req:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_hrs):
            t_b = d - s
            b = self._hour_basket(t_b, self.valid30[t_b + 1])
            if b:
                n_ok += 1
                for ii, w in b.items():
                    acc[ii] = acc.get(ii, 0.0) + w
        if n_ok < max(self.smooth_hrs // 2, 1):
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
