"""
Alpha AI 1D 20261218_03: [MEAN_REV] VolRegime_IdioPullback_OFI_Rot
Target Cell #1:
  - Archetype: [MEAN_REV]
  - Struct: VOL_REGIME_CONTINUOUS (continuous vol-targeted exposure, no 0/1 switch)
  - Sizing: Act 60-100% (always-in continuous softmax x inv-vol rotation, NO 0/1 gate)
  - Signals: Short-term idiosyncratic_return pullback within healthy medium-term trend,
    confirmed by OFI absorption (ofi) and perp_basis discount (NaN-safe),
    continuously tilted toward low-vol/defensive coins as realized vol stress rises.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.rev_days = int(xml_node.get("rev_days", 6))
        self.trend_days = int(xml_node.get("trend_days", 45))
        self.vol_short = int(xml_node.get("vol_short", 10))
        self.vol_long = int(xml_node.get("vol_long", 50))
        self.ofi_days = int(xml_node.get("ofi_days", 7))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.w_rev = float(xml_node.get("w_rev", 0.9))
        self.w_trend = float(xml_node.get("w_trend", 1.1))
        self.w_ofi = float(xml_node.get("w_ofi", 0.8))
        self.w_basis = float(xml_node.get("w_basis", 0.4))
        self.vol_aversion = float(xml_node.get("vol_aversion", 1.5))
        self.score_floor = float(xml_node.get("score_floor", 0.15))
        self.temp = float(xml_node.get("temp", 1.0))
        self.top_k = int(xml_node.get("top_k", 8))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

    @staticmethod
    def _cs_zscore(vals):
        arr = np.asarray(vals, dtype=np.float64)
        fin = np.isfinite(arr)
        if int(np.sum(fin)) < 3:
            return np.zeros_like(arr)
        mu = float(np.mean(arr[fin]))
        sd = float(np.std(arr[fin]))
        if sd <= 1e-9:
            return np.zeros_like(arr)
        out = np.where(fin, (arr - mu) / sd, 0.0)
        return np.clip(out, -3.0, 3.0)

    def _day_weights(self, t):
        valid_row = self.valid30[t]
        n_insts = len(self.alpha)

        idxs = []
        raw_rev = []
        raw_trend = []
        raw_ofi = []
        raw_basis = []
        vols_s = []
        vol_ratios = []
        abs_trends = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_prev = float(self.close[t - self.trend_days, ii])
            if not (np.isfinite(c_now) and np.isfinite(c_prev)) or c_now < self.min_price or c_prev <= 0.0:
                continue

            r_long = self.ret[t - self.vol_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_long)):
                continue
            v_long = float(np.std(r_long))
            v_short = float(np.std(r_long[-self.vol_short :]))
            if not (np.isfinite(v_long) and np.isfinite(v_short)) or v_long <= 1e-6 or v_short <= 1e-6:
                continue

            idio_win = self.idio_ret[t - self.vol_long + 1 : t + 1, ii]
            idio_short = idio_win[-self.rev_days :]
            if not np.all(np.isfinite(idio_short)):
                continue
            idio_fin = idio_win[np.isfinite(idio_win)]
            idio_vol = float(np.std(idio_fin)) if len(idio_fin) >= 5 else v_long
            idio_vol = max(idio_vol, 0.005)
            # Oversold vs BTC over rev_days
            rev_sig = -float(np.sum(idio_short)) / (idio_vol * math.sqrt(self.rev_days))

            # Medium-term risk-adjusted trend (avoids falling knives)
            c_win = self.close[t - self.trend_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_win)):
                continue
            sma_t = float(np.mean(c_win))
            if sma_t <= 0.0:
                continue
            trend_raw = (c_now / sma_t - 1.0) / max(v_long * math.sqrt(self.trend_days), 0.02)

            # OFI absorption
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 2 else np.nan

            # Perp basis discount vs 30d mean (NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-3:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 1:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    basis_sig = -(float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_rev.append(rev_sig)
            raw_trend.append(trend_raw)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            vols_s.append(v_short)
            vol_ratios.append(v_short / v_long)
            abs_trends.append(trend_raw)

        if len(idxs) < 4:
            return {}

        # Continuous market vol-regime stress (median short/long vol ratio across TOP30)
        mkt_vol_stress = float(np.median(vol_ratios))
        # Continuous vol-regime factor in (0.2, 1.5): high stress -> more defensive inv-vol tilt
        vol_power = 1.0 + self.vol_aversion * max(mkt_vol_stress - 0.85, 0.0)
        vol_power = min(vol_power, 3.5)

        z_rev = self._cs_zscore(raw_rev)
        z_trend = self._cs_zscore(raw_trend)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)

        # Continuous per-coin quality score: pullback + medium-term health + OFI + basis - vol stress penalty
        abs_t_arr = np.asarray(abs_trends, dtype=np.float64)
        # In calm regimes rev dominates; in stressed regimes trend health & OFI dominate
        rev_scale = math.exp(-0.7 * max(mkt_vol_stress - 1.0, 0.0))
        scores = (
            self.w_rev * rev_scale * z_rev
            + self.w_trend * z_trend
            + self.w_ofi * z_ofi
            + self.w_basis * z_basis
            + 0.6 * np.clip(abs_t_arr, -2.0, 2.0)
        )

        # Keep coins above continuous score_floor (soft quality filter, no 0/1 market gate)
        candidates = [pos for pos in range(len(idxs)) if scores[pos] > self.score_floor and abs_t_arr[pos] > -0.35]
        if not candidates:
            return {}

        candidates.sort(key=lambda p: float(scores[p]), reverse=True)
        picked = candidates[: min(self.top_k, len(candidates))]
        max_s = max(float(scores[p]) for p in picked)

        raw_w = {}
        tot = 0.0
        for pos in picked:
            s_val = float(scores[pos])
            inv_v = (1.0 / max(vols_s[pos], 0.01)) ** vol_power
            w_val = math.exp(self.temp * (s_val - max_s)) * inv_v
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.vol_long, self.trend_days, self.basis_days) + self.smooth_days + 5
        if d < min_req:
            return

        acc = {}
        n_ok = 0
        for s in range(self.smooth_days):
            tb = d - s
            w_map = self._day_weights(tb)
            if w_map:
                n_ok += 1
                for ii, w in w_map.items():
                    acc[ii] = acc.get(ii, 0.0) + w

        if n_ok == 0:
            return
        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
