"""
Alpha AI 1D 20261218_07: [DERIV] VolRegime_FundingCarry_BasisOFI_Rot
Target Cell #1:
  - Archetype: [DERIV]
  - Struct: VOL_REGIME_CONTINUOUS (continuous vol-targeted exposure, no 0/1 switch)
  - Sizing: Act 60-100% (continuous softmax x inv-vol rotation, NO 0/1 gate)
  - Signals: Derivatives carry & squeeze-fuel composite using funding_rate (healthy positive
    carry without euphoria), perp_basis z-score discount (washed-out perp leverage), OFI
    net buying confirmation, and continuous vol-regime power scaling (tilting smoothly into
    low-vol defensive majors when cross-sectional volatility stress rises).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.fr_days = int(xml_node.get("fr_days", 14))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_short = int(xml_node.get("vol_short", 14))
        self.vol_long = int(xml_node.get("vol_long", 60))
        self.smooth_days = int(xml_node.get("smooth_days", 8))
        self.w_fr = float(xml_node.get("w_fr", 1.1))
        self.w_basis = float(xml_node.get("w_basis", 0.9))
        self.w_ofi = float(xml_node.get("w_ofi", 0.8))
        self.w_idio = float(xml_node.get("w_idio", 0.5))
        self.vol_aversion = float(xml_node.get("vol_aversion", 2.0))
        self.fr_floor = float(xml_node.get("fr_floor", -0.00005))
        self.temp = float(xml_node.get("temp", 1.0))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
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
        raw_fr = []
        raw_basis = []
        raw_ofi = []
        raw_idio = []
        vols_s = []
        vol_ratios = []
        fr_means = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            r_long = self.ret[t - self.vol_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_long)):
                continue
            v_long = float(np.std(r_long))
            v_short = float(np.std(r_long[-self.vol_short :]))
            if not (np.isfinite(v_long) and np.isfinite(v_short)) or v_long <= 1e-6 or v_short <= 1e-6:
                continue

            # Funding rate carry + anti-euphoria (NaN-safe)
            fr_win = self.fr[t - self.basis_days + 1 : t + 1, ii]
            fr_short = fr_win[-self.fr_days :]
            fr_s_fin = fr_short[np.isfinite(fr_short)]
            fr_l_fin = fr_win[np.isfinite(fr_win)]
            if len(fr_s_fin) >= 3 and len(fr_l_fin) >= 10:
                fr_mu = float(np.mean(fr_s_fin))
                # Sweet spot: healthy positive funding (bull demand) without extreme euphoria (>0.0006)
                fr_sig = fr_mu - 2.5 * max(fr_mu - 0.0004, 0.0)
            else:
                fr_mu = np.nan
                fr_sig = np.nan

            # Perp basis discount vs 30d mean (NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-5:]
            b_s_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_s_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    # Mild discount or improving from negative basis -> squeeze tailwind
                    basis_sig = -(float(np.mean(b_s_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            # OFI buying pressure
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 3 else np.nan

            # Short-term idiosyncratic pullback (-7d residual)
            idio_win = self.idio_ret[t - 7 + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            idio_sig = -float(np.sum(idio_fin)) / max(v_long * math.sqrt(7.0), 0.01) if len(idio_fin) >= 4 else np.nan

            idxs.append(ii)
            raw_fr.append(fr_sig)
            raw_basis.append(basis_sig)
            raw_ofi.append(ofi_sig)
            raw_idio.append(idio_sig)
            vols_s.append(v_short)
            vol_ratios.append(v_short / v_long)
            fr_means.append(fr_mu)

        if len(idxs) < 4:
            return {}

        # Continuous vol-regime scaling: high vol stress -> heavier inverse-vol defensive tilt
        mkt_stress = float(np.median(vol_ratios))
        vol_power = 1.5 + self.vol_aversion * max(mkt_stress - 0.85, 0.0)
        vol_power = min(vol_power, 4.0)

        z_fr = self._cs_zscore(raw_fr)
        z_basis = self._cs_zscore(raw_basis)
        z_ofi = self._cs_zscore(raw_ofi)
        z_idio = self._cs_zscore(raw_idio)

        scores = (
            self.w_fr * z_fr
            + self.w_basis * z_basis
            + self.w_ofi * z_ofi
            + self.w_idio * z_idio
        )

        # Per-coin continuous carry eligibility (no binary market switch)
        eligible = []
        for pos in range(len(idxs)):
            fm = fr_means[pos]
            if np.isfinite(fm):
                if fm >= self.fr_floor:
                    eligible.append(pos)
            else:
                eligible.append(pos)

        if len(eligible) < 2:
            return {}

        eligible.sort(key=lambda p: float(scores[p]), reverse=True)
        picked = eligible[: min(self.top_k, len(eligible))]
        max_s = max(float(scores[p]) for p in picked)

        raw_w = {}
        tot = 0.0
        for pos in picked:
            inv_v = (1.0 / max(vols_s[pos], 0.01)) ** vol_power
            w_val = math.exp(self.temp * (float(scores[pos]) - max_s)) * inv_v
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.vol_long, self.basis_days, self.fr_days, self.ofi_days) + self.smooth_days + 5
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
