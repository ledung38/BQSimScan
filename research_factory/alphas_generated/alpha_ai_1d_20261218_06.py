"""
Alpha AI 1D 20261218_06: [VOL_SQZ] DispSqz_IdioBreak_OFI_Swing
Target Cell #2:
  - Archetype: [VOL_SQZ]
  - Struct: DISPERSION_SPREAD (cross-sectional dispersion compression & alt-vs-leader breakout)
  - Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
  - Signals: Cross-sectional return dispersion regime (avoiding panic blow-offs) + slow
    TOP30 macro trend (60d median return > 0) for Act ~45-60%. Selects coins breaking upward
    out of compressed prior volatility (low lagged vol ratio) with positive idiosyncratic_return,
    sustained OFI accumulation, and healthy perp_basis (NaN-safe).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sqz_short = int(xml_node.get("sqz_short", 15))
        self.sqz_long = int(xml_node.get("sqz_long", 60))
        self.mom_days = int(xml_node.get("mom_days", 30))
        self.macro_days = int(xml_node.get("macro_days", 60))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.disp_cap = float(xml_node.get("disp_cap", 1.45))
        self.smooth_days = int(xml_node.get("smooth_days", 8))
        self.w_sqz = float(xml_node.get("w_sqz", 0.7))
        self.w_idio = float(xml_node.get("w_idio", 1.2))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_basis = float(xml_node.get("w_basis", 0.35))
        self.top_k = int(xml_node.get("top_k", 5))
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

    def _cs_dispersion_ratio(self, t):
        valid_mask = self.valid30[t].astype(bool)
        if int(np.sum(valid_mask)) < 6:
            return 1.0
        r_mat = self.ret[t - self.sqz_long + 1 : t + 1, valid_mask]
        # Daily cross-sectional dispersion (std across valid coins each day)
        disps = np.nanstd(r_mat, axis=1)
        fin = disps[np.isfinite(disps)]
        if len(fin) < self.sqz_short + 5:
            return 1.0
        d_long = float(np.mean(fin))
        d_short = float(np.mean(fin[-self.sqz_short :]))
        if d_long <= 1e-7:
            return 1.0
        return d_short / d_long

    def _day_weights(self, t):
        valid_row = self.valid30[t]
        n_insts = len(self.alpha)

        # Cross-sectional dispersion regime check (avoid panic dispersion blow-off)
        disp_ratio = self._cs_dispersion_ratio(t)
        if disp_ratio > self.disp_cap:
            return {}

        idxs = []
        raw_sqz = []
        raw_idio = []
        raw_ofi = []
        raw_basis = []
        vols = []
        macro_rets = []
        mom_rets = []
        ofi_means = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_macro = float(self.close[t - self.macro_days, ii])
            c_mom = float(self.close[t - self.mom_days, ii])
            if not (np.isfinite(c_now) and np.isfinite(c_macro) and np.isfinite(c_mom)):
                continue
            if c_now < self.min_price or c_macro <= 0.0 or c_mom <= 0.0:
                continue

            macro_r = c_now / c_macro - 1.0
            mom_r = c_now / c_mom - 1.0
            macro_rets.append(macro_r)

            r_win = self.ret[t - self.sqz_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            rv_long = float(np.std(r_win))
            # Prior volatility compression (lagged 5d before current breakout)
            rv_prior = float(np.std(r_win[-(self.sqz_short + 5) : -5]))
            if rv_long <= 1e-6 or rv_prior <= 1e-6:
                continue
            # Tight prior vol base before breakout
            sqz_sig = -(rv_prior / rv_long)

            idio_win = self.idio_ret[t - self.mom_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(8, self.mom_days // 2):
                continue
            idio_sig = float(np.sum(idio_fin)) / max(rv_long * math.sqrt(len(idio_fin)), 0.01)

            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 3 else np.nan

            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-5:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    b_z = (float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                    basis_sig = -abs(b_z - 0.3)
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_sqz.append(sqz_sig)
            raw_idio.append(idio_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            vols.append(max(rv_long, 0.01))
            mom_rets.append(mom_r)
            ofi_means.append(ofi_sig if np.isfinite(ofi_sig) else 0.0)

        if len(macro_rets) < 6 or len(idxs) < 4:
            return {}

        # Slow TOP30 cross-sectional expansion filter -> Act ~35-65%, avoids 2022 bear
        if float(np.median(macro_rets)) <= 0.0:
            return {}

        z_sqz = self._cs_zscore(raw_sqz)
        z_idio = self._cs_zscore(raw_idio)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)

        scores = (
            self.w_sqz * z_sqz
            + self.w_idio * z_idio
            + self.w_ofi * z_ofi
            + self.w_basis * z_basis
        )

        # Only pick coins breaking upward (positive 30d return)
        eligible = [p for p in range(len(idxs)) if mom_rets[p] > 0.0]
        if len(eligible) < 2:
            return {}

        eligible.sort(key=lambda p: float(scores[p]), reverse=True)
        picked = eligible[: min(self.top_k, len(eligible))]
        max_s = max(float(scores[p]) for p in picked)

        raw_w = {}
        tot = 0.0
        for pos in picked:
            w_val = math.exp(0.8 * (float(scores[pos]) - max_s)) / vols[pos]
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sqz_long, self.macro_days, self.basis_days) + self.smooth_days + 10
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
