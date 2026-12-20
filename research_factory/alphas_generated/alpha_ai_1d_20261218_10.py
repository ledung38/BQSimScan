"""
Alpha AI 1D 20261218_10: [VOL_SQZ] DispCompress_LeaderLag_BasisOFI
Target Cell #2:
  - Archetype: [VOL_SQZ]
  - Struct: DISPERSION_SPREAD (cross-sectional dispersion compression + alt-vs-leader lag)
  - Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
  - Signals: Swing regime requires positive TOP30 cross-sectional 20d & 60d EW trend
    and non-panic dispersion (Act ~40-55%). Selects tightly coiled low-vol coins lagging
    the TOP30 median over 7d (-market_excess_return) with positive OFI absorption and
    perp_basis discount (NaN-safe).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sqz_short = int(xml_node.get("sqz_short", 10))
        self.sqz_long = int(xml_node.get("sqz_long", 50))
        self.lag_days = int(xml_node.get("lag_days", 7))
        self.fast_trend = int(xml_node.get("fast_trend", 20))
        self.slow_trend = int(xml_node.get("slow_trend", 60))
        self.ofi_days = int(xml_node.get("ofi_days", 10))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.disp_cap = float(xml_node.get("disp_cap", 1.35))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.w_sqz = float(xml_node.get("w_sqz", 0.9))
        self.w_lag = float(xml_node.get("w_lag", 1.1))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_basis = float(xml_node.get("w_basis", 0.6))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.mkt_excess = global_data["market_excess_return"]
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

        if self._cs_dispersion_ratio(t) > self.disp_cap:
            return {}

        idxs = []
        raw_sqz = []
        raw_lag = []
        raw_ofi = []
        raw_basis = []
        vols = []
        fast_rets = []
        slow_rets = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_fast = float(self.close[t - self.fast_trend, ii])
            c_slow = float(self.close[t - self.slow_trend, ii])
            if not (np.isfinite(c_now) and np.isfinite(c_fast) and np.isfinite(c_slow)):
                continue
            if c_now < self.min_price or c_fast <= 0.0 or c_slow <= 0.0:
                continue

            fast_rets.append(c_now / c_fast - 1.0)
            slow_rets.append(c_now / c_slow - 1.0)

            r_win = self.ret[t - self.sqz_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            rv_long = float(np.std(r_win))
            rv_short = float(np.std(r_win[-self.sqz_short :]))
            if rv_long <= 1e-6 or rv_short <= 1e-6:
                continue
            sqz_sig = -(rv_short / rv_long)

            # Alt-vs-leader lag: negative 7d market_excess_return
            ex_win = self.mkt_excess[t - self.lag_days + 1 : t + 1, ii]
            ex_fin = ex_win[np.isfinite(ex_win)]
            if len(ex_fin) < max(3, self.lag_days // 2):
                continue
            lag_sig = -float(np.sum(ex_fin)) / max(rv_long * math.sqrt(len(ex_fin)), 0.01)

            # OFI accumulation
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 3 else np.nan

            # Perp basis discount vs 30d mean (NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-5:]
            b_s_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_s_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    basis_sig = -(float(np.mean(b_s_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_sqz.append(sqz_sig)
            raw_lag.append(lag_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            vols.append(max(rv_long, 0.01))

        if len(fast_rets) < 6 or len(idxs) < 4:
            return {}

        # Dual-horizon TOP30 cross-sectional uptrend -> swing Act ~35-55%, avoids 2022 bear
        if float(np.median(fast_rets)) <= 0.0 or float(np.median(slow_rets)) <= 0.0:
            return {}

        z_sqz = self._cs_zscore(raw_sqz)
        z_lag = self._cs_zscore(raw_lag)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)

        scores = (
            self.w_sqz * z_sqz
            + self.w_lag * z_lag
            + self.w_ofi * z_ofi
            + self.w_basis * z_basis
        )

        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]
        max_s = float(np.max(scores[picked]))

        raw_w = {}
        tot = 0.0
        for pos in picked:
            w_val = math.exp(0.9 * (float(scores[pos]) - max_s)) / (vols[pos] ** 2)
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sqz_long, self.slow_trend, self.basis_days) + self.smooth_days + 5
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
