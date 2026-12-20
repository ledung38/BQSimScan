"""
Alpha AI 1D 20261218_11: [VOL_SQZ] CS_LowVolCoiled_OFI_Basis_SlowRot
Target Cell #1:
  - Archetype: [VOL_SQZ]
  - Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate)
  - Sizing: Act 60-100% (always-in continuous softmax x inv-vol rotation, NO 0/1 gate)
  - Signals: Cross-sectional rank of volatility compression (20d/90d realized vol ratio)
    and low absolute realized volatility, combined with sustained OFI accumulation (21d),
    perp_basis discount (45d z-score, NaN-safe), and mild 7d idiosyncratic_return pullback.
    14-day weight smoothing and vol^3 defensive weighting minimize turnover and bear DD.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sqz_short = int(xml_node.get("sqz_short", 20))
        self.sqz_long = int(xml_node.get("sqz_long", 90))
        self.ofi_days = int(xml_node.get("ofi_days", 21))
        self.basis_days = int(xml_node.get("basis_days", 45))
        self.idio_days = int(xml_node.get("idio_days", 7))
        self.smooth_days = int(xml_node.get("smooth_days", 14))
        self.w_sqz = float(xml_node.get("w_sqz", 0.9))
        self.w_lvol = float(xml_node.get("w_lvol", 1.2))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_basis = float(xml_node.get("w_basis", 0.7))
        self.w_idio = float(xml_node.get("w_idio", 0.5))
        self.vol_pow = float(xml_node.get("vol_pow", 3.0))
        self.temp = float(xml_node.get("temp", 1.2))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

    @staticmethod
    def _cs_rank(vals):
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        out = np.full(n, 0.5, dtype=np.float64)
        fin_idx = np.where(np.isfinite(arr))[0]
        if len(fin_idx) < 3:
            return out
        order = np.argsort(arr[fin_idx])
        ranks = np.empty(len(fin_idx), dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(fin_idx))
        out[fin_idx] = ranks
        return out

    def _day_weights(self, t):
        valid_row = self.valid30[t]
        n_insts = len(self.alpha)

        idxs = []
        raw_sqz = []
        raw_lvol = []
        raw_ofi = []
        raw_basis = []
        raw_idio = []
        vols = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            r_win = self.ret[t - self.sqz_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            rv_long = float(np.std(r_win))
            rv_short = float(np.std(r_win[-self.sqz_short :]))
            if rv_long <= 1e-6 or rv_short <= 1e-6:
                continue
            sqz_sig = -(rv_short / rv_long)

            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 5 else np.nan

            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-7:]
            b_s_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 15 and len(b_s_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    basis_sig = -(float(np.mean(b_s_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idio_win = self.idio_ret[t - self.idio_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            idio_sig = -float(np.sum(idio_fin)) / max(rv_long * math.sqrt(len(idio_fin)), 0.01) if len(idio_fin) >= 4 else np.nan

            idxs.append(ii)
            raw_sqz.append(sqz_sig)
            raw_lvol.append(-rv_long)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            raw_idio.append(idio_sig)
            vols.append(max(rv_short, 0.01))

        if len(idxs) < 4:
            return {}

        r_sqz = self._cs_rank(raw_sqz)
        r_lvol = self._cs_rank(raw_lvol)
        r_ofi = self._cs_rank(raw_ofi)
        r_basis = self._cs_rank(raw_basis)
        r_idio = self._cs_rank(raw_idio)

        scores = (
            self.w_sqz * r_sqz
            + self.w_lvol * r_lvol
            + self.w_ofi * r_ofi
            + self.w_basis * r_basis
            + self.w_idio * r_idio
        )

        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]
        max_s = float(np.max(scores[picked]))

        raw_w = {}
        tot = 0.0
        for pos in picked:
            inv_v = (1.0 / vols[pos]) ** self.vol_pow
            w_val = math.exp(self.temp * (float(scores[pos]) - max_s)) * inv_v
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sqz_long, self.basis_days, self.ofi_days) + self.smooth_days + 5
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
