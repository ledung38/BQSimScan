"""
Alpha AI 1D 20261218_01: [MEAN_REV] IdioRev_OFI_Basis_SoftRot
Target Cell #1:
  - Archetype: [MEAN_REV]
  - Struct: RESIDUAL_VS_BTC (cumulative idiosyncratic_return pullback vs BTC beta)
  - Microstructure / Derivatives: OFI absorption (ofi) + Perp Basis discount (perp_basis, NaN-safe)
  - Sizing: Always-in continuous softmax x inv-vol rotation (Act ~60-100%, NO 0/1 gate)
  - Turnover control: 7d rolling weight smoothing to mitigate 15bps fee drag.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.rev_days = int(xml_node.get("rev_days", 7))
        self.ofi_days = int(xml_node.get("ofi_days", 5))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.smooth_days = int(xml_node.get("smooth_days", 7))
        self.temp = float(xml_node.get("temp", 0.8))
        self.w_rev = float(xml_node.get("w_rev", 1.0))
        self.w_ofi = float(xml_node.get("w_ofi", 0.8))
        self.w_basis = float(xml_node.get("w_basis", 0.5))
        self.top_k = int(xml_node.get("top_k", 10))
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
        raw_ofi = []
        raw_basis = []
        inv_vols = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            r_win = self.ret[t - self.vol_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            vol = float(np.std(r_win))
            if not np.isfinite(vol) or vol <= 1e-6:
                continue

            idio_win = self.idio_ret[t - self.vol_days + 1 : t + 1, ii]
            idio_short = idio_win[-self.rev_days :]
            if not np.all(np.isfinite(idio_short)):
                continue
            idio_fin = idio_win[np.isfinite(idio_win)]
            idio_vol = float(np.std(idio_fin)) if len(idio_fin) >= 5 else vol
            idio_vol = max(idio_vol, 0.005)
            # Negative cumulative idiosyncratic return -> oversold vs BTC
            rev_sig = -float(np.sum(idio_short)) / (idio_vol * math.sqrt(self.rev_days))

            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 2 else np.nan

            # Perp basis discount vs 30d mean (NaN-safe for early IS)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-3:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 1:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    # Negative basis relative to 30d mean -> washed-out leverage -> mean-rev tailwind
                    basis_sig = -(float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_rev.append(rev_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            inv_vols.append(1.0 / max(vol, 0.01))

        if len(idxs) < 3:
            return {}

        z_rev = self._cs_zscore(raw_rev)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)

        scores = self.w_rev * z_rev + self.w_ofi * z_ofi + self.w_basis * z_basis

        # Keep top_k highest composite scores for cleaner focus, weighted by softmax * inv_vol
        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]
        picked_scores = scores[picked]
        max_s = float(np.max(picked_scores))

        raw_w = {}
        tot = 0.0
        for pos in picked:
            s_val = float(scores[pos])
            w_val = math.exp(self.temp * (s_val - max_s)) * inv_vols[pos]
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.basis_days, self.vol_days, self.rev_days) + self.smooth_days + 5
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
