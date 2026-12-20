"""
Alpha AI 1D 20261218_05: [LEAD_LAG] IdioLead_OFI_Basis_SoftRot
Target Cell #1:
  - Archetype: [LEAD_LAG]
  - Struct: RESIDUAL_VS_BTC (coin return/strength minus BTC beta via idiosyncratic_return & btc_beta)
  - Sizing: Act 60-100% (always-in continuous softmax x inv-vol rotation, NO 0/1 gate)
  - Signals: Multi-week idiosyncratic_return leadership (45d residual vs BTC), sustained
    OFI net buying lead (21d ofi), low-beta defensive tilt during stress, and perp_basis
    health (penalizing overcrowded positive basis spikes, NaN-safe). Slow 10d weight
    smoothing minimizes 15bps fee drag.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.idio_days = int(xml_node.get("idio_days", 45))
        self.ofi_days = int(xml_node.get("ofi_days", 21))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 10))
        self.w_idio = float(xml_node.get("w_idio", 1.2))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_beta = float(xml_node.get("w_beta", 0.5))
        self.w_basis = float(xml_node.get("w_basis", 0.35))
        self.temp = float(xml_node.get("temp", 1.2))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.btc_beta = global_data["btc_beta"]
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
        raw_idio = []
        raw_ofi = []
        raw_low_beta = []
        raw_basis = []
        inv_vols = []
        abs_idios = []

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

            # Cumulative idiosyncratic return vs BTC over idio_days (normalized by idio vol)
            idio_win = self.idio_ret[t - self.idio_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(10, self.idio_days // 2):
                continue
            idio_vol = max(float(np.std(idio_fin)), 0.005)
            idio_sig = float(np.sum(idio_fin)) / (idio_vol * math.sqrt(len(idio_fin)))

            # Sustained OFI lead signal
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 5 else np.nan

            # Lower BTC beta = stronger defensive idiosyncratic decoupling
            beta_val = float(self.btc_beta[t, ii])
            low_beta_sig = -beta_val if np.isfinite(beta_val) else np.nan

            # Perp basis anti-crowding (avoid extreme positive basis spikes, NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-5:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    b_z = (float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                    # Penalize crowded positive basis spikes; reward neutral-to-discount basis
                    basis_sig = -max(b_z - 0.5, 0.0) - 0.3 * abs(b_z)
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_idio.append(idio_sig)
            raw_ofi.append(ofi_sig)
            raw_low_beta.append(low_beta_sig)
            raw_basis.append(basis_sig)
            inv_vols.append(1.0 / max(vol, 0.01))
            abs_idios.append(idio_sig)

        if len(idxs) < 4:
            return {}

        z_idio = self._cs_zscore(raw_idio)
        z_ofi = self._cs_zscore(raw_ofi)
        z_beta = self._cs_zscore(raw_low_beta)
        z_basis = self._cs_zscore(raw_basis)

        scores = (
            self.w_idio * z_idio
            + self.w_ofi * z_ofi
            + self.w_beta * z_beta
            + self.w_basis * z_basis
        )

        # Continuous always-in rotation among top_k idiosyncratic leaders
        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]
        max_s = float(np.max(scores[picked]))

        raw_w = {}
        tot = 0.0
        for pos in picked:
            s_val = float(scores[pos])
            # Mild bonus if absolute idiosyncratic strength is positive
            pos_mult = 1.25 if abs_idios[pos] > 0.0 else 0.75
            w_val = math.exp(self.temp * (s_val - max_s)) * inv_vols[pos] * pos_mult
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.idio_days, self.vol_days, self.basis_days, self.ofi_days) + self.smooth_days + 5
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
