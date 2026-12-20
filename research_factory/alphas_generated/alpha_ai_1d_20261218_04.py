"""
Alpha AI 1D 20261218_04: [VOL_SQZ] CS_VolCompression_OFI_Release
Target Cell #2:
  - Archetype: [VOL_SQZ]
  - Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate)
  - Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
  - Signals: Cross-sectional volatility compression (short/long Parkinson & return vol ratio)
    combined with OFI accumulation (ofi), positive idiosyncratic_return drift, and perp_basis
    normalization (NaN-safe). Cross-sectional TOP30 breadth provides swing Act ~35-65%.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sqz_short = int(xml_node.get("sqz_short", 10))
        self.sqz_long = int(xml_node.get("sqz_long", 45))
        self.idio_days = int(xml_node.get("idio_days", 14))
        self.ofi_days = int(xml_node.get("ofi_days", 10))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.breadth_days = int(xml_node.get("breadth_days", 35))
        self.breadth_th = float(xml_node.get("breadth_th", 0.50))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.w_sqz = float(xml_node.get("w_sqz", 0.8))
        self.w_ofi = float(xml_node.get("w_ofi", 1.0))
        self.w_idio = float(xml_node.get("w_idio", 1.0))
        self.w_basis = float(xml_node.get("w_basis", 0.4))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.high = global_data["high"]
        self.low = global_data["low"]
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
        raw_ofi = []
        raw_idio = []
        raw_basis = []
        vols = []
        above_sma = 0
        total_checked = 0

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            c_b = self.close[t - self.breadth_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_b)):
                continue
            sma_b = float(np.mean(c_b))
            if sma_b <= 0.0:
                continue
            total_checked += 1
            if c_now > sma_b:
                above_sma += 1

            # Parkinson range volatility compression (short vs long)
            h_win = self.high[t - self.sqz_long + 1 : t + 1, ii]
            l_win = self.low[t - self.sqz_long + 1 : t + 1, ii]
            r_win = self.ret[t - self.sqz_long + 1 : t + 1, ii]
            if not (np.all(np.isfinite(h_win)) and np.all(np.isfinite(l_win)) and np.all(np.isfinite(r_win))):
                continue
            if np.any(l_win <= 0.0) or np.any(h_win < l_win):
                continue

            log_hl = np.log(h_win / l_win)
            pv_long = float(np.sqrt(np.mean(log_hl * log_hl)))
            pv_short = float(np.sqrt(np.mean(log_hl[-self.sqz_short :] ** 2)))
            rv_long = float(np.std(r_win))
            if pv_long <= 1e-6 or rv_long <= 1e-6:
                continue
            # Higher = tighter volatility compression (coiled spring)
            sqz_sig = -(pv_short / pv_long)

            # OFI accumulation during squeeze
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 2 else np.nan

            # Idiosyncratic directional release
            idio_win = self.idio_ret[t - self.idio_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(3, self.idio_days // 2):
                continue
            idio_sig = float(np.sum(idio_fin)) / max(rv_long * math.sqrt(self.idio_days), 0.01)

            # Perp basis shift (short 3d vs 30d mean, NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-3:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 1:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    # Mild positive basis expansion from compressed base (healthy breakout demand)
                    basis_sig = (float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                    basis_sig = -abs(basis_sig - 0.5)
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            raw_sqz.append(sqz_sig)
            raw_ofi.append(ofi_sig)
            raw_idio.append(idio_sig)
            raw_basis.append(basis_sig)
            vols.append(max(rv_long, 0.01))

        if total_checked < 6 or len(idxs) < 4:
            return {}

        # Cross-sectional TOP30 breadth (no single-coin gate) -> swing Act 35-65%
        breadth = above_sma / float(total_checked)
        if breadth < self.breadth_th:
            return {}

        r_sqz = self._cs_rank(raw_sqz)
        r_ofi = self._cs_rank(raw_ofi)
        r_idio = self._cs_rank(raw_idio)
        r_basis = self._cs_rank(raw_basis)

        scores = (
            self.w_sqz * r_sqz
            + self.w_ofi * r_ofi
            + self.w_idio * r_idio
            + self.w_basis * r_basis
        )

        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]

        raw_w = {}
        tot = 0.0
        for pos in picked:
            s_val = float(scores[pos])
            if s_val <= 0.0:
                continue
            w_val = (s_val ** 2) / vols[pos]
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sqz_long, self.breadth_days, self.basis_days) + self.smooth_days + 5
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
