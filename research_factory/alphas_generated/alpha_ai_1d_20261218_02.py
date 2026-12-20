"""
Alpha AI 1D 20261218_02: [VOL_SQZ] VolSqz_DispLag_BasisOFI
Target Cell #2:
  - Archetype: [VOL_SQZ]
  - Struct: DISPERSION_SPREAD (cross-sectional vol compression + alt-vs-leader lag via idiosyncratic_return)
  - Microstructure / Derivatives: OFI accumulation (ofi) + Perp Basis momentum (perp_basis, NaN-safe)
  - Sizing: Swing vol-targeted sizing (Act 35-65%), inv-vol weighted, 5d smooth rotation.
  - Strictly avoids banned indicators (Chandelier, Omega, Donchian, dnrng30, FundingRate).
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sqz_short = int(xml_node.get("sqz_short", 7))
        self.sqz_long = int(xml_node.get("sqz_long", 45))
        self.lag_days = int(xml_node.get("lag_days", 10))
        self.ofi_days = int(xml_node.get("ofi_days", 7))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.leader_days = int(xml_node.get("leader_days", 14))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.sqz_cap = float(xml_node.get("sqz_cap", 1.15))
        self.ofi_th = float(xml_node.get("ofi_th", 0.02))
        self.w_sqz = float(xml_node.get("w_sqz", 0.8))
        self.w_ofi = float(xml_node.get("w_ofi", 1.0))
        self.w_basis = float(xml_node.get("w_basis", 0.6))
        self.w_lag = float(xml_node.get("w_lag", 0.6))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.quote_volume = global_data["quote_volume"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"]
        self.btc_idx = -1
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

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

        # Leader return (BTCUSDT) over leader_days
        leader_ret = np.nan
        if self.btc_idx >= 0:
            c_btc = self.close[t - self.leader_days : t + 1, self.btc_idx]
            if np.all(np.isfinite(c_btc)) and float(c_btc[0]) > 0.0:
                leader_ret = float(c_btc[-1] / c_btc[0] - 1.0)

        idxs = []
        sqz_ratios = []
        raw_sqz = []
        raw_ofi = []
        raw_basis = []
        raw_lag = []
        inv_vols = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            r_long = self.ret[t - self.sqz_long + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_long)):
                continue
            vol_l = float(np.std(r_long))
            vol_s = float(np.std(r_long[-self.sqz_short :]))
            vol_20 = float(np.std(r_long[-20:]))
            if vol_l <= 1e-6 or vol_s <= 1e-6 or vol_20 <= 1e-6:
                continue

            ratio = vol_s / vol_l
            sqz_sig = -math.log(max(ratio, 0.2))

            idio_short = self.idio_ret[t - self.lag_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(idio_short)):
                continue
            lag_sig = -float(np.sum(idio_short)) / (max(vol_20, 0.005) * math.sqrt(self.lag_days))

            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 2 else np.nan

            # Perp basis expansion (5d vs 30d mean, NaN-safe)
            b_win = self.perp_basis[t - self.basis_days + 1 : t + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            b_short = b_win[-5:]
            b_short_fin = b_short[np.isfinite(b_short)]
            if len(b_fin) >= 10 and len(b_short_fin) >= 2:
                b_sd = float(np.std(b_fin))
                if b_sd > 1e-7:
                    basis_sig = (float(np.mean(b_short_fin)) - float(np.mean(b_fin))) / b_sd
                else:
                    basis_sig = np.nan
            else:
                basis_sig = np.nan

            idxs.append(ii)
            sqz_ratios.append(ratio)
            raw_sqz.append(sqz_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            raw_lag.append(lag_sig)
            inv_vols.append(1.0 / max(vol_20, 0.01))

        if len(idxs) < 5:
            return {}

        med_sqz_ratio = float(np.median(sqz_ratios))
        ofi_arr = np.asarray(raw_ofi, dtype=np.float64)
        ofi_fin_all = ofi_arr[np.isfinite(ofi_arr)]
        med_ofi = float(np.median(ofi_fin_all)) if len(ofi_fin_all) >= 5 else 0.0

        # Swing regime filter (Act ~35-65%): avoid panic vol spikes, activate on coiled leader lift or broad OFI accumulation
        if med_sqz_ratio > self.sqz_cap:
            return {}
        leader_ok = np.isfinite(leader_ret) and (leader_ret > 0.0)
        ofi_ok = med_ofi > self.ofi_th
        if not (leader_ok or ofi_ok):
            return {}

        z_sqz = self._cs_zscore(raw_sqz)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)
        z_lag = self._cs_zscore(raw_lag)

        scores = (
            self.w_sqz * z_sqz
            + self.w_ofi * z_ofi
            + self.w_basis * z_basis
            + self.w_lag * z_lag
        )

        # Pick top_k positive-score coins weighted by softmax * inv_vol
        pos_mask = scores > 0.0
        if int(np.sum(pos_mask)) < 2:
            return {}
        order = np.argsort(scores)[::-1]
        picked = [p for p in order if scores[p] > 0.0][: self.top_k]
        max_s = float(scores[picked[0]])

        raw_w = {}
        tot = 0.0
        for pos in picked:
            w_val = math.exp(0.6 * (float(scores[pos]) - max_s)) * inv_vols[pos]
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sqz_long, self.basis_days, self.leader_days, self.lag_days) + self.smooth_days + 5
        if d < min_req:
            return

        # Check current bar regime first so exit is responsive when vol spikes,
        # while smoothing active basket over smooth_days to cut turnover.
        cur_w = self._day_weights(d)
        if not cur_w:
            return

        acc = dict(cur_w)
        n_ok = 1
        for s in range(1, self.smooth_days):
            w_map = self._day_weights(d - s)
            if w_map:
                n_ok += 1
                for ii, w in w_map.items():
                    acc[ii] = acc.get(ii, 0.0) + w

        for ii, w in acc.items():
            self.alpha[ii] = w / n_ok
