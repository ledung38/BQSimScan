"""
Alpha AI 1D 20261218_08: [MEAN_REV] CS_IdioOversold_FR_OFI_Swing
Target Cell #2:
  - Archetype: [MEAN_REV]
  - Struct: CS_RANK (rank all TOP30 coins cross-sectionally, no single-coin gate)
  - Sizing: Act 35-65% (swing vol-targeted sizing, smooth exposure scaling)
  - Signals: Cross-sectional rank of 10d idiosyncratic_return oversold pullback, OFI
    dip absorption, funding_rate 30d flush/reset, and low-volatility quality. Swing regime
    uses TOP30 cross-sectional median funding carry (> fr_th, fallback 90d median return > 0)
    to target Act ~40-60% with no single-coin gate.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.rev_days = int(xml_node.get("rev_days", 10))
        self.ofi_days = int(xml_node.get("ofi_days", 7))
        self.fr_days = int(xml_node.get("fr_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 25))
        self.macro_days = int(xml_node.get("macro_days", 90))
        self.fr_th = float(xml_node.get("fr_th", 0.00004))
        self.smooth_days = int(xml_node.get("smooth_days", 6))
        self.w_rev = float(xml_node.get("w_rev", 1.1))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_fr = float(xml_node.get("w_fr", 0.7))
        self.w_lvol = float(xml_node.get("w_lvol", 0.8))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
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
        raw_rev = []
        raw_ofi = []
        raw_fr_reset = []
        raw_lvol = []
        vols = []
        cs_fr_14 = []
        cs_macro_ret = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            c_mac = float(self.close[t - self.macro_days, ii])
            if not (np.isfinite(c_now) and np.isfinite(c_mac)) or c_now < self.min_price or c_mac <= 0.0:
                continue
            cs_macro_ret.append(c_now / c_mac - 1.0)

            r_win = self.ret[t - self.vol_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            vol = float(np.std(r_win))
            if not np.isfinite(vol) or vol <= 1e-6:
                continue

            # Short-term idiosyncratic oversold pullback
            idio_win = self.idio_ret[t - self.rev_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(4, self.rev_days // 2):
                continue
            rev_sig = -float(np.sum(idio_fin)) / max(vol * math.sqrt(len(idio_fin)), 0.01)

            # OFI dip absorption
            ofi_win = self.ofi[t - self.ofi_days + 1 : t + 1, ii]
            ofi_fin = ofi_win[np.isfinite(ofi_win)]
            ofi_sig = float(np.mean(ofi_fin)) if len(ofi_fin) >= 2 else np.nan

            # Funding rate 30d z-score reset (lower short funding vs 30d = flushed leverage)
            fr_win = self.fr[t - self.fr_days + 1 : t + 1, ii]
            fr_fin = fr_win[np.isfinite(fr_win)]
            fr_s14 = fr_win[-14:]
            fr_s14_fin = fr_s14[np.isfinite(fr_s14)]
            if len(fr_s14_fin) >= 3:
                cs_fr_14.append(float(np.mean(fr_s14_fin)))
            fr_s3 = fr_win[-3:]
            fr_s3_fin = fr_s3[np.isfinite(fr_s3)]
            if len(fr_fin) >= 10 and len(fr_s3_fin) >= 1:
                fr_sd = float(np.std(fr_fin))
                if fr_sd > 1e-8:
                    fr_reset = -(float(np.mean(fr_s3_fin)) - float(np.mean(fr_fin))) / fr_sd
                else:
                    fr_reset = np.nan
            else:
                fr_reset = np.nan

            idxs.append(ii)
            raw_rev.append(rev_sig)
            raw_ofi.append(ofi_sig)
            raw_fr_reset.append(fr_reset)
            raw_lvol.append(-vol)
            vols.append(max(vol, 0.01))

        if len(idxs) < 4:
            return {}

        # Cross-sectional TOP30 carry/trend swing regime (no single-coin gate) -> Act ~35-65%
        if len(cs_fr_14) >= 6:
            if float(np.median(cs_fr_14)) < self.fr_th:
                return {}
        elif len(cs_macro_ret) >= 6:
            if float(np.median(cs_macro_ret)) <= 0.0:
                return {}
        else:
            return {}

        r_rev = self._cs_rank(raw_rev)
        r_ofi = self._cs_rank(raw_ofi)
        r_fr = self._cs_rank(raw_fr_reset)
        r_lvol = self._cs_rank(raw_lvol)

        scores = (
            self.w_rev * r_rev
            + self.w_ofi * r_ofi
            + self.w_fr * r_fr
            + self.w_lvol * r_lvol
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
        min_req = max(self.macro_days, self.fr_days, self.vol_days) + self.smooth_days + 5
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
