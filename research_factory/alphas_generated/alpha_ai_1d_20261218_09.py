"""
Alpha AI 1D 20261218_09: [LEAD_LAG] BTCLead_AltCatchup_OFI_Basis_Rot
Target Cell #1:
  - Archetype: [LEAD_LAG]
  - Struct: RESIDUAL_VS_BTC (BTC lead-lag signal + idiosyncratic_return catchup + btc_beta)
  - Sizing: Act 60-100% (continuous softmax x inv-vol rotation, NO 0/1 gate)
  - Signals: Continuous sigmoid of BTC 30d risk-adjusted trend tilts smoothly between:
    (a) BTC-leading risk-on: buying TOP30 laggards with negative 7d idiosyncratic_return,
        positive OFI absorption, and perp_basis discount;
    (b) BTC-weak defensive: shifting weight via higher inv-vol power (up to 4.5) and
        low btc_beta into defensive majors. Slow 10d weight smoothing keeps turnover low.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.btc_days = int(xml_node.get("btc_days", 30))
        self.lag_days = int(xml_node.get("lag_days", 7))
        self.ofi_days = int(xml_node.get("ofi_days", 10))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 10))
        self.w_lag = float(xml_node.get("w_lag", 1.1))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_basis = float(xml_node.get("w_basis", 0.7))
        self.w_def = float(xml_node.get("w_def", 1.2))
        self.temp = float(xml_node.get("temp", 1.0))
        self.top_k = int(xml_node.get("top_k", 6))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.btc_beta = global_data["btc_beta"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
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

    def _btc_risk_on(self, t):
        if self.btc_idx is None:
            return 0.5
        c_win = self.close[t - self.btc_days + 1 : t + 1, self.btc_idx]
        r_win = self.ret[t - self.vol_days + 1 : t + 1, self.btc_idx]
        if not (np.all(np.isfinite(c_win)) and np.all(np.isfinite(r_win))):
            return 0.5
        sma = float(np.mean(c_win))
        vol = max(float(np.std(r_win)), 0.01)
        if sma <= 0.0:
            return 0.5
        z_trend = (float(c_win[-1]) / sma - 1.0) / (vol * math.sqrt(self.btc_days) * 0.5)
        z_trend = max(min(z_trend, 6.0), -6.0)
        return 1.0 / (1.0 + math.exp(-1.5 * z_trend))

    def _day_weights(self, t):
        valid_row = self.valid30[t]
        n_insts = len(self.alpha)

        risk_on = self._btc_risk_on(t)
        # Continuous defensive inv-vol exponent: 1.5 in strong BTC uptrend, up to 4.5 in BTC downtrend
        vol_power = 1.5 + 3.0 * (1.0 - risk_on)

        idxs = []
        raw_lag = []
        raw_ofi = []
        raw_basis = []
        raw_low_beta = []
        vols = []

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

            # Negative 7d idiosyncratic_return = laggard vs BTC ready to catch up
            idio_win = self.idio_ret[t - self.lag_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(3, self.lag_days // 2):
                continue
            lag_sig = -float(np.sum(idio_fin)) / max(vol * math.sqrt(len(idio_fin)), 0.01)

            # OFI net buying absorption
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

            beta_val = float(self.btc_beta[t, ii])
            low_beta_sig = -beta_val if np.isfinite(beta_val) else np.nan

            idxs.append(ii)
            raw_lag.append(lag_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            raw_low_beta.append(low_beta_sig)
            vols.append(max(vol, 0.01))

        if len(idxs) < 4:
            return {}

        z_lag = self._cs_zscore(raw_lag)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)
        z_lbeta = self._cs_zscore(raw_low_beta)

        # Continuous regime blend: risk_on tilts toward catchup laggards; risk_off tilts toward low-beta + OFI
        scores = (
            risk_on * (self.w_lag * z_lag + self.w_basis * z_basis)
            + self.w_ofi * z_ofi
            + (1.0 - risk_on) * self.w_def * z_lbeta
        )

        order = np.argsort(scores)[::-1]
        k = min(self.top_k, len(idxs))
        picked = order[:k]
        max_s = float(np.max(scores[picked]))

        raw_w = {}
        tot = 0.0
        for pos in picked:
            inv_v = (1.0 / vols[pos]) ** vol_power
            w_val = math.exp(self.temp * (float(scores[pos]) - max_s)) * inv_v
            if np.isfinite(w_val) and w_val > 0.0:
                raw_w[idxs[pos]] = w_val
                tot += w_val

        if tot <= 1e-12:
            return {}
        return {ii: w / tot for ii, w in raw_w.items()}

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.btc_days, self.vol_days, self.basis_days, self.ofi_days) + self.smooth_days + 5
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
