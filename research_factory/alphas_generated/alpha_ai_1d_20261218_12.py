"""
Alpha AI 1D 20261218_12: [MEAN_REV] IdioDip_BTCRegime_OFI_Basis_Swing
Target Cell #2:
  - Archetype: [MEAN_REV]
  - Struct: RESIDUAL_VS_BTC (short-term idiosyncratic_return dip within healthy BTC & coin trend)
  - Sizing: Act 35-65% (swing vol-targeted sizing, ultra-low-turnover slow BTC trend regime)
  - Signals: Slow BTC structural regime (BTC 25d SMA > BTC 75d SMA, flips only a few times/yr
    to keep fee drag minimal and achieve Act ~45-60%). On active days, buys TOP30 coins
    experiencing 7d idiosyncratic_return pullbacks while above their 60d SMA, confirmed by
    positive OFI absorption and perp_basis discount (NaN-safe), smoothed over 10d.
Spot Long-Only, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.btc_fast = int(xml_node.get("btc_fast", 25))
        self.btc_slow = int(xml_node.get("btc_slow", 75))
        self.coin_trend = int(xml_node.get("coin_trend", 60))
        self.rev_days = int(xml_node.get("rev_days", 7))
        self.ofi_days = int(xml_node.get("ofi_days", 10))
        self.basis_days = int(xml_node.get("basis_days", 30))
        self.vol_days = int(xml_node.get("vol_days", 30))
        self.smooth_days = int(xml_node.get("smooth_days", 10))
        self.w_rev = float(xml_node.get("w_rev", 1.2))
        self.w_ofi = float(xml_node.get("w_ofi", 0.9))
        self.w_basis = float(xml_node.get("w_basis", 0.7))
        self.w_lvol = float(xml_node.get("w_lvol", 0.8))
        self.top_k = int(xml_node.get("top_k", 5))
        self.min_price = float(xml_node.get("min_price", 0.01))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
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

    def _btc_uptrend(self, d):
        if self.btc_idx is None:
            return True
        c_slow = self.close[d - self.btc_slow + 1 : d + 1, self.btc_idx]
        if not np.all(np.isfinite(c_slow)):
            return False
        sma_slow = float(np.mean(c_slow))
        sma_fast = float(np.mean(c_slow[-self.btc_fast :]))
        return sma_fast > sma_slow

    def _day_weights(self, t):
        valid_row = self.valid30[t]
        n_insts = len(self.alpha)

        idxs = []
        raw_rev = []
        raw_ofi = []
        raw_basis = []
        raw_lvol = []
        vols = []
        above_trend = []

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_now = float(self.close[t, ii])
            if not np.isfinite(c_now) or c_now < self.min_price:
                continue

            c_tr = self.close[t - self.coin_trend + 1 : t + 1, ii]
            if not np.all(np.isfinite(c_tr)):
                continue
            sma_tr = float(np.mean(c_tr))
            if sma_tr <= 0.0:
                continue

            r_win = self.ret[t - self.vol_days + 1 : t + 1, ii]
            if not np.all(np.isfinite(r_win)):
                continue
            vol = float(np.std(r_win))
            if not np.isfinite(vol) or vol <= 1e-6:
                continue

            # Short-term idiosyncratic dip vs BTC
            idio_win = self.idio_ret[t - self.rev_days + 1 : t + 1, ii]
            idio_fin = idio_win[np.isfinite(idio_win)]
            if len(idio_fin) < max(3, self.rev_days // 2):
                continue
            rev_sig = -float(np.sum(idio_fin)) / max(vol * math.sqrt(len(idio_fin)), 0.01)

            # OFI dip absorption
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
            raw_rev.append(rev_sig)
            raw_ofi.append(ofi_sig)
            raw_basis.append(basis_sig)
            raw_lvol.append(-vol)
            vols.append(max(vol, 0.01))
            above_trend.append(c_now > sma_tr)

        if len(idxs) < 4:
            return {}

        z_rev = self._cs_zscore(raw_rev)
        z_ofi = self._cs_zscore(raw_ofi)
        z_basis = self._cs_zscore(raw_basis)
        z_lvol = self._cs_zscore(raw_lvol)

        scores = (
            self.w_rev * z_rev
            + self.w_ofi * z_ofi
            + self.w_basis * z_basis
            + self.w_lvol * z_lvol
        )

        # Prefer coins in structural uptrend (pullback-in-trend); fallback to all if too few
        eligible = [p for p in range(len(idxs)) if above_trend[p]]
        if len(eligible) < 3:
            eligible = list(range(len(idxs)))

        eligible.sort(key=lambda p: float(scores[p]), reverse=True)
        picked = eligible[: min(self.top_k, len(eligible))]
        max_s = max(float(scores[p]) for p in picked)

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
        min_req = max(self.btc_slow, self.coin_trend, self.basis_days, self.vol_days) + self.smooth_days + 5
        if d < min_req:
            return

        # Slow BTC structural uptrend check at d -> minimal regime-flip turnover, Act ~45-60%
        if not self._btc_uptrend(d):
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
