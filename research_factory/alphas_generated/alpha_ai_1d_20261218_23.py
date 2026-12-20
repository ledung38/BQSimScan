"""
Alpha AI 1D 20261218_23: [DERIV] EWLinReg_Deriv_DnVol_L1
Economic mechanism:
  Cross-sectional TOP30 Equal-Weight Log-Index trend quality (30d linear regression
  slope > slope_th and R^2 > r2_th, above 120d EW index SMA — NO single-coin gate).
  Allocates to L1 ecosystem leaders above 20d SMA with healthy funding_rate carry
  (positive, non-euphoric) and non-backwardated perp_basis (NaN-safe for early IS),
  sized by inverse squared 20d downside semivariance.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.reg_days = int(xml_node.get("reg_days", 30))
        self.r2_th = float(xml_node.get("r2_th", 0.36))
        self.slope_th = float(xml_node.get("slope_th", 0.002))
        self.macro_days = int(xml_node.get("macro_days", 120))
        self.sma_days = int(xml_node.get("sma_days", 20))
        self.fr_days = int(xml_node.get("fr_days", 14))
        self.basis_days = int(xml_node.get("basis_days", 5))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.fr_min = float(xml_node.get("fr_min", 0.00005))
        self.fr_max = float(xml_node.get("fr_max", 0.0009))
        self.basis_floor = float(xml_node.get("basis_floor", -0.0005))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.fr = global_data["funding_rate"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        l1_set = {
            "SOLUSDT", "AVAXUSDT", "ADAUSDT", "NEARUSDT", "SUIUSDT",
            "TONUSDT", "ATOMUSDT", "DOTUSDT", "TRXUSDT", "BNBUSDT",
        }
        self.l1_idxs = [i for i, tk in enumerate(tickers) if str(tk).upper() in l1_set]

    def _ew_log_window(self, d, length):
        start = d - length + 1
        log_vals = np.zeros(length, dtype=np.float64)
        acc = 0.0
        for k in range(length):
            t = start + k
            mask = self.valid30[t].astype(bool)
            r_row = self.ret[t, mask]
            fin = r_row[np.isfinite(r_row)]
            if len(fin) >= 3:
                mean_r = float(np.mean(np.clip(fin, -0.5, 1.0)))
                acc += math.log1p(max(mean_r, -0.95))
            log_vals[k] = acc
        return log_vals

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.reg_days, self.sma_days, self.fr_days, self.vol_days) + 2
        if d < min_req:
            return

        ew_log = self._ew_log_window(d, self.macro_days)
        ew_idx = np.exp(ew_log)
        if float(ew_idx[-1]) <= float(np.mean(ew_idx)):
            return

        y = ew_log[-self.reg_days :]
        x = np.arange(self.reg_days, dtype=np.float64)
        xm = x - float(np.mean(x))
        ym = y - float(np.mean(y))
        x_ss = float(np.sum(xm * xm))
        y_ss = float(np.sum(ym * ym))
        if x_ss <= 1e-12 or y_ss <= 1e-12:
            return
        cov = float(np.sum(xm * ym))
        slope = cov / x_ss
        r2 = (cov * cov) / (x_ss * y_ss)
        if slope <= self.slope_th or r2 <= self.r2_th:
            return

        valid_row = self.valid30[d]
        for ii in self.l1_idxs:
            if not valid_row[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue

            c_win = self.close[d - self.sma_days + 1 : d + 1, ii]
            c_fin = c_win[np.isfinite(c_win)]
            if len(c_fin) < max(5, self.sma_days // 2) or c_now <= float(np.mean(c_fin)):
                continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            # NaN-safe derivatives confirmation (funding_rate + perp_basis)
            fr_win = self.fr[d - self.fr_days + 1 : d + 1, ii]
            fr_fin = fr_win[np.isfinite(fr_win)]
            if len(fr_fin) >= max(3, self.fr_days // 2):
                fr_mu = float(np.mean(fr_fin))
                if not (self.fr_min < fr_mu < self.fr_max):
                    continue

            b_win = self.perp_basis[d - self.basis_days + 1 : d + 1, ii]
            b_fin = b_win[np.isfinite(b_win)]
            if len(b_fin) >= max(2, self.basis_days // 2):
                if float(np.mean(b_fin)) <= self.basis_floor:
                    continue

            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = 1.0 / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
