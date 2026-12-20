"""
Alpha AI 1D 20261218_59: [DERIV] EW10_BasisExp7_30_IdioZ_T10 (refinement of 58)
Economic mechanism:
  Market-wide derivatives positioning expansion: computes the equal-weighted TOP10
  7-day minus 30-day perp_basis spread (NaN-safe fallback to EW10 30d return t-stat
  > 1.0 on early IS). Enters when market-wide basis expands (> basis_th) while EITHER
  BTC OR TRX is above its 100-day macro SMA (preventing 2026 single-day under-activity).
  Allocates across TOP10 coins using soft-tilted inverse-variance weighting based on
  20d idiosyncratic_return z-score (NO FundingRate).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.basis_short = int(xml_node.get("basis_short", 7))
        self.basis_long = int(xml_node.get("basis_long", 30))
        self.basis_th = float(xml_node.get("basis_th", 0.00003))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.idio_days = int(xml_node.get("idio_days", 20))
        self.idio_floor = float(xml_node.get("idio_floor", -0.30))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.perp_basis = global_data["perp_basis"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.trx_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "TRXUSDT":
                self.trx_idx = i

    def _above_macro(self, d, idx):
        if idx is None:
            return False
        c_now = float(self.close[d, idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return False
        c_mac = self.close[d - self.macro_days + 1 : d + 1, idx]
        return bool(np.all(np.isfinite(c_mac)) and c_now > float(np.mean(c_mac)))

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.basis_long, self.idio_days, self.vol_days) + 2
        if d < min_req:
            return

        if not (self._above_macro(d, self.btc_idx) or self._above_macro(d, self.trx_idx)):
            return

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        b_diffs = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            bl_w = self.perp_basis[d - self.basis_long + 1 : d + 1, ii]
            bs_w = bl_w[-self.basis_short :]
            bl_f = bl_w[np.isfinite(bl_w)]
            bs_f = bs_w[np.isfinite(bs_w)]
            if len(bl_f) >= max(5, self.basis_long // 3) and len(bs_f) >= max(2, self.basis_short // 2):
                b_diffs.append(float(np.mean(bs_f)) - float(np.mean(bl_f)))

        if len(b_diffs) >= 3:
            if float(np.mean(b_diffs)) <= self.basis_th:
                return
        else:
            r_w = self.ret[d - 30 + 1 : d + 1, :]
            v_w = self.valid10[d - 30 + 1 : d + 1, :]
            mask = v_w & np.isfinite(r_w)
            cnt = np.sum(mask, axis=1)
            if np.any(cnt < 3):
                return
            ew_r = np.sum(np.where(mask, r_w, 0.0), axis=1) / cnt
            sd = max(float(np.std(ew_r)), 1e-6)
            if (float(np.mean(ew_r)) / sd) * math.sqrt(30.0) <= 1.0:
                return

        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            c_i = float(self.close[d, ii])
            if not np.isfinite(c_i) or c_i <= 0.0:
                continue
            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue
            id_win = self.idio_ret[d - self.idio_days + 1 : d + 1, ii]
            id_fin = id_win[np.isfinite(id_win)]
            if len(id_fin) < max(5, self.idio_days // 2):
                continue
            idio_z = float(np.sum(id_fin)) / (vol * math.sqrt(float(self.idio_days)))
            if idio_z <= self.idio_floor:
                continue
            w = max(idio_z + 0.8, 0.1) / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
