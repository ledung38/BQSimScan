"""
Alpha AI 1D 20261218_16: [DERIV] BTC_PerpBasisFR_CoreMajors
Economic mechanism:
  Macro derivatives-confirmed regime on BTC (BTC close > fast SMA > slow SMA, BTC 7d
  perp_basis improving vs 30d perp_basis, and BTC 14d funding_rate positive carry,
  NaN-safe for early IS). Allocates across Core Majors (BTC, ETH, BNB, SOL) with
  healthy 14d OFI using OFI-tilted inverse-variance weighting.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sma_fast = int(xml_node.get("sma_fast", 20))
        self.sma_slow = int(xml_node.get("sma_slow", 90))
        self.basis_short = int(xml_node.get("basis_short", 7))
        self.basis_long = int(xml_node.get("basis_long", 30))
        self.fr_days = int(xml_node.get("fr_days", 14))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.fr_floor = float(xml_node.get("fr_floor", 0.00005))
        self.basis_tol = float(xml_node.get("basis_tol", 0.0002))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        core_set = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"}
        self.btc_idx = None
        self.core_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in core_set:
                self.core_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.sma_slow, self.basis_long, self.fr_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        b_idx = self.btc_idx
        c_btc = float(self.close[d, b_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return

        c_slow = self.close[d - self.sma_slow + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(c_slow)):
            return
        sma_s = float(np.mean(c_slow))
        sma_f = float(np.mean(c_slow[-self.sma_fast :]))
        if not (c_btc > sma_f and sma_f > sma_s):
            return

        # NaN-safe BTC derivatives confirmation (perp_basis + funding_rate)
        b_long = self.perp_basis[d - self.basis_long + 1 : d + 1, b_idx]
        b_short = b_long[-self.basis_short :]
        bl_fin = b_long[np.isfinite(b_long)]
        bs_fin = b_short[np.isfinite(b_short)]
        fr_win = self.fr[d - self.fr_days + 1 : d + 1, b_idx]
        fr_fin = fr_win[np.isfinite(fr_win)]
        if len(bl_fin) >= max(5, self.basis_long // 2) and len(bs_fin) >= max(2, self.basis_short // 2):
            if float(np.mean(bs_fin)) <= float(np.mean(bl_fin)) - self.basis_tol:
                return
        if len(fr_fin) >= max(3, self.fr_days // 2):
            if float(np.mean(fr_fin)) <= self.fr_floor:
                return

        valid_row = self.valid30[d]
        for ii in self.core_idxs:
            if not valid_row[ii]:
                continue
            o_win = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_win[np.isfinite(o_win)]
            if len(o_fin) < max(3, self.ofi_days // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if o_mean <= self.ofi_floor:
                continue

            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = max(float(np.std(r_fin)), 0.01)

            w = max(o_mean + 0.04, 0.01) / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
