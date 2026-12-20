"""
Alpha AI 1D 20261218_41: [DERIV] DualETHSOL_BasisExp_OFIv3_ALT6
Economic mechanism:
  Non-BTC / non-TRX dual-anchor smart-contract derivatives regime: enters when EITHER
  ETH OR SOL exhibits 5d perp_basis expansion above its 30d mean (+ basis_th) while
  above its 120d SMA (NaN-safe fallback to 30d tstat > 1.0 on early IS). Allocates
  across non-BTC liquid majors (BNB, SOL, TRX, LINK, AVAX, XRP) with healthy 14d OFI,
  sized by OFI strength / cubed 20d realized volatility. No FundingRate used.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.basis_long = int(xml_node.get("basis_long", 30))
        self.basis_th = float(xml_node.get("basis_th", 0.0001))
        self.basis_short = int(xml_node.get("basis_short", 5))
        self.macro_days = int(xml_node.get("macro_days", 120))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.ofi_floor = float(xml_node.get("ofi_floor", -0.02))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        alt_set = {"BNBUSDT", "SOLUSDT", "TRXUSDT", "LINKUSDT", "AVAXUSDT", "XRPUSDT"}
        self.eth_idx = None
        self.sol_idx = None
        self.alt_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "ETHUSDT":
                self.eth_idx = i
            elif u == "SOLUSDT":
                self.sol_idx = i
            if u in alt_set:
                self.alt_idxs.append(i)

    def _coin_basis_active(self, d, idx):
        if idx is None:
            return False
        c_now = float(self.close[d, idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return False
        c_mac = self.close[d - self.macro_days + 1 : d + 1, idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return False

        bl_win = self.perp_basis[d - self.basis_long + 1 : d + 1, idx]
        bs_win = bl_win[-self.basis_short :]
        bl_fin = bl_win[np.isfinite(bl_win)]
        bs_fin = bs_win[np.isfinite(bs_win)]
        if len(bl_fin) >= max(5, self.basis_long // 2) and len(bs_fin) >= max(2, self.basis_short // 2):
            return float(np.mean(bs_fin)) > float(np.mean(bl_fin)) + self.basis_th
        r_win = self.ret[d - 30 + 1 : d + 1, idx]
        if not np.all(np.isfinite(r_win)):
            return False
        sd = max(float(np.std(r_win)), 1e-6)
        return (float(np.mean(r_win)) / sd) * math.sqrt(30.0) > 1.0

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.basis_long, self.ofi_days, self.vol_days) + 2
        if d < min_req:
            return

        if not (self._coin_basis_active(d, self.eth_idx) or self._coin_basis_active(d, self.sol_idx)):
            return

        valid_row = self.valid30[d]
        for ii in self.alt_idxs:
            if not valid_row[ii]:
                continue
            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            o_win = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_win[np.isfinite(o_win)]
            if len(o_fin) < max(3, self.ofi_days // 2):
                continue
            o_mean = float(np.mean(o_fin))
            if o_mean <= self.ofi_floor:
                continue

            w = max(o_mean + 0.04, 0.01) / (vol * vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
