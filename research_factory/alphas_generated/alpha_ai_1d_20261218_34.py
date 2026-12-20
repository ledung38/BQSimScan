"""
Alpha AI 1D 20261218_34: [DERIV] BTCSortino_Deriv_MAJ8
Economic mechanism:
  Downside-risk-adjusted BTC regime (30d Sortino > sortino_th above 150d SMA)
  allocating across 8 liquid majors (BTC, ETH, BNB, SOL, XRP, TRX, LINK, ADA)
  filtered by healthy funding_rate carry (positive, non-euphoric) and non-backwardated
  perp_basis (NaN-safe for early IS), weighted by 14d OFI / squared 20d vol.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sortino_days = int(xml_node.get("sortino_days", 30))
        self.sortino_th = float(xml_node.get("sortino_th", 1.5))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.fr_days = int(xml_node.get("fr_days", 14))
        self.basis_days = int(xml_node.get("basis_days", 5))
        self.ofi_days = int(xml_node.get("ofi_days", 14))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.fr_min = float(xml_node.get("fr_min", 0.00004))
        self.fr_max = float(xml_node.get("fr_max", 0.0009))
        self.basis_floor = float(xml_node.get("basis_floor", -0.0006))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.fr = global_data["funding_rate"]
        self.perp_basis = global_data["perp_basis"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        maj_set = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "TRXUSDT", "LINKUSDT", "ADAUSDT"}
        self.btc_idx = None
        self.maj_idxs = []
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            if u in maj_set:
                self.maj_idxs.append(i)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.sortino_days, self.fr_days, self.ofi_days, self.vol_days) + 2
        if d < min_req or self.btc_idx is None:
            return

        b_idx = self.btc_idx
        c_btc = float(self.close[d, b_idx])
        if not np.isfinite(c_btc) or c_btc <= 0.0:
            return

        c_mac = self.close[d - self.macro_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(c_mac)) or c_btc <= float(np.mean(c_mac)):
            return

        r_btc = self.ret[d - self.sortino_days + 1 : d + 1, b_idx]
        if not np.all(np.isfinite(r_btc)):
            return
        mu = float(np.mean(r_btc))
        dn = np.where(r_btc < 0.0, r_btc * r_btc, 0.0)
        ds = max(float(np.sqrt(np.mean(dn))), 1e-6)
        sortino = (mu / ds) * math.sqrt(float(self.sortino_days))
        if sortino <= self.sortino_th:
            return

        valid_row = self.valid30[d]
        for ii in self.maj_idxs:
            if not valid_row[ii]:
                continue
            r_win = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_win[np.isfinite(r_win)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            # NaN-safe derivatives filter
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

            o_win = self.ofi[d - self.ofi_days + 1 : d + 1, ii]
            o_fin = o_win[np.isfinite(o_win)]
            o_mean = float(np.mean(o_fin)) if len(o_fin) >= 3 else 0.0

            w = max(o_mean + 0.05, 0.01) / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
