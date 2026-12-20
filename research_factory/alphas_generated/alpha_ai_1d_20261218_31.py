"""
Alpha AI 1D 20261218_31: [LEAD_LAG] UNISortino_Idio_NOBTC10
Economic mechanism:
  DeFi liquidity leader regime: UNIUSDT 30d rolling Sortino ratio > sortino_th above
  its 100d SMA (DeFi spot/DEX risk appetite leads broad altcoin expansion with low
  correlation to BTC/EW10 gates). Allocates across non-BTC TOP10 coins weighted by
  20d idiosyncratic_return (causal BTC-beta residual) divided by squared 20d vol.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.sortino_days = int(xml_node.get("sortino_days", 30))
        self.sortino_th = float(xml_node.get("sortino_th", 1.35))
        self.macro_days = int(xml_node.get("macro_days", 100))
        self.idio_days = int(xml_node.get("idio_days", 20))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.idio_floor = float(xml_node.get("idio_floor", -0.3))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.idio_ret = global_data["idiosyncratic_return"]
        self.valid10 = global_data["TOP10"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.uni_idx = None
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "UNIUSDT":
                self.uni_idx = i
            elif u == "BTCUSDT":
                self.btc_idx = i

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.sortino_days, self.idio_days, self.vol_days) + 2
        if d < min_req or self.uni_idx is None:
            return

        u_idx = self.uni_idx
        c_uni = float(self.close[d, u_idx])
        if not np.isfinite(c_uni) or c_uni <= 0.0:
            return

        c_mac = self.close[d - self.macro_days + 1 : d + 1, u_idx]
        if not np.all(np.isfinite(c_mac)) or c_uni <= float(np.mean(c_mac)):
            return

        r_uni = self.ret[d - self.sortino_days + 1 : d + 1, u_idx]
        if not np.all(np.isfinite(r_uni)):
            return
        mu = float(np.mean(r_uni))
        dn = np.where(r_uni < 0.0, r_uni * r_uni, 0.0)
        ds = max(float(np.sqrt(np.mean(dn))), 1e-6)
        sortino = (mu / ds) * math.sqrt(float(self.sortino_days))
        if sortino <= self.sortino_th:
            return

        valid_row = self.valid10[d]
        n_insts = len(self.alpha)
        for ii in range(n_insts):
            if ii == self.btc_idx or not valid_row[ii]:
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
