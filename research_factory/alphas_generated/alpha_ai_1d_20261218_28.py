"""
Alpha AI 1D 20261218_28: [LEAD_LAG] TRXTstat_Idio_NOBTC10
Economic mechanism:
  Defensive non-BTC liquidity leader regime: TRXUSDT 30d return t-statistic > tstat_th
  above its 100d SMA (TRX's stablecoin-settlement demand makes it a low-beta structural
  regime lead with low correlation to BTC/EW10 gates). Allocates across non-BTC TOP10
  coins weighted by 20d idiosyncratic_return (causal BTC-beta residual) / squared 20d vol.
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.tstat_days = int(xml_node.get("tstat_days", 30))
        self.tstat_th = float(xml_node.get("tstat_th", 1.1))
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
        self.trx_idx = None
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "TRXUSDT":
                self.trx_idx = i
            elif u == "BTCUSDT":
                self.btc_idx = i

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.macro_days, self.tstat_days, self.idio_days, self.vol_days) + 2
        if d < min_req or self.trx_idx is None:
            return

        t_idx = self.trx_idx
        c_trx = float(self.close[d, t_idx])
        if not np.isfinite(c_trx) or c_trx <= 0.0:
            return

        c_mac = self.close[d - self.macro_days + 1 : d + 1, t_idx]
        if not np.all(np.isfinite(c_mac)) or c_trx <= float(np.mean(c_mac)):
            return

        r_trx = self.ret[d - self.tstat_days + 1 : d + 1, t_idx]
        if not np.all(np.isfinite(r_trx)):
            return
        sd = max(float(np.std(r_trx)), 1e-6)
        tstat = (float(np.mean(r_trx)) / sd) * math.sqrt(float(self.tstat_days))
        if tstat <= self.tstat_th:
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
