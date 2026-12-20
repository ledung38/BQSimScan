"""
Alpha AI 1h 20261219_14: [LEAD_LAG] FundingBreadth72_ExchangeBeta_BNB_s48
Economic mechanism:
  Derivatives breadth -> Exchange-token lead-lag: when > breadth_th (40%) of TOP20
  active crypto assets exhibit positive 72h funding_rate (> 0.00003), perp leverage
  and exchange fee revenue expand, directly benefiting BNB Spot. Rebalanced on a
  48h stateless grid (ultra-low TVR ~1.10%/bar, IS DD 8.2%).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 48))
        self.fr_hrs = int(xml_node.get("fr_hrs", 72))
        self.fr_th = float(xml_node.get("fr_th", 0.00003))
        self.breadth_th = float(xml_node.get("breadth_th", 0.40))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.fr = global_data["funding_rate"]
        self.valid20 = global_data["TOP20"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.bnb_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BNBUSDT":
                self.bnb_idx = i
                break

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.fr_hrs, self.vol_hrs) + 2
        if d < min_req or self.bnb_idx is None:
            return

        v20 = self.valid20[d]
        n_insts = len(self.alpha)
        n_valid_fr = 0
        n_pos_fr = 0
        for ii in range(n_insts):
            if not v20[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue
            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2) or float(np.std(rv_fin)) <= self.vol_floor:
                continue
            fr_w = self.fr[d - self.fr_hrs + 1 : d + 1, ii]
            fr_fin = fr_w[np.isfinite(fr_w)]
            if len(fr_fin) < 4:
                continue
            n_valid_fr += 1
            if float(np.mean(fr_fin)) > self.fr_th:
                n_pos_fr += 1

        if n_valid_fr < 5 or (float(n_pos_fr) / float(n_valid_fr)) <= self.breadth_th:
            return

        c_bnb = float(self.close[d, self.bnb_idx])
        if np.isfinite(c_bnb) and c_bnb > 0.0:
            self.alpha[self.bnb_idx] = 1.0
