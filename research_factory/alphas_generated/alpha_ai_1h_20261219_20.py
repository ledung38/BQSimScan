"""
Alpha AI 1h 20261219_20: [BREADTH] MarketOFIBreadth72_IdioZ_T20NB_s72
Economic mechanism:
  Market-wide spot order-flow breadth paired with BTC-beta residual selection
  (Target Cell #2, NO FundingRate): computes the fraction of TOP30 active coins
  exhibiting positive 72h OFI. When breadth > breadth_th (0.35), allocates across
  non-BTC TOP20 coins with non-backwardated 48h perp_basis (> -0.0006) and healthy
  168h idiosyncratic_return z-score (> idio_floor), soft-tilted by (idio_z + 0.8) / vol168^2
  on a 72h stateless grid (MaxCorr ~0.31 vs pool {13, 19}).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import math
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.step_hrs = int(xml_node.get("step_hrs", 72))
        self.ofi_hrs = int(xml_node.get("ofi_hrs", 72))
        self.breadth_th = float(xml_node.get("breadth_th", 0.35))
        self.basis_hrs = int(xml_node.get("basis_hrs", 48))
        self.basis_floor = float(xml_node.get("basis_floor", -0.0006))
        self.idio_hrs = int(xml_node.get("idio_hrs", 168))
        self.idio_floor = float(xml_node.get("idio_floor", -0.20))
        self.vol_hrs = int(xml_node.get("vol_hrs", 168))
        self.vol_floor = float(xml_node.get("vol_floor", 0.003))
        self.min_coins = int(xml_node.get("min_coins", 3))

        self.close = global_data["close"]
        self.ret = global_data["return"]
        self.ofi = global_data["ofi"]
        self.idio = global_data["idiosyncratic_return"]
        self.perp_basis = global_data["perp_basis"]
        self.valid20 = global_data["TOP20"]
        self.valid30 = global_data["TOP30"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        for i, tk in enumerate(tickers):
            if str(tk).upper() == "BTCUSDT":
                self.btc_idx = i
                break

    def generate(self, di):
        d_raw = di - self.delay
        d = d_raw - (d_raw % self.step_hrs)
        min_req = max(self.ofi_hrs, self.basis_hrs, self.idio_hrs, self.vol_hrs) + 2
        if d < min_req:
            return

        # 1. Market-wide TOP30 72h OFI Breadth
        v30 = self.valid30[d]
        n_insts = len(self.alpha)
        n_valid = 0
        n_pos = 0
        for ii in range(n_insts):
            if not v30[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue
            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2) or float(np.std(rv_fin)) <= self.vol_floor:
                continue
            o_w = self.ofi[d - self.ofi_hrs + 1 : d + 1, ii]
            o_fin = o_w[np.isfinite(o_w)]
            if len(o_fin) < max(12, self.ofi_hrs // 2):
                continue
            n_valid += 1
            if float(np.mean(o_fin)) > 0.0:
                n_pos += 1

        if n_valid < 5 or (float(n_pos) / float(n_valid)) <= self.breadth_th:
            return

        # 2. Allocate across non-BTC TOP20 soft-tilted by 168h IdioZ / vol168^2 with PerpBasis floor
        v20 = self.valid20[d]
        cands = []
        for ii in range(n_insts):
            if ii == self.btc_idx or not v20[ii]:
                continue
            c_now = float(self.close[d, ii])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue
            r_vol = self.ret[d - self.vol_hrs + 1 : d + 1, ii]
            rv_fin = r_vol[np.isfinite(r_vol)]
            if len(rv_fin) < max(24, self.vol_hrs // 2):
                continue
            vol = float(np.std(rv_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue

            b_w = self.perp_basis[d - self.basis_hrs + 1 : d + 1, ii]
            b_fin = b_w[np.isfinite(b_w)]
            if len(b_fin) < max(8, self.basis_hrs // 3):
                continue
            if float(np.mean(b_fin)) <= self.basis_floor:
                continue

            id_w = self.idio[d - self.idio_hrs + 1 : d + 1, ii]
            id_fin = id_w[np.isfinite(id_w)]
            if len(id_fin) < max(24, self.idio_hrs // 2):
                continue
            idio_z = (float(np.mean(id_fin)) * float(self.idio_hrs)) / (vol * math.sqrt(float(self.idio_hrs)))
            if not np.isfinite(idio_z) or idio_z <= self.idio_floor:
                continue

            w = max(idio_z + 0.8, 0.1) / (vol * vol)
            if np.isfinite(w) and w > 0.0:
                cands.append((ii, w))

        if len(cands) < self.min_coins:
            return
        for ii, w in cands:
            self.alpha[ii] = w
