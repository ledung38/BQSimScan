"""
Alpha AI 1D 20261218_53: [VOL_SQZ] DualBTCTRX_VarRatio3_Core3_InvDnV
Economic mechanism:
  Dual-anchor Lo-MacKinlay Variance Ratio persistence regime: computes VR(q=3, W=50) =
  Var(3d cumulative return) / (3 * Var(1d return)) over 50 days for BTC and TRX.
  When EITHER BTC OR TRX exhibits trending persistence (VR > vr_th) while above its
  150-day macro SMA, allocates across the {BTC, SOL, TRX} core barbell weighted by
  inverse squared 20-day downside semivariance (1 / dnvol20^2).
Spot Long-Only, 100% stateless, strictly no look-ahead (all indexing <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.vr_q = int(xml_node.get("vr_q", 3))
        self.vr_days = int(xml_node.get("vr_days", 50))
        self.vr_th = float(xml_node.get("vr_th", 1.00))
        self.macro_days = int(xml_node.get("macro_days", 150))
        self.vol_days = int(xml_node.get("vol_days", 20))
        self.vol_floor = float(xml_node.get("vol_floor", 0.015))

        self.close = global_data["close"]
        self.ret = global_data["return"]

        tickers = global_data["tickers"] if "tickers" in global_data else []
        self.btc_idx = None
        self.trx_idx = None
        self.target_idxs = []
        target_set = {"BTCUSDT", "SOLUSDT", "TRXUSDT"}
        for i, tk in enumerate(tickers):
            u = str(tk).upper()
            if u == "BTCUSDT":
                self.btc_idx = i
            elif u == "TRXUSDT":
                self.trx_idx = i
            if u in target_set:
                self.target_idxs.append(i)

    def _vr_active(self, d, idx):
        if idx is None:
            return False
        c_now = float(self.close[d, idx])
        if not np.isfinite(c_now) or c_now <= 0.0:
            return False
        c_mac = self.close[d - self.macro_days + 1 : d + 1, idx]
        if not np.all(np.isfinite(c_mac)) or c_now <= float(np.mean(c_mac)):
            return False

        r_ext = self.ret[d - self.vr_days - self.vr_q + 2 : d + 1, idx]
        if not np.all(np.isfinite(r_ext)):
            return False
        r1 = r_ext[self.vr_q - 1 :]
        var1 = float(np.var(r1))
        if var1 <= 1e-10:
            return False
        cs = np.concatenate([[0.0], np.cumsum(r_ext)])
        rq = cs[self.vr_q :] - cs[: -self.vr_q]
        varq = float(np.var(rq))
        vr = varq / (float(self.vr_q) * var1)
        return bool(np.isfinite(vr) and vr > self.vr_th)

    def generate(self, di):
        d = di - self.delay
        min_req = max(self.vr_days + self.vr_q, self.macro_days, self.vol_days) + 2
        if d < min_req or not self.target_idxs:
            return

        if not (self._vr_active(d, self.btc_idx) or self._vr_active(d, self.trx_idx)):
            return

        for ii in self.target_idxs:
            c_i = float(self.close[d, ii])
            if not np.isfinite(c_i) or c_i <= 0.0:
                continue
            r_i = self.ret[d - self.vol_days + 1 : d + 1, ii]
            r_fin = r_i[np.isfinite(r_i)]
            if len(r_fin) < max(5, self.vol_days // 2):
                continue
            vol = float(np.std(r_fin))
            if not np.isfinite(vol) or vol <= self.vol_floor:
                continue
            dn = np.where(r_fin < 0.0, r_fin * r_fin, 0.0)
            dn_vol = max(float(np.sqrt(np.mean(dn))), 0.005)
            w = 1.0 / (dn_vol * dn_vol)
            if np.isfinite(w) and w > 0.0:
                self.alpha[ii] = w
