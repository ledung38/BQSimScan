"""
Alpha AI 20261214_01: BTC Volatility-Squeeze Upper-Bollinger Expansion Gate + Defensive Liquidity/Downside-Range Rotation.
Orthogonal to MFI/Omega/Chandelier/NH-NL120 by targeting early volatility-expansion breakouts.
Spot Long-Only, strictly stateless & no look-ahead (index <= di - delay).
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.bb_days = int(xml_node.get("bb_days", 20))
        self.bb_k = float(xml_node.get("bb_k", 1.75))
        self.sqz_days = int(xml_node.get("sqz_days", 90))
        self.sqz_mult = float(xml_node.get("sqz_mult", 1.15))
        self.hold_days = int(xml_node.get("hold_days", 8))
        self.smooth_days = int(xml_node.get("smooth_days", 5))
        self.coin_sma_days = int(xml_node.get("coin_sma_days", 20))
        self.range_days = int(xml_node.get("range_days", 30))
        self.top_k = int(xml_node.get("top_k", 4))

        self.close = global_data["close"]
        self.high = global_data["high"]
        self.low = global_data["low"]
        self.qv = global_data["quote_volume"]
        self.valid = global_data[xml_node.get("universe", "TOP30")]
        self.ticker_map = global_data["ticker_map"]
        self.btc_idx = self.ticker_map.get("BTCUSDT", -1)

    def _is_bb_squeeze_breakout(self, t):
        if self.btc_idx < 0:
            return False
        need = self.sqz_days + self.bb_days + 2
        if t < need:
            return False

        c_btc = self.close[t - self.sqz_days - self.bb_days + 1 : t + 1, self.btc_idx]
        if not np.all(np.isfinite(c_btc)):
            return False

        # Current 20d Bollinger band
        cur_win = c_btc[-self.bb_days :]
        ma = float(np.mean(cur_win))
        sd = float(np.std(cur_win))
        if ma <= 0 or sd <= 0:
            return False
        upper = ma + self.bb_k * sd
        if float(cur_win[-1]) < upper:
            return False

        # Check recent bandwidth compression relative to 90d median bandwidth (prior 5 bars)
        widths = []
        n_total = len(c_btc)
        for end in range(self.bb_days, n_total + 1):
            w = c_btc[end - self.bb_days : end]
            m = float(np.mean(w))
            if m > 0:
                widths.append(float(np.std(w)) / m)
        if len(widths) < 20:
            return False

        med_w = float(np.median(widths[:-1]))
        recent_min_w = float(np.min(widths[-6:-1])) if len(widths) >= 6 else widths[-1]
        return recent_min_w <= med_w * self.sqz_mult

    def _gate_on(self, d):
        for lag in range(self.hold_days):
            if self._is_bb_squeeze_breakout(d - lag):
                return True
        return False

    def _raw_weights_at(self, d, valid_row):
        n_insts = len(valid_row)
        out = np.zeros((n_insts,), dtype=np.float64)
        if not self._gate_on(d):
            return out

        min_req = max(self.coin_sma_days, self.range_days) + 2
        if d < min_req:
            return out

        c_sma = self.close[d - self.coin_sma_days + 1 : d + 1]
        c_rng = self.close[d - self.range_days + 1 : d + 1]
        l_rng = self.low[d - self.range_days + 1 : d + 1]
        qv_rng = self.qv[d - self.range_days + 1 : d + 1]

        scored = []
        for ii in range(n_insts):
            if not valid_row[ii]:
                continue
            cw = c_sma[:, ii]
            if not np.all(np.isfinite(cw)):
                continue
            c_now = float(cw[-1])
            if c_now <= 0 or c_now <= float(np.mean(cw)):
                continue

            cr = c_rng[:, ii]
            lr = l_rng[:, ii]
            qr = qv_rng[:, ii]
            if not (np.all(np.isfinite(cr)) and np.all(np.isfinite(lr)) and np.all(np.isfinite(qr))):
                continue

            # Downside intrabar range: (close - low) / close
            dnrng = float(np.mean(np.maximum(cr - lr, 0.0) / np.maximum(cr, 1e-12)))
            mean_qv = float(np.mean(qr))
            if dnrng < 1e-5 or mean_qv <= 1.0:
                continue

            score = float(np.log(mean_qv)) / dnrng
            scored.append((ii, score))

        if not scored:
            return out

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[: self.top_k]
        total_sc = sum(sc for _, sc in top)
        if total_sc > 0:
            for ii, sc in top:
                out[ii] = sc / total_sc
        return out

    def generate(self, di):
        d = di - self.delay
        if d < self.sqz_days + self.bb_days + self.hold_days + self.smooth_days + 2:
            return

        valid_row = self.valid[di]
        acc = np.zeros((len(self.alpha),), dtype=np.float64)
        for lag in range(self.smooth_days):
            acc += self._raw_weights_at(d - lag, valid_row)
        acc /= float(self.smooth_days)

        for ii in range(len(self.alpha)):
            if valid_row[ii] and acc[ii] > 1e-6:
                self.alpha[ii] = float(acc[ii])
