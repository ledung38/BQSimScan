"""
Alpha Smoke Test Always-On: FinTrade & BQSim End-to-End Verification
Purpose:
  Designed ONLY for live/paper system testing (Kafka klines -> BarCloseBarrier ->
  quant-worker PortfolioComboEngine -> RabbitMQ trading.rebalance -> NestJS
  PortfolioRebalancerService -> Paper/Binance Execution -> Bot Positions & Audit).
  NOT a profit-seeking alpha.

Behavior:
  - 100% Spot Long-Only, 100% stateless, strictly no look-ahead (index <= di - delay).
  - Pure Spot OHLCV (close, volume, return + universe) — 100% compatible with both
    fintrade-be/quant-worker (CandleBuffer) and BQSim (BSim.py).
  - Works identically on 1m, 5m, 15m, 1h, 4h, 1d.
  - Always invested (Act = 100%) in the top_k (default 3) most liquid coins in universe.
  - Uses bar timestamp parity (dates[d] // dt) so alternating +/- tilt works even when
    quant-worker's CandleBuffer is capped at 1000 rolling bars (constant di = 999).
  - Default tilt = 0.04 (+/-4% shift -> 8% per-coin swing, 16% total turnover) cleanly
    clears FinTrade PortfolioRebalancerService's 2% turnover deadband every rebalance_bars.
"""
import numpy as np


class Alpha:
    def create(self, global_data, xml_node):
        self.delay = int(xml_node.get("delay", 1))
        self.top_k = max(2, int(xml_node.get("top_k", 3)))
        self.vol_bars = max(5, int(xml_node.get("vol_bars", 20)))
        self.rebalance_bars = max(1, int(xml_node.get("rebalance_bars", 1)))
        self.tilt = float(xml_node.get("tilt", 0.04))

        self.dates = global_data["dates"] if "dates" in global_data else None
        self.close = global_data["close"]
        self.volume = global_data["volume"] if "volume" in global_data else None
        self.ret = global_data["return"]
        self.qvol = global_data["quote_volume"] if "quote_volume" in global_data else None

        univ_name = xml_node.get("universe", "TOP10")
        if univ_name in global_data:
            self.valid = global_data[univ_name]
        elif "TOP10" in global_data:
            self.valid = global_data["TOP10"]
        else:
            self.valid = global_data["ALL"]

    def _bar_phase(self, d):
        if self.dates is not None and d >= 1:
            t_cur = int(self.dates[d])
            t_prev = int(self.dates[d - 1])
            dt = t_cur - t_prev
            if dt > 0:
                return ((t_cur // dt) // self.rebalance_bars) % 2
        return (d // self.rebalance_bars) % 2

    def generate(self, di):
        d = di - self.delay
        if d < 2:
            return

        valid_row = self.valid[d]
        close_row = self.close[d]
        candidates = []
        for idx in range(len(valid_row)):
            if not valid_row[idx]:
                continue
            c = float(close_row[idx])
            if not np.isfinite(c) or c <= 0.0:
                continue
            liq = 0.0
            if self.qvol is not None:
                qv = float(self.qvol[d, idx])
                if np.isfinite(qv) and qv > 0.0:
                    liq = qv
            elif self.volume is not None:
                v = float(self.volume[d, idx])
                if np.isfinite(v) and v > 0.0:
                    liq = c * v
            candidates.append((liq, idx))

        if not candidates:
            return

        # Pick top_k most liquid coins (highest dollar volume at bar d)
        candidates.sort(key=lambda x: (-x[0], x[1]))
        picked = [idx for _, idx in candidates[: self.top_k]]

        # Inverse-volatility weights (fallback to equal weight if early bars)
        raw_w = []
        start = max(0, d - self.vol_bars + 1)
        for idx in picked:
            r_win = self.ret[start : d + 1, idx]
            finite_r = r_win[np.isfinite(r_win)]
            if len(finite_r) >= 5:
                vol = max(float(np.std(finite_r)), 1e-4)
                raw_w.append(1.0 / vol)
            else:
                raw_w.append(1.0)

        w_sum = sum(raw_w)
        if w_sum <= 0.0:
            return
        weights = [w / w_sum for w in raw_w]

        # Deterministic alternating tilt every rebalance_bars to guarantee
        # verifiable BUY/SELL rebalance orders (clears FinTrade 2% turnover deadband).
        if len(weights) >= 2 and self.tilt > 0.0:
            phase = self._bar_phase(d)
            shift = min(self.tilt, weights[0] * 0.5, weights[1] * 0.5)
            if phase == 0:
                weights[0] += shift
                weights[1] -= shift
            else:
                weights[0] -= shift
                weights[1] += shift

        for idx, w in zip(picked, weights):
            if w > 0.0:
                self.alpha[idx] = w
