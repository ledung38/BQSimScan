import numpy as np

EPS = 1e-9


def parse_alpha_ids_spec(spec_text):
    """
    Parse thuộc tính `alpha_ids` tương thích 100% với `bluequant-api` (`config-bot.util.ts`):
    - Dạng thủ công: "1=30 2=50 3=20" hoặc "1=0.3 2=0.5 3=0.2"
    - Dạng đều nhau / tự động: "1 2 3" -> tự chia đều 1/N khi mode=0
    """
    tokens = [tok.strip() for tok in spec_text.replace(",", " ").split() if tok.strip()]
    parsed = []
    for tok in tokens:
        if "=" in tok:
            aid, w_str = tok.split("=", 1)
            parsed.append((aid.strip(), float(w_str.strip())))
        else:
            parsed.append((tok, None))
    return parsed


class Alpha:
    """
    Bot kết hợp nhiều Alpha (Multi-Alpha Combo) tương thích chuẩn XML của `bluequant-api` & `BQSim`:
    - `mode="0"`: Kết hợp theo tỷ trọng thủ công (vd `alpha_ids="1=30 2=50 3=20"`) hoặc đều nhau (`alpha_ids="1 2 3"`).
    - `mode="1"`: Tự động điều chỉnh trọng số theo Inverse-Volatility trên cửa sổ quá khứ `lookback_days` (không look-ahead).
    - Xuất đầy đủ `self.alpha_set` và `self.weights` để `trade/save_combo_weights.py` lưu file `weights_{id}.txt`.
    """

    def create(self, global_data, xml_node):
        self.mode = int(xml_node.get("mode", "0"))
        self.lookback_days = int(xml_node.get("lookback_days", "60"))
        self.pos_offset = int(xml_node.get("pos_offset", "0"))
        self.dates = global_data["dates"]
        self.tickers = global_data["tickers"]
        self.ret1 = global_data["return"] if "return" in global_data else None

        valid_univ = xml_node.get("universe", "ALL")
        self.valid = global_data[valid_univ] if valid_univ in global_data else None

        alpha_db_name = xml_node.get("alpha_db", "AlphaDatabase")
        alpha_db = global_data[alpha_db_name]

        spec_text = xml_node.get("alpha_ids", "")
        parsed = parse_alpha_ids_spec(spec_text)
        if not parsed:
            raise Exception("alpha_combo_basic: attribute 'alpha_ids' is empty!")

        self.alpha_set = []
        raw_weights = []
        for aid, raw_w in parsed:
            if aid not in alpha_db:
                raise Exception(f"alpha_combo_basic: alpha '{aid}' not found in {alpha_db_name}")
            start_di, pos_data = alpha_db[aid]
            self.alpha_set.append((aid, start_di, pos_data))
            raw_weights.append(raw_w)

        n = len(self.alpha_set)
        if any(w is None for w in raw_weights):
            self.base_weights = [1.0 / n] * n
        else:
            total_w = sum(abs(w) for w in raw_weights)
            if total_w <= EPS:
                self.base_weights = [1.0 / n] * n
            else:
                self.base_weights = [w / total_w for w in raw_weights]

        self.weights = list(self.base_weights)
        self._pnl_history = [[] for _ in range(n)]

    def _get_component_pos(self, idx, di):
        _, start_di, pos_data = self.alpha_set[idx]
        pos_idx = di - self.pos_offset - start_di
        if pos_idx < 0 or pos_idx >= len(pos_data):
            return None
        vec = pos_data[pos_idx]
        if vec is None or len(vec) == 0:
            return None
        return vec

    def _update_dynamic_weights(self, di):
        n = len(self.alpha_set)
        if self.ret1 is not None and di > 0:
            rt_row = self.ret1[di]
            for idx in range(n):
                prev_vec = self._get_component_pos(idx, di - 1)
                if prev_vec is None:
                    self._pnl_history[idx].append(0.0)
                    continue
                l1 = float(np.nansum(np.abs(prev_vec)))
                if l1 <= EPS:
                    self._pnl_history[idx].append(0.0)
                    continue
                m = min(len(prev_vec), len(rt_row))
                rt_slice = np.nan_to_num(rt_row[:m], nan=0.0)
                pos_slice = np.nan_to_num(prev_vec[:m], nan=0.0) / l1
                day_ret = float(np.dot(pos_slice, rt_slice))
                self._pnl_history[idx].append(day_ret)

        inv_vols = []
        for idx in range(n):
            hist = self._pnl_history[idx][-self.lookback_days:]
            if len(hist) < 5:
                inv_vols.append(1.0)
            else:
                std = float(np.std(hist))
                inv_vols.append(1.0 / std if std > 1e-6 else 1.0)

        total_iv = sum(inv_vols)
        if total_iv <= EPS:
            self.weights = [1.0 / n] * n
        else:
            self.weights = [v / total_iv for v in inv_vols]

    def generate(self, di):
        if self.mode == 1:
            self._update_dynamic_weights(di)
        else:
            self.weights = list(self.base_weights)

        num_tickers = len(self.alpha)
        combined = np.zeros((num_tickers,), dtype=np.float64)
        has_any = False

        for idx, w in enumerate(self.weights):
            if abs(w) <= EPS:
                continue
            vec = self._get_component_pos(idx, di)
            if vec is None:
                continue
            m = min(len(vec), num_tickers)
            arr = np.nan_to_num(np.asarray(vec[:m], dtype=np.float64), nan=0.0)
            l1 = float(np.sum(np.abs(arr)))
            if l1 <= EPS:
                continue
            combined[:m] += w * (arr / l1)
            has_any = True

        if not has_any:
            self.alpha[:] = 0.0
            return

        if self.valid is not None:
            valid_row = self.valid[di]
            for ii in range(num_tickers):
                self.alpha[ii] = combined[ii] if valid_row[ii] else 0.0
        else:
            for ii in range(num_tickers):
                self.alpha[ii] = combined[ii]
