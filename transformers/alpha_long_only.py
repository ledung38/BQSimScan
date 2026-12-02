import math


class Transform:
    """
    Bộ lọc bắt buộc cho Backtest SPOT (Long-Only):
    1. Kẹp mọi tín hiệu âm (< 0) và NaN về 0.0 -> không bao giờ phát sinh vị thế Short.
    2. Tùy chọn `max_weight` (vd "0.40"): giới hạn tỷ trọng tối đa của bất kỳ 1 token nào
       khi có đủ số tín hiệu dương (`n_pos * max_weight >= 1.0`).
       Lưu ý: Do `BSim` luôn gọi `BUtils.scale_to_booksize` sau bước Transform (ép tổng tỷ trọng = 100% booksize),
       khi `n_pos * max_weight < 1.0` (vd `max_weight=0.40` nhưng chỉ có 1-2 tín hiệu), transformer sẽ chia đều `1 / n_pos`
       để giảm tập trung tối đa trong ràng buộc full-booksize.
    """

    def create(self, global_data, xml_node):
        self.max_weight = float(xml_node.get("max_weight", "1.0"))
        if self.max_weight <= 0.0 or self.max_weight > 1.0:
            self.max_weight = 1.0

    def transform(self, alpha):
        size = len(alpha)
        total = 0.0
        positive_indices = []

        for ii in range(size):
            val = float(alpha[ii])
            if math.isnan(val) or val <= 0.0:
                alpha[ii] = 0.0
            else:
                alpha[ii] = val
                total += val
                positive_indices.append(ii)

        if total <= 1e-12 or self.max_weight >= 1.0 - 1e-12:
            return

        weights = {ii: float(alpha[ii]) / total for ii in positive_indices}
        n_pos = len(positive_indices)

        if n_pos * self.max_weight >= 1.0 - 1e-9:
            fixed = {}
            free = dict(weights)
            for _ in range(n_pos + 1):
                over = [ii for ii, w in free.items() if w > self.max_weight + 1e-12]
                if not over:
                    break
                for ii in over:
                    fixed[ii] = self.max_weight
                    del free[ii]
                rem_budget = max(1.0 - sum(fixed.values()), 0.0)
                free_sum = sum(free.values())
                if free_sum <= 1e-12 or rem_budget <= 1e-12:
                    for ii in list(free.keys()):
                        free[ii] = 0.0
                    break
                scale = rem_budget / free_sum
                for ii in free:
                    free[ii] *= scale
            for ii, w in fixed.items():
                alpha[ii] = w
            for ii, w in free.items():
                alpha[ii] = w
        else:
            equal_w = 1.0 / n_pos
            for ii in positive_indices:
                alpha[ii] = equal_w
