import math
import pickle

import BUtils

EPS = 1e-9


class Trade:
    def create(self, global_data, xml_node):
        self.output_dir = xml_node.get("output_dir", "./pnl")
        BUtils.create_dir(self.output_dir)
        self.mode = int(xml_node.get("mode", 0))
        self.fee_bps = float(xml_node.get("fee_bps", 15.0))
        self.periods_per_year = (
            float(global_data["periods_per_year"])
            if "periods_per_year" in global_data
            else 365.0
        )

        self.dates = global_data["dates"]
        self.ret1 = global_data["return"]
        self.num_days = 0
        self.total_pnl = 0.0
        self.total_pnl_2 = 0.0
        self.total_gross_pnl = 0.0
        self.total_fee_cost = 0.0
        self.total_trade = 0.0
        self.total_booksize = 0.0
        self.total_long = 0.0
        self.total_short = 0.0
        self.stats = []

    def calculate(self, di, alp):
        alpha = alp.alpha
        prev_alpha = alp.prev_alpha
        size = len(alpha)
        booksize = 0.0
        gross_pnl = 0.0
        long_book = 0.0
        short_book = 0.0
        trade = 0.0
        num_long = 0
        num_short = 0

        for ii in range(size):
            a_val = 0.0 if math.isnan(alpha[ii]) else float(alpha[ii])
            p_val = 0.0 if math.isnan(prev_alpha[ii]) else float(prev_alpha[ii])

            booksize += abs(a_val)
            if a_val > 0.0:
                long_book += a_val
                num_long += 1
            elif a_val < 0.0:
                short_book -= a_val
                num_short += 1

            trade += abs(a_val - p_val)
            rt = float(self.ret1[di][ii])
            if math.isnan(rt) or abs(rt) > 10.0:
                rt = 0.0
            gross_pnl += p_val * rt

        fee_cost = trade * (self.fee_bps / 10000.0)
        pnl = gross_pnl - fee_cost

        self.stats.append([self.dates[di], long_book, short_book, num_long, num_short, trade, pnl])
        self.total_gross_pnl += gross_pnl
        self.total_fee_cost += fee_cost
        self.total_pnl += pnl
        self.total_pnl_2 += pnl * pnl
        self.num_days += 1
        self.total_booksize += booksize
        self.total_long += long_book
        self.total_short += short_book
        self.total_trade += trade

        n = self.num_days
        if self.total_booksize > EPS:
            ret = (self.total_pnl / self.total_booksize) * self.periods_per_year
            tvr = self.total_trade / self.total_booksize
        else:
            ret = 0.0
            tvr = 0.0

        ir = 0.0
        if n > 1:
            avg_pnl = self.total_pnl / n
            var = max((self.total_pnl_2 - n * avg_pnl * avg_pnl) / (n - 1), 0.0)
            std = math.sqrt(var)
            if std > EPS:
                ir = avg_pnl / std

        print_output = str(self.dates[di]) + " %15s   LONG x SHORT  %6.1f x %6.1f  %3d x %3d" % (
            alp.id, long_book * 1e-3, short_book * 1e-3, num_long, num_short
        )
        print_output += "     TVR %5.1f   PNL %8.1f   Total PNL  %8.1f   RET %7.1f   IR %8.3f" % (
            tvr * 100, pnl * 1e-3, self.total_pnl * 1e-3, ret * 100, ir
        )
        return print_output

    def finish(self):
        mode_str = "a" if self.mode == 1 else "w"
        with open(self.output_dir + "/" + self.alpha_id, mode_str) as f:
            for stat in self.stats:
                f.write(",".join(str(item) for item in stat) + "\n")

    def save_object_state(self, fo):
        pickle.dump(
            (
                self.num_days,
                self.total_pnl,
                self.total_pnl_2,
                self.total_trade,
                self.total_booksize,
                self.total_long,
                self.total_short,
                self.total_gross_pnl,
                self.total_fee_cost,
            ),
            fo,
        )

    def load_object_state(self, fi):
        state = pickle.load(fi)
        if len(state) >= 9:
            (
                self.num_days,
                self.total_pnl,
                self.total_pnl_2,
                self.total_trade,
                self.total_booksize,
                self.total_long,
                self.total_short,
                self.total_gross_pnl,
                self.total_fee_cost,
            ) = state[:9]
        else:
            (
                self.num_days,
                self.total_pnl,
                self.total_pnl_2,
                self.total_trade,
                self.total_booksize,
                self.total_long,
                self.total_short,
            ) = state
            self.total_gross_pnl = self.total_pnl
            self.total_fee_cost = 0.0
