"""
Text position exporter for live execution (tradeWithPos.py).
Writes one line per bar:
  YYYYMMDD,BTCUSDT=350000.00,ETHUSDT=330000.00,SOLUSDT=320000.00
"""
import math
import BUtils


class Trade:
    def create(self, global_data, xml_node):
        self.output_dir = xml_node.get("output_dir", "./pos_txt")
        self.mode = int(xml_node.get("mode", 0))
        self.dates = global_data["dates"]
        self.tickers = global_data["tickers"]
        BUtils.create_dir(self.output_dir)
        self.filename = self.output_dir + "/" + self.alpha_id + ".txt"
        self.out_file = open(self.filename, "a" if self.mode == 1 else "w", encoding="utf-8")

    def calculate(self, di, alp):
        parts = [str(self.dates[di])]
        alpha = alp.alpha
        n = min(len(alpha), len(self.tickers))
        for i in range(n):
            v = float(alpha[i])
            if not math.isnan(v) and abs(v) > 1e-6:
                parts.append(f"{self.tickers[i]}={v:.2f}")
        self.out_file.write(",".join(parts) + "\n")
        return None

    def finish(self):
        self.out_file.close()
        print("Saved text positions: " + self.filename)
