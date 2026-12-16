# BQSim (BlueQuant Simulator) — Hướng Dẫn Vận Hành & Backtest Spot / Combo / Intraday

Công cụ backtest đa tài sản cho chiến lược **Alpha đơn**, **Bot Combo ghép nhiều Alpha**, hỗ trợ cả **Daily (`1d`)** lẫn **Intraday (`5m`, `15m`, `1h`, `4h`)** trên dữ liệu Binance Spot USDT sạch (đã loại Stablecoin & Fiat).

---

## 1. Cài Đặt Môi Trường

Yêu cầu: **Python 3.11+** (khuyến nghị Python 3.11 hoặc 3.13 có wheel `TA-Lib`).

```powershell
# Từ thư mục gốc BQSim
pip install -r requirement.txt
```

**Cài đặt TA-Lib trên Windows**:
Tải file wheel `.whl` phù hợp phiên bản Python từ [cgohlke/talib-build](https://github.com/cgohlke/talib-build/releases) rồi cài:

```powershell
pip install ta_lib-0.5.1-cp311-cp311-win_amd64.whl
```

Kiểm tra nhanh môi trường & bộ unit test:

```powershell
python -m unittest discover -s tests -v
```

---

## 2. Tải Dữ Liệu Sạch Từ Binance Spot

Toàn bộ script tải dữ liệu đã tích hợp bộ lọc chuẩn `BUtils.is_valid_spot_usdt_symbol`:

- Chỉ lấy cặp Spot `quoteAsset == "USDT"`, `status == "TRADING"`.
- **Tự động loại bỏ** các cặp USDT đứng đầu (`USDTTRY`, `USDTBRL`...) và Stablecoin/Fiat (`FDUSDUSDT`, `USDCUSDT`, `TUSDUSDT`, `USDEUSDT`, `BUSDUSDT`, `EURUSDT`...).
- Tự động phân trang (`limit=1000`), kiểm soát rate limit (`X-MBX-USED-WEIGHT-1M`) và backoff khi gặp HTTP 429/418.

### 2.1. Tải dữ liệu Daily (`1d`)

```powershell
python daily.py --start 2026-11-10 --end 2026-11-26 --interval 1d --folder bluequant_daily
```

### 2.2. Tải dữ liệu Intraday (`5m`, `15m`, `1h`, `4h`)

```powershell
# Tải khung 1h cho toàn bộ cặp Spot USDT sạch
python download_intraday.py --interval 1h --start 2025-01-01 --end 2025-03-01 --out bluequant_1h

# Hoặc tải nhanh cho một nhóm coin cụ thể (vd khung 15m)
python download_intraday.py --interval 15m --start 2025-02-01 --end 2025-02-15 --out bluequant_15m --symbols BTCUSDT,ETHUSDT,SOLUSDT,ZECUSDT,BCHUSDT
```

---

## 3. Chạy Alpha Đơn Mẫu (`alpha6_spot_sample.xml` — Chế Độ Spot Long-Only)

File mẫu: `alphas/alpha6/alpha6_spot_sample.xml`

```powershell
cd alphas
python ../BSim.py alpha6/alpha6_spot_sample.xml
```

### Các cấu hình cốt lõi trong `alpha6_spot_sample.xml`:

- **Nạp dữ liệu sạch (không cần xóa CSV cũ)**:
  ```xml
  <Data id="BaseData"
    processor="../data_loader/binance_base_data_loader_v3.py"
    field_map="open=2 high=3 low=4 close=5 volume=6 quote_volume=8"
    exclude_stablecoins="true"
    data_path="../bluequant_daily"
  />
  ```
- **Universe thanh khoản (`top_liquid_univ.py`)**: Tính tổng **20 ngày `quote_volume`** (`min_adv="1e6"`, tức trung bình $\ge \$1M/\text{ngày}$) và chọn Top `size` đồng lớn nhất (`TOP10`, `TOP20`, `TOP30`, `TOP50`, `TOP100`, `ALL`).
- **Ép Spot Long-Only & chống dồn vốn (`alpha_long_only.py`)**:
  ```xml
  <Transforms>
    <!-- Kẹp toàn bộ tín hiệu < 0 về 0 (không Short), giới hạn tối đa 40% vốn cho 1 mã -->
    <Transform processor="../transformers/alpha_long_only.py" max_weight="0.40"/>
  </Transforms>
  ```
- **Trừ phí Spot + slippage thực tế (`tradesimple.py`)**:
  ```xml
  <!-- fee_bps="15" = 0.10% phí Spot Binance + 0.05% slippage. Đặt fee_bps="0" để xem Gross PnL -->
  <Trade id="trade_at_close" processor="../trade/tradesimple.py" output_dir="pnl" fee_bps="15"/>
  ```
- **Quét tham số (`sim_scan.py`)**:
  - Muốn quét nhiều tham số cùng lúc, ngăn cách bằng dấu `;` (vd `universe="TOP10;TOP20;TOP30"`, `mode="1;5;13"`).
  - `allow_reverse="false"` bắt buộc tắt đảo dấu âm khi backtest Spot.
- **Kết quả xuất ra**:
  - `alphas/pnl/<alpha_id>`: lịch sử PnL, Long/Short book, Turnover từng ngày.
  - `alphas/pos/<alpha_id>`: tỷ trọng phân bổ từng token mỗi ngày (vd `20260106,ZECUSDT=500000.0,BCHUSDT=500000.0,`).
  - `alphas/alpha_configs/<alpha_id>.xml`: cấu hình XML của các alpha đạt ngưỡng `min_ir`, `min_return`, `min_margin`.

---

## 4. Chạy Bot Combo Kết Hợp Nhiều Alpha (`alpha_combo_basic.py` & `alpha_combo_spot_sample.xml`)

> **Lưu ý quan trọng về cách chạy**:
>
> - `sim_scan.py` dùng để **quét tham số** cho alpha đơn (chỉ chạy 1 `<Trade>` module).
> - Để chạy **Combo nhiều Alpha**, ta dùng **`BSim.py` chuẩn** (không gắn `processor="../sim_scan.py"` trong thẻ `<Simulation>`) qua **2 bước**:

### Bước 1: Xuất vị thế nhị phân (`./pos_bin/`) của các Alpha thành phần

Tạo (hoặc sửa) XML chạy các alpha thành phần (`alpha_a`, `alpha_b`...) với **2 `<Trade>` module** (vừa tính PnL, vừa lưu vị thế nhị phân bằng `save_alpha_pos.py`):

```xml
<Simulation>
  <TradeModules>
    <Trade id="trade_at_close" processor="../trade/tradesimple.py" output_dir="./pnl" fee_bps="15"/>
    <Trade id="save_pos" processor="../trade/save_alpha_pos.py" output_dir="./pos_bin"/>
  </TradeModules>

  <AlphaModules>
    <Alpha id="alpha_a" processor="alpha6/alpha6.py" universe="TOP30" booksize="1e6" days="100" mode="13">
      <Transforms>
        <Transform processor="../transformers/alpha_long_only.py" max_weight="0.40"/>
      </Transforms>
    </Alpha>

    <Alpha id="alpha_b" processor="alpha6/alpha6.py" universe="TOP50" booksize="1e6" days="30" mode="1">
      <Transforms>
        <Transform processor="../transformers/alpha_long_only.py" max_weight="0.40"/>
      </Transforms>
    </Alpha>
  </AlphaModules>
</Simulation>
```

Chạy để sinh `./pos_bin/alpha_a` và `./pos_bin/alpha_b`:

```powershell
cd alphas
python ..\BSim.py my_components.xml
```

### Bước 2: Chạy Combo ghép các Alpha (`alpha_combo_spot_sample.xml`)

File mẫu `alphas/alpha_combo_spot_sample.xml` nạp `AlphaDatabase` từ `./pos_bin` rồi chạy `alpha_combo_basic.py`:

```powershell
cd alphas
python ..\BSim.py alpha_combo_spot_sample.xml
```

### 3 Chế độ tỷ trọng của `alpha_combo_basic.py` (tương thích 100% XML `bluequant-api`):

| Chế độ                        | Cấu hình XML `<Alpha ...>`                                          | Hành vi                                                                                                                                               |
| :---------------------------- | :------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Tỷ trọng `%` tùy chỉnh** | `alpha_ids="alpha_a=60 alpha_b=40" mode="0"` _(hoặc `0.6` / `0.4`)_ | Tự chuẩn hóa tổng trọng số $= 1$, cộng gộp danh mục theo đúng `%` đã chọn (Internal Netting)                                                          |
| **2. Tỷ trọng đều nhau**      | `alpha_ids="alpha_a alpha_b" mode="0"`                              | Không có dấu `=` $\rightarrow$ tự chia đều `1/N` (50% / 50%)                                                                                          |
| **3. Tỷ trọng động tự động**  | `alpha_ids="alpha_a alpha_b" mode="1" lookback_days="60"`           | Tự tính trọng số Inverse-Volatility mỗi ngày trên PnL quá khứ 60 ngày (không look-ahead) và ghi ra `./weights/<combo_id>` qua `save_combo_weights.py` |

---

## 5. Chạy Backtest Intraday (`5m`, `15m`, `1h`, `4h`)

Thay thẻ `<Data id="BaseData" ...>` bằng `intraday_base_data_loader.py` — **không cần sửa file Alpha hay `top_liquid_univ.py`** vì loader tự gán `bars_per_day` và `periods_per_year`:

### Cách A: Đọc từ thư mục CSV đã tải bằng `download_intraday.py`

```xml
<Data id="BaseData"
  processor="../data_loader/intraday_base_data_loader.py"
  data_source="csv"
  bar_interval="1h"
  data_path="../bluequant_1h"
  exclude_stablecoins="true"
/>
```

### Cách B: Kéo trực tiếp nến chốt từ API `fintrade-be` (`GET /api/market/klines`)

```xml
<Data id="BaseData"
  processor="../data_loader/intraday_base_data_loader.py"
  data_source="fintrade_api"
  api_url="http://localhost:8000"
  bar_interval="5m"
  symbols="BTCUSDT,ETHUSDT,SOLUSDT"
  limit="1000"
  exclude_stablecoins="true"
/>
```

> Hệ số quy năm `periods_per_year` tự động: `1d = 365`, `4h = 2190`, `1h = 8760`, `15m = 35040`, `5m = 105120`.

---

## 6. Xem Thống Kê PnL & Vẽ Biểu Đồ Lợi Nhuận

> **Lưu ý về thư mục chạy & dấu gạch chéo `/`**:
> - Dùng dấu gạch chéo `/` (hoạt động tốt trên cả **PowerShell** lẫn **Git Bash / UCRT64**; trong Git Bash, dấu `\` sẽ bị hiểu là ký tự escape).
> - Khi đã kích hoạt `(.venv)` (IDE tự kích hoạt nhờ `.vscode/settings.json`), đứng ở **thư mục gốc repo (`BQSimScan`)** và chạy trực tiếp `python ...`.

### 6.1. Xem bảng tổng hợp (`pnl_summary.py`)

```bash
# Chạy từ thư mục gốc BQSimScan (khuyên dùng)
# Khung Daily (mặc định --periods-per-year 365)
python alpha-tools/pnl_summary.py alphas/pnl/alpha6_spot_0

# Xem tất cả file trong thư mục alphas/pnl/
python alpha-tools/pnl_summary.py alphas/pnl

# Khung Intraday (vd 1h = 8760, 15m = 35040, 5m = 105120)
python alpha-tools/pnl_summary.py alphas/pnl/my_1h_alpha --periods-per-year 8760
```

_(Nếu bạn đã `cd alphas` vào trong thư mục `alphas`, khi đó dùng `python ../alpha-tools/pnl_summary.py pnl/alpha6_spot_0`.)_

### 6.2. Vẽ biểu đồ PnL (`pnl_plot.py`)

```bash
# Chạy từ thư mục gốc BQSimScan
python alpha-tools/pnl_plot.py alphas/pnl/alpha6_spot_0

# So sánh nhiều alpha trên cùng đồ thị:
python alpha-tools/pnl_plot.py alphas/pnl/alpha6_spot_0 alphas/pnl/combo_spot_v1
```

---

## 7. Lưu Ý Về Cache Dữ Liệu (`alphas/data/`)

- **Dữ liệu gốc** nằm trong `bluequant_daily/*.csv` (và `bluequant_1h/*.csv` nếu tải intraday) — **không bao giờ bị xóa** khi chạy sim.
- **`alphas/data/`** là cache nhị phân dẫn xuất (`BaseData`, `TOP10..TOP100`, `Return`, `Return7`). Khi bạn đổi bộ lọc `exclude_stablecoins`, thêm ngày dữ liệu mới, hoặc nâng cấp loader, chỉ cần xóa `alphas/data/` để `BSim.py` tự build lại sạch sẽ:
  ```powershell
  Remove-Item -Recurse -Force alphas\data
  ```
- Nếu chạy **Combo (`AlphaDatabase`)**, sau khi rebuild `BaseData` (`data_version` thay đổi), cần chạy lại **Bước 1** để sinh lại `./pos_bin/` khớp với `data_version` mới.

---

## 8. Xem Summary & Biểu Đồ cho Alpha AI trong `research_factory`

Khi `research_factory/evaluator.py` đánh giá alpha, file PnL chạy trong thư mục tạm và chỉ giữ lại OOS PnL tại `research_factory/pool/<interval>/pnl/<alpha_id>` nếu alpha đạt chuẩn **PROMOTED**.

Để xem **bảng summary từng năm + chỉ số IS/OOS + biểu đồ Cumulative Return & Drawdown** cho **bất kỳ** `alpha_ai` nào trong `research_factory/alphas_generated/` (kể cả chưa PROMOTED), dùng script `research_factory/inspect_alpha.py` (tự động đọc `interval`, `universe`, `params` từ `research_factory/leaderboard.csv` và xuất file PnL ra `research_factory/pnl/<alpha_id>`):

```bash
# Chạy từ thư mục gốc BQSimScan (sau khi đã active .venv)
# 1) Xem summary + mở cửa sổ biểu đồ (Full IS + OOS, có vạch chia IS | OOS)
python research_factory/inspect_alpha.py alpha_ai_20261212_18

# 2) So sánh nhiều alpha_ai trên cùng một biểu đồ
python research_factory/inspect_alpha.py alpha_ai_20261212_17 alpha_ai_20261212_18 alpha_ai_20261212_19

# 3) Chỉ xem summary và lưu ảnh biểu đồ PNG (không bật cửa sổ GUI)
python research_factory/inspect_alpha.py alpha_ai_20261212_18 --no-plot --save research_factory/reports/alpha_18.png

# 4) Chỉ chạy riêng giai đoạn OOS (hoặc IS)
python research_factory/inspect_alpha.py alpha_ai_20261212_18 --period oos

# 5) Sau khi đã xuất PnL ra research_factory/pnl/, có thể dùng lại pnl_summary / pnl_plot bình thường:
python alpha-tools/pnl_summary.py research_factory/pnl/alpha_ai_20261212_18
python alpha-tools/pnl_plot.py research_factory/pnl/alpha_ai_20261212_18
```

Với các alpha đã **PROMOTED**, có thể xem nhanh trực tiếp từ thư mục pool:

```bash
python alpha-tools/pnl_summary.py research_factory/pool/1d/pnl
python alpha-tools/pnl_plot.py research_factory/pool/1d/pnl/<alpha_id>
```
