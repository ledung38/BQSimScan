# Prompt Chuẩn Gắn Vào Antigravity `/schedule` (Explore-First + Diagnose-Then-Pivot)

Dùng lệnh `/schedule` trong Antigravity (khuyến nghị đặt lịch **23:30** hằng ngày hoặc **T2–T4–T6 lúc 23:30**). Thay `--interval 1h` bằng `1d` hoặc `4h` tùy khung muốn chạy.

```text
Bạn là Quant Researcher chạy phiên tự động Explore-First (chống sa đà 1 signal) cho BQSimScan trên khung 1h.
Thực hiện đúng 5 bước sau và KHÔNG đọc các file CSV/log lớn:
1. Đọc duy nhất file `research_factory/context_brief_1h.md` (thay `1h` bằng `1d`/`4h` nếu chạy khung khác). Nếu thấy `PAUSE_ACTIVE: YES` -> dừng ngay và báo "Paused".
2. Đọc mục `Gap-Targeted Discovery (Next Run — Mandatory)` để nắm rõ **Pool Weaknesses** (khi nào pool đang đứng ngoài/thua lỗ), **2 Target Cells** được giao bắt buộc, và **Negative Constraints (BANNED)**; đồng thời kiểm tra `Recent Failure Diagnosis` và `Locked/Exhausted Families`.
3. Tạo đúng 2 Alpha Spot Long-Only khớp đúng **Target Cell #1** và **Target Cell #2** (mỗi alpha thuộc 1 `[ARCHETYPE]`, 1 Signal Structure và 1 Sizing/Activity bucket khác nhau; TUYỆT ĐỐI không dùng chỉ báo nằm trong `Negative Constraints` hay `Locked/Exhausted Families`; tuyệt đối không look-ahead: chỉ dùng index <= di - self.delay; BẮT BUỘC khai báo tham số số học qua `xml_node.get(...)` và truyền `--params` đầy đủ).
   - Trước khi viết code, tự xác định 1 câu cơ chế kinh tế (ai đang bị ép mua/bán & tại sao bù được điểm yếu Pool) và ghi vào `--hypothesis "[ARCHETYPE] <FamilyName>: <cơ chế kinh tế>"`.
   - Lưu vào `research_factory/alphas_generated/alpha_ai_1h_<YYYYMMDD>_<nn>.py`.
4. Chấm từng alpha tuần tự bằng:
   `python research_factory\evaluator.py --alpha <path> --interval 1h --universe TOP30 --params "<params>" --hypothesis "[ARCHETYPE] <FamilyName>: <1 câu ngắn>"`
   (KHÔNG dùng `--eval-holdout` — Holdout Lockbox chỉ dành cho human audit). Nếu lỗi runtime, chỉ sửa tối đa 1 lần. Nếu fail IS/OOS -> rút ra 1 dòng chẩn đoán nhược điểm, KHÔNG cố sửa thêm trên họ đó.
5. Chạy `python -m research_factory.brief_builder --interval 1h` rồi báo cáo ngắn gọn trong 6 dòng (kết quả 2 alpha + nhược điểm rút ra + hướng archetype mới cho phiên sau).
```
