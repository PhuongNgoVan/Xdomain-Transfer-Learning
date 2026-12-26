# Giao thức Lấy mẫu Dữ liệu Đích (`data_sampling_protocol.md`)

Tài liệu mô tả cách tạo và kiểm định các tập huấn luyện đích ở các mức tài nguyên **`10%`, `25%`, `50%` và `100%`**, được cài đặt trong [configs/stratified_subsets.yaml](../configs/stratified_subsets.yaml) và [src/transfer/subsets.py](../src/transfer/subsets.py).

## 1. Nguyên tắc lấy mẫu & chống rò rỉ

1. **Cố định tập `dev` (validation) và `test`:** Mọi mức tài nguyên (`10%`, `25%`, `50%`, `100%`) và mọi phương pháp (`DFT`, `C0`, `Seq`, `LLRD`, `LoRA`, `XLM-R`, `Qwen2.5-7B`) đều dùng chung 100% tập `dev` và tập `test` nguyên bản:
   - `UIT-VSMEC`: `dev = 686` câu, `test = 692` câu.
   - `NEU-ESC`: `dev = 3.305` câu, `test = 6.613` câu.
2. **Tiền xử lý riêng theo kiến trúc:** `ViSoBERT` và `XLM-RoBERTa-base` sử dụng cột văn bản thô `text` (`emoji_mode = "keep"`, không dùng văn bản tách từ có dấu gạch dưới `_`); `PhoBERT` sử dụng cột `text_seg` đã tách từ.
3. **Lấy mẫu phân tầng lồng nhau đơn điệu (`Nested Stratified Sampling`):**
   - Với mỗi `dataset` (`vsmec` mã `1`, `neuesc` mã `2`), mỗi `seed s ∈ {0, 1, 2, 3, 4}` và từng lớp `c`, toàn bộ ID của lớp `c` trong tập `train` sạch được hoán vị tất định bằng bộ sinh ngẫu nhiên `PCG64([20261126, dataset_code, seed, class_id])`.
   - Áp dụng cấp phát đơn điệu theo lớp để bảo đảm tính bao hàm chặt cả trên tổng mẫu lẫn từng lớp: **`5% ⊂ 10% ⊂ 25% ⊂ 50% ⊂ 100%`**.
   - Độ lệch phân phối từng lớp ở `10%, 25%, 50%` so với tập `train 100%` luôn nhỏ hơn ngưỡng **`1,0` điểm phần trăm** (`≤ 0,1062 pp` cho `UIT-VSMEC`; `≤ 0,0233 pp` cho `NEU-ESC`).

## 2. Kích thước tập con theo từng mức và từng lớp

*(Nguồn kiểm định: [reports/audits/stratified_subsets_audit.md](../reports/audits/stratified_subsets_audit.md); số lượng từng lớp đồng nhất trên cả 5 seed `0..4`).*

### 2.1 `UIT-VSMEC` (tập `train` miền đích cho chiều B & SD)

| Mức | Enjoyment (`0`) | Sadness (`1`) | Fear (`2`) | Anger (`3`) | Disgust (`4`) | Surprise (`5`) | Other (`6`) | Tổng `train` |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| `10%` | 156 | 95 | 31 | 39 | 107 | 24 | 102 | **554** |
| `25%` | 390 | 237 | 79 | 98 | 267 | 60 | 255 | **1.386** |
| `50%` | 779 | 474 | 158 | 195 | 535 | 120 | 510 | **2.771** |
| `100%` | 1.558 | 947 | 316 | 391 | 1.069 | 241 | 1.020 | **5.542** |

### 2.2 `NEU-ESC` (tập `train` miền đích cho chiều A & SC)

| Mức | negative (`0`) | neutral (`1`) | positive (`2`) | Tổng `train` |
| :--- |---:|---:|---:|---:|
| `10%` | 421 | 1.594 | 290 | **2.305** |
| `25%` | 1.054 | 3.984 | 724 | **5.762** |
| `50%` | 2.108 | 7.968 | 1.448 | **11.524** |
| `100%` | 4.215 | 15.936 | 2.897 | **23.048** |

## 3. Tái lập và kiểm tra tính toàn vẹn

Toàn bộ 40 tệp chỉ mục ID (`{vsmec,neuesc}_f{5,10,25,50}_s{0..4}_ids.csv`) và mã băm SHA-256 được khóa tại [data/stratified_subsets/MANIFEST.json](../data/stratified_subsets/MANIFEST.json). Có thể tái tạo và kiểm định 5 cổng `S1–S5` bằng:

```bash
.venv/Scripts/python.exe -X utf8 -m scripts.generate_stratified_subsets --config configs/stratified_subsets.yaml
```
