# Báo cáo Kiểm định Dữ liệu Sạch, Tiền xử lý và Truy vết Nhãn

**Kết luận kiểm định dữ liệu sạch & tiền xử lý:** **PASS** (4 tệp dữ liệu lõi khớp SHA-256 100%, 0 trùng lặp/rò rỉ, tiền xử lý đúng chuẩn theo từng kiến trúc).

> Mọi kiểm tra chạy ở chế độ chỉ đọc (không chỉnh sửa bất kỳ file nào trong `data/` hay `configs/seq.yaml`). Chi tiết từng mã băm xem tại [clean_manifest_audit.json](clean_manifest_audit.json).

## 1. Kiểm toán `MANIFEST.json` và lỗi `polarity_long.csv` / `polarity_nhat.csv`

- `data/clean/MANIFEST.json`: trạng thái tổng **`WARN`** | 4 file lõi train/dev/test (`vsmec_{train,dev,test}.csv`, `neuesc_100.csv`): **khớp 100% (`core_files_ok=True`)**.
- `data/splits/MANIFEST.json`: trạng thái tổng **`PASS`** (`12` mục).
- File nằm trên đĩa `data/clean/` nhưng không có trong `MANIFEST.json`: `3` file (`manifest_run1.json`, `polarity_key.csv`, `vsmec_clean_report.json`).

### 1.1. Điều tra riêng `polarity_long.csv` và `polarity_nhat.csv`

| File | Kích thước (bytes) | Số dòng | Nhãn đã điền | SHA-256 trong `data/clean/MANIFEST.json` | SHA-256 thực tế trên đĩa | Khớp `results/polarity/polarity_files_hash.json`? |
|---|---:|---:|---:|---|---|---|
| `polarity_long.csv` | 6863 | 100 | 100 | `bba9a68c2af398bd...` | `054ffc6808815a79...` | **True** |
| `polarity_nhat.csv` | 6863 | 100 | 100 | `bba9a68c2af398bd...` | `a22f50bcd290569e...` | **True** |

- **Nguyên nhân:** Mã hash trùng trong data/clean/MANIFEST.json phản ánh ảnh chụp file mẫu trống trước khi hai người gán nhãn (Long, Nhật) điền cột polarity_label; sau khi gán nhãn, hash thật của từng file đã được lưu khớp tại results/polarity/polarity_files_hash.json nhưng data/clean/MANIFEST.json đóng băng không được ghi đè.
- **Ảnh hưởng đến huấn luyện & lấy mẫu:** KHÔNG ảnh hưởng đến việc lấy mẫu hoặc huấn luyện trên UIT-VSMEC và NEU-ESC (hai file polarity chỉ phục vụ gán nhãn kiểm chứng cực tính, không tham gia nạp train/dev/test).
- **Quy ước áp dụng:** Giữ nguyên `data/clean/MANIFEST.json` đóng băng để bảo toàn provenance dữ liệu gốc; sử dụng `results/polarity/polarity_files_hash.json` khi đối chiếu artifact gán nhãn polarity.

## 2. Toàn vẹn dữ liệu Train / Dev / Test, Phân phối nhãn & Dự báo mức 5%

### 2.1. Kiểm tra cấu trúc, trùng lặp và rò rỉ

| Bộ dữ liệu | Schema & Nhãn | C1 (Trùng nội bộ) | C2 (Xung đột nhãn) | C3 (Rò rỉ giữa split) | D1/D2 (Trùng chéo miền trên test) |
|---|---|---:|---:|---:|---:|
| UIT-VSMEC (7 lớp) | `PASS` | 0 | 0 | 0 | 0 |
| NEU-ESC (3 lớp) | `PASS` | 0 | 0 | 0 | 0 |

- **Ghi chú D4 (trùng gần đã ghi nhận từ Bước 2):** Giữ dữ liệu đóng băng; 2 cặp trùng gần: vsmec_test id=6311 (Sadness→negative) ↔ neuesc_dev id=[25960] (negative→negative, khớp=True); neuesc_test id=28482 (neutral→neutral) ↔ vsmec_train id=[3607] (Other→neutral, khớp=True). Ảnh hưởng độ nhạy: vsmec_test 1/692 (0.1445%), neuesc_test 1/6613 (0.0151%) — đã xuất near_duplicate_exclude_ids.csv
- **Quy mô `dev` UIT-VSMEC:** `686` câu (`>= 172`: **True** — giữ nguyên toàn bộ tập `dev` cố định nên tự động thỏa ngưỡng tối thiểu `≥ 172` câu).

### 2.2. Phân bố nhãn UIT-VSMEC (7 lớp) & Dự báo phân tầng mức 5% (≈ 277 câu)

| Split | Enjoyment (0) | Sadness (1) | Fear (2) | Anger (3) | Disgust (4) | Surprise (5) | Other (6) | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 1558 | 947 | 316 | 391 | 1069 | 241 | 1020 | **5542** |
| `dev` | 214 | 86 | 31 | 49 | 135 | 30 | 141 | **686** |
| `test` | 193 | 116 | 46 | 40 | 131 | 37 | 129 | **692** |
| `train 5% (dự kiến)` | 78 | 47 | 16 | 20 | 53 | 12 | 51 | **277** |

- **Nhận xét sơ bộ mức 5% UIT-VSMEC:** Lớp nhỏ nhất dự kiến là `Surprise` với **`12` mẫu** (ngưỡng tối thiểu `< 5` mẫu để loại bỏ V7 → đạt ngưỡng kỹ thuật: **True**; bảng đếm chính thức trên 5 seed xem tại [stratified_subsets_audit.md](stratified_subsets_audit.md)).

### 2.3. Phân bố nhãn NEU-ESC (3 lớp) & Khả năng truy vết nhãn `toxic` gốc (cho `V3-NEU-noToxic`)

| Split | negative (0) | neutral (1) | positive (2) | Tổng |
|---|---:|---:|---:|---:|
| `train` | 4215 | 15936 | 2897 | **23048** |
| `dev` | 609 | 2279 | 417 | **3305** |
| `test` | 1221 | 4558 | 834 | **6613** |

- **Truy vết nhãn gốc 4 lớp từ `data/raw/NEU_ESC_full.csv`:** **THÀNH CÔNG 100%** (khớp `id` = 32966/32966, khớp `normalize_text` = 100.00%, nhất quán ánh xạ `NEUESC_ORIG_TO_LABEL3` = `True`).

| Split (nhãn gốc 4 lớp) | neutral (0) | positive (1) | negative (2) | toxic (3) | Tổng |
|---|---:|---:|---:|---:|---:|
| `train` | 15936 | 2897 | 3630 | **585** | **23048** |
| `dev` | 2279 | 417 | 524 | **85** | **3305** |
| `test` | 4558 | 834 | 1046 | **175** | **6613** |
- **Kết luận `V3-NEU-noToxic`:** Tập `test` NEU-ESC có `175` câu gốc `toxic`; loại bỏ còn `6438` câu — cho phép đánh giá góc nhìn `V3-NEU-noToxic` mà không cần sửa `neuesc_100.csv`.

## 3. Kiểm tra tiền xử lý ViSoBERT / XLM-R, tỷ lệ dấu `_` và tỷ lệ cắt cụt (`max_length=256`)

- **Trạng thái kiểm định tổng thể:** **`PASS`** (mọi split đều thỏa Unicode NFC, `normalize_text` idempotent, `preprocess_text(..., emoji_mode='keep')` idempotent và bảo toàn emoji).

| Tập dữ liệu | Số câu | Câu có emoji (gốc → keep) | Câu có `_` (gốc `text`) | Câu có `_` (đầu vào ViSoBERT/XLM-R) | Câu có `_` (`text_seg` PhoBERT) | Kiểm tra `_` | Hash đầu vào ViSoBERT/XLM-R (16 ký tự đầu) |
|---|---:|---|---:|---:|---:|---|---|
| `vsmec_train` | 5542 | 957 → 957 | 24 (0.43%) | 24 (0.43%) | 4406 (79.50%) | **PASS** | `e0d6c3dceaf7095d` |
| `vsmec_dev` | 686 | 114 → 114 | 1 (0.15%) | 1 (0.15%) | 535 (77.99%) | **PASS** | `dbc7d37ffc90ed7b` |
| `vsmec_test` | 692 | 132 → 132 | 3 (0.43%) | 3 (0.43%) | 555 (80.20%) | **PASS** | `d15cc0298e418561` |
| `neuesc_train` | 23048 | 0 → 0 | 0 (0.00%) | 0 (0.00%) | 17203 (74.64%) | **PASS** | `221929926b2d3330` |
| `neuesc_dev` | 3305 | 0 → 0 | 0 (0.00%) | 0 (0.00%) | 2484 (75.16%) | **PASS** | `5d122493e6fce342` |
| `neuesc_test` | 6613 | 0 → 0 | 0 (0.00%) | 0 (0.00%) | 4923 (74.44%) | **PASS** | `d3a0897f1d8783d4` |

### 3.1. Tỷ lệ cắt cụt ở `max_length = 256`

Số liệu đã ghi sẵn trong `results/token_stats.csv` (chỉ phủ **NEU-ESC**, chưa có bảng riêng cho **UIT-VSMEC**):

| Tokenizer | Split | Số câu | p95 token | Max token | Số câu cắt cụt (>256) | Tỷ lệ cắt cụt |
|---|---|---:|---:|---:|---:|---:|
| `PhoBERT (vinai/phobert-base-v2)` | `all` | 32966 | 76.0 | 1431 | 199 | 0.6037% |
| `PhoBERT (vinai/phobert-base-v2)` | `train` | 23048 | 74.65 | 1303 | 134 | 0.5814% |
| `PhoBERT (vinai/phobert-base-v2)` | `dev` | 3305 | 74.0 | 670 | 20 | 0.6051% |
| `PhoBERT (vinai/phobert-base-v2)` | `test` | 6613 | 81.4 | 1431 | 45 | 0.6805% |
| `ViSoBERT (uitnlp/visobert)` | `all` | 32966 | 89.0 | 1629 | 291 | 0.8827% |
| `ViSoBERT (uitnlp/visobert)` | `train` | 23048 | 87.0 | 1629 | 192 | 0.8330% |
| `ViSoBERT (uitnlp/visobert)` | `dev` | 3305 | 88.0 | 842 | 30 | 0.9077% |
| `ViSoBERT (uitnlp/visobert)` | `test` | 6613 | 96.0 | 1610 | 69 | 1.0434% |

- **Đo tokenizer trực tiếp (`--with-tokenizer`):** chế độ `SKIP_OFFLINE`.
  - Bỏ qua nạp tokenizer trực tiếp khi chạy mặc định offline (truyền --with-tokenizer để đo từ cache local); đã trích xuất số liệu NEU-ESC sẵn có từ results/token_stats.csv (chú ý results/token_stats.csv chưa có dòng riêng cho UIT-VSMEC).
