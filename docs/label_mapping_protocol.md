# Giao thức Ánh xạ Nhãn & Phân phối Dữ liệu (`label_mapping_protocol.md`)

Tài liệu chuẩn hóa quy tắc ánh xạ nhãn và phân phối lớp của ba tập dữ liệu được dùng trong dự án, khớp trực tiếp với mã nguồn thực thi tại [src/common/constants.py](../src/common/constants.py), [src/transfer/protocol.py](../src/transfer/protocol.py) và [src/zs/views.py](../src/zs/views.py).

## 1. Bảng ánh xạ nhãn cho `UIT-VSMEC` (7 lớp cảm xúc)

| Nhãn gốc `UIT-VSMEC` (ID) | `V7-VSMEC` (Chính, 7 lớp) | `V5-VSMEC` (Chọn dev & độ nhạy, 5 lớp) | `V3-VSMEC` (`HARD_MERGE_RULE`, 3 lớp) | `V3-VSMEC-strict` (2 lớp nghiêm ngặt) |
| :--- | :--- | :--- | :--- | :--- |
| `Enjoyment` (`0`) | `Enjoyment` | `Enjoyment` | `positive` (`2`) | `positive` (`2`) |
| `Sadness` (`1`) | `Sadness` | `Sadness` | `negative` (`0`) | `negative` (`0`) |
| `Fear` (`2`) | `Fear` | `Fear` | `negative` (`0`) | `negative` (`0`) |
| `Anger` (`3`) | `Anger` | `Anger` | `negative` (`0`) | `negative` (`0`) |
| `Disgust` (`4`) | `Disgust` | `Disgust` | `negative` (`0`) | `negative` (`0`) |
| `Surprise` (`5`) | `Surprise` | Không tính vào trung bình Macro-F1* | `neutral` (`1`) | Loại khỏi tập chấm điểm** |
| `Other` (`6`) | `Other` | Không tính vào trung bình Macro-F1* | `neutral` (`1`) | Loại khỏi tập chấm điểm** |

\* *Ghi chú `V5-VSMEC`: Mô hình vẫn dự đoán đủ trên toàn bộ 7 lớp (`{0..6}`) và không lọc bỏ hàng dữ liệu (`filter_dev_rows: false`); dự đoán nhầm vào hoặc ra khỏi `Surprise`/`Other` vẫn bị tính là sai trên 5 lớp rõ cực tính `{0..4}` khi tính `f1_score(..., labels=[0,1,2,3,4], average="macro")`.*

\*\* *Ghi chú `V3-VSMEC-strict`: Theo [docs/vsmec_strict_rule.md](vsmec_strict_rule.md), chỉ chấm trên `526/692` câu tập test có nhãn thực thuộc `{0..4}` (`negative` / `positive`); mọi dự đoán `neutral (1)` trên các mẫu này vẫn tính là dự đoán sai, và bảng kết quả per-class chỉ xuất hai lớp `negative` và `positive`.*

\*\*\* *Góc nhìn bổ trợ `V3-VSMEC-noSurprise`: Giữ `655/692` câu tập test bằng cách loại `37` mẫu có nhãn thực `Surprise (5)`, chấm 3 lớp theo `HARD_MERGE_RULE`.*

## 2. Ánh xạ nhãn cho `NEU-ESC` và `UIT-VSFC`

- **`NEU-ESC` (`V3-NEU`, 3 lớp cực tính `{0=negative, 1=neutral, 2=positive}`):** Gộp nhãn `toxic (3)` gốc vào `negative (0)` (`NEUESC_ORIG_TO_LABEL3`: `0→neutral`, `1→positive`, `2→negative`, `3→negative`). Góc nhìn độ nhạy `V3-NEU-noToxic` loại `175` câu gốc `toxic` trên tập test (`6.438/6.613` câu).
- **`UIT-VSFC` (3 lớp cực tính):** Giữ nguyên bộ 3 lớp chuẩn (`0=negative`, `1=neutral`, `2=positive`) làm miền nguồn mở rộng trong [configs/vsfc_source_transfer.yaml](../configs/vsfc_source_transfer.yaml).

## 3. Thống kê phân phối lớp trên dữ liệu sạch

### 3.1 `UIT-VSMEC` (từ `data/clean/vsmec_{train,dev,test}.csv`)

| Tập | Enjoyment | Sadness | Fear | Anger | Disgust | Surprise | Other | Tổng |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 1.558 (28,11%) | 947 (17,09%) | 316 (5,70%) | 391 (7,06%) | 1.069 (19,29%) | 241 (4,35%) | 1.020 (18,40%) | **5.542** |
| `dev` | 214 (31,20%) | 86 (12,54%) | 31 (4,52%) | 49 (7,14%) | 135 (19,68%) | 30 (4,37%) | 141 (20,55%) | **686** |
| `test` | 193 (27,89%) | 116 (16,76%) | 46 (6,65%) | 40 (5,78%) | 131 (18,93%) | 37 (5,35%) | 129 (18,64%) | **692** |

### 3.2 `NEU-ESC` (từ `data/clean/neuesc_100.csv`)

| Tập | negative (`0`) | neutral (`1`) | positive (`2`) | Tổng |
| :--- |---:|---:|---:|---:|
| `train` | 4.215 (18,29%) | 15.936 (69,14%) | 2.897 (12,57%) | **23.048** |
| `dev` | 609 (18,43%) | 2.279 (68,96%) | 417 (12,62%) | **3.305** |
| `test` | 1.221 (18,46%) | 4.558 (68,92%) | 834 (12,61%) | **6.613** |

### 3.3 `UIT-VSFC` (từ `data/vsfc_source/MANIFEST.json` và `data/clean/vsfc_test_clean.csv`)

| Tập | negative (`0`) | neutral (`1`) | positive (`2`) | Tổng |
| :--- |---:|---:|---:|---:|
| `train` | 5.324 (46,60%) | 458 (4,01%) | 5.642 (49,39%) | **11.424** |
| `dev` | 705 (44,54%) | 73 (4,61%) | 805 (50,85%) | **1.583** |
| `test` | 1.409 (44,50%) | 167 (5,27%) | 1.590 (50,22%) | **3.166** |

## 4. Tác động của lệch phân phối nhãn & độ mơ hồ `Surprise` / `Other`

- **Lệch cực tính liên miền:** `UIT-VSMEC` có `76,9%` câu train mang cực tính (`Enjoyment` + 4 cảm xúc tiêu cực) và `23,1%` là `Surprise + Other`; ngược lại `NEU-ESC` tập trung `69,14%` ở `neutral`, còn `UIT-VSFC` chỉ có `4,01%` ở `neutral` và `95,99%` ở hai cực `negative`/`positive`.
- **Thẩm định cực tính độc lập (`results/polarity/kappa_report.json`):** Trên mẫu 100 câu (`50 Surprise`, `50 Other`) được 2 người gán nhãn độc lập trước khi áp dụng `HARD_MERGE_RULE`, độ đồng thuận đạt **`Cohen's κ = 0,4102`** (`Surprise κ = 0,3305`, `Other κ = 0,4085`), cho thấy việc gộp `Surprise` và `Other` vào `neutral` là một quy ước ánh xạ có độ mơ hồ ngữ nghĩa cao, lý giải vì sao cần kiểm định song song trên `V7-VSMEC`, `V5-VSMEC`, `V3-VSMEC-noSurprise` và `V3-VSMEC-strict`.
