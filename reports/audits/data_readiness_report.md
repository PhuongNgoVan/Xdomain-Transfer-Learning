# Báo cáo Kiểm định Toàn vẹn Dữ liệu, Trùng lặp và Phân bố Nhãn (UIT-VSMEC ↔ NEU-ESC)

> **Kết luận kiểm định dữ liệu trên repository:** **PASS** toàn bộ **23/23** hạng mục kiểm định dữ liệu lõi (`A1–A4`, `B1–B3`, `C1–C3`, `D1–D3`, `E1`, `E3`, `F2`, `H1–H4`, `I1`, `I3–I4`), cùng `9/9` tệp lõi `data/clean/`, `12/12` tệp `data/splits/`, `2/2` tệp `data/vsfc_source/` và `50/50` tổ hợp tập con phân tầng (`data/stratified_subsets/`).

## 1. Tổng hợp kết quả kiểm định dữ liệu trên repository

### 1.1. Các hạng mục kiểm định dữ liệu lõi (23/23 PASS + kiểm chứng manifest & tập con)

| ID | Mức | Trạng thái | Chi tiết |
| --- | --- | --- | --- |
| `A1` | BLOCKER | **PASS** | Đủ 10 file mục 1, đọc được UTF-8, đúng cột quy định |
| `A2` | BLOCKER | **PASS** | VSMEC nhãn ∈ {0..6}, NEU nhãn ∈ {0,1,2}; id duy nhất; text & text_seg không rỗng/NaN |
| `A3` | BLOCKER | **PASS** | VSMEC=5542/686/692; NEU=23048/3305/6613 |
| `A4` | BLOCKER | **PASS** | EMOTIONS7 và (NEG, NEU, POS) == (0, 1, 2) khớp hằng số chuẩn |
| `B1` | BLOCKER | **PASS** | HARD_MERGE_RULE & HARD_MERGE_GROUPS khớp bảng v3.0 (0->2; 1,2,3,4->0; 5,6->1) |
| `B2` | BLOCKER | **PASS** | Hàm cộng xác suất 7->3 bảo toàn tổng hàng = 1.0, đúng thứ tự cột (neg, neu, pos) |
| `B3` | BLOCKER | **PASS** | NEUESC_ORIG_TO_LABEL3 khớp (toxic 3->neg 0); phân bố thực: neg=6045, neu=22773, pos=4148 |
| `C1` | BLOCKER | **PASS** | 0 câu trùng nội bộ trong cả 3 split của VSMEC và 3 split của NEU-ESC |
| `C2` | BLOCKER | **PASS** | 0 xung đột nhãn nội bộ và liên split trên cả VSMEC và NEU-ESC |
| `C3` | BLOCKER | **PASS** | train ∩ dev = 0, train ∩ test = 0, dev ∩ test = 0 cho cả VSMEC và NEU-ESC |
| `D1` | BLOCKER | **PASS** | 0 câu trong vsmec_test xuất hiện trong NEU-ESC (train, dev, test) |
| `D2` | BLOCKER | **PASS** | 0 câu trong neuesc_test xuất hiện trong VSMEC (train, dev, test) |
| `D3` | INFO | **PASS** | Đã ghi bảng đếm trùng chéo miền 3×2×2 (và ma trận 3×3) vào báo cáo |
| `E1` | BLOCKER | **PASS** | Lọc label <= 4 từ vsmec_test: giữ 526 câu, bỏ 166 câu Surprise/Other; giữ nguyên ID |
| `E3` | BLOCKER | **PASS** | Quy tắc label <= 4 đã ghi trong docs/vsmec_strict_rule.md; n=526, macro-F1 trên {neg,pos} |
| `F2` | BLOCKER | **PASS** | Tất cả 8 file lõi trong `step2_files` khớp SHA-256 trong `data/clean/MANIFEST.json` |
| `H1` | INFO | **PASS** | vsmec_test 3c={'negative': 333, 'neutral': 166, 'positive': 193}; neuesc_test 3c={'negative': 1221, 'neutral': 4558, 'positive': 834} |
| `H2` | WARN | **PASS** | JS(3c train)=0.1633 bits (0.1132 nats), JS(3c test)=0.1524 bits; lớp nhỏ nhất vsmec_test 7c là Surprise=37 (>=30) |
| `H3` | INFO | **PASS** | Trong vsmec_test (n=692): Surprise=37 (5.35%), Other=129 (18.64%), tổng gộp vào neutral theo B1 = 166 (23.99%) |
| `H4` | INFO | **PASS** | Lệch bề mặt test: vsmec_test (' .'=6.65%, emoji=19.08%, words=13.80/p95=31.0, lower=100.00%) vs neuesc_test (' .'=98.53%, emoji=0.00%, words=26.02/p95=89.0, lower=100.00%) |
| `I1` | WARN | **PASS** | Cả vsmec_test (692 câu) và neuesc_test (6613 câu) đều có cột text_seg đầy đủ, không rỗng |
| `I3` | WARN | **PASS** | normalize_text(normalize_text(x)) == normalize_text(x) trên toàn bộ 7305 câu test |
| `I4` | WARN | **PASS** | ViSoBERT emoji_mode='keep' (preprocess_text(..., emoji_mode='keep') trên cột text) đồng nhất, idempotent và không sinh chuỗi rỗng trên cả vsmec_test và neuesc_test |
| `MANIFEST+SUBSETS` | BLOCKER | **PASS** | `data/clean/MANIFEST.json` (9/9 tệp lõi gồm `vsfc_test_clean.csv`), `data/splits/MANIFEST.json` (12/12), `data/vsfc_source/MANIFEST.json` (2/2; `train=11424`, `dev=1583`, `test=3166`, nhãn `{0,1,2}`), và `load_phase2_target_splits` (`50/50` tổ hợp `vsmec`/`neuesc` × `{5,10,25,50,100}%` × `seed 0..4`, 0 rò rỉ ID, khớp SHA-256 `data/stratified_subsets/MANIFEST.json`) |

### 1.2. Hai lưu ý đã biết (mức `WARN`, không ảnh hưởng kết quả)

- **`D4` (trùng gần chéo miền):** có 2 cặp câu trùng gần sau khi bỏ dấu câu/emoji (`vsmec_test` id=6311 ↔ `neuesc_dev` id=25960, `1/692 = 0.1445%`; `neuesc_test` id=28482 ↔ `vsmec_train` id=3607, `1/6613 = 0.0151%`). Cả 2 cặp đều khớp nhãn 3 lớp; giữ nguyên dữ liệu đóng băng và lưu danh sách ID tại [near_duplicate_exclude_ids.csv](near_duplicate_exclude_ids.csv) (chi tiết ở Mục 2.2).
- **`F2b` (tệp phụ đóng băng trong `data/clean/`):** 5 tệp phụ (`manifest_run1.json`, `polarity_key.csv`, `polarity_long.csv`, `polarity_nhat.csv`, `vsmec_clean_report.json`) lệch hoặc không nằm trong `data/clean/MANIFEST.json`, nhưng **không** được bất kỳ luồng huấn luyện, lấy mẫu hay đánh giá nào nạp (chi tiết ở Mục 4).

### 1.3. Các hạng mục ngoài phạm vi kiểm định dữ liệu offline

- **`E2`:** `V3-VSMEC-strict` dùng quy tắc lọc tự động `label <= 4` ([docs/vsmec_strict_rule.md](../../docs/vsmec_strict_rule.md)), không gán nhãn tay lại nên không áp dụng kiểm tra Cohen's kappa.
- **`I2`:** tỉ lệ cắt cụt ở `max_length=256` đã được thống kê sẵn tại [results/token_stats.csv](../../results/token_stats.csv) (bỏ qua nạp tokenizer trực tuyến khi chạy offline).
- **`F1, F3, G1–G3, J1–J3`:** các hạng mục đối chiếu CSV kết quả lịch sử và checkpoint dung lượng lớn lưu ngoài Git (trên Google Drive); bảng kết quả tổng hợp từng seed của toàn bộ thực nghiệm xem tại [reports/tables/per_seed_metrics.csv](../tables/per_seed_metrics.csv).

## 2. Kiểm tra trùng chéo miền VSMEC ↔ NEU-ESC (D1 – D4)

### 2.1. Bảng đếm trùng chính xác (sau `normalize_text` + `hash_text`) theo 2 hướng (D3)

| Tập Test | Tập đối chiếu | Số hash trùng duy nhất | Số dòng ở Tập Test bị trùng | Số dòng ở Tập đối chiếu bị trùng |
| --- | --- | ---: | ---: | ---: |
| `vsmec_test` | `neuesc_train` | 0 | 0 | 0 |
| `vsmec_test` | `neuesc_dev` | 0 | 0 | 0 |
| `vsmec_test` | `neuesc_test` | 0 | 0 | 0 |
| `neuesc_test` | `vsmec_train` | 0 | 0 | 0 |
| `neuesc_test` | `vsmec_dev` | 0 | 0 | 0 |
| `neuesc_test` | `vsmec_test` | 0 | 0 | 0 |

### 2.2. Câu trùng gần phát hiện ở D4 (hạn chế đã biết & kiểm tra độ nhạy): `2` cặp

| Phía Test | ID | Nhãn gốc (7c/3c) | Nhãn B1 (3c) | Phía đối chiếu | ID khớp | Nhãn gốc đối chiếu | Nhãn B1 đối chiếu | Khớp nhãn 3c? | Chuỗi chuẩn hóa mạnh |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| `vsmec_test` | 6311 | `Sadness` (1) | `negative` (0) | `neuesc_dev` | `[25960]` | `negative` (0) | `negative` (0) | **True** | `chạm đáy nỗi đau` |
| `neuesc_test` | 28482 | `neutral` (1) | `neutral` (1) | `vsmec_train` | `[3607]` | `Other` (6) | `neutral` (1) | **True** | `vật chất quyết định ý thức` |

- **Tỉ lệ câu bị ảnh hưởng nếu kiểm tra độ nhạy:** `vsmec_test` = **1/692** (0.1445%); `neuesc_test` = **1/6613** (0.0151%).
- **Quyết định đã chốt:** Giữ nguyên dữ liệu đóng băng, không loại bỏ câu nào khỏi tập test gốc. Hai ID vi phạm được xuất ra [near_duplicate_exclude_ids.csv](near_duplicate_exclude_ids.csv) để đánh giá độ nhạy song song với tập test đầy đủ.

## 3. Phân bố nhãn, độ lệch tiên nghiệm và độ lệch bề mặt (H1 – H4)

### 3.1. Phân bố VSMEC 7 nhãn (H1)

| Split | Enjoyment (0) | Sadness (1) | Fear (2) | Anger (3) | Disgust (4) | Surprise (5) | Other (6) | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 1558 | 947 | 316 | 391 | 1069 | 241 | 1020 | **5542** |
| `dev` | 214 | 86 | 31 | 49 | 135 | 30 | 141 | **686** |
| `test` | 193 | 116 | 46 | 40 | 131 | 37 | 129 | **692** |

### 3.2. Phân bố 3 nhãn cực tính (VSMEC theo B1 vs NEU-ESC) và JS Divergence (H1, H2)

| Bộ dữ liệu | Split | negative (0) | neutral (1) | positive (2) | Tổng | JS Divergence (bits) | JS Divergence (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VSMEC (gộp B1) | `train` | 2723 | 1261 | 1558 | **5542** | 0.163287 | 0.113182 |
| NEU-ESC | `train` | 4215 | 15936 | 2897 | **23048** | — | — |
| VSMEC (gộp B1) | `dev` | 301 | 171 | 214 | **686** | 0.145426 | 0.100802 |
| NEU-ESC | `dev` | 609 | 2279 | 417 | **3305** | — | — |
| VSMEC (gộp B1) | `test` | 333 | 166 | 193 | **692** | 0.152440 | 0.105664 |
| NEU-ESC | `test` | 1221 | 4558 | 834 | **6613** | — | — |

### 3.3. Hệ quả của B1 lên Surprise và Other trong `vsmec_test` (H3)

- Tổng số câu `vsmec_test`: **692**
- `Surprise` (nhãn 5): **37** câu (5.35%)
- `Other` (nhãn 6): **129** câu (18.64%)
- Tổng gộp vào `neutral` (nhãn 1) theo quy tắc cứng B1: **166** câu (23.99%)

### 3.4. Lệch bề mặt giữa hai miền (H4)

| Bộ dữ liệu | Split | Số câu | Kết thúc `" ."` | Kết thúc `"."` | Có emoji Unicode | Số từ TB | Số từ p95 | Toàn chữ thường |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VSMEC | `train` | 5542 | 6.42% | 8.88% | 17.27% | 14.01 | 33.0 | 100.00% |
| VSMEC | `dev` | 686 | 5.39% | 7.87% | 16.62% | 14.18 | 31.0 | 100.00% |
| VSMEC | `test` | 692 | 6.65% | 9.10% | 19.08% | 13.80 | 31.0 | 100.00% |
| NEU-ESC | `train` | 23048 | 98.66% | 98.66% | 0.00% | 24.81 | 81.0 | 99.99% |
| NEU-ESC | `dev` | 3305 | 98.70% | 98.70% | 0.00% | 25.12 | 82.0 | 99.97% |
| NEU-ESC | `test` | 6613 | 98.53% | 98.53% | 0.00% | 26.02 | 89.0 | 100.00% |

Hiệu ứng này cần được xét khi phân tích độ lệch bề mặt giữa hai miền.

## 4. Các tệp phụ đóng băng trong `data/clean/` không tham gia huấn luyện (F2b)

> Các file dưới đây là tệp phụ đóng băng, **không** được các luồng huấn luyện, lấy mẫu hay đánh giá sử dụng. Sai khác với `MANIFEST.json` đã được ghi nhận và giữ nguyên `MANIFEST.json` để bảo toàn provenance dữ liệu sạch.

| File | SHA-256 thực tế | SHA-256 trong `MANIFEST.json` | Ghi chú |
| --- | --- | --- | --- |
| `manifest_run1.json` | `80a19181ad2c88373af0b93289c978328bed4569963acbb4a5a5a8d3d2fdde9c` | không có | không có trong MANIFEST |
| `polarity_key.csv` | `4c5587afe006a905c71af1441b1125a0bcda1035786e66ec828a1a692201b15b` | không có | không có trong MANIFEST |
| `polarity_long.csv` | `054ffc6808815a79ae9c3601d5e12977fbbadf6ba971d2e1e8ed17da2a05b0e6` | `bba9a68c2af398bdca44eccf6fea1194802f26b641fa1455c8ddbe7eddfc6834` | lệch MANIFEST |
| `polarity_nhat.csv` | `a22f50bcd290569e65e943b2e2c1c575b176762fd1941560458841d237df98da` | `bba9a68c2af398bdca44eccf6fea1194802f26b641fa1455c8ddbe7eddfc6834` | lệch MANIFEST |
| `vsfc_test_clean.csv` | `e6873a782eb1368b85a46fcabee091aa081a174f01fdc759951558aba4ed6023` | `e6873a782eb1368b85a46fcabee091aa081a174f01fdc759951558aba4ed6023` | khớp MANIFEST |
| `vsmec_clean_report.json` | `7071ea3ec51d3a8a72e597e39225757b139a33003758e6f52400b94dd4b59dd8` | không có | không có trong MANIFEST |
