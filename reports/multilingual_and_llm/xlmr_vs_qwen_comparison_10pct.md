# Báo Cáo So Sánh Mô Hình: `XLM-RoBERTa` (`xlm-roberta-base`) và `Qwen2.5-7B-Instruct` — Task 11 (Phase 2)

> [!NOTE]
> Báo cáo được tổng hợp và đối chiếu trực tiếp từ hai báo cáo kết quả thực nghiệm trong `results/phase2/task11/reports/` ([`xlmr_transfer_10pct_report.md`](xlmr_transfer_10pct_report.md) và [`qwen_zeroshot_fewshot_10pct_report.md`](qwen_zeroshot_fewshot_10pct_report.md)) theo giao thức `phase2-v1`, thực hiện trên GPU `NVIDIA A100-SXM4-80GB`.

---

## 1. Giới Thiệu Bài Toán

### 1.1. Bối cảnh và động lực nghiên cứu
Phân tích cảm xúc (Sentiment/Emotion Analysis) tiếng Việt gặp thách thức lớn khi triển khai thực tế do sự khác biệt sâu sắc giữa các miền dữ liệu (**domain shift**) và sự không đồng nhất về hệ thống nhãn (**label-space mismatch**). Cụ thể, nghiên cứu xét bài toán **chuyển giao liên miền (Cross-Domain Transfer Learning)** giữa hai bộ dữ liệu tiếng Việt tiêu chuẩn:
- **UIT-VSMEC (miền mạng xã hội):** Văn bản ngắn, ngôn ngữ tự nhiên trên mạng xã hội, gán nhãn theo **7 lớp cảm xúc mịn** (`Enjoyment`, `Sadness`, `Fear`, `Anger`, `Disgust`, `Surprise`, `Other`), tập kiểm thử gồm $n = 692$ mẫu.
- **NEU-ESC (miền phản hồi sinh viên / giáo dục):** Ngôn ngữ đánh giá học phần mang tính phản hồi, gán nhãn theo **3 lớp phân cực** (`negative`, `neutral`, `positive` — ký hiệu `V3-NEU`), tập kiểm thử gồm $n = 6,613$ mẫu.

### 1.2. Hai hướng chuyển giao và các góc nhìn nhãn (Label Views)
Bài toán đánh giá hai chiều chuyển giao chính:
1. **Hướng SA (`VSMEC → NEUESC`):** Chuyển giao từ miền mạng xã hội (7 nhãn) sang miền giáo dục (3 nhãn `V3-NEU`, $n_{\text{eval}} = 6,613$).
2. **Hướng SB (`NEUESC → VSMEC`):** Chuyển giao từ miền giáo dục (3 nhãn) sang miền mạng xã hội (7 nhãn). Để đánh giá toàn diện cả khả năng phân loại cảm xúc mịn lẫn phân cực thô, hướng `SB` được chấm trên 4 góc nhìn nhãn:
   - **`V7-VSMEC` ($n = 692$):** Đánh giá đầy đủ 7 cảm xúc gốc.
   - **`V5-VSMEC` ($n = 692$):** Đánh giá 5 cảm xúc chính.
   - **`V3-VSMEC` ($n = 692$):** Quy chiếu 7 nhãn về 3 lớp phân cực (`negative`, `neutral`, `positive`) thông qua ánh xạ xác suất (`sum`) hoặc nhãn cực đại (`argmax`).
   - **`V3-VSMEC-strict` ($n = 526$):** Lọc bỏ `Surprise` (37 câu) và `Other` (129 câu), chỉ giữ các nhãn `label <= 4` (`Enjoyment` $\rightarrow$ `positive`; `Sadness`, `Fear`, `Anger`, `Disgust` $\rightarrow$ `negative`). Macro-F1 chỉ tính trên hai lớp `{negative, positive}`, trong đó các dự đoán `neutral` vẫn bị tính là sai.

### 1.3. Mục tiêu so sánh
Trong điều kiện dữ liệu miền đích hạn chế (**mức `10%` dữ liệu huấn luyện**), báo cáo thực hiện so sánh toàn diện hai đại diện tiêu biểu cho hai trường phái mô hình ngôn ngữ hiện đại:
- **Encoder đa ngữ tinh chỉnh tham số:** `XLM-RoBERTa` (`xlm-roberta-base`, ~278M tham số).
- **Mô hình ngôn ngữ lớn (LLM) học trong ngữ cảnh (In-Context Learning):** `Qwen2.5-7B-Instruct` (~7.62B tham số, không cập nhật trọng số).

---

## 2. Cơ Sở Lý Thuyết

### 2.1. Kiến trúc mô hình
1. **`XLM-RoBERTa` (`xlm-roberta-base`, Masked Language Model Encoder):**
   - Dựa trên kiến trúc **Transformer Encoder** hai chiều (bidirectional self-attention), tiền huấn luyện theo mục tiêu Masked Language Modeling (MLM) trên dữ liệu đa ngữ quy mô lớn (bao gồm tiếng Việt).
   - Khi áp dụng cho phân loại văn bản, mô hình gắn thêm một đầu phân loại tuyến tính (classification head) trên vector biểu diễn đầu ra (tổng `278,045,955` tham số cho đầu ra 3 nhãn ở hướng `SA` và `278,049,031` tham số cho đầu ra 7 nhãn ở hướng `SB`).
   - **Đặc điểm:** Toàn bộ trọng số được cập nhật khi fine-tune; kích thước gọn, suy luận song song theo batch với độ trễ rất thấp.

2. **`Qwen2.5-7B-Instruct` (Autoregressive Causal LLM):**
   - Dựa trên kiến trúc **Transformer Decoder-only** một chiều (causal self-attention), tiền huấn luyện tự hồi quy (next-token prediction) trên hàng nghìn tỷ token và được tinh chỉnh theo chỉ dẫn (instruction tuning).
   - Tổng tham số `7,615,616,512`, vận hành ở chế độ đóng băng hoàn toàn trọng số (`trainable_params = 0`), thực hiện phân loại bằng cách sinh nhãn văn bản có cấu trúc từ prompt đầu vào.
   - **Đặc điểm:** Tận dụng tri thức ngữ nghĩa và suy luận ngôn ngữ sẵn có từ tiền huấn luyện; không cần bước huấn luyện gradient nhưng chi phí bộ nhớ (VRAM) và thời gian sinh token khi suy luận lớn hơn nhiều lần.

### 2.2. Các phương pháp chuyển giao và suy luận được đối chiếu
- **Zero-Shot (`zs` / `llm-zero_shot`):**
  - Với `XLMR`, mô hình được huấn luyện 100% trên dữ liệu miền nguồn rồi đánh giá trực tiếp trên miền đích (`0%` dữ liệu đích), dùng `sum` hoặc `argmax` khi cần quy đổi không gian nhãn.
  - Với `Qwen2.5-7B-Instruct`, mô hình nhận trực tiếp hướng dẫn phân loại (`concise` hoặc `rubric`) và câu đầu vào mà không có ví dụ minh họa.
- **Direct Fine-Tuning (`dft`):** Huấn luyện trực tiếp `XLMR` trên `10%` hoặc `100%` dữ liệu miền đích (một giai đoạn).
- **Sequential Transfer (`seq`):** Huấn luyện `XLMR` qua 2 giai đoạn: huấn luyện trên 100% miền nguồn trước, sau đó tiếp tục tinh chỉnh trên `10%` miền đích.
- **Few-Shot In-Context Learning (`llm-few_shot`):** Không cập nhật trọng số `Qwen2.5-7B-Instruct`; thay vào đó truy xuất các ví dụ từ tập `train_10pct_only` đưa vào prompt theo các chiến lược như `stratified_fixed`, `tfidf_knn` (truy xuất các mẫu tương đồng nhất theo TF-IDF) và `balanced_tfidf_knn` (truy xuất cân bằng theo lớp).

### 2.3. Chỉ số đánh giá
- **Hiệu năng phân loại:** `Macro-F1` (trung bình cộng F1 các lớp — phản ánh công bằng hiệu năng trên các lớp thiểu số, là chỉ số chọn cấu hình chính), `Weighted-F1`, `Accuracy`, và `Per-Class F1`.
- **Chi phí suy luận:** `Peak VRAM (MB)`, độ trễ trung bình batch size 1 (`Latency B1 Mean (ms)`), thông lượng (`Throughput`, samples/s), và chi phí tính toán quy đổi (`GPU-h / 1k samples`).

---

## 3. Thực Nghiệm (Cài Đặt Mô Hình & Huấn Luyện)

Toàn bộ thí nghiệm được triển khai theo giao thức `phase2-v1` trên phần cứng **`NVIDIA A100-SXM4-80GB`**. Bảng dưới đây tổng hợp thiết lập của hai mô hình:

| Tiêu chí thiết lập | `XLM-RoBERTa` (`xlm-roberta-base`) | `Qwen2.5-7B-Instruct` |
| :--- | :--- | :--- |
| **Tổng số tham số** | `278,045,955` (SA) / `278,049,031` (SB) | `7,615,616,512` (~14.2 GB footprint ở `bf16`) |
| **Tham số huấn luyện** | Full fine-tuning (100% tham số) | `0` (`trainable_params = 0`, inference-only) |
| **Độ chính xác số / Sinh** | Fine-tuning chuẩn | `bf16`, `quantization = none`, `temperature = 0.0`, `do_sample = false`, `max_input_length = 2048` |
| **Số seeds đánh giá** | `3` seeds (`0, 1, 2`) — báo cáo `Mean ± SD` | `1` seed (`seed = 0`, deterministic greedy decoding) |
| **Dữ liệu đích sử dụng** | `10%` (`seq`, `dft`) và `100%` (`dft`); `0%` (`zs`) | `0%` (`zero_shot`) và `train_10pct_only` (`few_shot`: 2 shots/class = 6 shots ở SA; 1 shot/class = 7 shots ở SB) |
| **Tìm kiếm cấu hình (Dev Sweep)** | LR sweep trên `fraction=10%`, `seed=0`: `dft` thử `{2e-5, 3e-5, 5e-5}`; `seq` thử `{1e-5, 2e-5, 3e-5}` | Thử 8 tổ hợp/miền: `2 prompt styles` (`concise`, `rubric`) $\times$ `4 strategies` (`zero_shot`, `stratified_fixed`, `tfidf_knn`, `balanced_tfidf_knn`) |
| **Cấu hình tốt nhất được chọn (Dev)** | **SA:** `dft` chọn `3e-5` (`0.7287`), `seq` chọn `2e-5` (`0.6952`). **SB:** `dft` chọn `5e-5` (`0.3627`, biên trên), `seq` chọn `3e-5` (`0.2457`, biên trên). | **SA:** `concise + zero_shot` (`0.6322`) và `concise + tfidf_knn` (`0.6518`). **SB:** `rubric + zero_shot` (`0.5456`) và `rubric + balanced_tfidf_knn` (`0.5938`). |
| **Tỷ lệ lỗi định dạng đầu ra** | Không áp dụng (classification head) | **`0.0%`** trên toàn bộ 16 lần chạy dev và 4 lần chạy test |

---

## 4. Đánh Giá Kết Quả

### 4.1. So sánh hiệu năng phân loại tổng thể

#### Hướng SA (`VSMEC → NEUESC`, `V3-NEU`, $n_{\text{eval}} = 6,613$)

| Mô hình | Phương pháp / Chế độ | Dữ liệu đích | Macro-F1 | Weighted-F1 | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`XLMR`** | `zs` (`argmax` / `sum`) | `0%` | `0.5477` / `0.5469` | `0.6118` / `0.6098` | `0.5902` / `0.5884` |
| **`Qwen2.5-7B`** | `llm-zero_shot` (`concise`) | `0%` | **`0.6346`** | **`0.7183`** | **`0.7091`** |
| **`XLMR`** | `seq` (`lr=2e-5`) | `10%` | `0.6823 ± 0.0031` | `0.7707 ± 0.0037` | `0.7698 ± 0.0060` |
| **`XLMR`** | `dft` (`lr=3e-5`) | `10%` | **`0.6970 ± 0.0084`** | **`0.7786 ± 0.0102`** | **`0.7762 ± 0.0145`** |
| **`Qwen2.5-7B`** | `llm-few_shot` (`concise + tfidf_knn`) | `10%` (6 shots) | `0.6479` | `0.7288` | `0.7184` |
| **`XLMR`** | `dft` (`lr=3e-5`, tham chiếu trần dữ liệu) | `100%` | **`0.7508 ± 0.0032`** | **`0.8183 ± 0.0028`** | **`0.8172 ± 0.0035`** |

- **Nhận xét hướng SA:** Ở chế độ `zero-shot`, `Qwen2.5-7B` vượt `XLMR zs` tới **+8.69 điểm Macro-F1** (`0.6346` vs `0.5477`). Tuy nhiên, khi có `10%` dữ liệu đích (tập NEU-ESC lớn nên 10% vẫn đủ lượng mẫu dồi dào để cập nhật trọng số), `XLMR dft 10%` (`0.6970`) và `XLMR seq 10%` (`0.6823`) vượt lại `Qwen2.5-7B few_shot` (`0.6479`) khoảng **3.4–4.9 điểm Macro-F1**.

#### Hướng SB (`NEUESC → VSMEC`) trên 4 góc nhìn nhãn

| Mô hình | Phương pháp | Dữ liệu đích | `V7-VSMEC` ($n=692$) | `V5-VSMEC` ($n=692$) | `V3-VSMEC` ($n=692$) | `V3-VSMEC-strict` ($n=526$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`XLMR`** | `zs` (`none`) | `0%` | — | — | `0.5700 ± 0.0112` | `0.6718 ± 0.0134` |
| **`Qwen2.5-7B`** | `llm-zero_shot` (`rubric`) | `0%` | `0.4709` | `0.5274` | `0.6640` | **`0.8370`** |
| **`XLMR`** | `seq` (`10%`, `sum`) | `10%` | `0.1993 ± 0.1105` | `0.2325 ± 0.1156` | `0.3640 ± 0.1261` | `0.5635 ± 0.1552` |
| **`XLMR`** | `dft` (`10%`, `sum`) | `10%` | `0.3453 ± 0.0420` | `0.4060 ± 0.0555` | `0.5629 ± 0.0745` | `0.7759 ± 0.0143` |
| **`Qwen2.5-7B`** | `llm-few_shot` (`balanced_tfidf_knn`) | `10%` (7 shots) | **`0.5000`** | **`0.5620`** | **`0.6707`** | `0.8271` |
| **`XLMR`** | `dft` (`100%`, `sum`, trần dữ liệu) | `100%` | **`0.6139 ± 0.0030`** | **`0.6344 ± 0.0040`** | **`0.7358 ± 0.0020`** | `0.8328 ± 0.0064` |

- **Nhận xét hướng SB:** Khi miền đích (`VSMEC`) có kích thước nhỏ và bài toán đòi hỏi phân biệt **7 cảm xúc mịn**, `10%` dữ liệu là quá ít để `XLMR` hội tụ ổn định. Ngược lại, `Qwen2.5-7B` (`llm-few_shot`) vượt trội hoàn toàn ở mức `10%`: đạt `0.5000` trên `V7-VSMEC` (cao hơn `XLMR dft 10%` **+15.47 điểm** và `XLMR seq 10%` **+30.07 điểm**). Đặc biệt trên `V3-VSMEC-strict`, `Qwen2.5-7B zero_shot` đạt **`0.8370`**, ngang bằng và thậm chí nhỉnh nhẹ so với `XLMR dft 100%` (`0.8328`).

![XLMR SA và SB Overview](xlmr_bidirectional_transfer_overview.png)
![Qwen2.5-7B-Instruct Test Performance](qwen_zeroshot_fewshot_test_overview.png)

---

### 4.2. Phân tích F1 theo từng lớp (Per-Class F1)

#### Trên hướng SA (`V3-NEU`)

| Lớp | `XLMR zs (sum)` | `XLMR seq (10%)` | `XLMR dft (10%)` | `Qwen2.5-7B zero_shot` | `Qwen2.5-7B few_shot` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `negative` | `0.5320` | `0.6328` | **`0.6487`** | `0.5879` | `0.6052` |
| `neutral` | `0.6602` | `0.8443` | **`0.8469`** | `0.7881` | `0.7960` |
| `positive` | `0.4485` | `0.5699` | **`0.5955`** | `0.5277` | `0.5424` |

#### Trên hướng SB (`V7-VSMEC`, mức `10%`)

| Cảm xúc | `XLMR seq (10%)` | `XLMR dft (10%)` | `Qwen2.5-7B zero_shot` | `Qwen2.5-7B few_shot` | `XLMR dft (100%)` *(tham chiếu)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Enjoyment` | `0.4843 ± 0.0727` | `0.6263 ± 0.0147` | **`0.7170`** | `0.7133` | `0.7365` |
| `Sadness` | `0.2798 ± 0.1839` | `0.6086 ± 0.0275` | `0.6637` | **`0.7064`** | `0.7139` |
| `Fear` | `0.2041 ± 0.1771` | `0.2019 ± 0.1892` | `0.5867` | **`0.6420`** | `0.6665` |
| `Anger` | `0.0000 ± 0.0000` | `0.1258 ± 0.0865` | `0.2750` | **`0.3465`** | `0.4728` |
| `Disgust` | `0.1942 ± 0.1618` | **`0.4673 ± 0.0201`** | `0.3945` | `0.4018` | `0.5821` |
| `Surprise` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.1818` | **`0.2182`** | `0.5695` |
| `Other` | `0.2327 ± 0.2018` | `0.3869 ± 0.0511` | **`0.4779`** | `0.4720` | `0.5562` |

Sự khác biệt lớn nhất nằm ở **các lớp thiểu số trên `V7-VSMEC`**: ở mức 10%, `XLMR` bị sụp đổ hoàn toàn trên `Surprise` (`0.0000` ở cả `seq` và `dft`) và `Anger` (`0.0000` ở `seq`, `0.1258` ở `dft`), trong khi `Qwen2.5-7B few_shot` giữ được F1 dương trên tất cả 7 lớp (`Surprise = 0.2182`, `Anger = 0.3465`, `Fear = 0.6420`).

![XLMR Per-Class F1 Breakdown](xlmr_per_class_f1_10pct.png)
![Qwen2.5-7B-Instruct Per-Class F1](qwen_per_class_f1_10pct.png)

---

### 4.3. So sánh chi phí suy luận và hiệu quả thực tiễn (mức `10%`, kèm tham chiếu `ViSoBERT`)

| Backbone | Phương pháp | SA (`V3-NEU`) | SB (`V7-VSMEC`) | Infer Peak VRAM (MB) (SA / SB) | Latency B1 Mean (ms) (SA / SB) | Throughput (samples/s) (SA / SB) | GPU-h / 1k samples (SA / SB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XLMR`** | `dft` (10%) | `0.6970` | `0.3453` | `1,342` / `1,154` | **`7.7`** / **`7.7`** | `2,275` / `2,803` | `0.00012` / `0.00010` |
| **`XLMR`** | `seq` (10%) | `0.6823` | `0.1993` | `1,342` / `1,154` | **`7.7`** / **`7.7`** | `2,275` / `2,803` | `0.00012` / `0.00010` |
| **`Qwen2.5-7B`** | `llm-zero_shot` | `0.6346` | `0.4709` | `17,171` / `16,676` | `65.0` / `101.7` | `70.7` / `40.2` | `0.0039` / `0.0069` |
| **`Qwen2.5-7B`** | `llm-few_shot` | `0.6479` | `0.5000` | `23,557` / `18,986` | `77.6` / `116.7` | `23.0` / `21.3` | `0.0121` / `0.0130` |
| *`ViSoBERT` (tham chiếu)* | `dft` / `seq` (10%) | *`0.7080` / `0.6338`* | *`0.5050` / `0.5137`* | *`653` / `454`* | *`10.0` / `7.7`* | *`2,379` / `3,015`* | *`0.00012` / `0.00009`* |

![XLMR vs ViSoBERT vs Qwen2.5-7B](xlmr_vs_visobert_10pct.png)
![Qwen2.5-7B vs Encoders](qwen_vs_encoders_10pct.png)

### 4.4. Độ ổn định và lựa chọn siêu tham số
- **`XLMR`:**
  - Hướng `SA` rất ổn định giữa 3 seeds (`SD <= 0.0084`).
  - Hướng `SB (10%)` có **phương sai rất lớn**, đặc biệt ở `Seed 1` (`seq 10%` trên `V3-VSMEC sum`: Seed 0 = `0.4520`, Seed 1 = `0.2195`, Seed 2 = `0.4205`, `SD = 0.1261`). Ngoài ra, LR tối ưu trên Dev của `SB` rơi vào biên trên của lưới tìm kiếm (`5e-5` cho `dft`, `3e-5` cho `seq`).
- **`Qwen2.5-7B-Instruct`:**
  - Việc dùng truy xuất ngữ nghĩa (`tfidf_knn` cho `SA`, `balanced_tfidf_knn` cho `SB`) giúp cải thiện rõ rệt so với `zero_shot` và `stratified_fixed` trên Dev. Riêng trên `NEUESC`, chiến lược `balanced_tfidf_knn` lại làm giảm mạnh Dev Macro-F1 (`0.5554` ở `concise`) so với `tfidf_knn` (`0.6518`), cho thấy việc ép cân bằng lớp trong prompt có thể gây nhiễu phân bố thực tế khi số lượng mẫu nguồn lệch lớn.

![XLMR LR Sweep and Per-Seed Stability](xlmr_lr_sweep_and_seed_stability.png)
![Qwen2.5-7B-Instruct Dev Sweep](qwen_validation_prompt_sweep.png)

### 4.5. Ý nghĩa nghiên cứu và thực tiễn
- **Về mặt nghiên cứu:** Kết quả chứng minh sự đánh đổi giữa **năng lực tổng quát hóa ít mẫu của LLM** và **khả năng thích nghi phân bố miền của Encoder**. Khi không gian nhãn đích phức tạp (7 cảm xúc) và dữ liệu ít (`10% VSMEC`), tri thức tiền huấn luyện + Few-shot retrieval của LLM giải quyết tốt vấn đề thiếu mẫu lớp thiểu số mà `XLMR` không học được. Ngược lại, khi tập đích có đặc thù diễn ngôn riêng và đủ mẫu (`10% NEUESC`), fine-tuning trực tiếp trên `XLMR` nắm bắt ranh giới quyết định (đặc biệt lớp `neutral` đạt `0.8469` vs `0.7960`) tốt hơn In-Context Learning.
- **Về mặt thực tiễn:** `Qwen2.5-7B-Instruct` tiêu tốn VRAM suy luận gấp **~13–20 lần** (`16.7–23.6 GB` vs `1.15–1.34 GB` của `XLMR`) và thông lượng chậm hơn **~32–131 lần** (`21.3–70.7` vs `2,275–2,803 samples/s`). Do đó, LLM không phù hợp để triển khai trực tiếp ở quy mô lớn (high-throughput production), mà phù hợp hơn cho giai đoạn **khởi tạo nhanh (rapid prototyping)**, **gán nhãn giả (pseudo-labeling)** hoặc xử lý các tác vụ ít dữ liệu.

---

## 5. Nhận Xét, Thảo Luận

1. **Vì sao `XLMR seq 10%` kém hơn `XLMR dft 10%`?**
   - Ở cả hai hướng, chuyển giao tuần tự (`seq`) đều thấp hơn tinh chỉnh trực tiếp (`dft`) ở mức 10% (`SA`: `0.6823` vs `0.6970`; `SB V7`: `0.1993` vs `0.3453`) và làm tăng mạnh phương sai trên `SB`. Điều này cho thấy hiện tượng **chuyển giao âm (negative transfer) / quên thảm họa (catastrophic forgetting)** khi biểu diễn học từ miền nguồn (ví dụ 3 lớp phân cực của `NEUESC`) chưa tương thích tốt với không gian 7 cảm xúc mịn của `VSMEC` khi lượng mẫu đích quá nhỏ, và `XLMR` (mô hình đa ngữ) nhạy cảm hơn với sự lệch miền này so với encoder chuyên biệt tiếng Việt như `ViSoBERT` (`seq 10%` trên `SB V7` đạt `0.5137`).
2. **Vai trò của Prompt Style và Retrieval Strategy ở `Qwen2.5-7B-Instruct`:**
   - Với `SA` (3 lớp phân cực quen thuộc), prompt ngắn gọn (`concise`) + `tfidf_knn` cho kết quả tốt nhất; trong khi với `SB` (7 cảm xúc có ranh giới tinh tế như `Anger` vs `Disgust`, `Sadness` vs `Fear`), mô tả tiêu chí chi tiết (`rubric`) kết hợp `balanced_tfidf_knn` lại phát huy hiệu quả cao nhất.
3. **Lưu ý rò rỉ tiền huấn luyện (`pretraining_leakage_note`):**
   - Như ghi nhận trong báo cáo gốc, các bộ dữ liệu công khai tiếng Việt (`UIT-VSMEC`, `NEU-ESC`) có khả năng đã xuất hiện trong kho dữ liệu tiền huấn luyện của `Qwen2.5-7B-Instruct`. Vì vậy, điểm số `zero_shot` và `few_shot` của LLM nên được diễn giải như **ngưỡng tham chiếu cận trên (upper-bound reference)** hơn là năng lực tổng quát hóa zero-shot thuần túy trên dữ liệu hoàn toàn mới.
4. **Định hướng kết hợp:**
   - Trong thực tế nghiên cứu tiếp theo, có thể khai thác `Qwen2.5-7B-Instruct` để sinh nhãn giả hoặc tăng cường dữ liệu (data augmentation) cho các lớp hiếm (`Surprise`, `Anger`) trên `VSMEC`, sau đó chưng cất tri thức (knowledge distillation) về các encoder gọn nhẹ như `XLM-RoBERTa` hoặc `ViSoBERT` để vừa giữ được độ chính xác đa lớp, vừa đạt thông lượng cao (~2,300–3,000 samples/s) khi triển khai.
