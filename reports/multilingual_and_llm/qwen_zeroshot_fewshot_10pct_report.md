# Báo Cáo Tổng Hợp Kết Quả LLM (`Qwen/Qwen2.5-7B-Instruct`) — Task 11 (Phase 2)

> [!NOTE]
> Báo cáo được tổng hợp trực tiếp từ `Task11_LLM-20261129T041213Z-1-001.zip` và các bảng tổng hợp trong `results/phase2/task11` (protocol `phase2-v1`, `seed = 0`, GPU `NVIDIA A100-SXM4-80GB`).

---

## 1. Tổng Quan Thiết Lập Thí Nghiệm

- **Mô hình:** `Qwen/Qwen2.5-7B-Instruct`
  - Tổng tham số: `7,615,616,512` (`trainable_params = 0`, `bf16`, `quantization = none`, `temperature = 0.0`, `do_sample = false`, `max_input_length = 2048`).
  - Memory footprint mô hình: `14,525.6 MB` (~14.2 GB).
- **Nguồn dữ liệu Few-Shot:** `train_10pct_only`
  - **NEUESC (`SA`):** `2 shots/class` (tổng 6 shots).
  - **VSMEC (`SB`):** `1 shot/class` (tổng 7 shots).
- **Quá trình chọn cấu hình (Dev Sweep):** Thử nghiệm 8 tổ hợp mỗi miền (`2 prompt styles`: `concise`, `rubric` $\times$ `4 strategies`: `zero_shot`, `stratified_fixed`, `tfidf_knn`, `balanced_tfidf_knn`). Tỷ lệ lỗi định dạng đầu ra (`invalid_output_rate`) là **`0.0%`** trên toàn bộ 16 lần chạy dev và 4 lần chạy test.

> [!IMPORTANT]
> **Lưu ý rò rỉ tiền huấn luyện (`pretraining_leakage_note`):** Các bộ dữ liệu công khai tiếng Việt (UIT-VSMEC, NEU-ESC) có thể nằm trong tập tiền huấn luyện của các LLM mở; kết quả phản ánh ngưỡng tham chiếu cận trên hơn là tổng quát hóa zero-shot thuần túy.

---

## 2. Kết Quả Test Chính & Trung Bình (`zero_shot` vs `few_shot`)

### 2.1. Hướng SA (NEUESC, `V3-NEU`, $n_{\text{eval}} = 6,613$)

| Chế độ | Prompt Style | Strategy | Macro-F1 | Weighted-F1 | Accuracy | Throughput (samples/s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `llm-zero_shot` | `concise` | `zero_shot` | `0.6346` | `0.7183` | `0.7091` | `84.06` |
| `llm-few_shot` | `concise` | `tfidf_knn` | **`0.6479`** | **`0.7288`** | **`0.7184`** | `29.86` |
| **Trung bình (`SA V3-NEU`)** | — | — | **`0.6412`** | **`0.7235`** | **`0.7137`** | **`56.96`** |

### 2.2. Hướng SB (VSMEC)

| Chế độ | Prompt Style | Strategy | Label View | Map Method | $n_{\text{eval}}$ | Macro-F1 | Weighted-F1 | Accuracy |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llm-zero_shot` | `rubric` | `zero_shot` | `V7-VSMEC` | `none` | 692 | `0.4709` | `0.5396` | `0.5390` |
| `llm-few_shot` | `rubric` | `balanced_tfidf_knn` | `V7-VSMEC` | `none` | 692 | **`0.5000`** | **`0.5558`** | **`0.5607`** |
| **Trung bình `V7-VSMEC`** | — | — | — | — | 692 | **`0.4855`** | **`0.5477`** | **`0.5499`** |
| `llm-zero_shot` | `rubric` | `zero_shot` | `V5-VSMEC` | `none` | 692 | `0.5274` | `0.5799` | `0.5390` |
| `llm-few_shot` | `rubric` | `balanced_tfidf_knn` | `V5-VSMEC` | `none` | 692 | **`0.5620`** | **`0.6001`** | **`0.5607`** |
| **Trung bình `V5-VSMEC`** | — | — | — | — | 692 | **`0.5447`** | **`0.5900`** | **`0.5499`** |
| `llm-zero_shot` | `rubric` | `zero_shot` | `V3-VSMEC` | `sum` / `argmax` | 692 | `0.6640` | `0.6985` | **`0.7081`** |
| `llm-few_shot` | `rubric` | `balanced_tfidf_knn` | `V3-VSMEC` | `sum` / `argmax` | 692 | **`0.6707`** | **`0.7021`** | `0.7052` |
| **Trung bình `V3-VSMEC`** | — | — | — | — | 692 | **`0.6674`** | **`0.7003`** | **`0.7066`** |
| `llm-zero_shot` | `rubric` | `zero_shot` | `V3-VSMEC-strict` | `sum` / `argmax` | 526 | **`0.8370`** | **`0.8428`** | **`0.8042`** |
| `llm-few_shot` | `rubric` | `balanced_tfidf_knn` | `V3-VSMEC-strict` | `sum` / `argmax` | 526 | `0.8271` | `0.8306` | `0.7814` |
| **Trung bình `V3-VSMEC-strict`** | — | — | — | — | 526 | **`0.8320`** | **`0.8367`** | **`0.7928`** |

![Qwen2.5-7B-Instruct Test Performance](qwen_zeroshot_fewshot_test_overview.png)

---

## 3. Kết Quả Dev Sweep (Prompt Style $\times$ Retrieval Strategy)

| Miền | Prompt Style | Strategy | Shots | Dev Macro-F1 | Dev Accuracy | Mean Prompt Tokens | Thời gian (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `NEUESC` | `concise` | `zero_shot` *(chọn ZS)* | 0 | `0.6322` | `0.7065` | `127.3` | `151.8` |
| `NEUESC` | `concise` | `stratified_fixed` | 6 | `0.6165` | `0.6738` | `346.3` | `383.9` |
| `NEUESC` | `concise` | `tfidf_knn` *(chọn FS)* | 6 | **`0.6518`** | **`0.7219`** | `400.7` | `461.9` |
| `NEUESC` | `concise` | `balanced_tfidf_knn` | 6 | `0.5554` | `0.5788` | `433.6` | `499.0` |
| `NEUESC` | `rubric` | `zero_shot` | 0 | `0.6146` | `0.6729` | `207.3` | `237.4` |
| `NEUESC` | `rubric` | `stratified_fixed` | 6 | `0.6210` | `0.6750` | `426.3` | `468.3` |
| `NEUESC` | `rubric` | `tfidf_knn` | 6 | `0.6450` | `0.7126` | `480.7` | `545.8` |
| `NEUESC` | `rubric` | `balanced_tfidf_knn` | 6 | `0.5772` | `0.6115` | `513.6` | `584.3` |
| **TB NEUESC (8 cấu hình)** | — | — | — | **`0.6142`** | **`0.6691`** | **`366.9`** | `416.6` |
| `VSMEC` | `concise` | `zero_shot` | 0 | `0.5358` | `0.5437` | `139.9` | `39.4` |
| `VSMEC` | `concise` | `stratified_fixed` | 7 | `0.5733` | `0.5743` | `389.9` | `91.5` |
| `VSMEC` | `concise` | `tfidf_knn` | 7 | `0.5924` | `0.5860` | `391.7` | `99.0` |
| `VSMEC` | `concise` | `balanced_tfidf_knn` | 7 | `0.5880` | `0.5802` | `401.3` | `101.4` |
| `VSMEC` | `rubric` | `zero_shot` *(chọn ZS)* | 0 | `0.5456` | `0.5598` | `278.9` | `71.4` |
| `VSMEC` | `rubric` | `stratified_fixed` | 7 | `0.5701` | `0.5802` | `528.9` | `127.4` |
| `VSMEC` | `rubric` | `tfidf_knn` | 7 | `0.5918` | `0.5875` | `530.7` | `132.4` |
| `VSMEC` | `rubric` | `balanced_tfidf_knn` *(chọn FS)* | 7 | **`0.5938`** | **`0.5889`** | `540.3` | `133.2` |
| **TB VSMEC (8 cấu hình)** | — | — | — | **`0.5739`** | **`0.5751`** | **`400.2`** | `99.5` |

![Qwen2.5-7B-Instruct Dev Sweep](qwen_validation_prompt_sweep.png)

---

## 4. Phân Tích F1 Theo Từng Lớp (Per-Class F1)

### 4.1. Hướng SA (`V3-NEU`)

| Lớp | `llm-zero_shot` | `llm-few_shot` | Trung bình |
| :--- | :---: | :---: | :---: |
| `negative` | `0.5879` | `0.6052` | **`0.5966`** |
| `neutral` | `0.7881` | `0.7960` | **`0.7920`** |
| `positive` | `0.5277` | `0.5424` | **`0.5350`** |

### 4.2. Hướng SB (`V7-VSMEC`)

| Cảm xúc | `llm-zero_shot` | `llm-few_shot` | Trung bình |
| :--- | :---: | :---: | :---: |
| `Enjoyment` | `0.7170` | `0.7133` | **`0.7151`** |
| `Sadness` | `0.6637` | `0.7064` | **`0.6851`** |
| `Fear` | `0.5867` | `0.6420` | **`0.6143`** |
| `Anger` | `0.2750` | `0.3465` | **`0.3107`** |
| `Disgust` | `0.3945` | `0.4018` | **`0.3981`** |
| `Surprise` | `0.1818` | `0.2182` | **`0.2000`** |
| `Other` | `0.4779` | `0.4720` | **`0.4749`** |

![Qwen2.5-7B-Instruct Per-Class F1](qwen_per_class_f1_10pct.png)

---

## 5. Chi Phí Suy Luận & So Sánh Với Encoders (Mức 10%)

| Backbone | Phương pháp | SA (`V3-NEU`) | SB (`V7-VSMEC`) | SB (`V3-VSMEC-strict`) | Peak VRAM (MB) | Latency B1 Mean (ms) | Throughput (samples/s) | GPU-h / 1k samples |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B** | `llm-few_shot` | `0.6479` | `0.5000` | `0.8271` | `23,557` / `18,986` | `77.6` / `116.7` | `23.0` / `21.3` | `0.0121` / `0.0130` |
| **Qwen2.5-7B** | `llm-zero_shot` | `0.6346` | `0.4709` | **`0.8370`** | `17,171` / `16,676` | `65.0` / `101.7` | `70.7` / `40.2` | `0.0039` / `0.0069` |
| **ViSoBERT** | `dft` (10%) | **`0.7080`** | `0.5050` | `0.8079` | `653` / `454` | `10.0` / `7.7` | `2,379` / `3,015` | `0.00012` / `0.00009` |
| **ViSoBERT** | `seq` (10%) | `0.6338` | **`0.5137`** | `0.8285` | `653` / `454` | `10.0` / `7.7` | `2,379` / `3,015` | `0.00012` / `0.00009` |
| **XLMR** | `dft` (10%) | `0.6970` | `0.3453` | `0.7759` | `1,342` / `1,154` | `7.7` / `7.7` | `2,275` / `2,803` | `0.00012` / `0.00010` |
| **XLMR** | `seq` (10%) | `0.6823` | `0.1993` | `0.5635` | `1,342` / `1,154` | `7.7` / `7.7` | `2,275` / `2,803` | `0.00012` / `0.00010` |

![Qwen2.5-7B vs Encoders](qwen_vs_encoders_10pct.png)

---

## 6. Kết Luận Chính

1. **Few-shot cải thiện rõ ở nhiệm vụ chi tiết, không cần huấn luyện:**
   - Thêm 6–7 ví dụ truy xuất qua TF-IDF kNN giúp tăng Macro-F1 từ `0.6346` lên `0.6479` ở `SA (V3-NEU)` và từ `0.4709` lên `0.5000` ở `SB (V7-VSMEC)` (đặc biệt kéo các lớp khó như `Anger` từ `0.2750` $\rightarrow$ `0.3465`, `Fear` từ `0.5867` $\rightarrow$ `0.6420`, `Sadness` từ `0.6637` $\rightarrow$ `0.7064`).
2. **Mạnh ở phân cực thô (`V3-VSMEC-strict`), yếu hơn encoder chuyên biệt ở `NEUESC`:**
   - Trên `V3-VSMEC-strict`, `Qwen2.5-7B` đạt tới **`0.8370`** (`zero_shot`), nhỉnh hơn cả `ViSoBERT seq` (`0.8285`) và `XLMR dft 10%` (`0.7759`).
   - Trên `SA (V3-NEU)`, `Qwen2.5-7B` (`0.6479`) vẫn thấp hơn `ViSoBERT dft` (`0.7080`) và `XLMR dft` (`0.6970`) ~5–6 điểm F1.
3. **Đánh đổi chi phí suy luận:**
   - `Qwen2.5-7B-Instruct` tiêu tốn VRAM suy luận gấp **~13–52 lần** (`16.7–23.6 GB`) và có throughput thấp hơn **~33–140 lần** (`21–71 samples/s`) so với `ViSoBERT` / `XLMR` (`2,275–3,015 samples/s`).
