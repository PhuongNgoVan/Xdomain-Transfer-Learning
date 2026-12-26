# Báo Cáo Tổng Hợp Kết Quả XLM-RoBERTa (XLMR) — Task 11 (Phase 2)

> [!NOTE]
> Báo cáo được tổng hợp trực tiếp từ các tệp kết quả đã xuất trong `results/phase2/task11` (protocol `phase2-v1`, 3 seeds: `0, 1, 2`), sử dụng GPU `NVIDIA A100-SXM4-80GB`.

---

## 1. Tổng Quan Thiết Lập Thí Nghiệm

- **Backbone:** `XLMR` (`xlm-roberta-base`)
  - Tổng tham số: `278,045,955` (hướng `SA`, 3 nhãn) / `278,049,031` (hướng `SB`, 7 nhãn).
- **Hai hướng chuyển giao (Directions):**
  - **SA (VSMEC $\rightarrow$ NEUESC):** Đánh giá trên `V3-NEU` (3 lớp: `negative`, `neutral`, `positive`; $n_{\text{eval}} = 6,613$).
  - **SB (NEUESC $\rightarrow$ VSMEC):** Đánh giá trên `V7-VSMEC` (7 cảm xúc gốc), `V5-VSMEC` (5 cảm xúc chính), `V3-VSMEC` (quy về 3 lớp qua `sum` hoặc `argmax`, $n_{\text{eval}} = 692$), và `V3-VSMEC-strict` (chỉ chấm lớp `negative`/`positive`, $n_{\text{eval}} = 526$).
- **Các phương pháp (Methods):**
  - `zs` (Zero-shot, nguồn 100%, đích 0%)
  - `seq` (Sequential Transfer, dữ liệu đích `10%`)
  - `dft` (Direct Fine-Tuning trên dữ liệu đích `10%` và `100%`)

---

## 2. Bảng Tổng Hợp Kết Quả Chính & Trung Bình (Mean ± SD, 3 Seeds)

### 2.1. Hướng SA (VSMEC $\rightarrow$ NEUESC, `V3-NEU`, $n = 6,613$)

| Phương pháp | Fraction | Map Method | LR | Dev Selection (Mean ± SD) | Test Macro-F1 (Mean ± SD) | Test Weighted-F1 (Mean ± SD) | Test Accuracy (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zs` | 100% (src) | `argmax` | — | — | `0.5477 ± 0.0070` | `0.6118 ± 0.0118` | `0.5902 ± 0.0131` |
| `zs` | 100% (src) | `sum` | — | — | `0.5469 ± 0.0079` | `0.6098 ± 0.0133` | `0.5884 ± 0.0143` |
| `seq` | 10% | `none` | `2e-5` | `0.6893 ± 0.0061` | `0.6823 ± 0.0031` | `0.7707 ± 0.0037` | `0.7698 ± 0.0060` |
| `dft` | 10% | `none` | `3e-5` | `0.7140 ± 0.0137` | `0.6970 ± 0.0084` | `0.7786 ± 0.0102` | `0.7762 ± 0.0145` |
| `dft` | 100% | `none` | `3e-5` | `0.7685 ± 0.0059` | **`0.7508 ± 0.0032`** | **`0.8183 ± 0.0028`** | **`0.8172 ± 0.0035`** |
| **Trung bình (3 cấu hình fine-tune: `seq 10%`, `dft 10%`, `dft 100%`)** | — | — | — | **`0.7239`** | **`0.7101`** | **`0.7892`** | **`0.7878`** |
| **Trung bình (toàn bộ 4 cấu hình chính, `zs=sum`)** | — | — | — | — | **`0.6693`** | **`0.7443`** | **`0.7379`** |

### 2.2. Hướng SB (NEUESC $\rightarrow$ VSMEC)

| Phương pháp | Fraction | Label View | Map Method | $n_{\text{eval}}$ | Test Macro-F1 (Mean ± SD) | Test Weighted-F1 (Mean ± SD) | Test Accuracy (Mean ± SD) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `zs` | 100% (src) | `V3-VSMEC` | `none` | 692 | `0.5700 ± 0.0112` | `0.6086 ± 0.0090` | `0.6204 ± 0.0060` |
| `zs` | 100% (src) | `V3-VSMEC-strict` | `none` | 526 | `0.6718 ± 0.0134` | `0.7109 ± 0.0095` | `0.6578 ± 0.0050` |
| `seq` | 10% | `V7-VSMEC` | `none` | 692 | `0.1993 ± 0.1105` | `0.2757 ± 0.1272` | `0.3391 ± 0.0762` |
| `seq` | 10% | `V5-VSMEC` | `none` | 692 | `0.2325 ± 0.1156` | `0.3056 ± 0.1202` | `0.3391 ± 0.0762` |
| `seq` | 10% | `V3-VSMEC` | `sum` | 692 | `0.3640 ± 0.1261` | `0.4270 ± 0.1004` | `0.5063 ± 0.0500` |
| `seq` | 10% | `V3-VSMEC-strict` | `sum` | 526 | `0.5635 ± 0.1552` | `0.6098 ± 0.1171` | `0.6407 ± 0.0784` |
| `dft` | 10% | `V7-VSMEC` | `none` | 692 | `0.3453 ± 0.0420` | `0.4580 ± 0.0248` | `0.4846 ± 0.0186` |
| `dft` | 10% | `V5-VSMEC` | `none` | 692 | `0.4060 ± 0.0555` | `0.5076 ± 0.0252` | `0.4846 ± 0.0186` |
| `dft` | 10% | `V3-VSMEC` | `sum` | 692 | `0.5629 ± 0.0745` | `0.6115 ± 0.0596` | `0.6440 ± 0.0307` |
| `dft` | 10% | `V3-VSMEC-strict` | `sum` | 526 | `0.7759 ± 0.0143` | `0.7939 ± 0.0122` | `0.7700 ± 0.0280` |
| `dft` | 100% | `V7-VSMEC` | `none` | 692 | **`0.6139 ± 0.0030`** | **`0.6410 ± 0.0007`** | **`0.6426 ± 0.0008`** |
| `dft` | 100% | `V5-VSMEC` | `none` | 692 | **`0.6344 ± 0.0040`** | **`0.6669 ± 0.0019`** | **`0.6426 ± 0.0008`** |
| `dft` | 100% | `V3-VSMEC` | `sum` | 692 | **`0.7358 ± 0.0020`** | **`0.7574 ± 0.0016`** | **`0.7582 ± 0.0017`** |
| `dft` | 100% | `V3-VSMEC-strict` | `sum` | 526 | **`0.8328 ± 0.0064`** | **`0.8420 ± 0.0042`** | **`0.8004 ± 0.0050`** |

- **Trung bình hướng SB (theo từng view):**
  - `V7-VSMEC` (trung bình `seq 10%`, `dft 10%`, `dft 100%`): Macro-F1 = **`0.3862`**, Accuracy = **`0.4888`**.
  - `V5-VSMEC` (trung bình `seq 10%`, `dft 10%`, `dft 100%`): Macro-F1 = **`0.4243`**, Accuracy = **`0.4888`**.
  - `V3-VSMEC (sum)` (trung bình 3 cấu hình fine-tune): Macro-F1 = **`0.5542`** (nếu tính cả `zs`: **`0.5582`**).
  - `V3-VSMEC-strict (sum)` (trung bình 3 cấu hình fine-tune): Macro-F1 = **`0.7241`** (nếu tính cả `zs`: **`0.7110`**).

![XLMR SA và SB Overview](xlmr_bidirectional_transfer_overview.png)

---

## 3. Phân Tích Chi Tiết F1 Theo Từng Lớp (Per-Class F1)

### 3.1. Hướng SA (`V3-NEU`)

| Lớp | `zs` (`sum`) | `seq` (10%) | `dft` (10%) | `dft` (100%) | Trung bình (4 cấu hình) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `negative` | `0.5320 ± 0.0117` | `0.6328 ± 0.0096` | `0.6487 ± 0.0056` | `0.7161 ± 0.0085` | **`0.6324`** |
| `neutral` | `0.6602 ± 0.0194` | `0.8443 ± 0.0049` | `0.8469 ± 0.0141` | `0.8742 ± 0.0039` | **`0.8064`** |
| `positive` | `0.4485 ± 0.0160` | `0.5699 ± 0.0058` | `0.5955 ± 0.0145` | `0.6622 ± 0.0085` | **`0.5690`** |

### 3.2. Hướng SB (`V7-VSMEC`)

| Cảm xúc | `seq` (10%) | `dft` (10%) | `dft` (100%) | Trung bình (3 cấu hình) |
| :--- | :---: | :---: | :---: | :---: |
| `Enjoyment` | `0.4843 ± 0.0727` | `0.6263 ± 0.0147` | `0.7365 ± 0.0077` | **`0.6157`** |
| `Sadness` | `0.2798 ± 0.1839` | `0.6086 ± 0.0275` | `0.7139 ± 0.0019` | **`0.5341`** |
| `Fear` | `0.2041 ± 0.1771` | `0.2019 ± 0.1892` | `0.6665 ± 0.0124` | **`0.3575`** |
| `Anger` | `0.0000 ± 0.0000` | `0.1258 ± 0.0865` | `0.4728 ± 0.0243` | **`0.1995`** |
| `Disgust` | `0.1942 ± 0.1618` | `0.4673 ± 0.0201` | `0.5821 ± 0.0063` | **`0.4145`** |
| `Surprise` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.5695 ± 0.0271` | **`0.1898`** |
| `Other` | `0.2327 ± 0.2018` | `0.3869 ± 0.0511` | `0.5562 ± 0.0154` | **`0.3919`** |

> [!IMPORTANT]
> Ở mức 10% dữ liệu VSMEC (tập train nhỏ), `XLMR` gặp khó khăn rõ rệt với các lớp thiểu số như `Surprise` (F1 = `0.000` ở cả `seq 10%` và `dft 10%`) và `Anger` (F1 = `0.000` ở `seq 10%`). Khi tăng lên 100% dữ liệu (`dft 100%`), các lớp này hồi phục mạnh (`Surprise` đạt `0.5695`, `Anger` đạt `0.4728`).

![XLMR Per-Class F1 Breakdown](xlmr_per_class_f1_10pct.png)

---

## 4. Chọn Learning Rate (Dev Sweep) & Độ Ổn Định Theo Seed

### 4.1. Kết quả Learning Rate Sweep (`fraction=10%`, `seed=0`, `split=dev`)

| Hướng | Phương pháp | Metric chọn | LR thử nghiệm | LR tốt nhất | Dev Score | Grid Edge? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `SA` | `dft` | `V3-NEU` Macro-F1 | `2e-5`, `3e-5`, `5e-5` | **`3e-5`** | `0.7287` | Không |
| `SA` | `seq` | `V3-NEU` Macro-F1 | `1e-5`, `2e-5`, `3e-5` | **`2e-5`** | `0.6952` | Không |
| `SB` | `dft` | `V5-VSMEC` Macro-F1 | `2e-5`, `3e-5`, `5e-5` | **`5e-5`** | `0.3627` | Có (`5e-5` là biên trên) |
| `SB` | `seq` | `V5-VSMEC` Macro-F1 | `1e-5`, `2e-5`, `3e-5` | **`3e-5`** | `0.2457` | Có (`3e-5` là biên trên) |

### 4.2. Độ ổn định giữa các Seed (`0, 1, 2`)

- **Hướng SA:** Rất ổn định ở mọi cấu hình (`SD <= 0.0084` trên Test Macro-F1).
- **Hướng SB (10%):** Biến động lớn ở `Seed 1` — đặc biệt với `seq 10%` (`V3-VSMEC sum`: Seed 0 = `0.4520`, Seed 1 = `0.2195`, Seed 2 = `0.4205`; `SD = 0.1261`), và `dft 10%` (`V3-VSMEC sum`: Seed 0 = `0.6080`, Seed 1 = `0.4769`, Seed 2 = `0.6039`). Ở `dft 100%`, độ ổn định rất cao (`SD = 0.0020`).

![XLMR LR Sweep and Per-Seed Stability](xlmr_lr_sweep_and_seed_stability.png)

---

## 5. So Sánh Với ViSoBERT & Qwen2.5-7B-Instruct (Mức 10% Dữ Liệu Đích)

| Backbone | Phương pháp | SA (`V3-NEU`) Macro-F1 | SB (`V7-VSMEC`) Macro-F1 | Train GPU Hours (SA / SB) | Train Peak VRAM (MB) | Infer Latency B1 (ms) | Infer Throughput (samples/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XLMR** | `dft` (10%) | `0.6970 ± 0.0084` | `0.3453 ± 0.0420` | `0.0508` / `0.0449` | `5,669` / `5,350` | `7.73` / `7.66` | `2,275` / `2,803` |
| **XLMR** | `seq` (10%) | `0.6823 ± 0.0031` | `0.1993 ± 0.1105` | `0.0668` / `0.0357` | `5,682` / `5,350` | `7.73` / `7.66` | `2,275` / `2,803` |
| **ViSoBERT** | `c0` (10%) | **`0.7103 ± 0.0022`** | `0.4981 ± 0.0272` | `0.0186` / `0.0056` | `2,985` / `2,123` | `10.00` / `7.66` | `2,379` / `3,015` |
| **ViSoBERT** | `dft` (10%) | `0.7080 ± 0.0046` | `0.5050 ± 0.0216` | `0.0258` / `0.0122` | `2,985` / `2,255` | `10.00` / `7.66` | `2,379` / `3,015` |
| **ViSoBERT** | `seq` (10%) | `0.6338 ± 0.0140` | **`0.5137 ± 0.0179`** | `0.0261` / `0.0093` | `3,368` / `2,255` | `10.00` / `7.66` | `2,379` / `3,015` |
| **Qwen2.5-7B** | `llm-few_shot` | `0.6479` | `0.5000` | `0.0` (no train) | — | `77.56` / `116.66` | `23.0` / `21.3` |
| **Qwen2.5-7B** | `llm-zero_shot` | `0.6346` | `0.4709` | `0.0` (no train) | — | `64.97` / `101.69` | `70.7` / `40.2` |

![XLMR vs ViSoBERT vs Qwen2.5-7B](xlmr_vs_visobert_10pct.png)

---

## 6. Kết Luận Chính

1. **Hiệu quả dữ liệu (100% vs 10% vs Zero-shot):**
   - Trên hướng **SA**, fine-tune `XLMR` với `10%` dữ liệu đích (`dft`: `0.6970`, `seq`: `0.6823`) cải thiện mạnh so với `zs` (`0.5469` `sum` / `0.5477` `argmax`), và `dft 100%` đạt đỉnh **`0.7508`**.
   - Trên hướng **SB**, `XLMR` cần nhiều dữ liệu hơn để phân biệt 7 cảm xúc mịn: `dft 100%` đạt `0.6139` (`V7-VSMEC`) và `0.7358` (`V3-VSMEC sum`), vượt xa mức `10%` (`0.3453` và `0.5629`).
2. **Sequential Transfer (`seq`) vs Direct Fine-Tuning (`dft`) ở mức 10%:**
   - Với `XLMR`, `seq 10%` **không vượt qua** `dft 10%` ở cả hai hướng (`SA`: `0.6823` vs `0.6970`; `SB V7`: `0.1993` vs `0.3453`), đồng thời có phương sai giữa các seed cao hơn đáng kể ở hướng `SB`.
3. **So sánh liên mô hình (10%):**
   - Ở hướng **SA**, `XLMR dft 10%` (`0.6970`) tiệm cận `ViSoBERT dft 10%` (`0.7080`) và vượt trội `Qwen2.5-7B` (`0.6479`), nhưng tốn ~2x VRAM huấn luyện và ~2x thời gian GPU so với `ViSoBERT`.
   - Ở hướng **SB (`V7-VSMEC`)**, `XLMR` ở mức 10% (`0.3453` / `0.1993`) thấp hơn rõ rệt so với `ViSoBERT` (`0.5050` / `0.5137`) và `Qwen2.5-7B` (`0.5000`).
