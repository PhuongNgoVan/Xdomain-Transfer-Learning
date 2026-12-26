# Báo cáo Thực nghiệm Chuyển giao ViSoBERT mức 25% và 50% (`06_visobert_transfer_25_50pct`, `52` lượt `main`, `phase2-v1`)

- **Commit:** `edf4067751d72f84ad5e70485614f2d1e71b6d9c`
- **Profile môi trường:** `colab-task06-v1` (session `20261127T172927Z`)
- **GPU / Precision:** `NVIDIA A100-SXM4-80GB` / `bf16` strict
- **Python / Torch / CUDA:** `3.13.18` / `2.14.1+cu130` / `13.0`
- **Tổng `train_seconds` (52 lượt mức 25%–50%):** `5463.28s` (`1.5176` GPU-giờ)
- **Peak VRAM cực đại (mức 25%–50%):** SA = `3371.5 MiB`, SB = `2476.0 MiB`
- **Ghép mốc `10%` từ `05_visobert_transfer_10pct`:** đã ghép đầy đủ (GPU đợt 10%: `NVIDIA A100-SXM4-80GB`)
- **Quy ước thống kê (`phase2-v1`):** Gia đình xác nhận chính chỉ gồm 2 so sánh tại `10%` (`Holm m=2`, `α=0.05`); toàn bộ so sánh ở `25%` và `50%` là **thăm dò (`exploratory=True`, `p_holm=NaN`)**.
- **Ghi chú mốc `100%` & biên lưới `SB`:** Kết quả `100%` GĐ1 chỉ làm tham chiếu lịch sử do khác giao thức; `10` lượt `100% SA` chuẩn `phase2-v1` thực hiện trong `07_visobert_llrd_lora_and_transfer_100pct`. Cờ `grid_edge=True` ở `SB` (từ `04_visobert_lr_sweep_10pct`) giữ nguyên.

## 1. Quỹ đạo chuyển giao theo mức dữ liệu & số câu (`10% → 25% → 50%`)

| Comparison ID | Chiều | Mức % (`n_train`) | Đối chứng | View | Ref F1 | New F1 | `Δ` (95% CI) | Dấu điểm / `CI ≠ 0` | `p_boot` | Vai trò |
|---|---|---:|---|---|---:|---:|---|---|---:|---|
| `P2_SA_10` | `SA` | `10% (2305)` | `seq_minus_dft` | `V3-NEU` | `0.7080` | `0.6338` | `-0.0743` (`[-0.0883, -0.0605]`) | `negative` / `excl0=True` | `0.00020` | `primary (p_holm=0.00040)` |
| `P2_SB_10` | `SB` | `10% (554)` | `seq_minus_dft` | `V7-VSMEC` | `0.5050` | `0.5137` | `+0.0087` (`[-0.0238, +0.0417]`) | `positive` / `excl0=False` | `0.59114` | `primary (p_holm=0.59114)` |
| `EXP_SA_10_SEQ_MINUS_C0` | `SA` | `10% (2305)` | `seq_minus_c0` | `V3-NEU` | `0.7103` | `0.6431` | `-0.0672` (`[-0.0806, -0.0538]`) | `negative` / `excl0=True` | `0.00020` | `exploratory` |
| `EXP_SA_10_C0_MINUS_DFT` | `SA` | `10% (2305)` | `c0_minus_dft` | `V3-NEU` | `0.7103` | `0.7103` | `-0.0001` (`[-0.0079, +0.0081]`) | `negative` / `excl0=False` | `0.97330` | `exploratory` |
| `EXP_SB_10_SEQ_MINUS_C0` | `SB` | `10% (554)` | `seq_minus_c0` | `V7-VSMEC` | `0.4981` | `0.5231` | `+0.0250` (`[-0.0127, +0.0630]`) | `positive` / `excl0=False` | `0.17998` | `exploratory` |
| `EXP_SB_10_C0_MINUS_DFT` | `SB` | `10% (554)` | `c0_minus_dft` | `V7-VSMEC` | `0.5039` | `0.4981` | `-0.0058` (`[-0.0263, +0.0146]`) | `negative` / `excl0=False` | `0.55594` | `exploratory` |
| `EXP_SB_10_V5_SEQ_MINUS_DFT` | `SB` | `10% (554)` | `seq_minus_dft` | `V5-VSMEC` | `0.5512` | `0.5793` | `+0.0281` (`[+0.0011, +0.0569]`) | `positive` / `excl0=True` | `0.04340` | `exploratory` |
| `EXP_SB_10_V3STRICT_SEQ_MINUS_DFT` | `SB` | `10% (554)` | `seq_minus_dft` | `V3-VSMEC-strict` | `0.8079` | `0.8285` | `+0.0206` (`[-0.0057, +0.0468]`) | `positive` / `excl0=False` | `0.12299` | `exploratory` |
| `EXP_SA_25_SEQ_MINUS_DFT` | `SA` | `25% (5762)` | `seq_minus_dft` | `V3-NEU` | `0.7267` | `0.6609` | `-0.0658` (`[-0.0779, -0.0540]`) | `negative` / `excl0=True` | `0.00020` | `exploratory` |
| `EXP_SB_25_SEQ_MINUS_DFT` | `SB` | `25% (1386)` | `seq_minus_dft` | `V7-VSMEC` | `0.5864` | `0.5882` | `+0.0019` (`[-0.0261, +0.0289]`) | `positive` / `excl0=False` | `0.89391` | `exploratory` |
| `EXP_SA_25_SEQ_MINUS_C0` | `SA` | `25% (5762)` | `seq_minus_c0` | `V3-NEU` | `0.7272` | `0.6674` | `-0.0598` (`[-0.0724, -0.0473]`) | `negative` / `excl0=True` | `0.00020` | `exploratory` |
| `EXP_SA_25_C0_MINUS_DFT` | `SA` | `25% (5762)` | `c0_minus_dft` | `V3-NEU` | `0.7291` | `0.7272` | `-0.0019` (`[-0.0115, +0.0075]`) | `negative` / `excl0=False` | `0.67393` | `exploratory` |
| `EXP_SB_25_SEQ_MINUS_C0` | `SB` | `25% (1386)` | `seq_minus_c0` | `V7-VSMEC` | `0.5520` | `0.5958` | `+0.0438` (`[-0.0030, +0.0880]`) | `positive` / `excl0=False` | `0.06519` | `exploratory` |
| `EXP_SB_25_C0_MINUS_DFT` | `SB` | `25% (1386)` | `c0_minus_dft` | `V7-VSMEC` | `0.6014` | `0.5520` | `-0.0494` (`[-0.0854, -0.0155]`) | `negative` / `excl0=True` | `0.00800` | `exploratory` |
| `EXP_SB_25_V5_SEQ_MINUS_DFT` | `SB` | `25% (1386)` | `seq_minus_dft` | `V5-VSMEC` | `0.6238` | `0.6303` | `+0.0065` (`[-0.0220, +0.0354]`) | `positive` / `excl0=False` | `0.66013` | `exploratory` |
| `EXP_SB_25_V3STRICT_SEQ_MINUS_DFT` | `SB` | `25% (1386)` | `seq_minus_dft` | `V3-VSMEC-strict` | `0.8225` | `0.8263` | `+0.0038` (`[-0.0238, +0.0319]`) | `positive` / `excl0=False` | `0.78712` | `exploratory` |
| `EXP_SA_50_SEQ_MINUS_DFT` | `SA` | `50% (11524)` | `seq_minus_dft` | `V3-NEU` | `0.7393` | `0.6864` | `-0.0529` (`[-0.0654, -0.0394]`) | `negative` / `excl0=True` | `0.00020` | `exploratory` |
| `EXP_SB_50_SEQ_MINUS_DFT` | `SB` | `50% (2771)` | `seq_minus_dft` | `V7-VSMEC` | `0.6019` | `0.6125` | `+0.0105` (`[-0.0158, +0.0370]`) | `positive` / `excl0=False` | `0.41816` | `exploratory` |
| `EXP_SA_50_SEQ_MINUS_C0` | `SA` | `50% (11524)` | `seq_minus_c0` | `V3-NEU` | `0.7452` | `0.6901` | `-0.0551` (`[-0.0671, -0.0434]`) | `negative` / `excl0=True` | `0.00020` | `exploratory` |
| `EXP_SA_50_C0_MINUS_DFT` | `SA` | `50% (11524)` | `c0_minus_dft` | `V3-NEU` | `0.7404` | `0.7452` | `+0.0048` (`[-0.0102, +0.0190]`) | `positive` / `excl0=False` | `0.49655` | `exploratory` |
| `EXP_SB_50_SEQ_MINUS_C0` | `SB` | `50% (2771)` | `seq_minus_c0` | `V7-VSMEC` | `0.5928` | `0.6210` | `+0.0282` (`[-0.0066, +0.0634]`) | `positive` / `excl0=False` | `0.10939` | `exploratory` |
| `EXP_SB_50_C0_MINUS_DFT` | `SB` | `50% (2771)` | `c0_minus_dft` | `V7-VSMEC` | `0.6072` | `0.5928` | `-0.0144` (`[-0.0500, +0.0216]`) | `negative` / `excl0=False` | `0.42016` | `exploratory` |
| `EXP_SB_50_V5_SEQ_MINUS_DFT` | `SB` | `50% (2771)` | `seq_minus_dft` | `V5-VSMEC` | `0.6469` | `0.6575` | `+0.0106` (`[-0.0182, +0.0404]`) | `positive` / `excl0=False` | `0.45455` | `exploratory` |
| `EXP_SB_50_V3STRICT_SEQ_MINUS_DFT` | `SB` | `50% (2771)` | `seq_minus_dft` | `V3-VSMEC-strict` | `0.8501` | `0.8516` | `+0.0015` (`[-0.0188, +0.0209]`) | `positive` / `excl0=False` | `0.86291` | `exploratory` |

## 2. Tổng hợp điểm `test` theo mức tài nguyên (`mean ± SD`)

| Chiều | Mức (`n_train`) | Phương pháp | Seeds | View | `Macro-F1` | `Weighted-F1` | `Accuracy` |
|---|---|---|---:|---|---:|---:|---:|
| `SA` | `10% (2305)` | `dft` | `5` | `V3-NEU/none` | `0.7080 ± 0.0046` | `0.7908 ± 0.0073` | `0.7924 ± 0.0111` |
| `SA` | `10% (2305)` | `c0` | `3` | `V3-NEU/none` | `0.7103 ± 0.0022` | `0.7960 ± 0.0087` | `0.8002 ± 0.0146` |
| `SA` | `10% (2305)` | `seq` | `5` | `V3-NEU/none` | `0.6338 ± 0.0140` | `0.7425 ± 0.0115` | `0.7467 ± 0.0129` |
| `SB` | `10% (554)` | `dft` | `5` | `V7-VSMEC/none` | `0.5050 ± 0.0216` | `0.5667 ± 0.0151` | `0.5798 ± 0.0106` |
| `SB` | `10% (554)` | `dft` | `5` | `V5-VSMEC/none` | `0.5512 ± 0.0127` | `0.6027 ± 0.0075` | `0.5798 ± 0.0106` |
| `SB` | `10% (554)` | `dft` | `5` | `V3-VSMEC-strict/sum` | `0.8079 ± 0.0103` | `0.8197 ± 0.0093` | `0.7833 ± 0.0183` |
| `SB` | `10% (554)` | `c0` | `3` | `V7-VSMEC/none` | `0.4981 ± 0.0272` | `0.5605 ± 0.0210` | `0.5751 ± 0.0159` |
| `SB` | `10% (554)` | `c0` | `3` | `V5-VSMEC/none` | `0.5551 ± 0.0145` | `0.6059 ± 0.0139` | `0.5751 ± 0.0159` |
| `SB` | `10% (554)` | `c0` | `3` | `V3-VSMEC-strict/sum` | `0.8113 ± 0.0122` | `0.8196 ± 0.0129` | `0.7814 ± 0.0198` |
| `SB` | `10% (554)` | `seq` | `5` | `V7-VSMEC/none` | `0.5137 ± 0.0179` | `0.5838 ± 0.0125` | `0.5948 ± 0.0127` |
| `SB` | `10% (554)` | `seq` | `5` | `V5-VSMEC/none` | `0.5793 ± 0.0134` | `0.6306 ± 0.0123` | `0.5948 ± 0.0127` |
| `SB` | `10% (554)` | `seq` | `5` | `V3-VSMEC-strict/sum` | `0.8285 ± 0.0176` | `0.8418 ± 0.0160` | `0.8046 ± 0.0288` |
| `SA` | `25% (5762)` | `dft` | `5` | `V3-NEU/none` | `0.7267 ± 0.0053` | `0.8007 ± 0.0087` | `0.8005 ± 0.0121` |
| `SA` | `25% (5762)` | `c0` | `3` | `V3-NEU/none` | `0.7272 ± 0.0033` | `0.8044 ± 0.0021` | `0.8062 ± 0.0011` |
| `SA` | `25% (5762)` | `seq` | `5` | `V3-NEU/none` | `0.6609 ± 0.0093` | `0.7593 ± 0.0087` | `0.7630 ± 0.0110` |
| `SB` | `25% (1386)` | `dft` | `5` | `V7-VSMEC/none` | `0.5864 ± 0.0209` | `0.6286 ± 0.0196` | `0.6318 ± 0.0181` |
| `SB` | `25% (1386)` | `dft` | `5` | `V5-VSMEC/none` | `0.6238 ± 0.0249` | `0.6624 ± 0.0192` | `0.6318 ± 0.0181` |
| `SB` | `25% (1386)` | `dft` | `5` | `V3-VSMEC-strict/sum` | `0.8225 ± 0.0218` | `0.8330 ± 0.0219` | `0.7840 ± 0.0335` |
| `SB` | `25% (1386)` | `c0` | `3` | `V7-VSMEC/none` | `0.5520 ± 0.0209` | `0.6004 ± 0.0130` | `0.6050 ± 0.0130` |
| `SB` | `25% (1386)` | `c0` | `3` | `V5-VSMEC/none` | `0.5962 ± 0.0271` | `0.6389 ± 0.0059` | `0.6050 ± 0.0130` |
| `SB` | `25% (1386)` | `c0` | `3` | `V3-VSMEC-strict/sum` | `0.8057 ± 0.0231` | `0.8202 ± 0.0239` | `0.7655 ± 0.0555` |
| `SB` | `25% (1386)` | `seq` | `5` | `V7-VSMEC/none` | `0.5882 ± 0.0161` | `0.6319 ± 0.0170` | `0.6347 ± 0.0170` |
| `SB` | `25% (1386)` | `seq` | `5` | `V5-VSMEC/none` | `0.6303 ± 0.0184` | `0.6671 ± 0.0202` | `0.6347 ± 0.0170` |
| `SB` | `25% (1386)` | `seq` | `5` | `V3-VSMEC-strict/sum` | `0.8263 ± 0.0108` | `0.8354 ± 0.0122` | `0.7859 ± 0.0131` |
| `SA` | `50% (11524)` | `dft` | `5` | `V3-NEU/none` | `0.7393 ± 0.0046` | `0.8125 ± 0.0045` | `0.8133 ± 0.0064` |
| `SA` | `50% (11524)` | `c0` | `3` | `V3-NEU/none` | `0.7452 ± 0.0080` | `0.8167 ± 0.0073` | `0.8181 ± 0.0098` |
| `SA` | `50% (11524)` | `seq` | `5` | `V3-NEU/none` | `0.6864 ± 0.0080` | `0.7779 ± 0.0056` | `0.7816 ± 0.0059` |
| `SB` | `50% (2771)` | `dft` | `5` | `V7-VSMEC/none` | `0.6019 ± 0.0140` | `0.6438 ± 0.0110` | `0.6477 ± 0.0092` |
| `SB` | `50% (2771)` | `dft` | `5` | `V5-VSMEC/none` | `0.6469 ± 0.0113` | `0.6823 ± 0.0087` | `0.6477 ± 0.0092` |
| `SB` | `50% (2771)` | `dft` | `5` | `V3-VSMEC-strict/sum` | `0.8501 ± 0.0072` | `0.8616 ± 0.0088` | `0.8259 ± 0.0175` |
| `SB` | `50% (2771)` | `c0` | `3` | `V7-VSMEC/none` | `0.5928 ± 0.0147` | `0.6385 ± 0.0187` | `0.6460 ± 0.0153` |
| `SB` | `50% (2771)` | `c0` | `3` | `V5-VSMEC/none` | `0.6393 ± 0.0044` | `0.6818 ± 0.0082` | `0.6460 ± 0.0153` |
| `SB` | `50% (2771)` | `c0` | `3` | `V3-VSMEC-strict/sum` | `0.8548 ± 0.0174` | `0.8626 ± 0.0185` | `0.8264 ± 0.0324` |
| `SB` | `50% (2771)` | `seq` | `5` | `V7-VSMEC/none` | `0.6125 ± 0.0155` | `0.6513 ± 0.0152` | `0.6546 ± 0.0163` |
| `SB` | `50% (2771)` | `seq` | `5` | `V5-VSMEC/none` | `0.6575 ± 0.0162` | `0.6894 ± 0.0156` | `0.6546 ± 0.0163` |
| `SB` | `50% (2771)` | `seq` | `5` | `V3-VSMEC-strict/sum` | `0.8516 ± 0.0100` | `0.8617 ± 0.0098` | `0.8205 ± 0.0127` |

## 3. Kiểm định & Dự toán đợt chạy tiếp theo (`07_visobert_llrd_lora_and_transfer_100pct`)

- **Kiểm định độc lập:** `52` lượt `main` (`25% + 50%`), `260` dòng CSV, khớp `C0` theo `(direction, fraction, seed)`, `SKIP`, tài nguyên đóng băng: **PASS**.
- **Quy tắc `V3-VSMEC-strict` per-class (`AGENTS.md`):** bảng F1 từng lớp theo mức dữ liệu chỉ xuất `negative` và `positive`.
- **Dự toán thô cho 10 lượt `100% SA` (`phase2-v1`, 5 DFT + 5 Seq) trên `NVIDIA A100-SXM4-80GB`:** ~`1.03` GPU-giờ (ước lượng gấp đôi từ tốc độ trung bình `50% SA`).
