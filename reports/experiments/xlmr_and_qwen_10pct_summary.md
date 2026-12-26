# Báo cáo Tham chiếu XLM-R-base & Qwen2.5-7B-Instruct mức 10% (`09_xlmr_transfer_10pct` & `10_qwen_zeroshot_fewshot_10pct`, `phase2-v1`)

- **Giao thức:** `phase2-v1`
- **Quy tắc thống kê:** Mọi đối chiếu của `XLMR` và `LLM` trong báo cáo này đều là **thăm dò (`exploratory = True`)**; gia đình kiểm định xác nhận `Holm m = 2` thuộc riêng hai so sánh chính của `ViSoBERT` ở `05_visobert_transfer_10pct`.
- **Cảnh báo rò rỉ dữ liệu tiền huấn luyện (LLM):** Public Vietnamese datasets (UIT-VSMEC, NEU-ESC) may overlap with pretraining corpora of open-weight LLMs; results are an upper-bound reference rather than strictly unseen zero-shot generalization.

## 1. Tóm tắt hiệu năng trên tập `test` (góc nhìn chính theo miền)

| Backbone | Chiều | Phương pháp | Mức | Seeds | View | `Macro-F1` | `Weighted-F1` | `Accuracy` |
|---|---|---|---:|---:|---|---:|---:|---:|
| `Qwen/Qwen2.5-7B-Instruct` | `SA` | `llm-few_shot` | `10%` | `1` | `V3-NEU/none` | `0.6479 ± 0.0000` | `0.7288 ± 0.0000` | `0.7184 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SA` | `llm-zero_shot` | `10%` | `1` | `V3-NEU/none` | `0.6346 ± 0.0000` | `0.7183 ± 0.0000` | `0.7091 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `10%` | `1` | `V3-VSMEC/argmax` | `0.6707 ± 0.0000` | `0.7021 ± 0.0000` | `0.7052 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `10%` | `1` | `V3-VSMEC/sum` | `0.6707 ± 0.0000` | `0.7021 ± 0.0000` | `0.7052 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `10%` | `1` | `V3-VSMEC-strict/argmax` | `0.8271 ± 0.0000` | `0.8306 ± 0.0000` | `0.7814 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `10%` | `1` | `V3-VSMEC-strict/sum` | `0.8271 ± 0.0000` | `0.8306 ± 0.0000` | `0.7814 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `10%` | `1` | `V7-VSMEC/none` | `0.5000 ± 0.0000` | `0.5558 ± 0.0000` | `0.5607 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `10%` | `1` | `V3-VSMEC/argmax` | `0.6640 ± 0.0000` | `0.6985 ± 0.0000` | `0.7081 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `10%` | `1` | `V3-VSMEC/sum` | `0.6640 ± 0.0000` | `0.6985 ± 0.0000` | `0.7081 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `10%` | `1` | `V3-VSMEC-strict/argmax` | `0.8370 ± 0.0000` | `0.8428 ± 0.0000` | `0.8042 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `10%` | `1` | `V3-VSMEC-strict/sum` | `0.8370 ± 0.0000` | `0.8428 ± 0.0000` | `0.8042 ± 0.0000` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `10%` | `1` | `V7-VSMEC/none` | `0.4709 ± 0.0000` | `0.5396 ± 0.0000` | `0.5390 ± 0.0000` |
| `ViSoBERT` | `SA` | `c0` | `10%` | `3` | `V3-NEU/none` | `0.7103 ± 0.0022` | `0.7960 ± 0.0087` | `0.8002 ± 0.0146` |
| `ViSoBERT` | `SA` | `dft` | `10%` | `5` | `V3-NEU/none` | `0.7080 ± 0.0046` | `0.7908 ± 0.0073` | `0.7924 ± 0.0111` |
| `ViSoBERT` | `SA` | `seq` | `10%` | `5` | `V3-NEU/none` | `0.6338 ± 0.0140` | `0.7425 ± 0.0115` | `0.7467 ± 0.0129` |
| `ViSoBERT` | `SB` | `c0` | `10%` | `3` | `V3-VSMEC/argmax` | `0.6439 ± 0.0253` | `0.6775 ± 0.0208` | `0.6797 ± 0.0197` |
| `ViSoBERT` | `SB` | `c0` | `10%` | `3` | `V3-VSMEC/sum` | `0.6580 ± 0.0189` | `0.6932 ± 0.0152` | `0.6970 ± 0.0159` |
| `ViSoBERT` | `SB` | `c0` | `10%` | `3` | `V3-VSMEC-strict/argmax` | `0.7945 ± 0.0103` | `0.8007 ± 0.0126` | `0.7598 ± 0.0173` |
| `ViSoBERT` | `SB` | `c0` | `10%` | `3` | `V3-VSMEC-strict/sum` | `0.8113 ± 0.0122` | `0.8196 ± 0.0129` | `0.7814 ± 0.0198` |
| `ViSoBERT` | `SB` | `c0` | `10%` | `3` | `V7-VSMEC/none` | `0.4981 ± 0.0272` | `0.5605 ± 0.0210` | `0.5751 ± 0.0159` |
| `ViSoBERT` | `SB` | `dft` | `10%` | `5` | `V3-VSMEC/argmax` | `0.6542 ± 0.0116` | `0.6851 ± 0.0078` | `0.6867 ± 0.0055` |
| `ViSoBERT` | `SB` | `dft` | `10%` | `5` | `V3-VSMEC/sum` | `0.6677 ± 0.0096` | `0.7007 ± 0.0059` | `0.7055 ± 0.0026` |
| `ViSoBERT` | `SB` | `dft` | `10%` | `5` | `V3-VSMEC-strict/argmax` | `0.7876 ± 0.0100` | `0.7973 ± 0.0089` | `0.7563 ± 0.0162` |
| `ViSoBERT` | `SB` | `dft` | `10%` | `5` | `V3-VSMEC-strict/sum` | `0.8079 ± 0.0103` | `0.8197 ± 0.0093` | `0.7833 ± 0.0183` |
| `ViSoBERT` | `SB` | `dft` | `10%` | `5` | `V7-VSMEC/none` | `0.5050 ± 0.0216` | `0.5667 ± 0.0151` | `0.5798 ± 0.0106` |
| `ViSoBERT` | `SB` | `seq` | `10%` | `5` | `V3-VSMEC/argmax` | `0.6818 ± 0.0084` | `0.7137 ± 0.0058` | `0.7205 ± 0.0056` |
| `ViSoBERT` | `SB` | `seq` | `10%` | `5` | `V3-VSMEC/sum` | `0.6865 ± 0.0091` | `0.7185 ± 0.0054` | `0.7263 ± 0.0049` |
| `ViSoBERT` | `SB` | `seq` | `10%` | `5` | `V3-VSMEC-strict/argmax` | `0.8255 ± 0.0184` | `0.8370 ± 0.0172` | `0.7973 ± 0.0312` |
| `ViSoBERT` | `SB` | `seq` | `10%` | `5` | `V3-VSMEC-strict/sum` | `0.8285 ± 0.0176` | `0.8418 ± 0.0160` | `0.8046 ± 0.0288` |
| `ViSoBERT` | `SB` | `seq` | `10%` | `5` | `V7-VSMEC/none` | `0.5137 ± 0.0179` | `0.5838 ± 0.0125` | `0.5948 ± 0.0127` |
| `XLMR` | `SA` | `dft` | `10%` | `3` | `V3-NEU/none` | `0.6970 ± 0.0084` | `0.7786 ± 0.0102` | `0.7762 ± 0.0145` |
| `XLMR` | `SA` | `dft` | `100%` | `3` | `V3-NEU/none` | `0.7508 ± 0.0032` | `0.8183 ± 0.0028` | `0.8172 ± 0.0035` |
| `XLMR` | `SA` | `seq` | `10%` | `3` | `V3-NEU/none` | `0.6823 ± 0.0031` | `0.7707 ± 0.0037` | `0.7698 ± 0.0060` |
| `XLMR` | `SA` | `zs` | `100%` | `3` | `V3-NEU/argmax` | `0.5477 ± 0.0070` | `0.6118 ± 0.0118` | `0.5902 ± 0.0131` |
| `XLMR` | `SA` | `zs` | `100%` | `3` | `V3-NEU/sum` | `0.5469 ± 0.0079` | `0.6098 ± 0.0133` | `0.5884 ± 0.0143` |
| `XLMR` | `SB` | `dft` | `10%` | `3` | `V3-VSMEC/argmax` | `0.5884 ± 0.0307` | `0.6267 ± 0.0293` | `0.6354 ± 0.0289` |
| `XLMR` | `SB` | `dft` | `10%` | `3` | `V3-VSMEC/sum` | `0.5629 ± 0.0745` | `0.6115 ± 0.0596` | `0.6440 ± 0.0307` |
| `XLMR` | `SB` | `dft` | `10%` | `3` | `V3-VSMEC-strict/argmax` | `0.7623 ± 0.0156` | `0.7741 ± 0.0182` | `0.7269 ± 0.0292` |
| `XLMR` | `SB` | `dft` | `10%` | `3` | `V3-VSMEC-strict/sum` | `0.7759 ± 0.0143` | `0.7939 ± 0.0122` | `0.7700 ± 0.0280` |
| `XLMR` | `SB` | `dft` | `10%` | `3` | `V7-VSMEC/none` | `0.3453 ± 0.0420` | `0.4580 ± 0.0248` | `0.4846 ± 0.0186` |
| `XLMR` | `SB` | `dft` | `100%` | `3` | `V3-VSMEC/argmax` | `0.7320 ± 0.0019` | `0.7535 ± 0.0021` | `0.7539 ± 0.0030` |
| `XLMR` | `SB` | `dft` | `100%` | `3` | `V3-VSMEC/sum` | `0.7358 ± 0.0020` | `0.7574 ± 0.0016` | `0.7582 ± 0.0017` |
| `XLMR` | `SB` | `dft` | `100%` | `3` | `V3-VSMEC-strict/argmax` | `0.8293 ± 0.0086` | `0.8380 ± 0.0065` | `0.7940 ± 0.0115` |
| `XLMR` | `SB` | `dft` | `100%` | `3` | `V3-VSMEC-strict/sum` | `0.8328 ± 0.0064` | `0.8420 ± 0.0042` | `0.8004 ± 0.0050` |
| `XLMR` | `SB` | `dft` | `100%` | `3` | `V7-VSMEC/none` | `0.6139 ± 0.0030` | `0.6410 ± 0.0007` | `0.6426 ± 0.0008` |
| `XLMR` | `SB` | `seq` | `10%` | `3` | `V3-VSMEC/argmax` | `0.3597 ± 0.1810` | `0.3641 ± 0.1984` | `0.4066 ± 0.1328` |
| `XLMR` | `SB` | `seq` | `10%` | `3` | `V3-VSMEC/sum` | `0.3640 ± 0.1261` | `0.4270 ± 0.1004` | `0.5063 ± 0.0500` |
| `XLMR` | `SB` | `seq` | `10%` | `3` | `V3-VSMEC-strict/argmax` | `0.4750 ± 0.1816` | `0.4549 ± 0.2152` | `0.4632 ± 0.1185` |
| `XLMR` | `SB` | `seq` | `10%` | `3` | `V3-VSMEC-strict/sum` | `0.5635 ± 0.1552` | `0.6098 ± 0.1171` | `0.6407 ± 0.0784` |
| `XLMR` | `SB` | `seq` | `10%` | `3` | `V7-VSMEC/none` | `0.1993 ± 0.1105` | `0.2757 ± 0.1272` | `0.3391 ± 0.0762` |
| `XLMR` | `SB` | `zs` | `100%` | `3` | `V3-VSMEC/none` | `0.5700 ± 0.0112` | `0.6086 ± 0.0090` | `0.6204 ± 0.0060` |
| `XLMR` | `SB` | `zs` | `100%` | `3` | `V3-VSMEC-strict/none` | `0.6718 ± 0.0134` | `0.7109 ± 0.0095` | `0.6578 ± 0.0050` |

## 2. Đánh đổi Hiệu năng – Chi phí trên cùng GPU chuẩn

| Backbone | Chiều | Phương pháp | `Macro-F1` | Total Params | Trainable | Train GPU-h | Infer Prec | Latency b=1 (ms) | Throughput (s/s) | GPU-h/1k |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `Qwen/Qwen2.5-7B-Instruct` | `SA` | `llm-few_shot` | `0.6479` | `7,615,616,512` | `0` | `0.0000` | `bf16` | `77.56` | `23.0` | `0.0121` |
| `Qwen/Qwen2.5-7B-Instruct` | `SA` | `llm-zero_shot` | `0.6346` | `7,615,616,512` | `0` | `0.0000` | `bf16` | `64.97` | `70.7` | `0.0039` |
| `ViSoBERT` | `SA` | `c0` | `0.7103` | `97,568,259` | `97,568,259` | `0.0186` | `fp32` | `10.00` | `2378.6` | `0.0001` |
| `ViSoBERT` | `SA` | `dft` | `0.7080` | `97,568,259` | `97,568,259` | `0.0258` | `fp32` | `10.00` | `2378.6` | `0.0001` |
| `ViSoBERT` | `SA` | `seq` | `0.6338` | `97,568,259` | `97,568,259` | `0.0261` | `fp32` | `10.00` | `2378.6` | `0.0001` |
| `XLMR` | `SA` | `dft` | `0.6970` | `278,045,955` | `278,045,955` | `0.0508` | `fp32` | `7.73` | `2275.2` | `0.0001` |
| `XLMR` | `SA` | `seq` | `0.6823` | `278,045,955` | `278,045,955` | `0.0668` | `fp32` | `7.73` | `2275.2` | `0.0001` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-few_shot` | `0.5000` | `7,615,616,512` | `0` | `0.0000` | `bf16` | `116.66` | `21.3` | `0.0130` |
| `Qwen/Qwen2.5-7B-Instruct` | `SB` | `llm-zero_shot` | `0.4709` | `7,615,616,512` | `0` | `0.0000` | `bf16` | `101.69` | `40.2` | `0.0069` |
| `ViSoBERT` | `SB` | `c0` | `0.4981` | `97,571,335` | `97,571,335` | `0.0056` | `fp32` | `7.66` | `3015.0` | `0.0001` |
| `ViSoBERT` | `SB` | `dft` | `0.5050` | `97,571,335` | `97,571,335` | `0.0122` | `fp32` | `7.66` | `3015.0` | `0.0001` |
| `ViSoBERT` | `SB` | `seq` | `0.5137` | `97,571,335` | `97,571,335` | `0.0093` | `fp32` | `7.66` | `3015.0` | `0.0001` |
| `XLMR` | `SB` | `dft` | `0.3453` | `278,049,031` | `278,049,031` | `0.0449` | `fp32` | `7.66` | `2802.8` | `0.0001` |
| `XLMR` | `SB` | `seq` | `0.1993` | `278,049,031` | `278,049,031` | `0.0357` | `fp32` | `7.66` | `2802.8` | `0.0001` |

## 3. Ghi chú kiểm định & Quy tắc xuất liệu

- Bảng F1 từng lớp: góc nhìn `V3-VSMEC-strict` chỉ xuất 2 lớp `negative` và `positive` theo đúng `AGENTS.md`.
- Bảng so sánh thăm dò: dùng `paired_gain` (`boot=10000, boot_seed=0`), toàn bộ dòng gắn `primary=False, exploratory=True`.
