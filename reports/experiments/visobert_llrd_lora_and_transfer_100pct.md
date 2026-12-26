# Báo cáo Thực nghiệm `Seq+LLRD`, `Seq+LoRA` và Mốc `100% SA` (`07_visobert_llrd_lora_and_transfer_100pct`, `phase2-v1`)

- **Commit:** `2456127a533cf89bc05af5f27372c276971e62bf` | **Profile:** `colab-task06-v1` (session `20261201T081709Z`)
- **GPU / Precision:** `NVIDIA A100-SXM4-40GB` / `bf16` strict | **Python / Torch / CUDA:** `3.13.18` / `2.14.1+cu130` / `13.0`
- **Chi phí chạy (`07_visobert_llrd_lora_and_transfer_100pct`):** Sweep (`17` lượt) = `1196.57s` (`0.3324h`); Main (`40` lượt) = `9061.80s` (`2.5172h`)
- **Ghép đối chứng `05_visobert_transfer_10pct` (`10%`, GPU `NVIDIA A100-SXM4-80GB`) & `06_visobert_transfer_25_50pct` (`25–50%`):** đã ghép đầy đủ
- **Siêu tham số khóa (`selection_p2_hparams.json`):** SA/LLRD=`seq-llrd-d0.9`, SB/LLRD=`seq-llrd-d0.9`, SA/LoRA=`seq-lora-r8 (lr=0.0005, ep=15)`, SB/LoRA=`seq-lora-r16 (lr=0.0005, ep=10)`

## 1. Bảng so sánh ghép cặp (`Macro-F1` & `SD ratio`, thăm dò 5 seed trừ `P2_SA_10`/`P2_SB_10` `Holm m=2`)

| Comparison ID | Chiều | Mức % | View | Đối chứng | Ref F1 | New F1 | `Δ` (95% CI) | `SD_new / SD_ref` (95% CI) | `p_boot` |
|---|---|---:|---|---|---:|---:|---|---|---:|
| `P2_SA_10` | `SA` | `10%` | `V3-NEU` | `seq_minus_dft` | `0.7080` | `0.6338` | `-0.0743` (`[-0.0883, -0.0605]`) | `3.032` (`[0.71, 12.76]`, nan=16) | `0.00020` |
| `P2_SB_10` | `SB` | `10%` | `V7-VSMEC` | `seq_minus_dft` | `0.5050` | `0.5137` | `+0.0087` (`[-0.0238, +0.0417]`) | `0.831` (`[0.16, 4.45]`, nan=19) | `0.59114` |
| `T10_SA_10_V3NEU_LLRD_MINUS_SEQ` | `SA` | `10%` | `V3-NEU` | `llrd_minus_seq` | `0.6338` | `0.6243` | `-0.0094` (`[-0.0178, -0.0011]`) | `0.756` (`[0.23, 2.38]`, nan=16) | `0.02660` |
| `T10_SA_10_V3NEU_LORA_MINUS_SEQ` | `SA` | `10%` | `V3-NEU` | `lora_minus_seq` | `0.6338` | `0.6177` | `-0.0161` (`[-0.0275, -0.0033]`) | `0.513` (`[0.10, 2.03]`, nan=16) | `0.01560` |
| `T10_SA_10_V3NEU_LLRD_MINUS_DFT` | `SA` | `10%` | `V3-NEU` | `llrd_minus_dft` | `0.7080` | `0.6243` | `-0.0837` (`[-0.0961, -0.0709]`) | `2.291` (`[0.44, 10.60]`, nan=16) | `0.00020` |
| `T10_SA_10_V3NEU_LORA_MINUS_DFT` | `SA` | `10%` | `V3-NEU` | `lora_minus_dft` | `0.7080` | `0.6177` | `-0.0904` (`[-0.1041, -0.0773]`) | `1.554` (`[0.23, 9.19]`, nan=16) | `0.00020` |
| `T10_SB_10_V7VSMEC_LLRD_MINUS_SEQ` | `SB` | `10%` | `V7-VSMEC` | `llrd_minus_seq` | `0.5137` | `0.5178` | `+0.0040` (`[-0.0261, +0.0286]`) | `1.327` (`[0.26, 6.04]`, nan=19) | `0.72793` |
| `T10_SB_10_V7VSMEC_LORA_MINUS_SEQ` | `SB` | `10%` | `V7-VSMEC` | `lora_minus_seq` | `0.5137` | `0.4982` | `-0.0155` (`[-0.0403, +0.0103]`) | `1.176` (`[0.25, 5.75]`, nan=19) | `0.22238` |
| `T10_SB_10_V7VSMEC_LLRD_MINUS_DFT` | `SB` | `10%` | `V7-VSMEC` | `llrd_minus_dft` | `0.5050` | `0.5178` | `+0.0128` (`[-0.0274, +0.0527]`) | `1.102` (`[0.20, 6.11]`, nan=19) | `0.52915` |
| `T10_SB_10_V7VSMEC_LORA_MINUS_DFT` | `SB` | `10%` | `V7-VSMEC` | `lora_minus_dft` | `0.5050` | `0.4982` | `-0.0067` (`[-0.0368, +0.0239]`) | `0.977` (`[0.22, 4.54]`, nan=19) | `0.67333` |
| `T10_SB_10_V5VSMEC_LLRD_MINUS_SEQ` | `SB` | `10%` | `V5-VSMEC` | `llrd_minus_seq` | `0.5793` | `0.5861` | `+0.0068` (`[-0.0169, +0.0282]`) | `1.238` (`[0.20, 5.20]`, nan=19) | `0.53535` |
| `T10_SB_10_V5VSMEC_LORA_MINUS_SEQ` | `SB` | `10%` | `V5-VSMEC` | `lora_minus_seq` | `0.5793` | `0.5758` | `-0.0035` (`[-0.0335, +0.0283]`) | `1.849` (`[0.29, 7.88]`, nan=19) | `0.79832` |
| `T10_SB_10_V5VSMEC_LLRD_MINUS_DFT` | `SB` | `10%` | `V5-VSMEC` | `llrd_minus_dft` | `0.5512` | `0.5861` | `+0.0349` (`[+0.0060, +0.0638]`) | `1.307` (`[0.19, 6.34]`, nan=19) | `0.01720` |
| `T10_SB_10_V5VSMEC_LORA_MINUS_DFT` | `SB` | `10%` | `V5-VSMEC` | `lora_minus_dft` | `0.5512` | `0.5758` | `+0.0246` (`[-0.0078, +0.0567]`) | `1.952` (`[0.30, 9.05]`, nan=19) | `0.13239` |
| `T10_SB_10_V3VSMECstrict_LLRD_MINUS_SEQ` | `SB` | `10%` | `V3-VSMEC-strict` | `llrd_minus_seq` | `0.8285` | `0.8253` | `-0.0032` (`[-0.0175, +0.0136]`) | `0.381` (`[0.11, 1.89]`, nan=16) | `0.66393` |
| `T10_SB_10_V3VSMECstrict_LORA_MINUS_SEQ` | `SB` | `10%` | `V3-VSMEC-strict` | `lora_minus_seq` | `0.8285` | `0.8302` | `+0.0017` (`[-0.0183, +0.0203]`) | `0.499` (`[0.12, 2.91]`, nan=16) | `0.84052` |
| `T10_SB_10_V3VSMECstrict_LLRD_MINUS_DFT` | `SB` | `10%` | `V3-VSMEC-strict` | `llrd_minus_dft` | `0.8079` | `0.8253` | `+0.0175` (`[-0.0062, +0.0410]`) | `0.653` (`[0.12, 4.26]`, nan=16) | `0.13939` |
| `T10_SB_10_V3VSMECstrict_LORA_MINUS_DFT` | `SB` | `10%` | `V3-VSMEC-strict` | `lora_minus_dft` | `0.8079` | `0.8302` | `+0.0224` (`[-0.0035, +0.0472]`) | `0.854` (`[0.14, 5.55]`, nan=16) | `0.08639` |
| `EXP_SA_25_SEQ_MINUS_DFT` | `SA` | `25%` | `V3-NEU` | `seq_minus_dft` | `0.7267` | `0.6609` | `-0.0658` (`[-0.0779, -0.0540]`) | `1.764` (`[0.40, 8.47]`, nan=16) | `0.00020` |
| `EXP_SB_25_SEQ_MINUS_DFT` | `SB` | `25%` | `V7-VSMEC` | `seq_minus_dft` | `0.5864` | `0.5882` | `+0.0019` (`[-0.0261, +0.0289]`) | `0.773` (`[0.16, 3.79]`, nan=19) | `0.89391` |
| `EXP_SA_50_SEQ_MINUS_DFT` | `SA` | `50%` | `V3-NEU` | `seq_minus_dft` | `0.7393` | `0.6864` | `-0.0529` (`[-0.0654, -0.0394]`) | `1.750` (`[0.27, 7.47]`, nan=16) | `0.00020` |
| `EXP_SB_50_SEQ_MINUS_DFT` | `SB` | `50%` | `V7-VSMEC` | `seq_minus_dft` | `0.6019` | `0.6125` | `+0.0105` (`[-0.0158, +0.0370]`) | `1.106` (`[0.20, 6.52]`, nan=19) | `0.41816` |
| `T10_SA_100_SEQ_MINUS_DFT` | `SA` | `100%` | `V3-NEU` | `seq_minus_dft` | `0.7574` | `0.7084` | `-0.0489` (`[-0.0614, -0.0361]`) | `1.663` (`[0.30, 7.64]`, nan=16) | `0.00020` |
| `T10_SA_100_LLRD_MINUS_SEQ` | `SA` | `100%` | `V3-NEU` | `llrd_minus_seq` | `0.7084` | `0.7024` | `-0.0060` (`[-0.0140, +0.0019]`) | `0.856` (`[0.17, 4.30]`, nan=16) | `0.12839` |
| `T10_SA_100_LORA_MINUS_SEQ` | `SA` | `100%` | `V3-NEU` | `lora_minus_seq` | `0.7084` | `0.7009` | `-0.0075` (`[-0.0180, +0.0019]`) | `0.639` (`[0.13, 3.82]`, nan=16) | `0.11919` |
| `T10_SA_100_LLRD_MINUS_DFT` | `SA` | `100%` | `V3-NEU` | `llrd_minus_dft` | `0.7574` | `0.7024` | `-0.0549` (`[-0.0670, -0.0431]`) | `1.425` (`[0.23, 7.26]`, nan=16) | `0.00020` |
| `T10_SA_100_LORA_MINUS_DFT` | `SA` | `100%` | `V3-NEU` | `lora_minus_dft` | `0.7574` | `0.7009` | `-0.0565` (`[-0.0675, -0.0454]`) | `1.063` (`[0.18, 6.32]`, nan=16) | `0.00020` |

## 2. Lưu ý diễn giải khoa học bắt buộc
- Mọi phân tích tỷ số SD trên `5` seed và mọi đối chứng của `LLRD`/`LoRA` đều mang nhãn **thăm dò (`exploratory`)**; gia đình xác nhận chính giữ nguyên `Holm m=2` trên `P2_SA_10` và `P2_SB_10`.
- Không khẳng định LLRD hay LoRA "giảm forgetting" khi chưa đo hiệu năng giữ lại trên miền nguồn.
- Không có nhánh đối chứng `DFT+LLRD` và `DFT+LoRA` trong phạm vi này nên chưa tách riêng lợi ích điều chuẩn thuần túy khỏi lợi ích bảo toàn tri thức nguồn.
