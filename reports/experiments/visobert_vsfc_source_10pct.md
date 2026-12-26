# Thực nghiệm Mở rộng Miền nguồn UIT-VSFC mức 10% (`11_visobert_vsfc_source_10pct`, `phase2-vsfc-ext-v1`)

- **Pha 1 (`ViSoBERT` trên `UIT-VSFC` 100% test, n=5 seeds):** Macro-F1 = `0.8168` (SD `0.0064`), Accuracy = `0.9272`.
- **Chế độ kiểm định:** Toàn bộ chênh lệch là **thăm dò** (`primary=False`, `exploratory=True`, `p_holm=NaN`, Bootstrap ghép cặp `10.000` mẫu).

## Hiệu năng tại mức 10% (`Mean ± SD`, 5 seeds)

- `neuesc` / `DFT (Target 10%)` (`V3-NEU`, `none`): Macro-F1 = `0.7080 ± 0.0046` | Acc = `0.7924`
- `neuesc` / `Seq (Source: UIT-VSMEC)` (`V3-NEU`, `none`): Macro-F1 = `0.6338 ± 0.0140` | Acc = `0.7467`
- `neuesc` / `Seq (Source: UIT-VSFC)` (`V3-NEU`, `none`): Macro-F1 = `0.7135 ± 0.0057` | Acc = `0.7953`
- `vsmec` / `DFT (Target 10%)` (`V7-VSMEC`, `none`): Macro-F1 = `0.5050 ± 0.0216` | Acc = `0.5798`
- `vsmec` / `Seq (Source: NEU-ESC)` (`V7-VSMEC`, `none`): Macro-F1 = `0.5137 ± 0.0179` | Acc = `0.5948`
- `vsmec` / `Seq (Source: UIT-VSFC)` (`V7-VSMEC`, `none`): Macro-F1 = `0.5185 ± 0.0321` | Acc = `0.5835`
- `vsmec` / `DFT (Target 10%)` (`V5-VSMEC`, `none`): Macro-F1 = `0.5512 ± 0.0127` | Acc = `0.5798`
- `vsmec` / `Seq (Source: NEU-ESC)` (`V5-VSMEC`, `none`): Macro-F1 = `0.5793 ± 0.0134` | Acc = `0.5948`
- `vsmec` / `Seq (Source: UIT-VSFC)` (`V5-VSMEC`, `none`): Macro-F1 = `0.5689 ± 0.0097` | Acc = `0.5835`
- `vsmec` / `DFT (Target 10%)` (`V3-VSMEC-strict`, `sum`): Macro-F1 = `0.8079 ± 0.0103` | Acc = `0.7833`
- `vsmec` / `Seq (Source: NEU-ESC)` (`V3-VSMEC-strict`, `sum`): Macro-F1 = `0.8285 ± 0.0176` | Acc = `0.8046`
- `vsmec` / `Seq (Source: UIT-VSFC)` (`V3-VSMEC-strict`, `sum`): Macro-F1 = `0.8016 ± 0.0084` | Acc = `0.7719`

## Chênh lệch ghép cặp thăm dò (95% Bootstrap CI)

- `SC` `seq_vsfc_minus_dft` (`V3-NEU/none`): `+0.0055` [-0.0030, +0.0136] (`p_boot=0.1864`, exploratory)
- `SC` `seq_vsfc_minus_seq_old` (`V3-NEU/none`): `+0.0798` [+0.0658, +0.0942] (`p_boot=0.0002`, exploratory)
- `SD` `seq_vsfc_minus_dft` (`V7-VSMEC/none`): `+0.0135` [-0.0158, +0.0433] (`p_boot=0.3564`, exploratory)
- `SD` `seq_vsfc_minus_seq_old` (`V7-VSMEC/none`): `+0.0047` [-0.0379, +0.0443] (`p_boot=0.8145`, exploratory)
- `SD` `seq_vsfc_minus_dft` (`V5-VSMEC/none`): `+0.0177` [-0.0070, +0.0436] (`p_boot=0.1640`, exploratory)
- `SD` `seq_vsfc_minus_seq_old` (`V5-VSMEC/none`): `-0.0104` [-0.0421, +0.0207] (`p_boot=0.4914`, exploratory)
- `SD` `seq_vsfc_minus_dft` (`V3-VSMEC/sum`): `-0.0136` [-0.0429, +0.0115] (`p_boot=0.3100`, exploratory)
- `SD` `seq_vsfc_minus_seq_old` (`V3-VSMEC/sum`): `-0.0324` [-0.0711, +0.0053] (`p_boot=0.0894`, exploratory)
- `SD` `seq_vsfc_minus_dft` (`V3-VSMEC-strict/sum`): `-0.0063` [-0.0253, +0.0119] (`p_boot=0.5129`, exploratory)
- `SD` `seq_vsfc_minus_seq_old` (`V3-VSMEC-strict/sum`): `-0.0269` [-0.0562, +0.0026] (`p_boot=0.0724`, exploratory)
