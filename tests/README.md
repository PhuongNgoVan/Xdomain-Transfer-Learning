# Tests

Chạy toàn bộ kiểm thử trên CPU:

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q
```

Các tệp kiểm thử:
- [test_phase2_subsets.py](test_phase2_subsets.py): Tập con phân tầng lồng nhau `5%–50%` và `MANIFEST.json`.
- [test_phase2_protocol_stats.py](test_phase2_protocol_stats.py): Giao thức `configs/phase2.yaml`, `V5-VSMEC`, Holm `m = 2` và tỉ số SD.
- [test_phase2_training_pipeline.py](test_phase2_training_pipeline.py): Pipeline `DFT`, `C0`, `Seq`, `resume` và `SKIP`.
- [test_phase2_llrd_lora.py](test_phase2_llrd_lora.py): `LLRD`, `LoRA`, chọn siêu tham số `selection_p2_hparams.json` và CLI.
- [test_phase2_anchor100_notebook.py](test_phase2_anchor100_notebook.py): Kiểm tra cấu trúc và mã phân tích của notebook mốc 100%.
- [test_phase2_vsfc_ext.py](test_phase2_vsfc_ext.py): Kiểm tra dữ liệu nguồn `UIT-VSFC`, pipeline `SC/SD` và notebook `07`.
- `test_zs_*.py`, [test_seq_core.py](test_seq_core.py), [test_step2_data_ready.py](test_step2_data_ready.py), [test_vsmec_strict_rule.py](test_vsmec_strict_rule.py), [test_model_ckpt.py](test_model_ckpt.py): Kiểm thử Giai đoạn 1 và các quy tắc nền tảng.
