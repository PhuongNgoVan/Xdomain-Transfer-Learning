# Results

- [token_stats.csv](token_stats.csv): Thống kê độ dài token.
- `polarity/`: Kết quả đánh giá độ đồng thuận cực tính (Cohen's Kappa) cho `Surprise` và `Other` ([polarity/polarity_files_hash.json](polarity/polarity_files_hash.json)).
- `phase2/`: Kết quả chạy thực nghiệm lưu cục bộ theo từng đợt khớp với `notebooks/`:
  - `01_gpu_smoke_test/`
  - `02_visobert_lr_sweep_10pct/`
  - `03_visobert_core_transfer_10pct/`
  - `04_visobert_scaling_25_50pct/`
  - `05_visobert_llrd_lora_and_sa100/`
  - `06_visobert_anchor_100pct/`
  - `07_xlmr_and_qwen_10pct/`
  - `08_visobert_vsfc_source_10pct/`

Mỗi đợt chạy trong `phase2/` gồm `phase2_runs.csv`, `tables/*.csv`, `runs/<run_id>/` và `work/<run_id>/provenance.json`.
