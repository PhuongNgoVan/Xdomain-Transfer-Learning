# Reports

## Giai đoạn 2 (`reports/phase2/`)

Kiểm định dữ liệu và giao thức:
- [phase2/inventory.md](phase2/inventory.md): Kiểm kê mã nguồn và dữ liệu đầu vào.
- [phase2/data_audit.md](phase2/data_audit.md): Kiểm định dữ liệu sạch, chống trùng lặp và rò rỉ tập chia.
- [phase2/subset_audit.md](phase2/subset_audit.md): Kiểm định tập con phân tầng `5% ⊂ 10% ⊂ 25% ⊂ 50%`.
- [phase2/decisions.md](phase2/decisions.md): Giao thức thực nghiệm và kiểm định thống kê `phase2-v1`.

Thiết kế và kết quả thực nghiệm:
- [phase2/00_training_pipeline_design.md](phase2/00_training_pipeline_design.md): Thiết kế pipeline `src/phase2/`.
- [phase2/02_visobert_lr_sweep_10pct.md](phase2/02_visobert_lr_sweep_10pct.md): Dò `learning rate` trên validation mức 10%.
- [phase2/03_visobert_core_transfer_10pct.md](phase2/03_visobert_core_transfer_10pct.md): Kết quả `DFT`, `C0`, `Seq` ở mức 10%.
- [phase2/04_visobert_scaling_25_50pct.md](phase2/04_visobert_scaling_25_50pct.md): Kết quả `DFT`, `C0`, `Seq` ở mức 25% và 50%.
- [phase2/05_visobert_llrd_lora_and_sa100.md](phase2/05_visobert_llrd_lora_and_sa100.md): Kết quả `LLRD`, `LoRA` (10%) và mốc 100% chiều A.
- [phase2/07_xlmr_and_qwen_10pct.md](phase2/07_xlmr_and_qwen_10pct.md): Kết quả `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` ở mức 10%.
- [phase2/08_visobert_vsfc_source_10pct.md](phase2/08_visobert_vsfc_source_10pct.md): Kết quả mở rộng miền nguồn `UIT-VSFC` (`SC/SD`) ở mức 10%.
- [phase2/tables/per_seed_metrics_phase2.csv](phase2/tables/per_seed_metrics_phase2.csv), [phase2/tables/per_seed_cost_phase2.csv](phase2/tables/per_seed_cost_phase2.csv): Bảng tổng hợp kết quả và chi phí từng seed.
- [phase2/task11/](phase2/task11/): Báo cáo chi tiết và biểu đồ PNG của đối chiếu `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct`.

## Giai đoạn 1 (`reports/step2/`)

- [step2/readiness_report.md](step2/readiness_report.md): Kiểm định sẵn sàng dữ liệu cho Zero-shot và Sequential Transfer.

## Kiểm toán nhánh

- [branch_audit_2026-11-14/README.md](branch_audit_2026-11-14/README.md): Biên bản kiểm toán các nhánh v2 cũ.
