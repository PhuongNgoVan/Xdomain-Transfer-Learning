# Reports

## Kiểm định dữ liệu & mã nguồn (`reports/audits/`)
- [audits/data_readiness_report.md](audits/data_readiness_report.md): Kiểm định tính sẵn sàng dữ liệu, chống trùng lặp nội bộ và rò rỉ chéo tập chia.
- [audits/resource_inventory.md](audits/resource_inventory.md): Kiểm kê mã nguồn, cấu hình và dữ liệu đầu vào.
- [audits/data_clean_audit.md](audits/data_clean_audit.md): Kiểm định mã băm dữ liệu sạch ([audits/clean_manifest_audit.json](audits/clean_manifest_audit.json)) và quy trình tiền xử lý.
- [audits/stratified_subsets_audit.md](audits/stratified_subsets_audit.md): Kiểm định các tập con phân tầng lồng nhau `5% ⊂ 10% ⊂ 25% ⊂ 50%` ([audits/vsmec_5pct_class_counts.csv](audits/vsmec_5pct_class_counts.csv)).
- [audits/legacy_branch_audit/README.md](audits/legacy_branch_audit/README.md): Biên bản kiểm toán các nhánh thử nghiệm cũ.

## Báo cáo thực nghiệm (`reports/experiments/`)
- [experiments/protocol_decisions.md](experiments/protocol_decisions.md): Giao thức thực nghiệm và kiểm định thống kê đã chốt.
- [experiments/training_pipeline_architecture.md](experiments/training_pipeline_architecture.md): Thiết kế kiến trúc pipeline huấn luyện `src/transfer/`.
- [experiments/visobert_lr_sweep_10pct.md](experiments/visobert_lr_sweep_10pct.md): Kết quả dò `learning rate` trên validation mức 10%.
- [experiments/visobert_transfer_10pct.md](experiments/visobert_transfer_10pct.md): Kết quả `DFT`, `C0`, `Seq` ở mức 10%.
- [experiments/visobert_transfer_25_50pct.md](experiments/visobert_transfer_25_50pct.md): Kết quả `DFT`, `C0`, `Seq` ở mức 25% và 50%.
- [experiments/visobert_llrd_lora_and_transfer_100pct.md](experiments/visobert_llrd_lora_and_transfer_100pct.md): Kết quả `LLRD`, `LoRA` (10%) và mốc 100% chiều A.
- [experiments/xlmr_and_qwen_10pct_summary.md](experiments/xlmr_and_qwen_10pct_summary.md): Tổng hợp đối chiếu `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` ở mức 10%.
- [experiments/visobert_vsfc_source_10pct.md](experiments/visobert_vsfc_source_10pct.md): Kết quả mở rộng miền nguồn `UIT-VSFC` (`SC/SD`) ở mức 10%.

## Báo cáo chi tiết & biểu đồ XLM-R / Qwen (`reports/multilingual_and_llm/`)
- [multilingual_and_llm/xlmr_transfer_10pct_report.md](multilingual_and_llm/xlmr_transfer_10pct_report.md): Báo cáo chi tiết `XLM-RoBERTa-base` ở mức 10%.
- [multilingual_and_llm/qwen_zeroshot_fewshot_10pct_report.md](multilingual_and_llm/qwen_zeroshot_fewshot_10pct_report.md): Báo cáo chi tiết `Qwen2.5-7B-Instruct` ở mức 10%.
- [multilingual_and_llm/xlmr_vs_qwen_comparison_10pct.md](multilingual_and_llm/xlmr_vs_qwen_comparison_10pct.md): Đối chiếu tổng hợp hiệu năng – chi phí cùng các biểu đồ PNG đi kèm.

## Bảng số liệu tổng hợp từng seed (`reports/tables/`)
- [tables/per_seed_metrics.csv](tables/per_seed_metrics.csv): Bảng kết quả từng `run_id` / `seed` trên mọi góc nhìn nhãn (`688` dòng).
- [tables/per_seed_cost.csv](tables/per_seed_cost.csv): Bảng tham số huấn luyện, VRAM đỉnh, thời gian và GPU-giờ của từng lượt chạy (`158` lượt).
