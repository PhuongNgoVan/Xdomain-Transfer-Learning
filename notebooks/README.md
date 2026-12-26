# Notebooks

Các Google Colab notebook chạy thực nghiệm trên GPU, được đánh số theo đúng thứ tự thực thi (`01` → `11`, gồm `08a` và `08b`).

## Thực nghiệm chính (`01` → `11`)
1. [01_gpu_smoke_check_colab.ipynb](01_gpu_smoke_check_colab.ipynb): Kiểm tra môi trường GPU, lưu/nạp checkpoint, `resume` và `SKIP`.
2. [02_zeroshot_transfer_eval_colab.ipynb](02_zeroshot_transfer_eval_colab.ipynb): Suy luận Zero-shot hai chiều (`VSMEC ↔ NEU-ESC`), đối chiếu tham chiếu nội miền và ước lượng Bootstrap 2 tầng (`10.000` mẫu).
3. [03_sequential_transfer_100pct_colab.ipynb](03_sequential_transfer_100pct_colab.ipynb): Dò LR, chạy chính chuyển giao tuần tự `SA/SB` (`5` seed), đối chứng `C0N/C0V` (`3` seed) và kiểm định Holm (`m = 4`) ở mức 100%.
4. [04_visobert_lr_sweep_10pct_colab.ipynb](04_visobert_lr_sweep_10pct_colab.ipynb): Dò `learning rate` trên tập validation 10% (`seed 0`), xuất `selection_p1_lr.json`.
5. [05_visobert_transfer_10pct_colab.ipynb](05_visobert_transfer_10pct_colab.ipynb): Chạy `DFT`, `C0`, `Seq` ở mức 10% (`26` lượt).
6. [06_visobert_transfer_25_50pct_colab.ipynb](06_visobert_transfer_25_50pct_colab.ipynb): Chạy `DFT`, `C0`, `Seq` ở mức 25% và 50% (`52` lượt).
7. [07_visobert_llrd_lora_and_transfer_100pct_colab.ipynb](07_visobert_llrd_lora_and_transfer_100pct_colab.ipynb): Dò siêu tham số và chạy chính `Seq + LLRD`, `Seq + LoRA` (10% hai chiều) cùng mốc 100% chiều A.
8. Mốc `100%` bổ sung (tách thành 2 notebook độc lập):
   - [08a_visobert_sb_100pct_colab.ipynb](08a_visobert_sb_100pct_colab.ipynb): Chạy đầy đủ mốc `100%` chiều B (`SB: NEU-ESC → UIT-VSMEC`, `13` lượt: `DFT s0..4`, `C0 s0..2`, `Seq s0..4`).
   - [08b_visobert_sa_c0_100pct_colab.ipynb](08b_visobert_sa_c0_100pct_colab.ipynb): Chạy bổ sung `C0 100%` chiều A (`SA: UIT-VSMEC → NEU-ESC`, `6` lượt: `DFT s0..2` lưu checkpoint Stage-1 + `C0 s0..2`).
9. [09_xlmr_transfer_10pct_colab.ipynb](09_xlmr_transfer_10pct_colab.ipynb): Đối chiếu mô hình đa ngôn ngữ `XLM-RoBERTa-base` ở mức 10%.
10. [10_qwen_zeroshot_fewshot_10pct_colab.ipynb](10_qwen_zeroshot_fewshot_10pct_colab.ipynb): Đối chiếu `Qwen2.5-7B-Instruct` zero-shot và few-shot ở mức 10%.
11. [11_visobert_vsfc_source_10pct_colab.ipynb](11_visobert_vsfc_source_10pct_colab.ipynb): Mở rộng miền nguồn `UIT-VSFC` (`5` lượt nguồn + `10` lượt đích `SC/SD` ở mức 10%).

## Huấn luyện checkpoint nguồn lịch sử (`notebooks/source_checkpoints/`)
Các notebook sinh 4 bộ checkpoint nguồn (`5` seed/nhóm) trên các nhánh lịch sử tương ứng, đã được **ghim cứng đúng commit SHA thực thi gốc** để bảo toàn khả năng tái lập và tránh clone nhầm commit lỗi ngày 12/11:
- [source_checkpoints/phobert_vsmec_7c_source_colab.ipynb](source_checkpoints/phobert_vsmec_7c_source_colab.ipynb) (`phobert-vsmec-7c` @ `373f42a6`)
- [source_checkpoints/visobert_vsmec_7c_source_colab.ipynb](source_checkpoints/visobert_vsmec_7c_source_colab.ipynb) (`visobert-vsmec-7c` @ `a3c1240e`)
- [source_checkpoints/phobert_neuesc_3c_source_colab.ipynb](source_checkpoints/phobert_neuesc_3c_source_colab.ipynb) (`Neu3-phobert` @ `1b85c178`)
- [source_checkpoints/visobert_neuesc_3c_source_colab.ipynb](source_checkpoints/visobert_neuesc_3c_source_colab.ipynb) (`Neu3-visobert` @ `877675e9`)

> Lưu ý: Sau khi đổi nhánh `consolidated-all` thành `main` trên GitHub, chỉ cần đổi giá trị `REPO_REF` / `BRANCH` trong các notebook chạy trên nhánh chính sang `"main"` (hoặc giữ commit SHA 40 ký tự khi cần tái lập phiên cũ).
