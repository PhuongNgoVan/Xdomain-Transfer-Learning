# Notebooks

Các notebook chạy thực nghiệm Giai đoạn 2 trên Google Colab theo thứ tự:

1. [01_gpu_smoke_test_colab.ipynb](01_gpu_smoke_test_colab.ipynb): Kiểm tra môi trường GPU, lưu/nạp checkpoint, `resume` và `SKIP`.
2. [02_visobert_lr_sweep_10pct_colab.ipynb](02_visobert_lr_sweep_10pct_colab.ipynb): Dò `learning rate` trên tập validation 10% (`seed 0`), xuất `selection_p1_lr.json`.
3. [03_visobert_core_transfer_10pct_colab.ipynb](03_visobert_core_transfer_10pct_colab.ipynb): Chạy `DFT`, `C0`, `Seq` ở mức 10% (26 lượt).
4. [04_visobert_scaling_25_50pct_colab.ipynb](04_visobert_scaling_25_50pct_colab.ipynb): Chạy `DFT`, `C0`, `Seq` ở mức 25% và 50% (52 lượt).
5. [05_visobert_llrd_lora_and_sa100_colab.ipynb](05_visobert_llrd_lora_and_sa100_colab.ipynb): Dò siêu tham số và chạy chính `Seq + LLRD`, `Seq + LoRA` (10% hai chiều) cùng mốc 100% chiều A.
6. [06_visobert_anchor_100pct_colab.ipynb](06_visobert_anchor_100pct_colab.ipynb): Chạy mốc 100% chiều B (`DFT`, `C0`, `Seq`) và `C0` 100% chiều A.
7. [07_visobert_vsfc_source_10pct_colab.ipynb](07_visobert_vsfc_source_10pct_colab.ipynb): Mở rộng nguồn `UIT-VSFC` (`5` lượt Pha 1 + `10` lượt Pha 2 `SC/SD` ở mức 10%).

Notebook đối chiếu bổ sung (10%):
- [phase2_task11_xlmr_colab.ipynb](phase2_task11_xlmr_colab.ipynb): Đối chiếu `XLM-RoBERTa-base` ở mức 10%.
- [phase2_task11_llm_colab.ipynb](phase2_task11_llm_colab.ipynb): Đối chiếu `Qwen2.5-7B-Instruct` zero-shot/few-shot ở mức 10%.

Khi nối lại phiên cũ trên Google Drive từ một commit trước, đặt `REPO_REF` ở Cell 02 bằng đúng commit SHA 40 ký tự lưu trong `environment/environment.json` của đợt chạy đó.
