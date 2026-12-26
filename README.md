# vi-emo2sent

Nghiên cứu chuyển giao liên miền hai chiều giữa **UIT-VSMEC** (7 lớp cảm xúc) và **NEU-ESC** (3 lớp cực tính), cùng mở rộng miền nguồn **UIT-VSFC**:
- **Suy luận Zero-shot & Chuyển giao tuần tự toàn phần**: Đánh giá Zero-shot qua ánh xạ cực tính ([configs/zs.yaml](configs/zs.yaml)) và chuyển giao tuần tự mức 100% ([configs/seq.yaml](configs/seq.yaml)).
- **Chuyển giao có kiểm soát theo mức tài nguyên dữ liệu đích**: So sánh `DFT`, đối chứng `C0`, `Seq` ở các mức `10%`, `25%`, `50%`, `100%`, kiểm soát cập nhật trọng số (`LLRD`, `LoRA`), đối chiếu với `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` ([configs/transfer.yaml](configs/transfer.yaml)), cùng thực nghiệm miền nguồn `UIT-VSFC` ([configs/vsfc_source_transfer.yaml](configs/vsfc_source_transfer.yaml)).

## Cấu trúc thư mục

- `configs/`: Cấu hình thực nghiệm và kiểm định dữ liệu (YAML).
- `data/`: Dữ liệu đã làm sạch (`clean/`, `vsfc_source/`), tập chia cố định (`splits/`) và tập con phân tầng lồng nhau (`stratified_subsets/`).
- `src/`: Mã nguồn chính (`common`, `data`, `eval`, `plm`, `zs`, `seq`, `stats`, `transfer`, `vsfc_ext`).
- `scripts/`: Script kiểm định dữ liệu, tạo tập con phân tầng và xuất bảng kết quả.
- `notebooks/`: Google Colab notebook chạy từng thực nghiệm trên GPU ([notebooks/README.md](notebooks/README.md)).
- `reports/`: Báo cáo kiểm định dữ liệu (`audits/`), báo cáo thực nghiệm (`experiments/`, `multilingual_and_llm/`) và bảng kết quả từng seed (`tables/`).
- `results/`: Thống kê độ dài token (`token_stats.csv`) và lưu trữ chi tiết từng lượt chạy thực nghiệm (`phase2/`).
- `docs/`: Giao thức ánh xạ nhãn ([docs/label_mapping_protocol.md](docs/label_mapping_protocol.md)), lấy mẫu ([docs/data_sampling_protocol.md](docs/data_sampling_protocol.md)), hướng dẫn tái lập ([docs/reproducibility_guide.md](docs/reproducibility_guide.md)) và quy tắc đánh giá.

## Cài đặt môi trường

Yêu cầu Python 3.10+. Khuyến nghị dùng môi trường ảo `.venv`:

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Kiểm chứng & Chạy thực nghiệm

```bash
python -m compileall -q src scripts
python -m src.transfer.cli --help
```

- CLI huấn luyện và đánh giá chuyển giao theo mức tài nguyên: `python -m src.transfer.cli --config configs/transfer.yaml ...`
- Các notebook chạy trên GPU Colab xem tại [notebooks/](notebooks/) và báo cáo kết quả tổng hợp tại [reports/](reports/).
