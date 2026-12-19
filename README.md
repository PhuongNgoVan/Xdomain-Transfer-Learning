# vi-emo2sent

Nghiên cứu chuyển giao liên miền hai chiều giữa **UIT-VSMEC** (7 lớp cảm xúc) và **NEU-ESC** (3 lớp cực tính):
- **Giai đoạn 1**: Baseline nội miền, suy luận Zero-shot ([configs/zs.yaml](configs/zs.yaml)) và chuyển giao tuần tự ở mức 100% dữ liệu ([configs/seq.yaml](configs/seq.yaml)).
- **Giai đoạn 2**: Chuyển giao theo mức tài nguyên dữ liệu đích (`10%`, `25%`, `50%`, `100%`) giữa `DFT`, đối chứng `C0`, `Seq`, chuyển giao có kiểm soát (`LLRD`, `LoRA`), đối chiếu với `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` ([configs/phase2.yaml](configs/phase2.yaml)), cùng mở rộng miền nguồn `UIT-VSFC` ([configs/phase2_vsfc_ext.yaml](configs/phase2_vsfc_ext.yaml)).

## Cấu trúc thư mục

- `configs/`: Cấu hình thực nghiệm (YAML).
- `data/`: Dữ liệu đã làm sạch (`clean/`, `vsfc_source/`), tập chia cố định (`splits/`), tập con phân tầng (`subsets_phase2/`) và ma trận cực tính (`wtrans/`).
- `src/`: Mã nguồn chính (`common`, `data`, `eval`, `plm`, `zs`, `seq`, `stats`, `phase2`, `vsfc_ext`).
- `scripts/`: Script kiểm định dữ liệu, chuẩn bị dữ liệu và xuất bảng kết quả.
- `notebooks/`: Google Colab notebook chạy thực nghiệm theo thứ tự `01` → `07` cùng notebook đối chiếu `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` (`phase2_task11_*`).
- `reports/`: Báo cáo kiểm định dữ liệu, phân tích thực nghiệm (`step2/`, `phase2/`) và bảng kết quả từng seed (`phase2/tables/`).
- `results/`: Thống kê token, kiểm định cực tính (`polarity/`) và thư mục lưu kết quả chạy (`phase2/`).
- `docs/`: Giao thức ánh xạ nhãn ([docs/label_mapping_protocol.md](docs/label_mapping_protocol.md)), lấy mẫu ([docs/data_sampling_protocol.md](docs/data_sampling_protocol.md)), hướng dẫn tái lập ([docs/reproducibility_guide.md](docs/reproducibility_guide.md)) và tài liệu kỹ thuật.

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
python -m src.phase2.cli --help
```

- CLI huấn luyện và đánh giá Giai đoạn 2: `python -m src.phase2.cli --config configs/phase2.yaml ...`
- Các bước chạy trên GPU Colab nằm trong [notebooks/](notebooks/) và báo cáo kết quả tổng hợp tại [reports/phase2/](reports/phase2/).
