# vi-emo2sent

Nghiên cứu chuyển giao liên miền hai chiều giữa **UIT-VSMEC** (7 lớp cảm xúc) và **NEU-ESC** (3 lớp cực tính):
- **Giai đoạn 1**: Baseline nội miền, suy luận Zero-shot ([configs/zs.yaml](configs/zs.yaml)) và chuyển giao tuần tự ở mức 100% dữ liệu ([configs/seq.yaml](configs/seq.yaml)).
- **Giai đoạn 2**: Chuyển giao theo mức tài nguyên dữ liệu đích (`10%`, `25%`, `50%`, `100%`) giữa `DFT`, đối chứng `C0`, `Seq`, chuyển giao có kiểm soát (`LLRD`, `LoRA`), cùng đối chiếu với `XLM-RoBERTa-base` và `Qwen2.5-7B-Instruct` ([configs/phase2.yaml](configs/phase2.yaml)).

## Cấu trúc thư mục

- `configs/`: Cấu hình thực nghiệm (YAML).
- `data/`: Dữ liệu đã làm sạch (`clean/`), tập chia cố định (`splits/`), tập con phân tầng (`subsets_phase2/`) và ma trận cực tính (`wtrans/`).
- `src/`: Mã nguồn chính (`common`, `data`, `eval`, `plm`, `zs`, `seq`, `stats`, `phase2`).
- `scripts/`: Script kiểm định dữ liệu và tạo tập con phân tầng.
- `notebooks/`: Google Colab notebook chạy thực nghiệm theo thứ tự `01` → `06`.
- `reports/`: Báo cáo kiểm định dữ liệu và kết quả phân tích (`step2/`, `phase2/`).
- `results/`: Thống kê token, kiểm định cực tính (`polarity/`) và thư mục lưu kết quả chạy (`phase2/`).
- `docs/`: Quy tắc nhãn, định nghĩa độ đo, kế hoạch nghiên cứu (`plans/`) và hướng dẫn kỹ thuật (`guides/`).
- `tests/`: Bộ kiểm thử đơn vị và tích hợp trên CPU.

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

## Kiểm thử & Chạy thực nghiệm

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q
```

- CLI huấn luyện và đánh giá Giai đoạn 2: `python -m src.phase2.cli --config configs/phase2.yaml ...`
- Các bước chạy trên GPU Colab nằm trong [notebooks/](notebooks/) và báo cáo kết quả tổng hợp tại [reports/phase2/](reports/phase2/).
