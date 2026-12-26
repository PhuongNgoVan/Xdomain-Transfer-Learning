# Hướng dẫn Tái lập & Công bố Kết quả (`reproducibility_guide.md`)

Tài liệu đối chiếu các trục đóng góp khoa học của nghiên cứu với cấu hình thực thi, mã nguồn đánh giá, notebook GPU và tệp kết quả chi tiết từng seed trên repository.

## 1. Bốn trục đóng góp khoa học

1. **Hiệu quả chuyển giao khi dữ liệu đích hạn chế (`10% → 25% → 50% → 100%`):** So sánh có kiểm soát giữa tinh chỉnh trực tiếp (`DFT`), đối chứng hai pha cùng miền (`C0`) và chuyển giao tuần tự (`Seq`), xác định chính xác vùng tài nguyên và chiều chuyển giao mang lại lợi ích hoặc chịu suy giảm hiệu năng.
2. **Sự phụ thuộc của chuyển giao âm vào corpus nguồn, không gian nhãn và backbone:** Đối chiếu hai chiều chính `UIT-VSMEC ↔ NEU-ESC`, phân tích độ nhạy đa góc nhìn (`V7`, `V5`, `V3`, `V3-noSurprise`, `V3-VSMEC-strict`, `V3-NEU-noToxic`), so sánh giữa mô hình đơn ngữ mạng xã hội (`ViSoBERT`) với mô hình đa ngôn ngữ (`XLM-RoBERTa-base`), và kiểm chứng bổ sung với miền nguồn `UIT-VSFC` (`SC/SD` ở `10%`).
3. **Đánh đổi giữa hiệu năng phân loại, độ ổn định qua các seed và chi phí tính toán:** Đánh giá cơ chế điều chỉnh tốc độ học phân tầng (`LLRD`), tinh chỉnh tham số nhẹ (`LoRA`) về điểm số và tỷ số độ lệch chuẩn (`SD ratio`), đồng thời đối chiếu `Macro-F1 (95% CI)`, tham số huấn luyện, VRAM đỉnh, GPU-giờ, độ trễ `batch=1` và thông lượng giữa encoder và `Qwen2.5-7B-Instruct`.
4. **Khai thác và tái sử dụng tài nguyên tiếng Việt hiện có:** Chuẩn hóa bộ giao thức tiền xử lý công bằng theo kiến trúc, ánh xạ nhãn minh bạch, tập con phân tầng cố định, kiểm định Bootstrap ghép cặp và công khai đầy đủ kết quả từng seed.

## 2. Bản đồ tài nguyên tái lập trên GitHub

| Thành phần | Vị trí trong repository | Nội dung |
| :--- | :--- | :--- |
| **Giao thức & cấu hình** | [configs/transfer.yaml](../configs/transfer.yaml), [configs/vsfc_source_transfer.yaml](../configs/vsfc_source_transfer.yaml), [configs/stratified_subsets.yaml](../configs/stratified_subsets.yaml) | Siêu tham số, lưới sweep, luật chọn validation, kiểm định Bootstrap & Holm `m = 2` |
| **Dữ liệu & tập con ID** | `data/clean/`, `data/stratified_subsets/`, `data/vsfc_source/` | Tập sạch, 40 tệp ID phân tầng `s0..4`, mã băm `MANIFEST.json` |
| **Ánh xạ nhãn & lấy mẫu** | [docs/label_mapping_protocol.md](label_mapping_protocol.md), [docs/data_sampling_protocol.md](data_sampling_protocol.md) | Quy tắc ánh xạ `V7/V5/V3/strict`, phân phối lớp, quy trình rút mẫu `10–100%` |
| **Mã nguồn huấn luyện & thống kê** | `src/transfer/`, `src/vsfc_ext/`, `src/stats/`, `src/seq/`, `src/zs/` | Trainer `DFT/C0/Seq/LLRD/LoRA`, thực nghiệm `UIT-VSFC`, Bootstrap `10.000` mẫu & Holm |
| **Notebook GPU Colab** | [notebooks/README.md](../notebooks/README.md) | Toàn bộ notebook chạy Colab có kiểm tra hash đóng băng đầu/cuối phiên |
| **Kết quả từng seed & chi phí** | [reports/tables/per_seed_metrics.csv](../reports/tables/per_seed_metrics.csv), [reports/tables/per_seed_cost.csv](../reports/tables/per_seed_cost.csv) | Kết quả từng `run_id` / `seed` theo mọi góc nhìn nhãn cùng VRAM, GPU-giờ, tham số |
| **Báo cáo kiểm định & phân tích** | [reports/README.md](../reports/README.md) | Báo cáo kiểm định (`audits/`), báo cáo thực nghiệm (`experiments/`, `multilingual_and_llm/`) và [protocol_decisions.md](../reports/experiments/protocol_decisions.md) |

## 3. Lệnh kiểm chứng nhanh sau khi clone

```bash
# 1. Kiểm tra cú pháp toàn bộ mã nguồn và script
.venv/Scripts/python.exe -X utf8 -m compileall -q src scripts

# 2. Kiểm tra CLI thực nghiệm chuyển giao theo mức tài nguyên
.venv/Scripts/python.exe -X utf8 -m src.transfer.cli --help
```
