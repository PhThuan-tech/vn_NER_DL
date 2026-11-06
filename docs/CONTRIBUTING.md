# Quy ước làm việc nhóm

## Branch

- `main`: bản ổn định, chỉ merge qua Pull Request.
- Mỗi người làm trên branch riêng:
  - `feat/bilstm-crf`
  - `feat/pretrained`
  - `feat/llm`

## Commit

Commit nhỏ, thường xuyên, thông điệp theo dạng:

- `feat: ...` – thêm tính năng
- `fix: ...` – sửa lỗi
- `docs: ...` – tài liệu
- `chore: ...` – việc vặt (cấu hình, cấu trúc)

## Viết code

- **Comment bằng tiếng Việt**, giải thích *vì sao* làm vậy (không chỉ *làm gì*) để cả hai người đọc hiểu. Hàm mới có docstring ngắn nêu đầu vào/đầu ra và một ví dụ nếu cần.
- **Dùng chung, không chép lại:** đọc dữ liệu, danh sách nhãn và metric lấy từ `src/common/` (xem README, mục "Code dùng chung"). Cần sửa phần này thì sửa trực tiếp ở `src/common/` và báo người còn lại, đừng tạo bản riêng.
- Chạy code từ **thư mục gốc repo** và import dạng `from src.common.data import ...`.
  - Chạy file trong `src/` bằng **`python -m`**, ví dụ `python -m src.pretrained.train` (dấu chấm, không có `.py`).
    Chạy bằng đường dẫn (`python src/pretrained/train.py`, hoặc nút ▶ "Run Python File" của VSCode) sẽ báo
    `ModuleNotFoundError: No module named 'src'`.
  - Script trong `scripts/` muốn chạy bằng đường dẫn thì thêm 2 dòng này lên đầu (xem `scripts/make_labels.py`):
    ```python
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # thêm thư mục gốc repo vào sys.path
    ```
- **Không sửa tay `configs/labels.json`:** thứ tự nhãn quyết định id nhãn, đổi sẽ làm hỏng checkpoint đã lưu.
- Mọi thí nghiệm log lên W&B (team `vn_ner_dl`, project `vi-ner-phoner`) với tên run/tag theo hướng làm (`bilstm-crf-...`, `phobert-...`, `llm-fewshot-...`), và luôn báo cáo F1 theo từng loại thực thể cùng micro/macro F1.
- Notebook commit **không kèm output** (Cell → Clear All Outputs) để diff gọn, trừ khi cần nộp kết quả.

## Pull Request

- Trước khi mở PR chạy `python -m pytest -q` và đảm bảo test đạt.
- Mở PR vào `main`, có ít nhất một thành viên khác xem qua trước khi merge.
- Cập nhật README khi thêm cách chạy mới.

## Tuyệt đối không commit

- Dữ liệu (`data/`), trọng số mô hình (`*.pt`, `*.ckpt`, `*.bin`...).
- Bí mật: `.env`, API key, token.
