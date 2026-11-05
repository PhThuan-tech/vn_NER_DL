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

## Pull Request

- Mở PR vào `main`, có ít nhất một thành viên khác xem qua trước khi merge.
- Cập nhật README khi thêm cách chạy mới.

## Tuyệt đối không commit

- Dữ liệu (`data/`), trọng số mô hình (`*.pt`, `*.ckpt`, `*.bin`...).
- Bí mật: `.env`, API key, token.
