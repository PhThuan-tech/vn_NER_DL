# Nhận dạng thực thể có tên tiếng Việt (Vietnamese NER)

Bài tập lớn môn Deep Learning – Đề tài 7. Bài toán gán nhãn chuỗi theo lược đồ BIO trên bộ dữ liệu **PhoNER_COVID19**.

## Hướng tiếp cận

1. **BiLSTM-CRF** tự cài đặt (có character embedding) – `src/bilstm_crf/`
2. **Fine-tune PhoBERT / XLM-R** – `src/pretrained/`
3. **Few-shot NER bằng LLM** và phân tích – `src/llm/`

## Thành viên

| Họ tên | MSSV | Phụ trách |
|--------|------|-----------|
| Phạm Văn Vương Thuận | 24022461 | BiLSTM-CRF / LLM few -shot |
| Vũ Đức Phong | 24022425 | PhoBERT / XLM-R |

## Cài đặt môi trường

Yêu cầu Python >= 3.10.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1   |  Linux/macOS:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

> Nên dùng `python -m pip` (thay vì `pip`) để thư viện được cài đúng vào môi trường đang bật.
> Gói `torch`/`transformers` khá nặng (vài GB). Chỉ để thử W&B thì cài tạm: `python -m pip install wandb python-dotenv`.

## Tải dữ liệu

Từ thư mục gốc của repo, chạy (không cần bash/WSL):

```bash
python scripts/download_data.py
```

Cách khác (cần Git Bash): mở terminal trong VSCode, bấm mũi tên xuống cạnh dấu `+`, chọn `Git Bash`, rồi chạy `bash scripts/download_data.sh`.

Script tải PhoNER_COVID19 từ [repo chính thức của VinAI](https://github.com/VinAIResearch/PhoNER_COVID19) vào `data/word/` và `data/syllable/` (các file `train|dev|test` ở dạng `.conll` và `.json`). Dữ liệu **không** được commit lên repo.

## Bật Weights & Biases (W&B)

1. Tạo file `.env` từ mẫu (PowerShell: `copy .env.example .env`, Linux/macOS: `cp .env.example .env`).
2. Mở `.env`, điền `WANDB_API_KEY` của chính bạn (không commit file này). Hoặc thay bằng `wandb login`.
3. Chạy smoke test, kết quả in ra `Run URL: ...`:

```bash
python scripts/wandb_smoke_test.py
```

- Cả nhóm ghi log vào chung team (entity) `vn_ner_dl`, project `vi-ner-phoner`. Hai giá trị này đã có sẵn trong `.env.example`.
- Mỗi người dùng API key riêng, không chia sẻ key. Lấy key trên **cùng hệ thống W&B với team** (hiện là <https://forge.coreweave.com/wandb>, mục User settings → API keys), không dùng key từ tài khoản wandb.ai khác.
- Khi chạy smoke test thành công, dòng đầu sẽ có dạng `Currently logged in as: <tài khoản> (vn_ner_dl) to https://api.forge.coreweave.com`. Nếu entity không phải `vn_ner_dl` hoặc báo lỗi quyền, kiểm tra lại key và lời mời vào team.
- Đặt tên run/tag theo hướng làm (`bilstm-crf-...`, `phobert-...`, `llm-fewshot-...`) để dễ lọc trên dashboard.

## Huấn luyện

Đang cập nhật.

## Đánh giá

Đang cập nhật.

## Cấu trúc thư mục

```
.
├── configs/        # cấu hình (yaml) cho từng thí nghiệm
├── data/           # dữ liệu (không commit)
├── scripts/        # tải dữ liệu (.py / .sh), smoke test W&B
├── src/
│   ├── bilstm_crf/ # BiLSTM-CRF
│   ├── pretrained/ # PhoBERT / XLM-R
│   ├── llm/        # few-shot LLM
│   └── common/     # đọc dữ liệu BIO, metric F1
├── notebooks/
├── reports/        # proposal, milestone, báo cáo cuối
└── logs/           # log cục bộ (gitignore)
```

## Quy ước làm việc nhóm

Xem [CONTRIBUTING.md](CONTRIBUTING.md). Tóm tắt: mỗi người một branch riêng, commit nhỏ và thường xuyên, merge vào `main` qua Pull Request. Không commit dữ liệu, trọng số mô hình hay API key.
