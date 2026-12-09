# Nhận dạng thực thể có tên tiếng Việt (Vietnamese NER)

Bài tập lớn môn Deep Learning – Đề tài 7. Bài toán gán nhãn chuỗi theo lược đồ BIO trên bộ dữ liệu **PhoNER_COVID19**.

## Hướng tiếp cận

1. **BiLSTM-CRF** tự cài đặt (có character embedding) – `src/bilstm_crf/`
2. **Fine-tune PhoBERT / XLM-R** – `src/pretrained/`
3. **Few-shot NER bằng LLM** và phân tích – `src/llm/`

## Thành viên

| Họ tên | MSSV | Phụ trách |
|--------|------|-----------|
| Phạm Văn Vương Thuận | 24022461 | BiLSTM-CRF, LLM few-shot, phân tích lỗi |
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

**Máy có GPU NVIDIA (kiểm tra bằng `nvidia-smi`):** bản `torch` mặc định trên Windows chỉ chạy CPU. Cài bản CUDA **trước** khi chạy lệnh cài `requirements.txt` (chọn đúng lệnh tại <https://pytorch.org/get-started/locally/>), ví dụ:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # phải in True
```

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

## Khám phá dữ liệu (EDA)

Notebook [notebooks/EDA_phoner_covid19.ipynb](notebooks/EDA_phoner_covid19.ipynb) thống kê bộ dữ liệu (độ dài câu, phân bố loại thực thể, OOV, chất lượng dữ liệu...) và in ra `label2id`, gợi ý `max_len`.

- Cần tải dữ liệu trước (`python scripts/download_data.py`) và cài `requirements.txt` (có `pandas`, `matplotlib`, `ipykernel`).
- Mở bằng VSCode, chọn kernel là `.venv`, rồi **Run All**. Đổi `LEVEL = "word" | "syllable"` ở ô cấu hình để phân tích mức token khác.
- Hình lưu ra `reports/figures/` khi đặt `SAVE_FIG = True`.

## Code dùng chung (`src/common/`)

Cả ba hướng làm dùng chung phần đọc dữ liệu, danh sách nhãn và metric, **không tự viết lại trong thư mục riêng** để kết quả so sánh được với nhau. Luôn chạy code từ **thư mục gốc của repo** và chạy file trong `src/` bằng `python -m` (ví dụ `python -m src.pretrained.train`), vì chạy bằng đường dẫn file sẽ báo `No module named 'src'`.

```python
from src.common.data import load_dataset, load_labels, bio_spans, tags_to_ids, ids_to_tags
from src.common.metrics import compute_f1, format_report, flatten_metrics

data = load_dataset("word")                      # {"train": [...], "dev": [...], "test": [...]}
tokens, tags = data["train"][0]                  # một câu = (danh sách token, danh sách nhãn BIO)
label_list, label2id, id2label = load_labels()   # 21 nhãn, đọc từ configs/labels.json

result = compute_f1(y_true, y_pred)              # F1 mức thực thể (micro, macro, theo từng loại)
print(format_report(result))
wandb.log(flatten_metrics(result, prefix="val")) # tên khoá phẳng để log lên W&B
```

- [src/common/data.py](src/common/data.py): đọc `.conll`, tách thực thể từ nhãn BIO, đọc/ghi danh sách nhãn.
- [src/common/metrics.py](src/common/metrics.py): precision/recall/F1 mức thực thể (khớp cả loại lẫn ranh giới), đã đối chiếu với `seqeval`.
- [configs/labels.json](configs/labels.json): thứ tự nhãn cố định, **không sửa tay** (đổi thứ tự sẽ làm lệch id của mọi checkpoint). Chỉ sinh lại bằng `python scripts/make_labels.py` khi đổi bộ dữ liệu.
- [src/common/alignment.py](src/common/alignment.py): `word_to_syllable_tags(...)` đổi nhãn mức từ sang mức âm tiết để so sánh hai mức token trên cùng đơn vị (trần điểm ~0,999).
- [src/common/predictions.py](src/common/predictions.py): `save_predictions(...)` / `load_predictions(...)` lưu dự đoán của mọi mô hình theo một định dạng chung (`results/predictions/`, đã gitignore) để phân tích lỗi dùng chung được.
- [configs/test_subset_500.json](configs/test_subset_500.json): 500 câu test cố định cho phần LLM few-shot; lấy bằng `load_test_subset(sentences)` trong `data.py`.
- Mức token: PhoBERT dùng `word` (từ nối bằng `_`); BiLSTM-CRF có thể thử cả `word` lẫn `syllable`.

### Phân tích và báo cáo

| Việc | Lệnh (từ thư mục gốc repo) |
|---|---|
| Bảng điểm từ file dự đoán (trung bình ± độ lệch chuẩn) | `python -m src.common.score table <run> ... --subset500 [--unit syllable]` |
| Phân tích lỗi (đúng, sai biên, nhầm loại, bỏ sót, thừa) | `python -m src.common.errors <run> ... --subset500 --out reports/tables/errors.md` |
| Số liệu cho phân tích lỗi | `python scripts/error_evidence.py` |
| So sánh mức từ và mức âm tiết | `python scripts/compare_word_syllable.py` |
| Hình (thêm `--paper` cho hình trong báo cáo) | `python scripts/make_figures.py fetch` rồi `plot` |

## Kiểm thử

```bash
python -m pytest -q
```

Test nằm trong `tests/`. Các test dùng dữ liệu thật sẽ tự bỏ qua nếu bạn chưa tải dữ liệu.

## Huấn luyện

**BiLSTM-CRF** (chạy từ thư mục gốc repo):

```bash
python -m src.bilstm_crf.train --level word --seed 42            # baseline mức từ, không log W&B
python -m src.bilstm_crf.train --level word --seed 42 --wandb    # có log lên W&B
python -m src.bilstm_crf.train --overfit 32 --epochs 40 --dropout 0 --lr 0.01   # kiểm tra nhanh: học thuộc 32 câu
python -m src.bilstm_crf.train --no-char                          # ablation: bỏ nhánh ký tự (cũng có --no-crf)
python -m src.bilstm_crf.train --pretrained-emb data/embeddings/word2vec_vi_words_100dims.zip   # khởi tạo bằng PhoW2V
```

Chạy cả lưới thí nghiệm (nhiều cấu hình, nhiều seed) bằng `scripts/run_bilstm_grid.ps1` (thêm `-DryRun` để chỉ in lệnh, xem hướng dẫn ở đầu file). Chấm test một lần từ checkpoint đã lưu: `python -m src.bilstm_crf.evaluate --run <tên_run> --split test`.

Mỗi lần chạy mức từ mất khoảng 8–9 phút trên RTX 4060 Laptop. Tải PhoW2V (vào `data/embeddings/`, không cần giải nén; cần Git Bash): `bash scripts/download_phow2v.sh` (hoặc thêm `word` / `syllable` để tải một bản). Chi tiết cách ghép từ điển: [src/bilstm_crf/embeddings.py](src/bilstm_crf/embeddings.py).

Checkpoint lưu ở `checkpoints/`, dự đoán ở `results/predictions/` (cả hai bị gitignore).

**PhoBERT word-level**:

```bash
python -m src.pretrained.train --wandb
```

Mặc định dùng `vinai/phobert-base-v2`, seed 42, batch size train 2, batch size validation/test 4, learning rate `3e-5`, tối đa 10 epoch và early stopping theo validation micro-F1. Các batch train được gom theo độ dài để giảm padding; thứ tự dự đoán validation được khôi phục theo thứ tự dữ liệu gốc. Bỏ `--wandb` nếu chỉ muốn chạy cục bộ; dùng `--no-fp16` để tắt mixed precision; dùng `--device cpu` để ép chạy CPU thay vì tự chọn CUDA. Chạy `python -m src.pretrained.train --help` để xem các tuỳ chọn.

Khi bật W&B, config ghi số tham số tổng/trainable, tên GPU, tổng VRAM, bộ nhớ cấp phát/lưu trữ lúc bắt đầu và mức peak trong run (GiB).

PhoBERT được nạp từ checkpoint `safetensors` để tránh nạp file pickle `pytorch_model.bin`.

Checkpoint tốt nhất lưu trong `checkpoints/phobert-word-seed42/`; dự đoán validation lưu trong `results/predictions/phobert-word-seed42_val.jsonl`. Vòng chạy chỉ dùng train/dev; giữ test cho lần đánh giá cuối sau khi chốt cấu hình.

Để chấm test từ các checkpoint PhoBERT đã có mà không huấn luyện lại, chạy:

```bash
python -m src.pretrained.evaluate --wandb --device cuda --seeds 42 43 44
```

Đối với XLM-R syllable-level, chỉ định model và các seed đã train (batch đánh giá 2 để giảm VRAM):

```bash
python -m src.pretrained.evaluate --model xlmr --wandb --device cuda --eval-batch-size 2 --seeds 43
```

Hai lệnh chỉ chạy inference test, lưu dự đoán trong `results/predictions/` và metric trong `results/evaluations/`. Nếu đầu ra test của bất kỳ seed nào đã tồn tại, lệnh sẽ dừng để tránh chấm lặp hoặc ghi đè. Có thể bỏ `--seeds` để tự tìm các checkpoint sẵn có của model được chọn.

**XLM-R mức âm tiết** (huấn luyện):

```bash
python -m src.pretrained.train --model-name xlm-roberta-base --level syllable --batch-size 4 --eval-batch-size 8 --seed 43
```

**LLM few-shot (Gemini)**: điền `GEMINI_API_KEY` và `GEMINI_MODEL` vào `.env`, rồi chạy:

```bash
python -m src.llm.run --split dev --n 40 --k 5   # thử prompt trên val
python -m src.llm.run --split test --k 5         # 500 câu test cố định, 5 ví dụ
python -m src.llm.run --split test --k 0         # 500 câu test cố định, không ví dụ
```

Kết quả được ghi sau từng câu, nên khi hết hạn mức ngày chỉ cần chạy lại cùng lệnh để tiếp tục từ chỗ dừng.

## Đánh giá

F1 mức thực thể (`src/common/metrics.py`): micro, macro và theo từng loại; một thực thể đúng khi trùng cả ranh giới và loại. Epoch được chọn theo val micro-F1; test chỉ chấm một lần cho mỗi lần chạy (BiLSTM-CRF và PhoBERT/XLM-R: `--eval-test` hoặc script `evaluate`).

## Demo cục bộ

```bash
pip install -r requirements.txt      # thêm gradio, pyvi
python scripts/demo.py               # mở http://127.0.0.1:7860
```

| Tab | Nội dung | Cần gì |
|---|---|---|
| Ví dụ từ tập test | Nhãn gốc và dự đoán đã lưu của BiLSTM-CRF, PhoBERT, XLM-R, Gemini k=5/k=0; tô màu theo loại hoặc theo đúng/sai (đúng, nhầm loại, sai ranh giới, thừa, bỏ sót). Có 8 câu chọn sẵn minh hoạ các kiểu lỗi trong báo cáo. | `data/`, `results/predictions/*_test.jsonl` |
| Nhập câu mới | Chạy trực tiếp các checkpoint trên máy, hiện thời gian mỗi câu. Không có nhãn gốc nên không chấm đúng/sai. | `checkpoints/bilstm-crf-{word,syllable}-seed42.pt`, `checkpoints/phobert-word-seed42/`, `checkpoints/xlmr-syllable-seed43/` (tokenizer gốc `xlm-roberta-base` tải một lần từ Hugging Face) |
| Kết quả thực nghiệm | Bảng F1 tính lại từ file dự đoán, tách riêng toàn bộ test và 500 câu cố định. | `results/predictions/` |

- Không cần Internet hay khoá API: Gemini chỉ dùng dự đoán đã lưu (500 câu test).
- Thiếu checkpoint hoặc file dự đoán nào thì chỉ phần đó báo "không có", phần còn lại vẫn chạy. `python scripts/demo.py --no-live` bỏ qua nạp mô hình.
- Câu mới được tách từ bằng `pyvi`, khác công cụ tách từ của bộ dữ liệu, nên kết quả có thể lệch đôi chút. Gõ sẵn `_` (ví dụ `Bệnh_viện Chợ_Rẫy`) để tự chỉ định từ ghép.
- Lỗi thường gặp: cổng 7860 bận thì thêm `--port 7861`; GPU hết bộ nhớ thì thêm `--device cpu` (mỗi câu vẫn dưới 1 giây); `--debug` hiện chi tiết lỗi.

## Cấu trúc thư mục

```
.
├── configs/        # labels.json (danh sách nhãn), test_subset_500.json (500 câu test cố định)
├── data/           # dữ liệu (không commit)
├── scripts/        # tải dữ liệu, lưới thí nghiệm, phân tích, vẽ hình, demo
├── src/
│   ├── bilstm_crf/ # BiLSTM-CRF
│   ├── pretrained/ # PhoBERT / XLM-R
│   ├── llm/        # few-shot LLM
│   ├── demo/       # ứng dụng demo
│   └── common/     # code dùng chung: dữ liệu, metric, chấm điểm, phân tích lỗi
├── tests/          # kiểm thử (pytest)
├── notebooks/      # EDA và notebook thử nghiệm
└── conftest.py     # để pytest import được `src` (không xoá)
```

Các thư mục `results/`, `reports/`, `checkpoints/` và `logs/` được sinh ra khi chạy và không commit.

## Quy ước làm việc nhóm

Mỗi người làm trên một branch riêng, commit nhỏ và thường xuyên, merge vào `main` qua Pull Request. Không commit dữ liệu, trọng số mô hình hay API key.
