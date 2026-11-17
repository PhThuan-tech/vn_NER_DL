# Hướng dẫn cho Phong: fine-tune PhoBERT và XLM-R, huấn luyện trên Kaggle (2 GPU T4)

Dành cho **Phong** (nhánh `feat/pretrained`, thư mục `src/pretrained/`) **và tác nhân (agent) của Phong**. Máy của Phong chỉ có CPU, nên cách làm là: **viết và kiểm tra code trên máy cá nhân (CPU), đưa lên GitHub, rồi chạy huấn luyện trên Kaggle (2 GPU T4)**. Quy ước chung của nhóm nằm ở [PLAN_TUAN_2.md](PLAN_TUAN_2.md) mục 3; danh sách việc, hạn và ô tích hoàn thành nằm ở [CHECKLIST.md](CHECKLIST.md).

> **Lưu ý:** các con số về thời gian chạy trong tài liệu này là **ước lượng của Thuận, chưa đo**. Phong ghi lại số đo thật (giây mỗi epoch) từ lần chạy đầu. Tên mô hình trên Hugging Face và cách tải tokenizer cũng cần Phong tự mở trang mô hình để xác nhận trước khi chạy.

## Mục lục

0. [Phần dành cho tác nhân (agent)](#0-phần-dành-cho-tác-nhân-agent)
1. [Mục tiêu và sản phẩm](#1-mục-tiêu-và-sản-phẩm)
2. [Danh sách đầy đủ việc của Phong](#2-danh-sách-đầy-đủ-việc-của-phong)
3. [Quy trình tổng thể](#3-quy-trình-tổng-thể)
4. [Chuẩn bị trên máy cá nhân](#4-chuẩn-bị-trên-máy-cá-nhân)
5. [Viết code (CPU)](#5-viết-code-trên-máy-cá-nhân-chỉ-cpu)
6. [Chọn cấu hình theo val, rồi chạy chốt](#6-chọn-cấu-hình-theo-val-rồi-chạy-chốt)
7. [Chạy trên Kaggle, gồm các file zip cần tải lên](#7-chạy-trên-kaggle-2-gpu-t4)
8. [Lấy kết quả về và bàn giao cho Thuận](#8-lấy-kết-quả-về-và-bàn-giao-cho-thuận)
9. [Sau khi có số liệu: gộp seed, F1 theo loại, phân tích lỗi, so sánh word với syllable, chi phí](#9-sau-khi-có-số-liệu)
10. [Viết báo cáo phần của Phong](#10-viết-báo-cáo-phần-của-phong)
11. [Lịch việc và hạn](#11-lịch-việc-và-hạn)
12. [Lỗi thường gặp](#12-lỗi-thường-gặp)
13. [Điều cần nhớ](#13-điều-cần-nhớ)

---

## 0. Phần dành cho tác nhân (agent)

Đọc phần này trước. Các phần sau là chi tiết.

**Bối cảnh.** Dự án nhận dạng thực thể có tên tiếng Việt trên bộ dữ liệu PhoNER_COVID19 (gán nhãn theo từng token, lược đồ BIO, **21 nhãn** gồm `O` và `B-`/`I-` của **10 loại** thực thể). Nhóm có hai người: **Thuận** (BiLSTM-CRF, đã xong và đã nằm trong `main`; LLM few-shot; công cụ phân tích lỗi chung) và **Phong** (fine-tune PhoBERT và XLM-R). Chỉ **báo cáo cuối** được chấm; hạn nộp **06/12/2026**. Dữ liệu: train 5.027 câu, val (tên tập là `dev`) 2.000 câu, test 3.000 câu.

**Nhiệm vụ của tác nhân (trên máy của Phong):** viết, kiểm tra và sửa code trong `src/pretrained/` cùng test và script phụ trợ; chuẩn bị các file zip và notebook để Phong chạy trên Kaggle; viết script gộp kết quả. **Tác nhân không thể tự làm:** thao tác trên giao diện Kaggle (tạo Dataset, bật GPU, Save Version), lấy khoá W&B, và **chấm test (`--eval-test`) khi chưa được Phong xác nhận cấu hình đã chốt**.

**Hợp đồng đầu vào, đầu ra (không đổi được nếu chưa báo Thuận):**

| Thành phần | Quy định |
|---|---|
| Đọc dữ liệu | `from src.common.data import load_split, load_labels, ids_to_tags, tags_to_ids`; `load_split("train"\|"dev"\|"test", level)` trả về `list[(tokens, tags)]`; `load_labels()` trả về `(label_list, label2id, id2label)` với 21 nhãn, **thứ tự cố định từ `configs/labels.json`**. Không tự đặt thứ tự nhãn. |
| Chấm điểm | `from src.common.metrics import compute_f1, flatten_metrics, format_report`; `compute_f1(y_true, y_pred)` với hai tham số là `list[list[str]]` nhãn BIO **theo từ** (cùng số câu, cùng độ dài từng câu). |
| Lưu dự đoán | `from src.common.predictions import save_predictions, load_predictions`; `save_predictions("results/predictions/<run>_<val\|test>.jsonl", sentences, pred_tags)`. |
| Lưu số liệu | Mỗi run lưu thêm `results/metrics/<run>_<val\|test>.json`: nội dung là **nguyên dict trả về của `compute_f1`** (khoá `micro`, `macro`, `per_type`), ghi bằng `json.dumps(result, ensure_ascii=False, indent=2)`. Định dạng giống `results/metrics/bilstm-crf-word-seed42_test.json` của Thuận để một script gộp dùng chung. |
| Lịch sử từng epoch | Mỗi run lưu thêm `results/metrics/<run>_history.json`: danh sách mỗi epoch một dict (`epoch`, `train_loss`, `val_loss`, `val_f1_micro`, `val_f1_macro`, `epoch_time_s`). **Để vẽ đường học và bảng chi phí không phụ thuộc vào W&B** (phòng khi W&B trên Kaggle không dùng được, mục 7.9). |
| Tên run | `phobert-word-seed<số>`, `xlmr-syllable-seed<số>`. Run thử và tìm learning rate **phải** có tên khác (ví dụ `phobert-word-lr3e-5-seed42`, `smoke-phobert`) và gắn tag `search` hoặc `smoke`. Run chính thức gắn tag `phobert` (hoặc `xlmr`) và `final`. |
| W&B | entity `vn_ner_dl`, project `vi-ner-phoner`; log bằng `wandb.log(flatten_metrics(result, "val"))`; thêm `epoch`, `train/loss`, `val/loss`, `epoch_time_s`; trong config/summary có `model`, `level`, `seed`, `lr`, `batch_size`, `n_params`, `gpu`, `best_epoch`, `epochs_run`, `stopped_by`. |
| Cách chạy | Từ **thư mục gốc repo**, bằng `python -m src.pretrained.train ...` (không chạy bằng đường dẫn file). |

**Quy tắc cứng:**
1. **Không chọn gì bằng tập test.** Mọi lựa chọn (learning rate, số epoch, mô hình) theo **val micro-F1**. Test chỉ chấm trong lần chạy chốt, một lần cho mỗi run.
2. **Không cắt câu khi đánh giá** (chỉ cắt khi huấn luyện nếu bắt buộc, và phải báo rõ có bao nhiêu câu bị ảnh hưởng). Không dùng `shuffle` khi dự đoán, để thứ tự câu khớp file dữ liệu.
3. **Không sửa** `src/common/`, `configs/`, `tests/` của người khác khi chưa báo Thuận. Cần sửa thì sửa trên nhánh và nêu rõ lý do trong commit.
4. **Một run dùng đúng một GPU.** Không để thư viện tự chia sang hai GPU.
5. **Không in, không commit** khoá W&B, token GitHub, hay file `.env`.
6. Comment trong code bằng **tiếng Việt, giải thích vì sao** làm vậy; hàm mới có docstring ngắn. Chạy `python -m pytest -q` trước mỗi lần push.
7. Không commit dữ liệu, trọng số mô hình, file zip hay thư mục `results/` (đã có trong `.gitignore`).

**Thứ tự làm và tiêu chí xong:**

| Bước | Việc (số trong CHECKLIST) | Xong khi |
|---|---|---|
| 1 | Code căn nhãn subword + test (19, 28) | Test đạt: với mọi câu train/dev/test, số nhãn khác `-100` đúng bằng số từ; dự đoán gộp về mức từ cùng độ dài câu gốc. |
| 2 | Vòng huấn luyện (29) | `--overfit 8` đưa F1 trên 8 câu đó lên gần 1; `--limit 64 --epochs 1` chạy trọn vẹn trên CPU và sinh được file `_val.jsonl`, `_val.json` đọc lại được. |
| 3 | Đẩy code lên `feat/pretrained` (18) | Có commit trên GitHub, `pytest` đạt. |
| 4 | Tạo các file zip, notebook Kaggle (mục 7) | Phong chạy được ô "chạy thử nhỏ" trên Kaggle. |
| 5 | Pha chọn cấu hình rồi chạy chốt 3 seed (31, 37) | Có đủ `_val.jsonl` và `_test.jsonl` cho 3 seed, số val trên W&B khớp số tính lại từ file. |
| 6 | Script gộp seed, F1 theo loại, so sánh word với syllable, phân tích lỗi, chi phí (33, 38, 42, 43) | Mục 9. |

**Khi gặp điều chưa rõ:** ghi câu hỏi và để Phong hỏi Thuận, không tự đoán thay đổi hợp đồng ở bảng trên.

---

## 1. Mục tiêu và sản phẩm

Fine-tune mô hình tiền huấn luyện để gán nhãn BIO trên PhoNER_COVID19, rồi so sánh với BiLSTM-CRF của Thuận và LLM few-shot.

| Mô hình | Mức token | Mức | Số run chốt |
|---|---|---|---|
| `vinai/phobert-base` | `word` (đầu vào đã tách từ, nối bằng `_`) | Bắt buộc | 3 seed (42, 43, 44) |
| `xlm-roberta-base` | `syllable` | Nên có (cắt trước nếu thiếu thời gian) | 3 seed |

Không dùng bản `large` (T4 chỉ có 16 GB mỗi chiếc, bản large chậm và khó chạy 3 seed trong hạn).

**Sản phẩm bàn giao cho Thuận:** với mỗi run, ba thứ.
```
results/predictions/phobert-word-seed42_val.jsonl     results/predictions/phobert-word-seed42_test.jsonl
results/metrics/phobert-word-seed42_val.json          results/metrics/phobert-word-seed42_test.json
(tương tự seed 43, 44, và xlmr-syllable-seed42/43/44 nếu làm XLM-R)
```
Kèm trên W&B: val micro-F1, macro-F1, F1 theo loại, thời gian mỗi epoch, số tham số.

## 2. Danh sách đầy đủ việc của Phong

Số là số thứ tự trong [CHECKLIST.md](CHECKLIST.md); cột "Mục" chỉ chỗ mô tả trong tài liệu này.

| Việc | Nội dung | Mức | Hạn | Mục |
|---|---|---|---|---|
| 1, 3, 4 | Cùng Thuận chốt: hạn nộp và định dạng báo cáo; F1 mặc định hay strict; chia việc (Phong viết script gộp 3 seed và tự phân tích lỗi mô hình của mình) | Bắt buộc | 17/11 | 11 |
| 18 | Đẩy commit đầu lên `feat/pretrained` | Bắt buộc | 17/11 | 4, 5 |
| 19 | Căn nhãn theo subword + test | Bắt buộc | 18/11 | 5.1, 5.2 |
| 28 | Gộp dự đoán về mức từ; kiểm tra token NFD | Bắt buộc | 20/11 | 5.1 |
| 29 | Vòng huấn luyện, kiểm tra học thuộc batch nhỏ, log W&B, run `phobert-word-seed42` | Bắt buộc | 21/11 | 5.3, 7 |
| 30 | Gửi dự đoán val của `phobert-word-seed42` cho Thuận | Bắt buộc | 22/11 | 8 |
| 31 | PhoBERT 3 seed, chọn learning rate và epoch theo val | Bắt buộc | 25/11 | 6, 7 |
| 32 | XLM-R mức syllable: đo độ dài subword, chạy `xlmr-syllable-seed42` | Nên có | 25/11 | 5.1, 7 |
| 33 | Script gộp 3 seed (trung bình ± độ lệch chuẩn) và sinh bảng | Nên có | 25/11 | 9.1 |
| 34 | Viết phần phương pháp PhoBERT/XLM-R | Bắt buộc | 25/11 | 10 |
| 35 | Họp đồng bộ (cả hai): cả ba hướng có số liệu | Bắt buộc | 25/11 | 11 |
| 36 | XLM-R 3 seed (chỉ nếu việc 31 xong đúng hạn) | Nên có | 28/11 | 6, 7 |
| 37 | Chốt cấu hình theo val, chấm test một lần, lưu dự đoán val và test mọi seed, gửi Thuận | Bắt buộc | 29/11 | 6, 8 |
| 38 | Ghi số tham số, giây mỗi epoch, bộ nhớ GPU vào W&B | Nên có | 29/11 | 9.5 |
| 39 | Đóng băng thí nghiệm (cả hai): từ 29/11 không huấn luyện mô hình mới | Bắt buộc | 29/11 | 11 |
| 42 | So sánh word với syllable cho PhoBERT/XLM-R (nếu có XLM-R) | Nên có | 01/12 | 9.4 |
| 43 | F1 theo loại + tự phân tích lỗi PhoBERT/XLM-R bằng công cụ chung | Bắt buộc | 01/12 | 9.2, 9.3 |
| 47 | Viết kết quả PhoBERT/XLM-R và thiết lập thí nghiệm chung | Bắt buộc | 02/12 | 10 |
| 48, 50, 51, 52, 54 | Họp 02/12; đối chiếu số với W&B; review chéo; sửa và xuất PDF; nộp | Bắt buộc (cả hai) | 02-06/12 | 11 |

## 3. Quy trình tổng thể

```
(1) Máy cá nhân, chỉ CPU        (2) GitHub               (3) Kaggle, 2 GPU T4                (4) Máy cá nhân
viết code + test + thử nhỏ  ->  push feat/pretrained ->  nạp code (clone hoặc zip), dữ liệu,  -> tải kết quả về, kiểm tra,
                                                          chạy huấn luyện, lưu dự đoán            gửi Thuận, gộp seed
```

Nguyên tắc:
1. **Code nằm trong `src/pretrained/`**; notebook Kaggle chỉ điều phối (nạp code, cài thư viện, gọi `python -m ...`, thu kết quả). Nhờ vậy code chạy giống nhau ở hai nơi.
2. **Kiểm tra bằng CPU trước, rồi mới dùng GPU**: mỗi lỗi phát hiện sau khi lên Kaggle đều tốn hạn mức giờ GPU.
3. **Một run dùng một GPU.** Muốn nhanh thì chạy **hai run song song, mỗi run một GPU** (mục 7.6).
4. **Chọn cấu hình theo val, chấm test một lần** (mục 6).

## 4. Chuẩn bị trên máy cá nhân

```powershell
git fetch origin
git checkout feat/pretrained
git merge main            # lấy code dùng chung và bản BiLSTM-CRF (PR #2 đã vào main)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt     # bản torch mặc định là CPU, đủ cho bước kiểm tra
python scripts/download_data.py               # tải PhoNER_COVID19 vào data/word và data/syllable
python -m pytest -q                           # phải đạt
```

Đọc nhanh, vì sẽ dùng lại:
- [src/common/data.py](../src/common/data.py), [src/common/metrics.py](../src/common/metrics.py), [src/common/predictions.py](../src/common/predictions.py), [src/common/alignment.py](../src/common/alignment.py) (đổi nhãn từ sang âm tiết).
- [src/bilstm_crf/train.py](../src/bilstm_crf/train.py) và [src/bilstm_crf/evaluate.py](../src/bilstm_crf/evaluate.py): mẫu của Thuận (tham số dòng lệnh, early stopping, log W&B, `--overfit`, `--eval-test`, lưu dự đoán và số liệu). Nên **đặt tên tham số giống** để hai hướng dùng giống nhau.

## 5. Viết code trên máy cá nhân (chỉ CPU)

```
src/pretrained/
├── __init__.py
├── align.py       # mã hoá từng từ thành subword, căn nhãn, gộp dự đoán về mức từ  (việc 19, 28)
├── dataset.py     # Dataset và hàm ghép batch (đệm theo câu dài nhất trong batch)
└── train.py       # vòng huấn luyện, early stopping, log W&B, lưu dự đoán và số liệu (việc 29)
tests/test_pretrained_align.py                                                         # test căn nhãn
```

### 5.1. Căn nhãn theo subword (`align.py`, việc 19, 28, 32)

**Vì sao cần:** PhoBERT chia một từ thành một hoặc nhiều subword, nhưng nhãn BIO gắn theo **từ**. Quy ước: **chỉ subword đầu của mỗi từ mang nhãn của từ, các subword còn lại đặt `-100`** (Hugging Face bỏ qua `-100` khi tính loss), `<s>` và `</s>` cũng là `-100`. Khi dự đoán chỉ đọc đầu ra tại subword đầu của mỗi từ để ra nhãn theo từ.

**Cách mã hoá an toàn:** mã hoá **từng từ riêng** rồi ghép lại, để biết chính xác từ nào chiếm những subword nào:

```python
# Phác thảo (Phong và tác nhân tự hoàn thiện, kiểm tra kỹ)
def encode_sentence(tokenizer, words):
    """Trả về input_ids (có <s> và </s>) và first_pos: vị trí subword đầu của từng từ trong input_ids."""
    ids = [tokenizer.cls_token_id]
    first_pos = []
    for w in words:
        piece_ids = tokenizer.encode(w, add_special_tokens=False)
        if not piece_ids:                       # từ rỗng sau khi mã hoá: dùng <unk> để từ vẫn có đúng một vị trí
            piece_ids = [tokenizer.unk_token_id]
        first_pos.append(len(ids))              # subword đầu của từ này
        ids.extend(piece_ids)
    ids.append(tokenizer.sep_token_id)
    return ids, first_pos

def make_labels(first_pos, tag_ids, length):
    labels = [-100] * length                    # mặc định bỏ qua: <s>, </s>, subword tiếp theo của từ
    for pos, t in zip(first_pos, tag_ids):
        labels[pos] = t
    return labels

# Gộp dự đoán: pred_ids_theo_subword[first_pos[i]] là nhãn của từ thứ i (không cần ánh xạ ngược phức tạp)
```

Cần nhớ:
- PhoBERT: `AutoTokenizer.from_pretrained("vinai/phobert-base", use_fast=False)` (tokenizer chậm; kiểm tra lại trên trang mô hình). XLM-R dùng được cùng cách mã hoá từng từ.
- **Không cắt câu khi đánh giá.** PhoBERT: câu dài nhất bộ dữ liệu là 184 subword, nhưng mô hình chỉ có 256 vị trí, nên **kiểm tra `tokenizer.model_max_length` và `max_position_embeddings`**. XLM-R (việc 32): **đo độ dài subword lớn nhất trên cả train, val và test trước**, rồi mới chọn `max_length`. Nếu bắt buộc cắt khi huấn luyện, ghi rõ trong báo cáo.
- Token ở dạng Unicode tách dấu (NFD) chiếm 0,2-0,6% token (test nhiều nhất, 491/85.678). **Kiểm tra tokenizer xử lý chúng thế nào** hoặc chuẩn hoá `unicodedata.normalize("NFC", w)` trước khi mã hoá (giữ nguyên số token). Chạy hai bản (có và không chuẩn hoá) ở một seed để biết có khác không; đây là phát hiện đáng ghi vào báo cáo (việc 28).

### 5.2. Test căn nhãn (`tests/test_pretrained_align.py`)

Tối thiểu:
1. Với mọi câu train/dev/test: **số nhãn khác `-100` đúng bằng số từ**, mỗi từ đúng một vị trí.
2. Dự đoán gộp về mức từ **cùng độ dài** với câu gốc.
3. Ví dụ nhỏ có từ chia nhiều subword: nhãn chỉ ở subword đầu.
4. Không câu nào vượt `max_length` khi đánh giá (hoặc đếm và báo bao nhiêu câu).

Test cần tải tokenizer (tệp nhỏ, cần Internet lần đầu); để test **tự bỏ qua** (`pytest.skip`) khi không tải được, như các test dữ liệu thật đang bỏ qua khi chưa tải dữ liệu.

### 5.3. Vòng huấn luyện (`train.py`, việc 29)

Giao diện dòng lệnh đề xuất:

```text
python -m src.pretrained.train
    --model vinai/phobert-base        # hoặc xlm-roberta-base, hoặc đường dẫn thư mục mô hình đã tải sẵn (mục 7.2)
    --level word                      # word cho PhoBERT, syllable cho XLM-R
    --seed 42
    --lr 3e-5  --batch-size 16  --epochs 10  --patience 3  --max-length 256
    --run-name phobert-word-seed42    # mặc định tự sinh theo quy ước; trên Kaggle nên luôn truyền rõ
    --wandb                           # log W&B
    --eval-test                       # chấm thêm test ở cuối: CHỈ cho lần chạy chốt (mục 6)
    --overfit 8                       # kiểm tra: học thuộc N câu, không early stopping
    --limit 64                        # kiểm tra nhanh: chỉ dùng N câu đầu của mỗi tập
    --device auto
```

Các điểm cần có:
- **Mô hình:** `AutoModelForTokenClassification.from_pretrained(model, num_labels=21, id2label=..., label2id=...)`, danh sách nhãn từ `load_labels()`. Khi truyền `labels`, loss tự bỏ qua `-100`.
- **Siêu tham số khởi điểm:** learning rate 2e-5 đến 5e-5, batch 16, tối đa 10 epoch, warmup khoảng 10% số bước, weight decay 0,01, AdamW, giảm learning rate tuyến tính. Chỉ là điểm bắt đầu, chọn theo val (mục 6).
- **fp16:** T4 hỗ trợ fp16 (không có bf16). Dùng `torch.autocast("cuda", dtype=torch.float16)` kèm `torch.cuda.amp.GradScaler`; trên CPU tắt.
- **Seed:** cố định `random`, `numpy`, `torch` và `torch.cuda.manual_seed_all` từ `--seed`.
- **Mỗi epoch:** huấn luyện, chấm val bằng `compute_f1` (nhãn theo từ đã gộp), ghi `train/loss`, `val/loss`, `val/f1_micro`, `val/f1_macro`, `epoch`, `epoch_time_s`. Nên thêm `train/f1_micro` trên một phần tập train nếu kịp (vẽ khoảng cách train/val như BiLSTM-CRF).
- **Early stopping theo val micro-F1**, `patience` 3. Giữ trọng số tốt nhất **trong bộ nhớ** (không ghi checkpoint ra đĩa). Cuối cùng nạp lại trọng số tốt nhất để dự đoán.
- **Cuối mỗi run:** lưu `results/predictions/<run>_val.jsonl` và `results/metrics/<run>_val.json`; nếu có `--eval-test` thì lưu thêm `<run>_test.jsonl` và `<run>_test.json`. Ghi vào W&B: `model`, `n_params`, `gpu`, `best_epoch`, `epochs_run`, `stopped_by` (`patience` hoặc `max_epochs`; nếu chạm trần epoch thì in cảnh báo, như BiLSTM-CRF).
- **Lịch sử:** ghi `results/metrics/<run>_history.json` (một dict mỗi epoch) song song với log W&B.
- **Đánh giá** không cắt câu, không `shuffle`.

### 5.4. Kiểm tra trên CPU rồi đẩy code lên GitHub

```powershell
python -m pytest tests/test_pretrained_align.py -q
python -m src.pretrained.train --model vinai/phobert-base --level word --overfit 8 --epochs 30 --lr 5e-5 --device cpu
python -m src.pretrained.train --model vinai/phobert-base --level word --limit 64 --epochs 1 --device cpu
python -m pytest -q
git add src/pretrained tests/test_pretrained_align.py
git commit -m "feat(pretrained): token-to-subword label alignment and training loop"
git push origin feat/pretrained
```

Đạt khi: test căn nhãn đạt; `--overfit 8` đưa loss xuống gần 0 và F1 trên 8 câu đó gần 1 (nếu không, gần như chắc chắn lỗi căn nhãn hoặc learning rate); vòng nhỏ chạy hết và sinh file dự đoán đọc lại được bằng `load_predictions`. **Hạn commit đầu 17/11**, kể cả khi chưa chạy xong.

## 6. Chọn cấu hình theo val, rồi chạy chốt

- **Pha A, chọn cấu hình (chỉ val, không `--eval-test`).** Chạy PhoBERT seed 42 với learning rate 2e-5, 3e-5, 5e-5 (tuỳ chọn thêm số epoch), so val micro-F1 trên W&B, chọn cấu hình tốt nhất, ghi lại lý do. Chỉ cần seed 42 cho pha này. Tên run có hậu tố `-lr...`, tag `search`.
- **Pha B, chạy chốt.** Với cấu hình đã chọn, chạy **3 seed (42, 43, 44)** với `--eval-test` và tên run chính thức. Mỗi run là một lần huấn luyện mới nên chấm test đúng một lần. **Không chỉnh cấu hình sau khi đã xem điểm test.**
- XLM-R làm tương tự **sau khi PhoBERT xong đúng hạn** (việc 31 trước, việc 36 sau).

## 7. Chạy trên Kaggle (2 GPU T4)

### 7.1. Chuẩn bị tài khoản (một lần, nên làm ngay)

1. Đăng nhập Kaggle, **xác minh số điện thoại** (không xác minh thì không bật được Internet trong notebook).
2. Tạo notebook mới; ở **Settings** bên phải: **Accelerator = GPU T4 x2**, **Internet = On** (nếu không bật được Internet thì dùng cách 2 ở mục 7.3).
3. **Add-ons > Secrets**: thêm `WANDB_API_KEY` (lấy ở <https://forge.coreweave.com/wandb>, User settings > API keys; dùng key **của chính Phong**). Nếu kho GitHub riêng tư, thêm `GITHUB_TOKEN` (token chỉ đọc). Không in giá trị secret, không lưu trong notebook.
4. Xem hạn mức giờ GPU còn lại trên trang Kaggle (hạn mức theo tuần, theo tài khoản).

### 7.2. Các file zip cần tải lên Kaggle

Có hai cách nạp code và dữ liệu vào Kaggle. **Cách 1 (clone từ GitHub, cần Internet)** thì không cần zip. **Cách 2 (dùng zip, không cần Internet để lấy code và dữ liệu)** cần các file sau. Tạo chúng trên máy cá nhân, đặt **ngoài thư mục repo** (để không lỡ commit):

```powershell
# Chạy từ thư mục gốc repo, đang ở nhánh feat/pretrained và ĐÃ commit code mới nhất
mkdir ..\kaggle_upload

# 1) Code: chỉ các file đã commit (không có dữ liệu, khoá, kết quả). Dùng git archive để đường dẫn trong zip đúng chuẩn
git archive --format=zip --output=..\kaggle_upload\vn-ner-code.zip HEAD

# 2) Dữ liệu PhoNER_COVID19: 12 file nhỏ (khoảng 16 MB). Dùng zipfile của Python (đường dẫn trong zip dùng dấu / chuẩn)
python -m zipfile -c ..\kaggle_upload\vn-ner-data.zip data/word data/syllable
```

| File zip | Chứa gì | Dùng để làm gì | Bắt buộc? |
|---|---|---|---|
| `vn-ner-code.zip` | `src/`, `configs/`, `scripts/`, `tests/`, `conftest.py`, `requirements.txt` (mọi file đã commit trên nhánh) | Code huấn luyện và code dùng chung | Chỉ khi dùng cách 2 (cách 1 thì clone) |
| `vn-ner-data.zip` | Hai thư mục `word/` và `syllable/` (mỗi thư mục có tập train, dev, test ở dạng `.conll` và `.json`; lệnh `python -m zipfile` không giữ phần `data/` ở đầu đường dẫn, notebook bên dưới đã tính đến điều này) | Dữ liệu huấn luyện, không phụ thuộc việc Kaggle ra được GitHub | Chỉ khi dùng cách 2 hoặc `download_data.py` không chạy được trên Kaggle |
| `phobert-base.zip` | Thư mục mô hình `vinai/phobert-base` (cấu hình, từ điển, tệp BPE, một tệp trọng số, khoảng 0,5 GB) | Nạp mô hình khi Kaggle **không** ra được Hugging Face | Chỉ khi Internet tắt |
| `xlm-roberta-base.zip` | Thư mục mô hình `xlm-roberta-base` (khoảng 1,1 GB) | Như trên, cho XLM-R | Chỉ khi Internet tắt và làm XLM-R |

**Tạo `phobert-base.zip` và `xlm-roberta-base.zip` (chỉ khi cần):**
```powershell
python -m pip install huggingface_hub
cd ..\kaggle_upload
# Mở trang "Files and versions" của mô hình trên Hugging Face và chọn ĐÚNG MỘT loại tệp trọng số
# (safetensors nếu có, nếu không thì pytorch_model.bin); tải kèm các tệp cấu hình và tokenizer, bỏ tệp tensorflow/flax
python -c "from huggingface_hub import snapshot_download as s; s('vinai/phobert-base', local_dir='phobert-base', allow_patterns=['*.json','*.txt','*.bpe','*.model','*.safetensors'])"
python -m zipfile -c phobert-base.zip phobert-base
```
(Nếu mô hình không có `safetensors`, đổi `'*.safetensors'` thành `'*.bin'`. Làm tương tự cho `xlm-roberta-base`.)

**Tải zip lên Kaggle thành Dataset riêng tư (một lần mỗi file):**
1. Kaggle > **Datasets** > **New Dataset**.
2. Kéo thả file zip vào (Kaggle tự giải nén), đặt tên (gợi ý trùng tên zip: `vn-ner-code`, `vn-ner-data`, `phobert-base`, `xlm-roberta-base`), **Visibility = Private**, bấm **Create**.
3. Trong notebook: **Add Input > Your Datasets**, chọn các dataset vừa tạo. Chúng xuất hiện dưới `/kaggle/input/`.
4. **Mỗi lần sửa code** mà dùng cách 2 phải tạo **version mới** của dataset `vn-ner-code` (tạo lại zip bằng `git archive`, rồi Dataset > New Version). Vì vậy cách 1 (clone) tiện hơn khi còn đang sửa code; cách 2 hợp khi code đã ổn định.

**File lấy xuống từ Kaggle (đầu ra), không phải tải lên:** `predictions_*.zip` chứa `results/predictions/` và `results/metrics/` (mục 7.7).

### 7.3. Notebook mẫu (mỗi khối là một ô)

**Ô 1. Kiểm tra GPU**
```python
!nvidia-smi
import torch
print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
```
Phải thấy 2 GPU T4. Không cài lại `torch` hay `transformers` trên Kaggle (đã có sẵn).

**Ô 2. Biến môi trường và W&B**
```python
import os
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["WANDB_API_KEY"] = secrets.get_secret("WANDB_API_KEY")
os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
os.environ["WANDB_ENTITY"] = "vn_ner_dl"
os.environ["WANDB_PROJECT"] = "vi-ner-phoner"
# Nếu Internet tắt: os.environ["WANDB_MODE"] = "offline"  (đồng bộ lên W&B sau, mục 12)
```

**Ô 3a. Cách 1: clone từ GitHub (cần Internet)**
```python
REPO = "https://github.com/PhThuan-tech/vn_NER_DL.git"
# Nếu kho riêng tư: REPO = f"https://{secrets.get_secret('GITHUB_TOKEN')}@github.com/PhThuan-tech/vn_NER_DL.git"
!rm -rf /kaggle/working/repo
!git clone -b feat/pretrained {REPO} /kaggle/working/repo
%cd /kaggle/working/repo
!git log --oneline -3
!python scripts/download_data.py
```
In `git log` để chắc đang chạy đúng commit. Sửa code ở máy cá nhân thì push rồi chạy lại ô này.

**Ô 3b. Cách 2: dùng zip đã thêm làm Dataset (không cần clone)**
```python
import glob, shutil
code_marker = glob.glob("/kaggle/input/**/src/common/data.py", recursive=True)[0]
code_root = code_marker.split("/src/common/")[0]
shutil.rmtree("/kaggle/working/repo", ignore_errors=True)
shutil.copytree(code_root, "/kaggle/working/repo")            # chép sang chỗ ghi được (/kaggle/input chỉ đọc)

# vn-ner-data.zip có hai thư mục word/ và syllable/ ở cấp ngoài cùng (lệnh python -m zipfile bỏ phần đường dẫn cha)
data_marker = glob.glob("/kaggle/input/**/word/train_word.conll", recursive=True)[0]
data_root = data_marker.rsplit("/word/", 1)[0]
for level in ("word", "syllable"):
    shutil.copytree(f"{data_root}/{level}", f"/kaggle/working/repo/data/{level}", dirs_exist_ok=True)
%cd /kaggle/working/repo
```

**Ô 4. Cài phần còn thiếu và chạy test**
```python
!pip install -q wandb seqeval python-dotenv pyyaml
!python -m pytest tests/test_pretrained_align.py -q
```

**Ô 5. Đường dẫn mô hình**
- Internet bật: dùng thẳng `vinai/phobert-base` và `xlm-roberta-base`.
- Internet tắt (đã thêm Dataset mô hình): tìm thư mục chứa `config.json` và truyền vào `--model`:
  ```python
  import glob, os
  os.environ["HF_HUB_OFFLINE"] = "1"
  PHOBERT = os.path.dirname(glob.glob("/kaggle/input/**/phobert-base/config.json", recursive=True)[0])
  print(PHOBERT)
  ```

**Ô 6. Chạy thử nhỏ để đo thời gian và kiểm tra W&B** (khoảng vài phút)
```python
!python -m src.pretrained.train --model vinai/phobert-base --level word --limit 256 --epochs 1 --run-name smoke-phobert --wandb
```
Xác nhận: chạy hết, có run mới trên W&B (đúng team `vn_ner_dl`), có số giây mỗi epoch. Gắn tag `smoke` hoặc xoá run này trên W&B.

### 7.4. Chạy một run (seed 42)

```python
!python -m src.pretrained.train --model vinai/phobert-base --level word --seed 42 --lr 3e-5 --run-name phobert-word-lr3e-5-seed42 --wandb
```
Ước lượng của Thuận (tính từ kích thước dữ liệu, **chưa đo**), batch 16, fp16, một T4:

| Mô hình | Một epoch (gồm chấm val) | Một run (khoảng 5-10 epoch, dừng sớm) |
|---|---|---|
| PhoBERT-base, mức `word` | khoảng 0,5-1,5 phút | khoảng 5-15 phút |
| XLM-R base, mức `syllable` | khoảng 1-2 phút | khoảng 8-20 phút |

Tổng cả kế hoạch (3 lần chọn learning rate + 3 seed chốt cho mỗi mô hình) khoảng 1-3 giờ GPU. Nếu một epoch lâu hơn 3 phút, kiểm tra lại fp16 và batch.

### 7.5. Pha chọn cấu hình

Chạy lần lượt (hoặc song song theo 7.6) các learning rate ở mục 6 với tên run có hậu tố `-lr...`, tag `search`, không `--eval-test`.

### 7.6. Chạy hai run song song, mỗi run một GPU

Dùng `subprocess` (cách `!lệnh &` trong notebook không đợi được tiến trình nền đáng tin cậy):

```python
import os, subprocess

def start(seed, gpu, extra=()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))     # mỗi tiến trình chỉ thấy một GPU
    cmd = ["python", "-m", "src.pretrained.train", "--model", "vinai/phobert-base", "--level", "word",
           "--seed", str(seed), "--lr", "3e-5",               # đổi --lr thành giá trị đã chọn ở pha A
           "--run-name", f"phobert-word-seed{seed}", "--wandb", *extra]
    log = open(f"/kaggle/working/run_seed{seed}.log", "w")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

# Pha B: run chốt, có --eval-test. Hai seed chạy song song, seed còn lại chạy sau.
procs = [start(42, 0, ["--eval-test"]), start(43, 1, ["--eval-test"])]
for p in procs:
    p.wait()
start(44, 0, ["--eval-test"]).wait()
```
Xem tiến độ: `!tail -n 5 /kaggle/working/run_seed42.log`. Với XLM-R đổi `--model xlm-roberta-base --level syllable` và tên run `xlmr-syllable-seed...`.

### 7.7. Đừng làm mất kết quả

Kaggle xoá hệ thống tệp khi phiên kết thúc. Vì `--eval-test` chỉ chấm test được một lần, **phải lấy file về ngay**:

```python
!cd /kaggle/working/repo && zip -r /kaggle/working/predictions_phobert.zip results/predictions results/metrics
```
1. Bấm **Save Version > Save & Run All (Commit)** để Kaggle giữ lại tệp trong `/kaggle/working`; xong vào tab **Output** của phiên bản đó, tải `predictions_phobert.zip`. Phiên tương tác tắt mà chưa lưu phiên bản thì mất tệp.
2. Khuyến nghị thêm: tải `results/predictions` và `results/metrics` lên **W&B Artifact** (loại `predictions`) làm bản sao thứ hai.

### 7.8. Lưu ý khi dùng Kaggle

- Một phiên giới hạn khoảng 12 giờ và có thể bị ngắt; lưu kết quả sau từng run.
- Hạn mức giờ GPU theo tài khoản và theo tuần; chạy song song hai GPU vẫn tính giờ theo thời gian thực. Tắt phiên khi không dùng, và không chạy huấn luyện ở chế độ CPU của Kaggle.
- Không dán khoá W&B hay token GitHub vào ô code hoặc tin nhắn.

### 7.9. W&B trên Kaggle: cần gì, kiểm tra thế nào, nếu không được thì sao

**Cách hoạt động.** Khi chạy `--wandb`, notebook Kaggle gửi log qua Internet tới máy chủ W&B của team (`https://api.forge.coreweave.com`, không phải wandb.ai) và ghi vào team `vn_ner_dl`, project `vi-ner-phoner`, cùng nơi với run của Thuận. Vì vậy cần:
1. Phong **đã là thành viên team `vn_ner_dl`** trên `forge.coreweave.com/wandb` (kiểm tra bằng cách đăng nhập và thấy project `vi-ner-phoner`; chưa thì nhờ Thuận mời lại).
2. **Khoá W&B của chính Phong**, lấy trên đúng máy chủ đó (User settings > API keys), lưu trong Kaggle Secrets với tên `WANDB_API_KEY`. Khoá lấy từ wandb.ai sẽ báo lỗi quyền.
3. Notebook Kaggle bật Internet và đặt đúng `WANDB_BASE_URL`, `WANDB_ENTITY`, `WANDB_PROJECT` (ô 2). Nếu Thuận chạy hộ trên tài khoản Kaggle của Thuận thì dùng khoá của Thuận; run vẫn vào cùng project, chỉ khác người tạo.

**Kiểm tra sớm (mất 2 phút, nên làm ngay sau khi tạo notebook, trước khi viết xong code):**
```python
import wandb
run = wandb.init(project="vi-ner-phoner", entity="vn_ner_dl", name="smoke-kaggle-wandb", tags=["smoke"])
run.log({"x": 1}); run.finish()
```
Thấy run xuất hiện trên dashboard của team là đạt. Tôi **chưa kiểm tra** việc Kaggle có truy cập được máy chủ `forge.coreweave.com` hay không, nên bước này quyết định hướng đi.

**Nếu W&B trên Kaggle không dùng được (theo thứ tự thử):**
1. **Chạy offline rồi đồng bộ sau:** đặt `WANDB_MODE=offline` (ô 2), chạy bình thường, tải thư mục `wandb/` về, trên máy cá nhân chạy `wandb sync <thư_mục_run>` bằng khoá của Phong (cần máy cá nhân ra được máy chủ W&B).
2. **Bỏ W&B cho các run trên Kaggle:** vẫn đủ để làm báo cáo, vì bảng số dùng `results/metrics/*.json` và đường học dùng `results/metrics/<run>_history.json`. W&B chỉ là chỗ xem trực quan và vẽ biểu đồ; báo cáo không phụ thuộc vào nó. Khi đó ghi rõ trong báo cáo cách lấy số.

**Điều cần giữ dù dùng hay không dùng W&B:** tên run đúng quy ước, và file `_history.json`, `_val.json`, `_test.json` đủ cho mọi run chính thức.

## 8. Lấy kết quả về và bàn giao cho Thuận

Trên máy cá nhân:
1. Giải nén `predictions_phobert.zip` vào thư mục gốc repo (tạo `results/predictions/` và `results/metrics/`).
2. Kiểm tra đọc được và đủ số câu:
   ```python
   from src.common.predictions import load_predictions
   rows = load_predictions("results/predictions/phobert-word-seed42_val.jsonl")
   print(len(rows), rows[0].keys())     # val phải đúng 2000 câu, test đúng 3000 câu
   ```
3. Chấm lại bằng `compute_f1` từ chính file dự đoán, phải ra đúng số val F1 trên W&B (bắt lỗi lệch thứ tự câu).
4. Gửi file cho Thuận (hoặc W&B Artifact). **Hạn gửi file val của `phobert-word-seed42` là 22/11** để Thuận kiểm tra định dạng sớm (việc 30). Hạn gửi val và test mọi seed là 29/11 (việc 37).

## 9. Sau khi có số liệu

### 9.1. Script gộp 3 seed và sinh bảng (việc 33, hạn 25/11)

`scripts/aggregate_results.py` (chạy từ thư mục gốc, import `src.common` theo mẫu ở `scripts/make_labels.py`):
- Đọc `results/metrics/<run>_<val|test>.json`; gom các run cùng tên sau khi bỏ hậu tố `-seed<số>` (ví dụ `phobert-word`).
- Với mỗi nhóm: **trung bình và độ lệch chuẩn mẫu** (n-1) của micro-F1, macro-F1 và F1 từng loại; ghi **số seed** đã dùng.
- Xuất bảng Markdown vào `reports/tables/` và in ra màn hình; **không gõ tay số vào báo cáo**.
- Chịu được thiếu file (nhóm nào chưa đủ 3 seed thì ghi rõ số seed hiện có). Bỏ qua các run có tag thử (`smoke`, `search`) bằng cách chỉ nhận tên đúng mẫu `*-seed<số>` và không có `-lr` trong tên.
- Số val của BiLSTM-CRF hiện nằm ở W&B và file tóm tắt của Thuận (chưa có file `_val.json`); Thuận sẽ cung cấp, script không phụ thuộc vào đó.

### 9.2. F1 theo loại thực thể (việc 43, hạn 01/12)

Lấy từ khoá `per_type` trong file metrics. Báo cáo bảng 10 loại cho từng mô hình, chú ý các loại hiếm và khó: `JOB`, `SYMPTOM_AND_DISEASE`, `ORGANIZATION` (với BiLSTM-CRF test: JOB khoảng 0,67, SYMPTOM_AND_DISEASE khoảng 0,84, ORGANIZATION khoảng 0,86).

### 9.3. Phân tích lỗi mô hình của Phong (việc 43)

Dùng **công cụ chung của Thuận** (việc 26, hạn 25/11) khi có; trong lúc chưa có thì tạm đọc `load_predictions` và dùng `bio_spans` trong `src/common/data.py`. Để thống nhất với Thuận, phân loại mỗi thực thể theo cách sau:

| Loại lỗi | Định nghĩa |
|---|---|
| Đúng | Có thực thể dự đoán trùng cả ranh giới lẫn loại với thực thể gốc |
| Sai biên | Có thực thể dự đoán **chồng lấn** thực thể gốc nhưng khác ranh giới |
| Nhầm loại | Cùng ranh giới nhưng khác loại |
| Bỏ sót | Thực thể gốc không có thực thể dự đoán nào chồng lấn |
| Thừa | Thực thể dự đoán không chồng lấn với thực thể gốc nào |

Chọn **10-15 câu ví dụ** minh hoạ các loại lỗi chính, kèm nhận xét ngắn nguyên nhân.

### 9.4. So sánh word với syllable (việc 42, hạn 01/12, nếu có XLM-R)

PhoBERT chạy mức `word`, XLM-R chạy mức `syllable`, nên phải đưa về **cùng một đơn vị** (âm tiết) rồi chấm với nhãn âm tiết gốc:

```python
from src.common.alignment import word_to_syllable_tags
from src.common.data import load_split
from src.common.metrics import compute_f1
from src.common.predictions import load_predictions

word_rows = load_predictions("results/predictions/phobert-word-seed42_test.jsonl")
syl_gold = load_split("test", "syllable")            # [(âm tiết, nhãn gốc), ...] cùng thứ tự câu
syl_pred = [word_to_syllable_tags(r["tokens"], r["pred"], s_tokens)
            for r, (s_tokens, _) in zip(word_rows, syl_gold)]
result = compute_f1([g for _, g in syl_gold], syl_pred)   # F1 mức âm tiết của PhoBERT
# So với F1 mức âm tiết trực tiếp của XLM-R (xlmr-syllable-seed42_test.jsonl)
```
Trần điểm khi đổi nhãn gốc là khoảng 0,999, nên chênh nhỏ hơn mức này không có ý nghĩa. Làm trên val trước, test chỉ dùng số đã có từ lần chạy chốt.

### 9.5. Chi phí (việc 38, hạn 29/11)

Ghi vào W&B config: số tham số (`sum(p.numel() for p in model.parameters())`), giây mỗi epoch, bộ nhớ GPU cao nhất (`torch.cuda.max_memory_allocated()`), tên GPU. Dùng cho bảng chi phí (đầu ra 8 của kế hoạch).

## 10. Viết báo cáo phần của Phong

Việc 34 (hạn 25/11, phần phương pháp, không cần số liệu): mô hình dùng (tên, số tham số), tokenizer và vì sao nhãn chỉ ở subword đầu, xử lý token NFD, cấu hình huấn luyện (optimizer, learning rate, batch, số epoch tối đa, early stopping, fp16), quy trình chọn cấu hình theo val và chấm test một lần, môi trường chạy (Kaggle, GPU T4).

Việc 47 (hạn 02/12): kết quả PhoBERT/XLM-R (bảng trung bình ± độ lệch chuẩn 3 seed, F1 theo loại), so sánh với BiLSTM-CRF và LLM, phân tích lỗi mô hình của Phong, so sánh word với syllable, chi phí; thiết lập thí nghiệm chung (dữ liệu, metric, seed). Mọi số lấy từ script ở mục 9.1.

## 11. Lịch việc và hạn

| Ngày | Việc của Phong |
|---|---|
| 17/11 | Chốt các việc 1, 3, 4 cùng Thuận; **commit đầu lên `feat/pretrained`** (việc 18) |
| 18/11 | Căn nhãn subword + test đạt (việc 19) |
| 20/11 | Gộp dự đoán về mức từ, kiểm tra NFD (việc 28) |
| 21/11 | Có run `phobert-word-seed42` trên W&B (việc 29). **Nếu chưa có, hai bạn họp ngay để tháo gỡ; XLM-R là phần bị bỏ trước** |
| 22/11 | Gửi `phobert-word-seed42_val.jsonl` cho Thuận (việc 30) |
| 25/11 | PhoBERT 3 seed (31), XLM-R seed 42 (32, nên có), script gộp seed (33), viết phần phương pháp (34); **họp đồng bộ: cả ba hướng có số liệu** (35) |
| 28/11 | XLM-R 3 seed (36, nếu việc 31 xong đúng hạn) |
| 29/11 | Chốt cấu hình, chấm test một lần, gửi dự đoán val và test mọi seed (37), ghi chi phí (38); **đóng băng thí nghiệm, họp** (39) |
| 01/12 | So sánh word với syllable (42), F1 theo loại và phân tích lỗi (43) |
| 02/12 | Viết kết quả và thiết lập (47); họp (48) |
| 03-06/12 | Ráp bản nháp, đối chiếu số (50), review chéo (51), sửa và xuất PDF (52), nộp (54, nên từ sáng 06/12) |

## 12. Lỗi thường gặp

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| F1 rất thấp dù loss giảm | Căn nhãn lệch (nhãn đặt sai subword) hoặc gộp dự đoán sai vị trí. Chạy lại test căn nhãn và `--overfit 8`. |
| `CUDA out of memory` | Giảm `--batch-size` (16 xuống 8); nhớ mỗi run chỉ dùng một GPU. |
| Hai GPU cùng bận trong một run | Chưa đặt `CUDA_VISIBLE_DEVICES`; kết quả có thể khác cấu hình đã định. |
| `No module named 'src'` | Chạy từ thư mục gốc repo và dùng `python -m src.pretrained.train`. |
| Không clone được hoặc không tải được mô hình trên Kaggle | Internet chưa bật, chưa xác minh điện thoại, hoặc kho riêng tư thiếu token. Chuyển sang cách 2 (zip) ở mục 7.2. |
| Không tìm thấy `src/common/data.py` trong `/kaggle/input` | Dataset code chưa được thêm vào notebook (Add Input) hoặc zip tạo sai; kiểm tra bằng `!find /kaggle/input -maxdepth 3`. |
| W&B báo lỗi quyền hay sai máy chủ | Key lấy từ hệ thống W&B khác; phải là key trên `forge.coreweave.com/wandb`, entity `vn_ner_dl`. |
| Chạy W&B ở chế độ offline rồi muốn đưa lên | Tải thư mục `wandb/` của lần chạy về máy, chạy `wandb sync <thư_mục_run>` với khoá W&B của Phong. |
| Số val trên W&B khác số tính lại từ file dự đoán | Lệch thứ tự câu (có `shuffle` khi dự đoán), hoặc gộp dự đoán khác lúc chấm. |
| Mất file dự đoán sau khi tắt phiên | Chưa Save Version hoặc chưa tải về (mục 7.7). |
| `git archive` không có file mới | Chưa commit; `git archive HEAD` chỉ chứa các file đã commit. |

## 13. Điều cần nhớ

- **Không dùng test để chọn gì cả.** Cấu hình, số epoch, learning rate chọn theo val.
- **Không sửa** `src/common/` và `configs/` mà không báo Thuận.
- Mọi bảng số trong báo cáo sinh từ file kết quả bằng script, không gõ tay.
- Phần phương pháp PhoBERT/XLM-R trong báo cáo do Phong viết, nên Phong cần hiểu rõ từng bước ở mục 5 (đặc biệt vì sao chỉ gán nhãn cho subword đầu và vì sao dùng `-100`), kể cả khi tác nhân hỗ trợ viết code.
