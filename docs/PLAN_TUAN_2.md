# Kế hoạch tuần 2: data loader và baseline đầu tiên (nhóm 3 người)

Tài liệu bàn giao cho **Thuận** (`feat/bilstm-crf`), **Phong** (`feat/pretrained`) và **Nam** (`feat/llm`). Nhóm chỉ nộp **báo cáo cuối**, không có proposal hay báo cáo tiến độ; các mốc dưới đây là mốc nội bộ để tự theo dõi.
Mốc thời gian tính từ commit đầu tiên ngày 05/11/2026 (**tuần 2 ≈ 12-18/11**); hạn nộp báo cáo cuối xem mục 7.

## 1. Hiện trạng (cập nhật 12/11)

| Hạng mục | Trạng thái |
|---|---|
| Đọc dữ liệu, danh sách nhãn (`configs/labels.json`), metric F1 (`src/common/`) | Xong, có test |
| EDA (`notebooks/EDA_phoner_covid19.ipynb`) | Xong; kết luận ở ô ghi chú cuối notebook |
| Môi trường Thuận: `torch 2.11+cu128`, GPU RTX 4060, W&B kết nối được | Xong |
| Đổi nhãn word <-> syllable (`src/common/alignment.py`) | Xong, có test |
| 500 câu test cố định cho LLM (`configs/test_subset_500.json`, `load_test_subset`) | Xong, có test |
| Định dạng file dự đoán dùng chung (`src/common/predictions.py`) | Mới thêm, có test |
| Code mô hình, vòng huấn luyện, run huấn luyện trên W&B | **Chưa có** (cả ba nhánh) |

## 2. Chia việc (ba hướng, mỗi người một hướng)

| | Thuận | Phong | Nam |
|---|---|---|---|
| Hướng | BiLSTM-CRF tự cài đặt | PhoBERT, XLM-R | LLM few-shot + phân tích lỗi |
| Nhánh / thư mục | `feat/bilstm-crf` / `src/bilstm_crf/` | `feat/pretrained` / `src/pretrained/` | `feat/llm` / `src/llm/` |
| Máy cần | GPU | GPU | **Không cần GPU** (gọi API) |
| Tuần 2 | Mục 4 | Mục 5 | Mục 6 |

Phần việc của Thuận và Phong **giữ nguyên như bản trước**. Hai bạn chỉ thêm một việc nhỏ: lưu dự đoán bằng `save_predictions` (mục 3) để Nam phân tích lỗi cho mọi mô hình.

## 3. Quy ước chung (cả ba tuân theo)

- **Dữ liệu và đánh giá:** dùng `src/common/data.py` và `src/common/metrics.py`, không viết lại. Chọn checkpoint theo **val micro-F1**; tập test chỉ chạy **một lần ở cuối** mỗi cấu hình.
- **Không cắt câu khi đánh giá.** Chỉ cắt khi huấn luyện nếu cần. Với PhoBERT, `max_length=256` không cắt câu nào (câu dài nhất 184 subword).
- **Seed:** 42, 43, 44 (tuần 2 chỉ cần chạy seed 42).
- **W&B:** team `vn_ner_dl`, project `vi-ner-phoner`. Tên run `<mô hình>-<mức token>-seed<số>` (ví dụ `bilstm-crf-word-seed42`, `phobert-word-seed42`, `llm-k5-word-seed42`), thêm tag theo hướng làm. Log bằng `wandb.log(flatten_metrics(result, prefix="val"))` để cả nhóm có cùng tên khoá (`val/f1_micro`, `val/f1_macro`, `val/f1/<loại>`...). Ghi **thời gian mỗi epoch** (hoặc thời gian và chi phí mỗi lần gọi LLM) vào config của run để lên kế hoạch tuần 4.
- **File dự đoán (để phân tích lỗi):** mỗi run lưu dự đoán trên val và test bằng
  `save_predictions("results/predictions/<tên_run>_<val|test>.jsonl", sentences, pred_tags)`
  (định dạng và lý do ở đầu `src/common/predictions.py`). Thư mục `results/` bị gitignore; chia sẻ cho Nam bằng W&B Artifact (loại `predictions`) hoặc gửi file trực tiếp.
- **Mức token:** PhoBERT dùng `word` (đầu vào đã tách từ). BiLSTM-CRF chạy `word` trước, `syllable` sau.
- **So sánh word với syllable (tuần 5):** mô hình mức từ dự đoán xong thì đổi sang mức âm tiết bằng `word_to_syllable_tags(word_tokens, word_pred_tags, syllable_tokens)` rồi chấm với nhãn âm tiết gốc. Trần điểm khi đổi nhãn gốc là ~0,999 (train 0,9995; dev 0,9992; test 0,9988), nên chênh nhỏ hơn mức này không có ý nghĩa.
- **Code:** comment tiếng Việt; chạy từ thư mục gốc repo, file trong `src/` chạy bằng `python -m src.<thư_mục>.<tên>`; xem `docs/CONTRIBUTING.md`.
- **Git:** sửa `src/common/`, `configs/` hoặc `tests/` thì báo cả nhóm. Thay đổi dùng chung nên vào `main` rồi mỗi người `git merge main` vào nhánh của mình. Chạy `python -m pytest -q` trước khi mở PR.

## 4. Phần việc của Thuận (`feat/bilstm-crf`)

1. **Từ điển:** từ điển từ (chỉ từ tập train, có `<PAD>`, `<UNK>`) và từ điển ký tự. Giữ nguyên chữ hoa/thường ở mức ký tự (EDA: hình thái viết hoa/chữ số khác biệt theo loại thực thể).
2. **Dataset và collate:** padding theo batch, có mask và độ dài thật; có thể sắp theo độ dài để gom batch. Câu dài nhất 162 từ nên không cần cắt.
3. **CRF tự cài đặt** (không dùng `pytorch-crf` trong mô hình): thuật toán forward (log-sum-exp), loss NLL, Viterbi. Điểm của một chuỗi nhãn là $s(x,y)=\sum_i (A_{y_{i-1},y_i}+P_{i,y_i})$; nếu thêm trạng thái bắt đầu/kết thúc, ghi rõ trong code.
4. **Test độ đúng CRF** (`tests/test_crf.py`): trên tensor ngẫu nhiên, NLL và đường đi Viterbi của bản tự viết phải khớp `torchcrf` (đặt `start_transitions` và `end_transitions` về 0 nếu bản tự viết không có). Đây là cách chắc chắn nhất để biết CRF viết đúng.
5. **Mô hình:** word embedding + BiLSTM mức ký tự (lấy trạng thái cuối hai chiều), nối lại, đưa qua BiLSTM hai chiều, lớp tuyến tính, CRF. Khởi tạo word embedding bằng PhoW2V để tuần 3 (README của PhoW2V khuyến cáo chuẩn hoá dấu thanh trước khi dùng).
6. **Vòng huấn luyện:** Adam, dropout, gradient clipping, early stopping theo val micro-F1; log W&B; lưu checkpoint tốt nhất (`checkpoints/` và `*.pt` đã bị gitignore).
7. **Kiểm tra trước khi chạy đầy đủ:** overfit một batch nhỏ (loss phải về gần 0).
8. **Lưu dự đoán** val/test bằng `save_predictions` (mục 3).

**Xong khi:** `tests/test_crf.py` đạt, có **một run** `bilstm-crf-word-seed42` trên W&B với val micro-F1 và thời gian mỗi epoch, và file dự đoán val đã lưu.

## 5. Phần việc của Phong (`feat/pretrained`)

1. **Căn nhãn theo subword:** nhãn chỉ gán cho subword đầu của mỗi từ, các subword còn lại đặt `-100` (bỏ qua khi tính loss). Cần kiểm tra cách mã hoá của tokenizer PhoBERT (mã hoá từng từ rồi ghép là cách an toàn với tokenizer chậm) và viết **test nhỏ** rằng mọi từ đều có đúng một subword mang nhãn.
2. **Gộp về mức từ:** dự đoán lấy từ subword đầu của mỗi từ, đưa về chuỗi nhãn theo từ để dùng chung `compute_f1`.
3. **Vòng huấn luyện:** có thể dùng `Trainer` của HuggingFace hoặc vòng tự viết; dùng fp16, batch nhỏ vừa GPU. Giá trị khởi điểm gợi ý: learning rate 2e-5 đến 5e-5, 5-10 epoch (chỉ là điểm bắt đầu, chọn theo val F1). Early stopping theo val micro-F1; log W&B bằng `flatten_metrics`.
4. **Kiểm tra trước khi chạy đầy đủ:** overfit một batch nhỏ.
5. **Lưu dự đoán** val/test bằng `save_predictions` (mục 3).
6. Sau baseline: chuẩn bị XLM-R ở mức âm tiết (độ dài subword của XLM-R chưa đo, cần đo trước khi chọn `max_length`).

**Xong khi:** test căn nhãn đạt, có **một run** `phobert-word-seed42` trên W&B với val micro-F1 và thời gian mỗi epoch, và file dự đoán val đã lưu.

## 6. Phần việc của Nam (`feat/llm`, thư mục `src/llm/`)

**Bắt đầu (1-2 ngày đầu):** nhận lời mời vào repo GitHub và team W&B `vn_ner_dl`; `git clone`, tạo `.venv`, cài `requirements.txt`; tạo `.env` bằng API key W&B **của chính bạn** (xem README); chạy `python scripts/download_data.py` và `python -m pytest -q`; đọc `notebooks/EDA_phoner_covid19.ipynb` (đặc biệt ô ghi chú cuối) và `src/common/`. Nam không cần cài `torch` bản CUDA vì phần LLM không cần GPU.

1. **Prompt:** định nghĩa ngắn của 10 loại thực thể (xem nhãn trong `configs/labels.json` và EDA, đặc biệt các cặp dễ nhầm: LOCATION/ORGANIZATION, PATIENT_ID/AGE/DATE), cộng $k \in \{0, 5\}$ ví dụ lấy từ tập train (cố định bằng seed, ghi lại danh sách ví dụ đã dùng). Đầu ra yêu cầu là danh sách JSON (chuỗi thực thể, loại).
2. **Bộ đọc đầu ra:** đọc JSON từ LLM (có xử lý đầu ra hỏng/không phải JSON, loại lạ ngoài 10 loại) và **căn chuỗi thực thể về span trong câu** để ra chuỗi nhãn BIO cùng độ dài với câu (cần xử lý chuỗi xuất hiện nhiều lần trong câu). Viết test bằng đầu ra LLM giả (không gọi API) trong `tests/`.
3. **Chạy thử:** vài chục câu từ `load_test_subset(...)` ở cả k=0 và k=5; đo thời gian và chi phí mỗi câu để ước lượng cho 500 câu. Chấm bằng `compute_f1`.
4. **Lưu dự đoán** bằng `save_predictions(..., indices=<chỉ số trong tập test 3000 câu>)` (mục 3) để phân tích lỗi dùng chung được với hai hướng kia.
5. Ghi lại phiên bản mô hình, tham số (nhiệt độ...), ngày chạy vào config của run W&B để tái lập được.

**Xong khi:** prompt, bộ đọc đầu ra và căn span có test đạt; có **một run** LLM trên W&B (ví dụ `llm-k5-word-seed42`) trên tập con thử, kèm ước lượng thời gian và chi phí cho 500 câu.

## 7. Lịch tuần 3-6 (đề xuất)

Không có báo cáo tiến độ; cột "mốc nội bộ" chỉ để tự kiểm soát.

| Tuần | Thuận | Phong | Nam | Mốc nội bộ (không nộp) |
|---|---|---|---|---|
| 3 | Hoàn thiện BiLSTM-CRF (PhoW2V, mức syllable) | Hoàn thiện PhoBERT, bắt đầu XLM-R | Chạy LLM k=0 và k=5 trên 500 câu; bắt đầu script phân tích lỗi | Cả ba hướng có val F1 trên W&B |
| 4 | Thí nghiệm, ablation, 3 seed | Thí nghiệm, ablation, 3 seed | Biến thể prompt; script gộp kết quả 3 seed (trung bình ± độ lệch chuẩn) | Bảng kết quả đủ seed |
| 5 | So sánh word/syllable cho BiLSTM-CRF | So sánh word/syllable cho PhoBERT/XLM-R | Phân tích lỗi cho cả ba hướng; các mô hình fine-tune chấm lại trên đúng 500 câu | Có số liệu cho báo cáo |
| 6 | Viết báo cáo cuối: phần của mình + phần chung | như vậy | như vậy | Nộp báo cáo cuối |

## 8. Quyết định cần chốt (ghi kết quả vào đây khi xong)

| # | Câu hỏi | Mặc định tạm thời |
|---|---|---|
| 1 | Hạn nộp báo cáo cuối là ngày nào? | **[điền]** |
| 2 | Thông tin Nam để mời vào repo và W&B: họ tên, MSSV, GitHub username, email W&B | **[điền]** |
| 3 | F1 theo chế độ mặc định hay strict của seqeval? | Mặc định (đang cài đặt); nếu chọn strict thì cần thêm chế độ strict vào `metrics.py` |
| 4 | `pytorch-crf`: bỏ khỏi `requirements.txt` hay giữ chỉ để đối chiếu test? | Giữ chỉ để đối chiếu test |
| 5 | LLM dùng cho few-shot, ngân sách API, và ai giữ API key | **[điền]** (trước đây ghi tạm Claude Sonnet 5.5; cần xác nhận quyền truy cập và chi phí) |

## 9. Rủi ro và cách giảm

- **CRF sai ngầm (loss vẫn giảm nhưng kết quả kém):** test đối chiếu `torchcrf` ở mục 4.4.
- **Căn nhãn subword sai:** test ở mục 5.1 và so thử số thực thể sau khi gộp về mức từ.
- **Căn chuỗi thực thể của LLM về span sai:** test bằng đầu ra giả ở mục 6.2, và đối chiếu số thực thể với dữ liệu thật ở vài chục câu.
- **Thiếu bộ nhớ GPU (8GB):** fp16, giảm batch, chạy PhoBERT/XLM-R ở `max_length` đủ dùng thay vì 256 nếu cần (nhưng không cắt câu khi đánh giá).
- **Thời gian chạy chưa biết:** đo thời gian mỗi epoch ngay ở run đầu rồi nhân lên cho tuần 4 (3 seed x các cấu hình).
- **Phụ thuộc giữa người với người:** Nam cần file dự đoán của hai bạn cho tuần 5. Vì vậy `save_predictions` được thêm ngay từ baseline.
- **Hai bản dữ liệu hơi lệch nhau (~0,3% câu):** đã xử lý trong `alignment.py`; không cần làm thêm.

## 10. Lệnh hay dùng

```powershell
git checkout main; git pull                   # lấy thay đổi chung mới nhất
git checkout feat/bilstm-crf; git merge main  # (Phong: feat/pretrained, Nam: feat/llm) cập nhật nhánh của mình
python -m pytest -q                            # chạy test (32 test hiện có)
python -m src.bilstm_crf.train                 # ví dụ chạy file trong src/ (dấu chấm, không có .py)
```
