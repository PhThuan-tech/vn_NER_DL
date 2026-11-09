# Kế hoạch tuần 2: data loader và baseline đầu tiên

Tài liệu bàn giao cho Thuận (`feat/bilstm-crf`) và Phong (`feat/pretrained`). Căn cứ: bảng kế hoạch 6 tuần trong proposal (tuần 2 = "Data loader, baseline đầu tiên").
Mốc thời gian tính từ commit đầu tiên ngày 05/11/2026 (tuần 1 ≈ 05-11/11, **tuần 2 ≈ 12-18/11**); hạn nộp thật xem mục 6.

## 1. Hiện trạng (kiểm tra ngày 09/11)

| Hạng mục | Trạng thái |
|---|---|
| Đọc dữ liệu, danh sách nhãn (`configs/labels.json`), metric F1 (`src/common/`) | Xong, có test |
| EDA (`notebooks/EDA_phoner_covid19.ipynb`) | Xong; kết luận ở ô ghi chú cuối notebook |
| Môi trường: `torch 2.11+cu128`, GPU RTX 4060 hoạt động, W&B kết nối được (run `smoke-test`) | Xong (máy Thuận) |
| Hàm đổi nhãn word <-> syllable (`src/common/alignment.py`) | Mới thêm, có test |
| 500 câu test cố định cho LLM (`configs/test_subset_500.json`, `load_test_subset`) | Mới thêm, có test |
| Code mô hình, vòng huấn luyện, run huấn luyện trên W&B | **Chưa có** (cả hai nhánh) |

## 2. Quy ước chung (cả hai tuân theo)

- **Dữ liệu và đánh giá:** dùng `src/common/data.py` và `src/common/metrics.py`, không viết lại. Chọn checkpoint theo **val micro-F1**; tập test chỉ chạy **một lần ở cuối** mỗi cấu hình.
- **Không cắt câu khi đánh giá.** Chỉ cắt khi huấn luyện nếu cần. Với PhoBERT, `max_length=256` không cắt câu nào (câu dài nhất 184 subword).
- **Seed:** 42, 43, 44 (tuần 2 chỉ cần chạy seed 42).
- **W&B:** team `vn_ner_dl`, project `vi-ner-phoner`. Tên run `<mô hình>-<mức token>-seed<số>` (ví dụ `bilstm-crf-word-seed42`, `phobert-word-seed42`), thêm tag theo hướng làm. Log bằng `wandb.log(flatten_metrics(result, prefix="val"))` để hai người có cùng tên khoá (`val/f1_micro`, `val/f1_macro`, `val/f1/<loại>`...). Ghi lại **thời gian mỗi epoch** vào config của run để lên kế hoạch tuần 4.
- **Mức token:** PhoBERT dùng `word` (đầu vào đã tách từ). BiLSTM-CRF chạy `word` trước, `syllable` sau.
- **So sánh word với syllable (tuần 5):** mô hình mức từ dự đoán xong thì đổi sang mức âm tiết bằng `word_to_syllable_tags(word_tokens, word_pred_tags, syllable_tokens)` rồi chấm với nhãn âm tiết gốc. Trần điểm khi đổi nhãn gốc là ~0,999 (train 0,9995; dev 0,9992; test 0,9988), nên chênh nhỏ hơn mức này không có ý nghĩa.
- **Code:** comment tiếng Việt; chạy từ thư mục gốc repo, file trong `src/` chạy bằng `python -m src.<thư_mục>.<tên>`; xem `docs/CONTRIBUTING.md`.
- **Git:** sửa `src/common/`, `configs/` hoặc `tests/` thì báo người kia. Thay đổi dùng chung nên vào `main` rồi cả hai `git merge main` vào nhánh của mình. Chạy `python -m pytest -q` trước khi mở PR.

## 3. Phần việc của Thuận (`feat/bilstm-crf`, thư mục `src/bilstm_crf/`)

1. **Từ điển:** từ điển từ (chỉ từ tập train, có `<PAD>`, `<UNK>`) và từ điển ký tự. Giữ nguyên chữ hoa/thường ở mức ký tự (EDA: hình thái viết hoa/chữ số khác biệt theo loại thực thể).
2. **Dataset và collate:** padding theo batch, có mask và độ dài thật; có thể sắp theo độ dài để gom batch. Câu dài nhất 162 từ nên không cần cắt.
3. **CRF tự cài đặt** (không dùng `pytorch-crf` trong mô hình): thuật toán forward (log-sum-exp), loss NLL, Viterbi. Khớp công thức proposal $s(x,y)=\sum_i (A_{y_{i-1},y_i}+P_{i,y_i})$; nếu thêm trạng thái bắt đầu/kết thúc, ghi rõ trong code.
4. **Test độ đúng CRF** (`tests/test_crf.py`): trên tensor ngẫu nhiên, NLL và đường đi Viterbi của bản tự viết phải khớp `torchcrf` (đặt `start_transitions` và `end_transitions` về 0 nếu bản tự viết không có). Đây là cách chắc chắn nhất để biết CRF viết đúng.
5. **Mô hình:** word embedding + BiLSTM mức ký tự (lấy trạng thái cuối hai chiều), nối lại, đưa qua BiLSTM hai chiều, lớp tuyến tính, CRF. Khởi tạo word embedding bằng PhoW2V để tuần 3 (README của PhoW2V khuyến cáo chuẩn hoá dấu thanh trước khi dùng).
6. **Vòng huấn luyện:** Adam, dropout, gradient clipping, early stopping theo val micro-F1; log W&B; lưu checkpoint tốt nhất (`checkpoints/` và `*.pt` đã bị gitignore).
7. **Kiểm tra trước khi chạy đầy đủ:** overfit một batch nhỏ (loss phải về gần 0).

**Xong khi:** `tests/test_crf.py` đạt, có **một run** `bilstm-crf-word-seed42` trên W&B với val micro-F1 và thời gian mỗi epoch.

## 4. Phần việc của Phong (`feat/pretrained`, thư mục `src/pretrained/`)

1. **Căn nhãn theo subword:** nhãn chỉ gán cho subword đầu của mỗi từ, các subword còn lại đặt `-100` (bỏ qua khi tính loss). Cần kiểm tra cách mã hoá của tokenizer PhoBERT (mã hoá từng từ rồi ghép là cách an toàn với tokenizer chậm) và viết **test nhỏ** rằng mọi từ đều có đúng một subword mang nhãn.
2. **Gộp về mức từ:** dự đoán lấy từ subword đầu của mỗi từ, đưa về chuỗi nhãn theo từ để dùng chung `compute_f1`.
3. **Vòng huấn luyện:** có thể dùng `Trainer` của HuggingFace hoặc vòng tự viết; dùng fp16, batch nhỏ vừa GPU. Giá trị khởi điểm gợi ý: learning rate 2e-5 đến 5e-5, 5-10 epoch (chỉ là điểm bắt đầu, chọn theo val F1). Early stopping theo val micro-F1; log W&B bằng `flatten_metrics`.
4. **Kiểm tra trước khi chạy đầy đủ:** overfit một batch nhỏ.
5. Sau baseline: chuẩn bị XLM-R ở mức âm tiết (độ dài subword của XLM-R chưa đo, cần đo trước khi chọn `max_length`).

**Xong khi:** test căn nhãn đạt, có **một run** `phobert-word-seed42` trên W&B với val micro-F1 và thời gian mỗi epoch.

## 5. Điều chỉnh lịch tuần 3-6 (đề xuất, cần cả hai đồng ý)

- **Tuần 4:** bắt đầu viết prompt và bộ đọc JSON cho LLM few-shot song song với thí nghiệm (việc này nhẹ GPU và độc lập), để tuần 5 chỉ còn chạy và phân tích. Tuần 5 hiện ôm cả so sánh word/syllable, LLM và phân tích lỗi.
- Tuần 5: LLM chạy trên `load_test_subset(...)` (500 câu cố định); các mô hình fine-tune chấm lại trên đúng 500 câu này.

## 6. Quyết định cần chốt (ghi kết quả vào đây khi xong)

| # | Câu hỏi | Mặc định tạm thời |
|---|---|---|
| 1 | Hạn milestone report và báo cáo cuối là ngày nào? | **[điền]** |
| 2 | Ai làm LLM few-shot? README ghi Thuận, bảng kế hoạch ghi "Cả hai" | Cả hai; đề xuất Thuận viết prompt/parser và chạy, Phong phân tích lỗi (cần xác nhận) |
| 3 | F1 theo chế độ mặc định hay strict của seqeval? | Mặc định (đang cài đặt); nếu chọn strict thì cần thêm chế độ strict vào `metrics.py` |
| 4 | `pytorch-crf`: bỏ khỏi `requirements.txt` hay giữ chỉ để đối chiếu test? | Giữ chỉ để đối chiếu test |
| 5 | Tên LLM dùng cho few-shot | Claude Sonnet 5.5 (đang ghi trong proposal, cần xác nhận quyền truy cập và chi phí) |
| 6 | Proposal còn `\todo{số nhóm}`; trạng thái xin dữ liệu VLSP | **[điền]** |

## 7. Rủi ro và cách giảm

- **CRF sai ngầm (loss vẫn giảm nhưng kết quả kém):** test đối chiếu `torchcrf` ở mục 3.4.
- **Căn nhãn subword sai:** test ở mục 4.1 và so thử số thực thể sau khi gộp về mức từ.
- **Thiếu bộ nhớ GPU (8GB):** fp16, giảm batch, chạy PhoBERT/XLM-R ở `max_length` đủ dùng thay vì 256 nếu cần (nhưng không cắt câu khi đánh giá).
- **Thời gian chạy chưa biết:** đo thời gian mỗi epoch ngay ở run đầu rồi nhân lên cho tuần 4 (3 seed x các cấu hình).
- **Hai bản dữ liệu hơi lệch nhau (~0,3% câu):** đã xử lý trong `alignment.py`; không cần làm thêm.

## 8. Lệnh hay dùng

```powershell
git checkout main; git pull                   # lấy thay đổi chung mới nhất
git checkout feat/bilstm-crf; git merge main  # (Phong: feat/pretrained) cập nhật nhánh của mình
python -m pytest -q                            # chạy test (28 test hiện có)
python -m src.bilstm_crf.train                 # ví dụ chạy file trong src/ (dấu chấm, không có .py)
```
