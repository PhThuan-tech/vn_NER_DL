# Kế hoạch tuần 2-6 (nhóm 2 người: Thuận và Phong)

Tài liệu phân công cho **Thuận** (`feat/bilstm-crf` và `feat/llm`) và **Phong** (`feat/pretrained`). Nhóm chỉ nộp **báo cáo cuối**, không có proposal hay báo cáo tiến độ; các mốc dưới đây là mốc nội bộ để tự theo dõi.
Mốc thời gian tính từ commit đầu tiên ngày 05/11/2026 (**tuần 2 ≈ 12-18/11**); hạn nộp báo cáo cuối xem mục 8.
Đề tài vốn thiết kế cho ba người (ba hướng); nhóm hai người nên **Thuận phụ trách hai hướng** (BiLSTM-CRF và LLM few-shot), Phong phụ trách hướng còn lại.

## 1. Hiện trạng (cập nhật 13/11)

| Hạng mục | Trạng thái |
|---|---|
| Đọc dữ liệu, danh sách nhãn (`configs/labels.json`), metric F1 (`src/common/`) | Xong, có test |
| EDA (`notebooks/EDA_phoner_covid19.ipynb`) | Xong; kết luận ở ô ghi chú cuối notebook |
| Đổi nhãn word <-> syllable (`src/common/alignment.py`), 500 câu test cố định (`configs/test_subset_500.json`), định dạng file dự đoán (`src/common/predictions.py`) | Xong, có test |
| BiLSTM-CRF (`src/bilstm_crf/`, hướng dẫn ở `docs/BILSTM_CRF_HUONG_DAN.md`) | **Xong tuần 2**, đã push lên `origin/feat/bilstm-crf` (chưa merge vào `main`); 47 test đạt |
| Baseline BiLSTM-CRF mức từ, seed 42 (cấu hình mặc định) | Val micro-F1 **0,9382** (epoch 24), 48,8 giây/epoch; run W&B `bilstm-crf-word-seed42` |
| PhoBERT / XLM-R (`src/pretrained/`) | Chưa thấy trên GitHub (chưa có nhánh `feat/pretrained`) |
| LLM few-shot (`src/llm/`) | Chưa bắt đầu |

## 2. Chia việc

| | Thuận | Phong |
|---|---|---|
| Hướng | BiLSTM-CRF tự cài đặt; LLM few-shot; phân tích lỗi | PhoBERT, XLM-R |
| Nhánh / thư mục | `feat/bilstm-crf` / `src/bilstm_crf/`; `feat/llm` / `src/llm/` | `feat/pretrained` / `src/pretrained/` |
| Máy | GPU cho BiLSTM-CRF; **LLM gọi API, không cần GPU** | GPU |
| Tuần 2 | Mục 4 (xong) và bắt đầu mục 6 | Mục 5 |

**Phong gửi cho Thuận** dự đoán val và test của PhoBERT/XLM-R (mục 3, "File dự đoán") để Thuận phân tích lỗi cho cả ba hướng.

**Lưu ý khối lượng:** Thuận giữ hai hướng và phân tích lỗi nên nặng hơn. Hai bạn có thể cân bằng bằng cách để Phong viết thêm script gộp kết quả 3 seed (trung bình ± độ lệch chuẩn) và tự phân tích lỗi cho PhoBERT/XLM-R bằng cùng công cụ; nếu đồng ý thì ghi vào mục 8.

## 3. Quy ước chung

- **Dữ liệu và đánh giá:** dùng `src/common/data.py` và `src/common/metrics.py`, không viết lại. Chọn checkpoint theo **val micro-F1**; tập test chỉ chạy **một lần ở cuối** mỗi cấu hình.
- **Không cắt câu khi đánh giá.** Chỉ cắt khi huấn luyện nếu cần. Với PhoBERT, `max_length=256` không cắt câu nào (câu dài nhất 184 subword).
- **Seed:** 42, 43, 44.
- **W&B:** team `vn_ner_dl`, project `vi-ner-phoner`. Tên run `<mô hình>-<mức token>-seed<số>` (ví dụ `bilstm-crf-word-seed42`, `phobert-word-seed42`, `llm-k5-word-seed42`), thêm tag theo hướng làm. Log bằng `wandb.log(flatten_metrics(result, prefix="val"))` để hai người có cùng tên khoá (`val/f1_micro`, `val/f1_macro`, `val/f1/<loại>`...). Ghi **thời gian mỗi epoch** (hoặc thời gian và chi phí mỗi lần gọi LLM) vào config của run.
- **File dự đoán (để phân tích lỗi):** mỗi run lưu dự đoán trên val và test bằng
  `save_predictions("results/predictions/<tên_run>_<val|test>.jsonl", sentences, pred_tags)`
  (định dạng và lý do ở đầu `src/common/predictions.py`). Thư mục `results/` bị gitignore; chia sẻ bằng W&B Artifact (loại `predictions`) hoặc gửi file trực tiếp.
- **Mức token:** PhoBERT dùng `word` (đầu vào đã tách từ). BiLSTM-CRF chạy cả `word` và `syllable`.
- **So sánh word với syllable:** mô hình mức từ dự đoán xong thì đổi sang mức âm tiết bằng `word_to_syllable_tags(word_tokens, word_pred_tags, syllable_tokens)` rồi chấm với nhãn âm tiết gốc. Trần điểm khi đổi nhãn gốc là ~0,999, nên chênh nhỏ hơn mức này không có ý nghĩa.
- **Code:** comment tiếng Việt; chạy từ thư mục gốc repo, file trong `src/` chạy bằng `python -m src.<thư_mục>.<tên>`; xem `docs/CONTRIBUTING.md`.
- **Git:** sửa `src/common/`, `configs/` hoặc `tests/` thì báo người kia. Thay đổi dùng chung nên vào `main` rồi mỗi người `git merge main` vào nhánh của mình. Chạy `python -m pytest -q` trước khi mở PR.

## 4. Phần việc của Thuận: BiLSTM-CRF (`feat/bilstm-crf`)

**Tuần 2 (đã xong):** từ điển và Dataset/collate, CRF tự cài đặt có test đối chiếu `torchcrf`, mô hình char-BiLSTM + BiLSTM + CRF, vòng huấn luyện có early stopping và log W&B, lưu dự đoán, kiểm tra học thuộc một batch nhỏ. Kết quả: xem mục 1.

**Tuần 3-4 (còn lại):**
1. Chạy mức `syllable` (`--level syllable --wandb`, khoảng 30 phút).
2. Tăng tốc bằng cách xếp batch theo độ dài câu (khoảng 20-25 lần chạy phía sau, nên có lợi nếu làm sớm).
3. Khởi tạo embedding từ bằng PhoW2V (bản 100 chiều khớp `word_dim=100`); kiểm tra độ phủ từ điển, chú ý chuẩn hoá dấu thanh theo README của PhoW2V và việc code đang chuẩn hoá từ (chữ thường, chữ số thành `0`).
4. Thêm tuỳ chọn ablation: bỏ nhánh ký tự, bỏ CRF (softmax từng token), có/không PhoW2V.
5. Tinh chỉnh vài siêu tham số (learning rate, dropout, kích thước ẩn) theo **val F1**, không dùng test.
6. Chốt cấu hình, chạy 3 seed cho mỗi mức token, chấm test **một lần** (`--eval-test`), lưu dự đoán val và test.

**Xong tuần 3-4 khi:** có bảng val F1 (trung bình ± độ lệch chuẩn, 3 seed) cho `word` và `syllable`, kết quả ablation, và dự đoán val/test đã lưu.

## 5. Phần việc của Phong: PhoBERT, XLM-R (`feat/pretrained`)

1. **Căn nhãn theo subword:** nhãn chỉ gán cho subword đầu của mỗi từ, các subword còn lại đặt `-100` (bỏ qua khi tính loss). Cần kiểm tra cách mã hoá của tokenizer PhoBERT (mã hoá từng từ rồi ghép là cách an toàn với tokenizer chậm) và viết **test nhỏ** rằng mọi từ đều có đúng một subword mang nhãn.
2. **Gộp về mức từ:** dự đoán lấy từ subword đầu của mỗi từ, đưa về chuỗi nhãn theo từ để dùng chung `compute_f1`.
3. **Vòng huấn luyện:** có thể dùng `Trainer` của HuggingFace hoặc vòng tự viết; dùng fp16, batch nhỏ vừa GPU. Giá trị khởi điểm gợi ý: learning rate 2e-5 đến 5e-5, 5-10 epoch (chỉ là điểm bắt đầu, chọn theo val F1). Early stopping theo val micro-F1; log W&B bằng `flatten_metrics`.
4. **Kiểm tra trước khi chạy đầy đủ:** overfit một batch nhỏ.
5. **Lưu dự đoán** val/test bằng `save_predictions` (mục 3) và gửi cho Thuận.
6. Sau baseline: XLM-R ở mức âm tiết (độ dài subword của XLM-R chưa đo, cần đo trước khi chọn `max_length`).

**Xong tuần 2 khi:** test căn nhãn đạt, có **một run** `phobert-word-seed42` trên W&B với val micro-F1 và thời gian mỗi epoch, và file dự đoán val đã lưu.

## 6. Phần việc của Thuận: LLM few-shot và phân tích lỗi (`feat/llm`, `src/llm/`)

**Cách xếp lịch:** các lần chạy BiLSTM-CRF chiếm GPU khoảng 25-30 phút mỗi lần, còn phần LLM chỉ gọi API. Nên viết prompt, bộ đọc đầu ra và chạy LLM **trong lúc GPU đang huấn luyện** thay vì chờ.

1. **Prompt:** định nghĩa ngắn của 10 loại thực thể (xem nhãn trong `configs/labels.json` và EDA, đặc biệt các cặp dễ nhầm: LOCATION/ORGANIZATION, PATIENT_ID/AGE/DATE), cộng $k \in \{0, 5\}$ ví dụ lấy từ tập train (cố định bằng seed, ghi lại danh sách ví dụ đã dùng). Đầu ra yêu cầu là danh sách JSON (chuỗi thực thể, loại).
2. **Bộ đọc đầu ra:** đọc JSON từ LLM (có xử lý đầu ra hỏng/không phải JSON, loại lạ ngoài 10 loại) và **căn chuỗi thực thể về span trong câu** để ra chuỗi nhãn BIO cùng độ dài với câu (cần xử lý chuỗi xuất hiện nhiều lần trong câu). Viết test bằng đầu ra LLM giả (không gọi API) trong `tests/`.
3. **Chạy thử:** vài chục câu từ `load_test_subset(...)` ở cả k=0 và k=5; đo thời gian và chi phí mỗi câu để ước lượng cho 500 câu. Chấm bằng `compute_f1`.
4. **Chạy chính thức:** 500 câu cố định ở k=0 và k=5; lưu dự đoán bằng `save_predictions(..., indices=<chỉ số trong tập test 3000 câu>)`. Các mô hình fine-tune được chấm lại trên đúng 500 câu này.
5. **Phân tích lỗi** (sai biên và nhầm loại, chú trọng các loại hiếm và các cặp dễ nhầm) cho cả ba hướng, dùng chung file dự đoán.
6. Ghi lại phiên bản mô hình, tham số (nhiệt độ...), ngày chạy vào config của run W&B để tái lập được.

**Xong khi:** prompt, bộ đọc đầu ra và căn span có test đạt; có **một run** LLM trên W&B (ví dụ `llm-k5-word-seed42`) trên tập con thử, kèm ước lượng thời gian và chi phí cho 500 câu.

## 7. Lịch tuần 3-6 (đề xuất)

Không có báo cáo tiến độ; cột "mốc nội bộ" chỉ để tự kiểm soát.

| Tuần | Thuận | Phong | Mốc nội bộ (không nộp) |
|---|---|---|---|
| 3 | BiLSTM-CRF mức `syllable`, tăng tốc, PhoW2V; viết prompt, bộ đọc đầu ra và test cho LLM | Hoàn thiện PhoBERT, bắt đầu XLM-R | Cả hai hướng fine-tune có val F1 trên W&B; LLM chạy thử được |
| 4 | Ablation, tinh chỉnh, 3 seed (GPU chạy nền); trong lúc đó chạy LLM k=0 và k=5 trên 500 câu | Thí nghiệm, ablation, 3 seed | Bảng kết quả đủ seed; có kết quả LLM |
| 5 | So sánh word/syllable cho BiLSTM-CRF; phân tích lỗi cho cả ba hướng | So sánh word/syllable cho PhoBERT/XLM-R; gửi dự đoán val/test cho Thuận | Có số liệu cho báo cáo |
| 6 | Viết báo cáo cuối: phần của mình (BiLSTM-CRF, LLM, phân tích lỗi) và phần chung | Viết phần PhoBERT/XLM-R và phần chung | Nộp báo cáo cuối |

**Nếu thiếu thời gian, cắt theo thứ tự này** (từ ít quan trọng nhất): biến thể prompt LLM, ablation tuỳ chọn, tinh chỉnh siêu tham số rộng, XLM-R. Giữ lại: ba baseline có 3 seed, so sánh word/syllable, LLM k=5 trên 500 câu, phân tích lỗi.

## 8. Quyết định cần chốt (ghi kết quả vào đây khi xong)

| # | Câu hỏi | Mặc định tạm thời |
|---|---|---|
| 1 | Hạn nộp báo cáo cuối là ngày nào? | **[điền]** |
| 2 | F1 theo chế độ mặc định hay strict của seqeval? | Mặc định (đang cài đặt); nếu chọn strict thì cần thêm chế độ strict vào `metrics.py`. Vì dự đoán đã lưu ra file nên chấm lại không cần huấn luyện lại |
| 3 | `pytorch-crf`: bỏ khỏi `requirements.txt` hay giữ chỉ để đối chiếu test? | Giữ chỉ để đối chiếu test |
| 4 | LLM dùng cho few-shot, ngân sách API, và ai giữ API key | **[điền]** (Thuận phụ trách; cần xác nhận quyền truy cập và chi phí) |
| 5 | Có cân bằng khối lượng như gợi ý ở mục 2 (Phong viết script gộp 3 seed và tự phân tích lỗi PhoBERT/XLM-R) không? | **[chưa quyết]** |

## 9. Rủi ro và cách giảm

- **CRF sai ngầm (loss vẫn giảm nhưng kết quả kém):** đã có test đối chiếu `torchcrf` và vét cạn (`tests/test_crf.py`).
- **Căn nhãn subword sai:** test ở mục 5.1 và so thử số thực thể sau khi gộp về mức từ.
- **Căn chuỗi thực thể của LLM về span sai:** test bằng đầu ra giả ở mục 6.2, và đối chiếu số thực thể với dữ liệu thật ở vài chục câu.
- **Thuận ôm hai hướng và phân tích lỗi:** xếp việc API chạy song song với GPU (mục 6), ưu tiên theo mục 7, và cân nhắc phương án cân bằng ở mục 2.
- **Thiếu bộ nhớ GPU (8GB):** fp16, giảm batch, chạy PhoBERT/XLM-R ở `max_length` đủ dùng thay vì 256 nếu cần (nhưng không cắt câu khi đánh giá).
- **Thời gian chạy:** BiLSTM-CRF khoảng 49 giây/epoch (đo thật ở baseline), tức khoảng 25-27 phút mỗi lần chạy; số lần chạy phía sau là nhiều (3 seed x 2 mức x ablation), nên mục 4.2 (tăng tốc) đáng làm sớm.
- **Phụ thuộc giữa hai người:** Thuận cần dự đoán val/test của Phong cho phân tích lỗi tuần 5; vì vậy `save_predictions` được dùng ngay từ baseline.
- **Hai bản dữ liệu hơi lệch nhau (~0,3% câu):** đã xử lý trong `alignment.py`; không cần làm thêm.

## 10. Lệnh hay dùng

```powershell
git checkout main; git pull                   # lấy thay đổi chung mới nhất
git checkout feat/bilstm-crf; git merge main  # (Phong: feat/pretrained) cập nhật nhánh của mình
python -m pytest -q                            # chạy test (47 test hiện có)
python -m src.bilstm_crf.train --wandb         # ví dụ chạy file trong src/ (dấu chấm, không có .py)
```
