# Checklist tiến độ (hạn nộp báo cáo: Chủ nhật 06/12/2026)

Cập nhật lần đầu 15/11/2026. Lịch và lý do xếp việc: [PLAN_TUAN_3_4_5.md](PLAN_TUAN_3_4_5.md). **Sửa file này trực tiếp rồi commit** để cả hai cùng thấy.

## Cách dùng

- **Tích xong:** đổi `[ ]` thành `[x]` ở cột *Xong*.
- **Cột "Hoàn thành" ghi ngày và tuần LÀM XONG THẬT**, dạng `ngày (tuần N)`. Việc được xếp ở tuần sau nhưng làm xong sớm thì ghi tuần đã làm và thêm *sớm*: ví dụ việc hạn tuần 4, làm xong ngày 23/11 thì ghi `23/11 (tuần 3, sớm)`. Làm sau hạn thì ghi *trễ*.
- **Mức:** *Bắt buộc* (thiếu là báo cáo thiếu), *Nên có*, *Tuỳ chọn* (cắt đầu tiên nếu trễ, xem mục 6 của plan).
- **Người làm:** *Thuận*, *Phong*, hoặc *Cả hai* (cả hai cùng làm hoặc cùng tham gia). Cột *Số* chỉ là số thứ tự để tham chiếu (ví dụ "việc 4").
- **Ước lượng:** thời gian máy chạy là số đo thật (có ghi "máy"); thời gian người làm là **ước lượng sơ bộ**, chỉnh lại sau tuần đầu theo thực tế.
- **Tuần:** tuần 1 = 05-11/11, tuần 2 = 12-18/11, **tuần 3 = 19-25/11, tuần 4 = 26/11-02/12, tuần 5 = 03-06/12**.
- Mốc cứng: **đóng băng thí nghiệm 29/11**, **nộp 06/12**.

## Chốt ngay (hạn 17/11)

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 1 | Xác nhận hạn nộp 06/12; hỏi giảng viên định dạng báo cáo (số trang, mẫu, có nộp kèm code hay slide không) | Cả hai | Bắt buộc | 17/11 | ~30 phút | [ ] | |
| 2 | Chốt LLM dùng cho few-shot, ngân sách API, ai giữ key | Thuận | Bắt buộc | 17/11 | ~1h | [x] | 17/11 (Gemini `gemini-3.1-flash-lite`, gói miễn phí 15 lượt/phút, 500 lượt/ngày; Thuận giữ key) |
| 3 | Chốt F1 mặc định hay strict (đề xuất: mặc định, ghi rõ trong báo cáo) | Cả hai | Bắt buộc | 17/11 | ~10 phút | [ ] | |
| 4 | Chốt cân bằng khối lượng: Phong viết script gộp 3 seed + sinh bảng, và tự phân tích lỗi PhoBERT/XLM-R | Cả hai | Nên có | 17/11 | ~10 phút | [ ] | |

## Đã xong trước đây (tuần 1-2)

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 5 | Khung repo, README, CONTRIBUTING, W&B (team, key) | Cả hai | Bắt buộc | 05/11 | | [x] | 05/11 (tuần 1) |
| 6 | Code dùng chung: đọc dữ liệu, metric F1, nhãn, test, notebook EDA | Thuận | Bắt buộc | 06/11 | | [x] | 06/11 (tuần 1) |
| 7 | Đổi nhãn word sang syllable, 500 câu test cố định, định dạng file dự đoán chung | Thuận | Bắt buộc | 12/11 | | [x] | trước 13/11 (tuần 2) |
| 8 | BiLSTM-CRF: từ điển, CRF tự cài đặt, mô hình, huấn luyện; test đối chiếu `torchcrf`; baseline val F1 0,9382 | Thuận | Bắt buộc | 18/11 | | [x] | 13/11 (tuần 2) |
| 9 | Tăng tốc huấn luyện (48,8 sang 10,5 giây/epoch), cờ ablation, nạp PhoW2V, chuẩn hoá NFC | Thuận | Bắt buộc | 18/11 | | [x] | 13/11 (tuần 2) |
| 10 | Lưới giai đoạn 1: 4 cấu hình x 3 seed (word/syllable, có/không PhoW2V) | Thuận | Bắt buộc | 18/11 | máy ~55 phút | [x] | 13/11 (tuần 2) |
| 11 | `evaluate.py` (chấm test từ checkpoint, từ chối chấm lần hai), script lưới, log val loss/train F1, trần 50 epoch | Thuận | Bắt buộc | 18/11 | | [x] | 15/11 (tuần 2) |
| 12 | Plan tuần 3-5 và checklist này | Thuận | Bắt buộc | 15/11 | | [x] | 15/11 (tuần 2) |

## Tuần 2, phần còn lại (đến 18/11)

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 13 | Chạy lưới giai đoạn 2 mức word: bản đầy đủ + `no-char` + `no-crf`, 3 seed, `-Wandb` (chạy nền/qua đêm) | Thuận | Bắt buộc | 16/11 | máy ~55 phút | [x] | 15/11 (xong 20:53; thực tế ~76 phút) |
| 14 | Chạy lưới giai đoạn 2 baseline syllable, 3 seed | Thuận | Bắt buộc | 16/11 | máy ~25 phút | [x] | 15/11 (xong 21:22; thực tế ~28 phút) |
| 15 | Kiểm tra không run nào của cấu hình chốt bị chạm trần 50 epoch (có dòng "CẢNH BÁO"); nếu có thì chạy lại | Thuận | Bắt buộc | 17/11 | ~10 phút | [x] | 15/11 (12 run đều dừng vì patience, nhiều nhất 45 epoch) |
| 16 | Chấm test một lần cho word và syllable (`-Stage 3`), lưu dự đoán test | Thuận | Bắt buộc | 17/11 | máy ~5 phút | [x] | 15/11 (21:26) |
| 17 | Commit, mở PR #2 `feat/bilstm-crf` vào `main`, merge, báo Phong `git merge main` | Thuận | Bắt buộc | 17/11 | ~20 phút | [x] | 17/11 (PR #2 và PR #3 đã merge vào `main`; còn báo Phong `git merge main`) |
| 18 | Push code đầu tiên lên `feat/pretrained` (dù chưa chạy xong) | Phong | Bắt buộc | 17/11 | | [ ] | |
| 19 | Căn nhãn theo subword (nhãn ở subword đầu, còn lại -100) + test: mọi từ có đúng một subword mang nhãn | Phong | Bắt buộc | 18/11 | ~3-4h | [ ] | |

## Tuần 3 (19-25/11): cả ba hướng có số liệu

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 20 | LLM: prompt (định nghĩa 10 loại, k=0 và k=5 ví dụ cố định theo seed, ghi lại danh sách ví dụ) | Thuận | Bắt buộc | 20/11 | ~3h | [x] | 17/11 (prompt v2, 10 loại theo quy ước gán nhãn thật) |
| 21 | LLM: bộ đọc JSON (xử lý đầu ra hỏng, loại lạ) + căn chuỗi thực thể về span + **test bằng đầu ra giả** | Thuận | Bắt buộc | 21/11 | ~5h | [x] | 17/11 (`src/llm/parse.py`, 23 test, vòng tròn nhãn gốc F1 0,9997) |
| 22 | LLM: pilot 30-50 câu, k=0 và k=5; đo thời gian và chi phí mỗi câu; ước lượng cho 500 câu | Thuận | Bắt buộc | 22/11 | ~2h | [x] | 17/11 (val: v2 k=5 0,918 / k=0 0,906 trên 40 câu; mẫu mới 0,918 / 0,902; ~1,7 giây, ~1.600+90 token mỗi câu với k=5) |
| 23 | LLM: **chạy chính thức 500 câu** (k=5 trước, rồi k=0), lưu dự đoán bằng `save_predictions(..., indices=...)`, log W&B | Thuận | Bắt buộc | 25/11 | ~2-4h (chờ API, chưa đo) | [x] | 17/11 (test 500 câu: k=5 micro-F1 0,8921; k=0 0,8768; lưu `llm-k{5,0}-word-seed42_test.jsonl`) |
| 24 | Công cụ chấm trên 500 câu từ file dự đoán test 3000 câu (+ test) | Thuận | Bắt buộc | 23/11 | ~2h | [x] | 17/11 (`src/common/score.py`, lệnh `score`/`table`, chấm trên 500 câu từ file dự đoán) |
| 25 | Công cụ so sánh word với syllable (`word_to_syllable_tags`, chấm lại với nhãn syllable gốc) (+ test) | Thuận | Bắt buộc | 24/11 | ~2h | [x] | 17/11 (`--unit syllable` đổi dự đoán word sang âm tiết; 11 test, trần đổi nhãn >= 0,998) |
| 26 | Công cụ phân tích lỗi (đúng / sai biên / nhầm loại / bỏ sót / thừa) (+ test); chạy thử trên BiLSTM-CRF | Thuận | Bắt buộc | 25/11 | ~5h | [x] | 17/11 (`src/common/errors.py`, 16 test, hệ thức khớp `compute_f1`; chạy thử trên BiLSTM-CRF và LLM k=5) |
| 27 | Khung báo cáo (mục lục, ai viết mục nào, bảng/hình lấy từ đâu) + viết phần phương pháp BiLSTM-CRF | Thuận | Bắt buộc | 25/11 | ~4h | [x] | 18/11 (tuần 2, sớm): `docs/BAO_CAO_KHUNG.md` (mục lục, người viết, nguồn, số đã chốt), `docs/BAO_CAO_3_1_BILSTM_CRF.md` (bản nháp mục 3.1; còn điền loại GPU); **chờ việc 1 để chỉnh số trang** |
| 28 | Gộp dự đoán về mức từ; kiểm tra tokenizer với token NFD (hoặc tự chuẩn hoá NFC, giữ nguyên số token) | Phong | Bắt buộc | 20/11 | ~2h | [ ] | |
| 29 | Vòng huấn luyện PhoBERT + kiểm tra overfit batch nhỏ + log W&B; run `phobert-word-seed42` | Phong | Bắt buộc | 21/11 | ~4h | [ ] | |
| 30 | Gửi dự đoán val của `phobert-word-seed42` cho Thuận (kiểm tra định dạng sớm) | Phong | Bắt buộc | 22/11 | ~15 phút | [ ] | |
| 31 | PhoBERT 3 seed (42, 43, 44); chọn learning rate và số epoch **theo val**, không dùng test | Phong | Bắt buộc | 25/11 | máy: Phong tự đo | [ ] | |
| 32 | XLM-R mức syllable: đo độ dài subword, chạy `xlmr-syllable-seed42` | Phong | Nên có | 25/11 | ~3h | [ ] | |
| 33 | Script gộp 3 seed (trung bình ± độ lệch chuẩn) + sinh bảng từ `results/metrics/*.json` *(nếu đồng ý việc 4)* | Phong | Nên có | 25/11 | ~3h | [ ] | |
| 34 | Viết phần phương pháp PhoBERT/XLM-R (cấu hình, tokenizer, nhãn subword) | Phong | Bắt buộc | 25/11 | ~3h | [ ] | |
| 35 | Họp đồng bộ 15-20 phút (25/11): kiểm tra mốc "cả ba hướng có số liệu" | Cả hai | Bắt buộc | 25/11 | ~20 phút | [ ] | |

## Tuần 4 (26/11-02/12): đóng băng thí nghiệm 29/11, rồi phân tích

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 36 | XLM-R 3 seed *(chỉ làm nếu việc 31 xong đúng hạn)* | Phong | Nên có | 28/11 | máy: Phong tự đo | [ ] | |
| 37 | Chốt cấu hình theo val; chấm test **một lần**; lưu dự đoán val **và test** (3000 câu) mọi seed; gửi Thuận | Phong | Bắt buộc | 29/11 | ~2h | [ ] | |
| 38 | Ghi số tham số, giây/epoch, bộ nhớ GPU vào config W&B (cho bảng chi phí, đầu ra 8) | Phong | Nên có | 29/11 | ~1h | [ ] | |
| 39 | **Đóng băng thí nghiệm (29/11):** từ đây không huấn luyện mô hình mới; họp đồng bộ | Cả hai | Bắt buộc | 29/11 | ~20 phút | [ ] | |
| 40 | Bảng đầu ra 2: mọi mô hình trên cùng 500 câu test | Thuận | Bắt buộc | 30/11 | ~2h | [ ] | |
| 41 | So sánh word với syllable cho BiLSTM-CRF (đầu ra 4) | Thuận | Nên có | 30/11 | ~1h | [ ] | |
| 42 | So sánh word với syllable cho PhoBERT/XLM-R *(nếu có XLM-R)* | Phong | Nên có | 01/12 | ~1h | [ ] | |
| 43 | F1 theo loại (đầu ra 5) + tự phân tích lỗi PhoBERT/XLM-R bằng công cụ chung *(nếu đồng ý việc 4)* | Phong | Bắt buộc | 01/12 | ~3h | [ ] | |
| 44 | Phân tích lỗi cả ba hướng (cơ cấu lỗi, các cặp nhầm lẫn, loại hiếm); chọn 10-15 câu ví dụ có chú giải (đầu ra 6) | Thuận | Bắt buộc | 02/12 | ~6h | [ ] | |
| 45 | Biểu đồ: đường học (train/val loss, train/val F1), F1 theo loại, cơ cấu lỗi; lưu `reports/figures/` (đầu ra 7) | Thuận | Nên có | 02/12 | ~3h | [x] | 18/11 (`scripts/make_figures.py`: 10 hình BiLSTM-CRF và LLM (4 hình cơ bản + 6 hình phân tích để trình bày); **còn thêm hàng PhoBERT/XLM-R khi Phong có dự đoán**) |
| 46 | Viết: kết quả và ablation BiLSTM-CRF, phần LLM, phân tích lỗi, phát hiện dữ liệu (NFC) | Thuận | Bắt buộc | 02/12 | ~6h | [ ] | |
| 47 | Viết: kết quả PhoBERT/XLM-R và thiết lập thí nghiệm chung | Phong | Bắt buộc | 02/12 | ~4h | [ ] | |
| 48 | Họp đồng bộ (02/12): kiểm tra mốc "số liệu, hình, phân tích lỗi xong" | Cả hai | Bắt buộc | 02/12 | ~20 phút | [ ] | |

## Tuần 5 (03-06/12): hoàn thiện và nộp

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 49 | Ráp bản nháp báo cáo đầy đủ (hai phần, bảng, hình, mục lục) | Thuận | Bắt buộc | 03/12 | ~3h | [ ] | |
| 50 | Đối chiếu từng con số trong báo cáo với W&B và `results/metrics/` | Cả hai | Bắt buộc | 04/12 | ~2h | [ ] | |
| 51 | Review chéo: mỗi người đọc và nhận xét phần của người kia | Cả hai | Bắt buộc | 04/12 | ~2h mỗi người | [ ] | |
| 52 | Sửa theo review, kiểm tra tài liệu tham khảo, xuất bản cuối (PDF) | Cả hai | Bắt buộc | 05/12 | ~4h | [ ] | |
| 53 | Dọn repo: README có kết quả và cách tái lập, merge nhánh vào `main`, `main` chạy được `python -m pytest -q` | Thuận | Nên có | 05/12 | ~1h | [ ] | |
| 54 | **Nộp báo cáo** (nên nộp từ sáng 06/12) | Cả hai | Bắt buộc | 06/12 | | [ ] | |

## Tuỳ chọn (chỉ làm khi mọi việc mức Bắt buộc đã xong và còn thời gian)

| Số | Việc | Người làm | Mức | Hạn | Ước lượng | Xong | Hoàn thành |
|---|---|---|---|---|---|---|---|
| 55 | Tinh chỉnh dropout / learning rate BiLSTM-CRF theo val | Thuận | Tuỳ chọn | trước 29/11 | máy ~40 phút | [ ] | |
| 56 | Ablation `no-char`, `no-crf` mức syllable | Thuận | Tuỳ chọn | trước 29/11 | máy ~55 phút | [ ] | |
| 57 | Biến thể prompt LLM (ví dụ thêm hướng dẫn xử lý các cặp dễ nhầm) | Thuận | Tuỳ chọn | trước 29/11 | ~3h | [ ] | |
| 58 | Thử PhoW2V với dropout cao hơn hoặc đóng băng embedding, để giải thích kết quả âm | Thuận | Tuỳ chọn | trước 29/11 | máy ~30 phút | [ ] | |
