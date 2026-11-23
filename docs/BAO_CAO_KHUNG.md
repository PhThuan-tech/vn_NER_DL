# Khung báo cáo cuối (việc 27)

Cập nhật 18/11/2026. Đây là **bộ khung để hai người cùng viết**: mục lục, ai viết mục nào, mỗi bảng và hình lấy từ đâu, số nào đã chốt. Định dạng nộp (số trang, mẫu, Word hay LaTeX) **chưa xác nhận** (việc 1 của checklist, quá hạn 17/11); khung viết bằng Markdown để đổi sang định dạng nào cũng được (ví dụ `pandoc`). Phần phương pháp BiLSTM-CRF đã viết sẵn ở [BAO_CAO_3_1_BILSTM_CRF.md](BAO_CAO_3_1_BILSTM_CRF.md).

Độ dài ghi bên dưới là **ước lượng theo trang A4 cỡ chữ 12**, chỉnh lại khi biết giới hạn của giảng viên. Nếu giới hạn chặt, cắt theo thứ tự: phụ lục, mục 6, mục 4.5, mục 4.3.

## 1. Mục lục, người viết, nguồn

| Mục | Nội dung chính | Người viết | Trang | Nguồn bảng và hình | Hạn nháp |
|---|---|---|---|---|---|
| Tóm tắt | 150-200 chữ: bài toán, ba hướng, kết quả chính, phát hiện chính | Thuận (Phong đọc) | 0,3 | số ở mục 3 của tài liệu này | 03/12 |
| 1. Giới thiệu | Bài toán nhận dạng thực thể có tên (NER) cho tiếng Việt, vì sao khó (từ ghép, dấu thanh, nhãn không nhất quán), câu hỏi nghiên cứu, đóng góp, bố cục | Thuận | 1 | không | 03/12 |
| 2. Dữ liệu và thiết lập thí nghiệm | PhoNER_COVID19, 10 loại thực thể, nhãn BIO (21 nhãn), thống kê train/dev/test, hai mức token (từ và âm tiết), phát hiện Unicode NFD, độ đo F1 mức thực thể, 500 câu test cố định, quy trình chọn mô hình theo val và chấm test một lần, 3 seed | Thuận viết, Phong bổ sung phần tokenizer | 1,5 | bảng 2.1 thống kê dữ liệu (xem mục 2 dưới), `notebooks/` phần EDA | 02/12 |
| 3.1 BiLSTM-CRF | Kiến trúc, CRF, huấn luyện, siêu tham số | **Thuận: ĐÃ VIẾT** | 1,5 | hình sơ đồ kiến trúc (tự vẽ), bảng siêu tham số | xong 18/11 |
| 3.2 PhoBERT và XLM-R | Mô hình tiền huấn luyện, căn nhãn theo subword, tinh chỉnh, siêu tham số, phần cứng | Phong | 1,5 | bảng siêu tham số | 02/12 |
| 3.3 LLM few-shot | Gemini, prompt (chỉ dẫn gán nhãn, ví dụ), chọn ví dụ, đầu ra JSON, căn chuỗi về token, giới hạn lượt gọi, 500 câu | Thuận | 1,5 | bảng cấu hình, đoạn trích prompt ở phụ lục | 02/12 |
| 4.1 Kết quả chính | Mọi mô hình trên val và test; mọi mô hình trên cùng 500 câu | Thuận ráp, Phong cấp số PhoBERT | 1 | bảng 4.1 (val/test, 3 seed), bảng 4.2 (500 câu), hình `overall_comparison_test500` | 02/12 |
| 4.2 Ablation BiLSTM-CRF | Bỏ nhánh ký tự, bỏ CRF, PhoW2V | Thuận | 0,7 | `reports/tables/bilstm_ablation_val.md`, hình `bilstm_ablation_val` | 02/12 |
| 4.3 Word so với syllable | Cùng đơn vị so sánh | Thuận (BiLSTM-CRF), Phong (XLM-R nếu có) | 0,5 | `python -m src.common.score table ... --unit syllable` | 30/11 |
| 4.4 Theo loại thực thể | F1 theo loại, loại hiếm | Thuận ráp, Phong cấp số | 0,8 | hình `f1_per_type_test500`, `precision_recall_per_type_test500`, `f1_vs_train_frequency` | 02/12 |
| 4.5 Chi phí | Tham số, giây mỗi epoch, thời gian và token LLM | Thuận | 0,4 | bảng 4.5 (số ở mục 3 dưới) | 02/12 |
| 5. Phân tích lỗi | Cơ cấu lỗi, cặp nhầm lẫn, sai ranh giới, loại hiếm, 10-15 ví dụ có chú giải | Thuận (Phong viết riêng đoạn về lỗi PhoBERT/XLM-R nếu chốt việc 4) | 2,5 | `reports/tables/errors.md`, hình `error_structure_test500`, `outcome_by_type_test500`, `confusion_types_test500`, `recall_by_entity_length`; hướng dẫn: [GOI_Y_PHAN_TICH_LOI.md](GOI_Y_PHAN_TICH_LOI.md) | 02/12 |
| 6. Thảo luận và hạn chế | Vì sao kết quả như vậy, nhiễu nhãn, một seed của LLM, 500 câu, gói miễn phí, không tinh chỉnh siêu tham số | Thuận, Phong rà | 0,8 | không | 03/12 |
| 7. Kết luận | Trả lời câu hỏi nghiên cứu, hướng tiếp theo | Thuận | 0,4 | không | 03/12 |
| Tài liệu tham khảo | Xem danh sách gợi ý ở mục 5 | Cả hai | 0,5 | | 05/12 |
| Phụ lục A | Prompt LLM đầy đủ (v2), ví dụ few-shot | Thuận | 1 | `src/llm/prompt.py`, `results/llm/*_fewshot.json` | 03/12 |
| Phụ lục B | Siêu tham số mọi mô hình, lệnh tái lập, phần cứng, phiên bản thư viện | Cả hai | 0,7 | `requirements.txt`, README | 05/12 |
| Phụ lục C | Bảng đầy đủ F1 theo loại (val và test), từng seed | Thuận | 1 | `python -m src.common.score ... --per-type` | 05/12 |

Tổng ước lượng khoảng 15-17 trang kể cả hình, chưa tính phụ lục.

## 2. Bảng thống kê dữ liệu (bảng 2.1)

Số đã đo trên dữ liệu thật (`python -c` với `load_split`), dùng thẳng:

| Tập | Số câu | Số token mức từ | Số token mức âm tiết | Số thực thể |
|---|---|---|---|---|
| train | 5.027 | 132.511 | 167.541 | 15.767 |
| dev (val) | 2.000 | 56.283 | 71.325 | 7.478 |
| test | 3.000 | 85.678 | 108.354 | 11.735 |

- 10 loại thực thể: PATIENT_ID, DATE, AGE, GENDER, TRANSPORTATION, LOCATION, NAME, ORGANIZATION, SYMPTOM_AND_DISEASE, JOB; 21 nhãn BIO.
- Số thực thể trong tập train theo loại: LOCATION 5.398, PATIENT_ID 3.240, DATE 2.549, SYMPTOM_AND_DISEASE 1.439, ORGANIZATION 1.137, AGE 682, GENDER 542, NAME 349, TRANSPORTATION 226, JOB 205.
- Số thực thể mỗi tập **không đổi** giữa hai mức token (mức âm tiết chỉ tách thêm token).
- Từ điển của BiLSTM-CRF (chỉ từ tập train, sau chuẩn hoá): mức từ 3.577 mục, mức âm tiết 2.216 mục; ký tự 170 và 169.
- Độ dài câu trung bình mức từ: 26,4 token.
- 500 câu test cố định: `configs/test_subset_500.json` (có 2.068 thực thể).

## 3. Số đã chốt (đối chiếu với W&B và `results/metrics/` ở việc 50)

Mọi điểm là F1 mức thực thể, trung bình ± độ lệch chuẩn mẫu qua 3 seed (42, 43, 44) trừ khi ghi khác. **Bảng trong báo cáo phải sinh từ script, không gõ tay**; bảng dưới đây chỉ để tra nhanh và kiểm tra.

| Mục | Số | Nguồn |
|---|---|---|
| BiLSTM-CRF word, test (3000 câu) | micro 0,9334 ± 0,0005; macro 0,9059 ± 0,0020 | `score table bilstm-crf-word` |
| BiLSTM-CRF syllable, test | micro 0,9297 ± 0,0026; macro 0,8961 ± 0,0056 | `score table bilstm-crf-syllable` |
| BiLSTM-CRF word, val (epoch tốt nhất) | 0,9409 ± 0,0007 | `bilstm_ablation_val.md` |
| BiLSTM-CRF syllable, val | 0,9375 ± 0,0017 | như trên |
| Ablation word, val | bỏ ký tự 0,9325 ± 0,0016; bỏ CRF 0,9274 ± 0,0031 | như trên |
| PhoW2V (lưới 1, cùng trần 30 epoch) | word 0,9389 → 0,9354; syllable 0,9390 → 0,9354 (kém khoảng 0,0035 ở cả hai mức) | như trên |
| 500 câu test: BiLSTM-CRF word | micro 0,9351 ± 0,0018; macro 0,8954 ± 0,0034 | `score table --subset500` |
| 500 câu test: Gemini k=5 | micro 0,8921; macro 0,8276 (một lần chạy) | như trên |
| 500 câu test: Gemini k=0 | micro 0,8768; macro 0,8161 (một lần chạy) | như trên |
| Cơ cấu lỗi 500 câu (BiLSTM-CRF / k=5 / k=0) | đúng 1913,7 / 1923 / 1907; sai ranh giới 60 / 82 / 97; nhầm loại 17 / 32 / 37; bỏ sót 77,3 / 31 / 27; thừa 31,7 / 190 / 218 (trên 2.068 thực thể gốc) | `errors.md` |
| Chi phí BiLSTM-CRF | 739.400 tham số (word), 603.270 (syllable); khoảng 13 giây mỗi epoch (word), 15 (syllable); epoch tốt nhất 33-37 (word), 21-30 (syllable) | W&B, `wandb_runs.json` |
| Chi phí LLM | k=5: 1.608 token vào, 86 token ra mỗi câu; k=0: 957 vào, 126 ra; chi phí 0 USD (gói miễn phí); độ trễ trung vị khoảng 3,0 giây (k=5) và 2,6 giây (k=0) | `results/llm/*_stats.json` |

**Lưu ý cho khi viết:**
- **Điểm val phải là điểm epoch tốt nhất**, không phải epoch cuối (khoá `val/f1_micro` trong tóm tắt W&B là epoch cuối). Xem `_best_val` trong `scripts/make_figures.py`.
- Độ trễ trung bình của LLM bị kéo lên bởi lỗi quá tải 503 (lớn nhất 298 giây), nên báo **trung vị**.
- Lần chạy k=0 dùng hai khoá API khác nhau (cùng mô hình, cùng cấu hình); ghi một câu trong phần hạn chế.
- Điểm 500 câu của BiLSTM-CRF là trung bình 3 seed; của LLM chỉ một lần chạy ở nhiệt độ 0, nên **không có độ lệch chuẩn**; không kết luận chênh lệch nhỏ giữa LLM và các mô hình khác.

## 4. Ba phát hiện đưa vào báo cáo

1. **0,2-0,6% token ở dạng Unicode tách dấu (NFD)** (test nhiều nhất, 491 trên 85.678 token): hai chuỗi trông giống nhau nhưng khác mã nên bị coi là hai từ khác; BiLSTM-CRF chuẩn hoá về NFC. Đặt ở mục 2 (dữ liệu) và nhắc ở mục 3.2 nếu Phong kiểm tra tokenizer.
2. **PhoW2V không giúp BiLSTM-CRF** (kết quả âm, kém khoảng 0,0035 ở cả hai mức, mọi seed). Đặt ở mục 4.2.
3. **Hai mức token cho kết quả sát nhau ở BiLSTM-CRF**: val word 0,9409 so với syllable 0,9375 (word hơn khoảng 0,003); test trên cùng đơn vị âm tiết 0,9326 ± 0,0006 so với 0,9297 ± 0,0026 (nằm trong nhiễu). Đặt ở mục 4.3.

Phát hiện thứ tư từ phân tích lỗi (đặt ở mục 5 và 6): **gán nhãn tập dữ liệu không nhất quán giữa ORGANIZATION và LOCATION** (ví dụ "Bệnh viện Đà Nẵng" là ORGANIZATION khi là chủ thể hành động, nhưng nhiều bệnh viện khác là LOCATION), nên nhầm ORGANIZATION thành LOCATION là cặp nhầm hàng đầu ở cả ba mô hình. Xem [GOI_Y_PHAN_TICH_LOI.md](GOI_Y_PHAN_TICH_LOI.md) về cách chứng minh bằng số.

## 5. Tài liệu tham khảo gợi ý (kiểm tra lại từng mục trước khi nộp, việc 52)

- Bộ dữ liệu: Truong và cộng sự, 2021, *COVID-19 Named Entity Recognition for Vietnamese* (NAACL, bộ PhoNER_COVID19).
- BiLSTM-CRF: Lample và cộng sự, 2016, *Neural Architectures for Named Entity Recognition*; Huang, Xu và Yu, 2015, *Bidirectional LSTM-CRF Models for Sequence Tagging*.
- CRF: Lafferty, McCallum và Pereira, 2001.
- PhoBERT: Nguyen và Nguyen, 2020, *PhoBERT: Pre-trained language models for Vietnamese* (Findings of EMNLP).
- XLM-R: Conneau và cộng sự, 2020, *Unsupervised Cross-lingual Representation Learning at Scale* (ACL).
- PhoW2V: Nguyen và cộng sự, 2020, vector từ tiếng Việt do VinAI công bố (kiểm tra trích dẫn chính xác từ kho dữ liệu).
- Độ đo: `seqeval` (Nakayama, 2018); CoNLL-2003 cho quy ước F1 mức thực thể.
- LLM few-shot: Brown và cộng sự, 2020, *Language Models are Few-Shot Learners*; tài liệu của Gemini (nhóm Gemini, Google).

Lưu ý: tôi viết danh sách này từ trí nhớ về các bài thường dùng, **chưa kiểm tra năm, tên tác giả và địa điểm đăng từng bài**; phải tra từng mục trước khi đưa vào báo cáo.

## 6. Quy ước viết (để hai phần đọc như một báo cáo)

- Số thập phân dùng dấu phẩy, dấu chấm cho hàng nghìn (0,9334; 739.400). Điểm F1 lấy 4 chữ số thập phân; độ lệch chuẩn cũng 4 chữ số.
- Luôn ghi **mức đánh giá** (val, test 3000 câu, hay 500 câu) và **số seed** cạnh mỗi con số.
- Gọi thống nhất: "độ đo F1 mức thực thể" (không viết tắt khi lần đầu), "micro-F1", "macro-F1"; "mức từ" và "mức âm tiết"; "chuẩn hoá NFC".
- Mỗi hình có tiêu đề nằm **dưới hình** và được nhắc trong thân bài ("Hình 3 cho thấy..."); mỗi bảng có tiêu đề **trên bảng**. Không để hình mà không có câu giải thích.
- Mỗi kết luận có số đi kèm; mỗi chênh lệch nhỏ hơn hai lần độ lệch chuẩn thì viết "không phân biệt được" thay vì "tốt hơn".
- Không đưa kết quả test vào việc chọn mô hình hay siêu tham số; câu này phải xuất hiện ở mục 2.
- Hai người đều dùng tên "Thuận" và "Phong" trong phần phân công nếu báo cáo có mục đóng góp.

## 7. Việc cần làm tiếp theo khung này

| Việc | Ai | Hạn |
|---|---|---|
| Hỏi giảng viên định dạng, số trang, mẫu (việc 1) rồi chỉnh cột "Trang" | Cả hai | ngay |
| Phong gửi dàn ý mục 3.2 và đoạn về tokenizer cho mục 2 | Phong | 28/11 |
| Thuận viết mục 3.3 (LLM), mục 2 | Thuận | 28/11 |
| Ráp bản nháp, đối chiếu số | Thuận, rồi cả hai | 03/12, 04/12 |
