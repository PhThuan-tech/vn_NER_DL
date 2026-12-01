# Gợi ý cách viết phân tích lỗi (việc 44, mục 5 của báo cáo)

Cập nhật 18/11/2026. Dành cho Thuận. Tài liệu này gồm: (1) phân tích lỗi phải trả lời câu hỏi gì, (2) dàn bài mục 5 kèm hình, số và ví dụ đã có sẵn, (3) cách chọn 10-15 câu ví dụ và mẫu chú giải, (4) hai việc kiểm tra thêm nên làm, (5) những chỗ dễ viết quá lời. Mọi số dưới đây lấy từ `reports/tables/errors.md` và `reports/tables/error_evidence.md` (sinh bằng script, xem mục 6); **trước khi đưa vào báo cáo phải chạy lại script và đối chiếu** (việc 50).

## 1. Phân tích lỗi phải trả lời được gì

Điểm F1 chỉ nói "mô hình nào cao hơn". Phân tích lỗi nói **vì sao** và **loại lỗi nào còn lại**. Người chấm muốn thấy bốn thứ:

1. Ba hướng sai **khác nhau ở chỗ nào** (không chỉ "cao hơn hay thấp hơn").
2. Sai ở **loại thực thể nào** và vì sao loại đó khó.
3. Phần lỗi nào do **mô hình**, phần nào do **dữ liệu** (nhãn không nhất quán).
4. Có **ví dụ cụ thể** với chú giải, để lập luận không chỉ là con số.

Câu mở đầu nên có thể là: "Ba mô hình đúng khoảng 92-93% thực thể gốc, nhưng sai theo cách rất khác nhau", vì đó là điều số liệu cho thấy (đúng 92,5% / 93,0% / 92,2%).

## 2. Dàn bài đề xuất (khoảng 2,5 trang, 5 đoạn lập luận)

Mỗi đoạn theo mẫu: **nêu luận điểm bằng một câu, dẫn số, dẫn hình, dẫn một ví dụ, giải thích**.

### 5.1. Cơ cấu lỗi: cùng độ chính xác, khác kiểu sai

- **Luận điểm:** BiLSTM-CRF sai bằng cách **bỏ sót**, Gemini sai bằng cách **đoán thừa**.
- **Số:** bỏ sót 77 / 31 / 27 và thừa 32 / 190 / 218 (BiLSTM-CRF / Gemini k=5 / k=0, trên 2.068 thực thể gốc). Precision 0,945 so với 0,857 và 0,836; recall 0,925 so với 0,930 và 0,922.
- **Hình:** `error_structure_test500` (ô trái), `precision_recall_per_type_test500`.
- **Giải thích gợi ý:** BiLSTM-CRF học đúng quy ước gán nhãn của bộ dữ liệu từ 15.767 thực thể nên ít đoán bừa, nhưng bỏ sót những thực thể hiếm. Gemini hiểu ngôn ngữ tốt nên bắt gần hết thực thể (recall cao), nhưng không biết **quy ước chọn lọc** của bộ dữ liệu nên gán nhãn cả những thứ mà bộ dữ liệu không gán. Few-shot với 5 ví dụ giúp ít (thừa 218 xuống 190), vì quy ước quá nhiều để nêu trong 5 ví dụ.

### 5.2. Theo loại: loại nào khó, và khó vì lý do gì

- **Luận điểm:** loại khó khác nhau giữa các mô hình; ORGANIZATION khó với mọi mô hình.
- **Số:** F1 theo loại (hình); ORGANIZATION: Gemini đúng chỉ 57% (k=5) và 46% (k=0) thực thể gốc, BiLSTM-CRF 83%. JOB: BiLSTM-CRF bỏ sót 40%, Gemini k=5 đoán thừa 47 thực thể JOB (precision khoảng 0,30). SYMPTOM_AND_DISEASE sai ranh giới 13 / 23 / 30.
- **Hình:** `f1_per_type_test500`, `precision_recall_per_type_test500`, `outcome_by_type_test500`.
- **Phản biện nên có:** nhiều dữ liệu không đủ để dễ (Spearman giữa tần suất train và F1 chỉ +0,39 / +0,39 / +0,28; hình `f1_vs_train_frequency`): ORGANIZATION (1.137 thực thể) và SYMPTOM_AND_DISEASE (1.439) nhiều gấp 5-7 lần JOB (205) nhưng vẫn khó. Lý do nằm ở **ranh giới khái niệm** (mục 5.3) và **độ dài** (mục 5.4), không chỉ ở số mẫu. Chú ý chỉ có 10 loại nên hệ số tương quan hạng rất thiếu chắc; đừng viết "không có quan hệ", chỉ viết "quan hệ yếu".

### 5.3. Nhầm loại: ORGANIZATION với LOCATION, và nhãn không nhất quán

- **Luận điểm:** cặp nhầm hàng đầu ở **cả ba** mô hình là ORGANIZATION bị đoán thành LOCATION (10 / 28 / 34 thực thể); phần lớn "lỗi" này phản ánh **bản thân nhãn không nhất quán**, không chỉ lỗi mô hình.
- **Bằng chứng từ tập train (bảng 1 của `error_evidence.md`):** thực thể bắt đầu bằng "Bệnh viện" là LOCATION 84% (1.004) và ORGANIZATION 16% (193); "Trung tâm" là ORGANIZATION 67% (168) và LOCATION 33% (84); "Khoa" là LOCATION 83% và ORGANIZATION 17%. Cùng một cấu trúc tên, hai nhãn khác nhau, và quy tắc có vẻ phụ thuộc vai trò trong câu. Ví dụ trong 500 câu test: "Từ 13h ngày 26/7, **Bệnh viện Đà Nẵng** thực hiện cách ly" gốc là ORGANIZATION (chủ thể hành động), còn "Bệnh nhân từng đến **Bệnh viện Chỉnh hình và phục hồi chức năng Đà Nẵng**" gốc là LOCATION (nơi chốn); cả ba mô hình đều đoán theo xác suất đa số (LOCATION).
- **Cách viết an toàn:** "Một mô hình, kể cả người, khó đạt trọn điểm ở cặp này, vì quy ước gán nhãn phụ thuộc ngữ cảnh mà bộ dữ liệu không nhất quán hoàn toàn." Không viết "nhãn của bộ dữ liệu sai", vì chưa có đối chiếu với hướng dẫn gán nhãn gốc.
- **Hình:** `confusion_types_test500`, `outcome_by_type_test500` (hàng ORGANIZATION).

### 5.4. Sai ranh giới: cắt ngắn, đặc biệt thực thể dài

- **Luận điểm:** phần lớn lỗi ranh giới là **đoán ngắn hơn** thực thể gốc; thực thể càng dài càng khó, và Gemini kém hơn BiLSTM-CRF ở thực thể dài.
- **Số:** đoán ngắn hơn 32 / 47 / 51; tách một thực thể thành nhiều 7 / 20 / 29. Tỉ lệ đoán đúng trọn vẹn theo độ dài: 1 từ 0,96-0,99; 5 từ trở lên 0,76 (BiLSTM-CRF) so với 0,62 (cả hai cấu hình Gemini).
- **Mẫu cụ thể (bảng 3 của `error_evidence.md`):** cả ba mô hình hay cắt tiền tố "BN" khỏi "BN 1030" (4,7 / 5 / 5 lần); Gemini bỏ từ "UBND" ở đầu thực thể gốc (5 lần) và bỏ từ "nặng" ở cuối thực thể gốc (8 lần với k=5, 10 lần với k=0). BiLSTM-CRF bỏ từ "Khoa" ở đầu (3 lần). **Chưa xem từng câu**: mở các câu này ở `errors.md` hoặc file dự đoán để biết cụm đầy đủ (ví dụ cụm bệnh kết thúc bằng "nặng") và loại gốc trước khi viết.
- **Hình:** `error_structure_test500` (ô phải), `recall_by_entity_length`.
- **Ý nghĩa cho phần thảo luận:** F1 mức thực thể **khắt khe** với ranh giới (lệch một từ là sai cả thực thể), nên lỗi này tốn điểm ngay cả khi mô hình hiểu đúng thực thể; nhắc rằng nhóm dùng độ đo nghiêm này (việc 3).

### 5.5. Đoán thừa của Gemini: lỗi thật hay khoảng trống quy ước?

- **Luận điểm:** phần lớn thực thể Gemini đoán thừa là những cụm **có vẻ hợp lý** nhưng **trái quy ước chọn lọc** của bộ dữ liệu.
- **Số (bảng 3 của `error_evidence.md`, Gemini k=5):** JOB 47 thực thể thừa (nhân viên y tế 8, bác sĩ 4, phi công 3, công an 3, điều dưỡng 3); LOCATION "Việt Nam" 8; GENDER "nữ" 7, "nam" 4; SYMPTOM_AND_DISEASE "sốt" 3.
- **Bằng chứng về quy ước (bảng 2 của `error_evidence.md`):** trong tập train "bác sĩ" xuất hiện 155 lần nhưng chỉ 4 lần (3%) được gán JOB; "nữ" được gán GENDER 69% số lần; "Việt Nam" được gán LOCATION 81%; "sốt" chỉ 53%. Tức là bộ dữ liệu **không gán mọi lần xuất hiện**, và Gemini không thể đoán ra quy tắc đó nếu chỉ có 5 ví dụ.
- **Hệ quả:** precision của Gemini có thể bị **đánh giá thấp** so với "mức đúng theo nghĩa thông thường". Đây là lý do nên làm việc kiểm tra thủ công ở mục 4.1 dưới đây.

## 3. Chọn và chú giải 10-15 câu ví dụ

### 3.1. Cơ cấu chọn (đề xuất 14 câu)

| Nhóm | Số câu | Mục đích | Nguồn |
|---|---|---|---|
| Sai ranh giới | 3 | cắt tiền tố ("BN 1030"), bỏ từ "nặng" ở cuối (tìm câu thật), tách một thực thể | BiLSTM-CRF và Gemini |
| Nhầm loại | 3 | ORGANIZATION với LOCATION: một câu bệnh viện là chủ thể (gốc ORGANIZATION), một câu bệnh viện là nơi chốn (gốc LOCATION), một câu "Trung tâm" | cả ba mô hình trên cùng câu |
| Bỏ sót | 3 | GENDER "nữ" của BiLSTM-CRF; JOB "du học sinh"; SYMPTOM_AND_DISEASE dài | BiLSTM-CRF |
| Thừa | 3 | JOB "bác sĩ" của Gemini; LOCATION "Việt Nam"; GENDER "nữ" | Gemini |
| **Một câu so sánh ba mô hình** | 2 | cùng một câu, ba dự đoán khác nhau | cả ba |

Chọn thêm theo **một nguyên tắc**: ví dụ phải **đại diện** cho lỗi hay gặp (dựa vào bảng đếm ở trên), không chọn lỗi hiếm cho đẹp. Ghi rõ trong báo cáo cách chọn ("chọn theo nhóm lỗi, mỗi nhóm lấy câu ngắn nhất rõ nghĩa") để không bị coi là chọn lọc để dễ biện luận.

### 3.2. Cách lấy câu

```powershell
# Ví dụ tự động cho BiLSTM-CRF (xác định, mỗi nhóm lỗi ba câu); đổi tên run để lấy cho Gemini
python -m src.common.errors bilstm-crf-word llm-k5-word llm-k0-word --subset500 --examples 3 --out reports/tables/errors.md
```

Để lấy **cùng một câu** cho ba mô hình, tìm `idx` ở file dự đoán rồi in ba dòng `pred` (file `results/predictions/<run>_test.jsonl`, mỗi dòng có `idx`, `tokens`, `gold`, `pred`); hàm `render_marked` trong `src/common/errors.py` in dạng `[Bệnh viện Chợ Rẫy]<LOCATION>`. Chỉ dùng seed 42 của BiLSTM-CRF cho ví dụ và ghi rõ.

### 3.3. Mẫu chú giải một ví dụ (đủ bốn dòng)

> **Ví dụ 3 (nhầm loại, câu 1491).** *Gốc:* Từ 13h ngày [26/7]<DATE>, [Bệnh viện Đà Nẵng]<ORGANIZATION> thực hiện cách ly y tế. *BiLSTM-CRF:* [Bệnh viện Đà Nẵng]<LOCATION>. *Gemini k=5:* [điền từ file dự đoán]. *Chú giải:* ranh giới đúng, loại sai. Trong câu này bệnh viện là **chủ thể hành động** nên bộ dữ liệu gán ORGANIZATION, nhưng 84% thực thể bắt đầu bằng "Bệnh viện" trong tập train là LOCATION, nên mô hình chọn theo đa số. Đây là loại lỗi cần ngữ cảnh động từ, một mô hình mức từ khó học.

Mỗi chú giải gồm: (1) câu gốc có đánh dấu, (2) dự đoán của mô hình, (3) **loại lỗi theo định nghĩa của nhóm**, (4) **một nguyên nhân** có thể kiểm chứng bằng số (như 84% ở trên), không chỉ suy đoán.

## 4. Hai việc kiểm tra thêm (đáng làm, khoảng 2 giờ)

### 4.1. Kiểm tra thủ công mẫu "đoán thừa" của Gemini (khoảng 1,5 giờ)

Mục tiêu: trả lời "Gemini đoán thừa vì sai thật, hay vì bộ dữ liệu bỏ qua?".
1. Lấy ngẫu nhiên **40** thực thể thừa của `llm-k5-word` (cố định seed ngẫu nhiên, ví dụ `random.Random(0)`), có kèm câu.
2. Tự gán mỗi cái vào một trong ba nhóm: **(a) sai thật** (không phải thực thể theo nghĩa thông thường), **(b) hợp lý nhưng trái quy ước chọn lọc của bộ dữ liệu** (ví dụ "bác sĩ" là nghề nhưng gốc không gán), **(c) dữ liệu có vẻ bỏ sót** (rõ ràng là thực thể, đồng loại với các câu khác được gán).
3. Báo tỉ lệ (a)/(b)/(c) và **ghi rõ đó là kiểm tra thủ công của một người trên 40 mẫu, không phải kết luận thống kê**. Nếu có thể, nhờ Phong gán độc lập 20 mẫu đầu rồi tính tỉ lệ trùng nhau.
4. Nếu (b)+(c) chiếm phần lớn, báo cáo có thể viết: "precision của LLM trong bảng chính là **cận dưới** vì độ đo tính mọi cụm trái quy ước là sai".

### 4.2. Kiểm tra nhiễu nhãn ORGANIZATION với LOCATION (khoảng 30 phút)

Với các thực thể bắt đầu bằng "Bệnh viện" trong tập train, xem 20 câu mỗi nhãn và ghi nhận quy tắc có vẻ áp dụng (vai trò chủ thể, hay có động từ hành động liền sau). Một đoạn "chúng tôi quan sát thấy... trong 20 mẫu" đủ; không cần xây thuật toán. Dùng bảng 1 của `error_evidence.md` làm số chính.

## 5. Những chỗ dễ viết quá lời

- **Gemini một lần chạy (seed 42, nhiệt độ 0), không có độ lệch chuẩn.** Chênh lệch giữa k=0 và k=5 (0,8768 và 0,8921, trên 500 câu) chưa đủ để nói chắc k=5 tốt hơn nếu không có độ biến thiên; viết "k=5 cao hơn trong lần chạy này".
- **500 câu, không phải 3000 câu**, và các số "đúng/thừa..." đều trên 2.068 thực thể gốc của 500 câu.
- **Không dùng phân tích lỗi trên test để sửa mô hình rồi báo lại điểm test.** Sau khi đã chấm test thì chỉ **mô tả**; nếu sửa prompt hay mô hình dựa trên lỗi test thì điểm test không còn độc lập. Phân tích lỗi trên val (nếu muốn sửa gì) phải chạy trên val.
- **"Nhãn không nhất quán" là quan sát từ tập train, chưa đối chiếu với hướng dẫn gán nhãn gốc.** Viết "quan sát cho thấy", không viết "bộ dữ liệu sai".
- **Không suy diễn nguyên nhân mà chưa kiểm chứng.** Ví dụ "Gemini cắt chữ 'nặng' vì hiểu 'nặng' là mức độ, không phải bệnh" là giả thuyết; viết "có thể do", hoặc bỏ nếu không kiểm tra.
- **Loại lỗi "tách" và "ngắn hơn" đã gồm trong "sai ranh giới"** nên không cộng chung với "thừa" khi nói số lỗi; dùng bảng cơ cấu lỗi để đảm bảo cộng đúng (các hệ thức kiểm tra nằm trong `tests/test_errors.py`).
- **Phần của Phong (PhoBERT, XLM-R):** khi có dự đoán, chạy lại hai script dưới đây với tên run của Phong và thêm một cột; đừng đoán trước kết quả.

## 6. Lệnh và thời gian

```powershell
# bảng cơ cấu lỗi, theo loại, cặp nhầm, hướng sai ranh giới, ví dụ
python -m src.common.errors bilstm-crf-word llm-k5-word llm-k0-word --subset500 --examples 3 --out reports/tables/errors.md
# bằng chứng số: quy ước gán nhãn trong train, chuỗi hay sai
python scripts/error_evidence.py
# vẽ lại hình
python scripts/make_figures.py plot
```

(Trên Windows đặt `$env:PYTHONIOENCODING = "utf-8"` trước nếu in ra lỗi mã hoá.)

| Việc | Thời gian |
|---|---|
| Đọc `errors.md` và `error_evidence.md`, chốt 5 luận điểm | 1 giờ |
| Chọn 14 ví dụ và chú giải | 1,5 giờ |
| Kiểm tra thủ công mục 4.1 và 4.2 | 2 giờ |
| Viết 2,5 trang | 1,5 giờ |
| **Tổng** | **khoảng 6 giờ** (khớp ước lượng của việc 44) |

Khi Phong có dự đoán PhoBERT/XLM-R (hạn 29/11), thêm cột vào mọi bảng và một đoạn ngắn: PhoBERT sai kiểu nào (nghiêng về bỏ sót như BiLSTM-CRF, hay đoán thừa như Gemini), và có còn nhầm ORGANIZATION với LOCATION không. Nếu vẫn nhầm, đó là bằng chứng mạnh hơn nữa cho luận điểm nhiễu nhãn ở mục 5.3.
