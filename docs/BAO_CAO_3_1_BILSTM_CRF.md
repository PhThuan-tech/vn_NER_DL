# Bản nháp mục 3.1: Mô hình BiLSTM-CRF

Phần dưới đường kẻ ngang là **văn bản dùng trong báo cáo** (đã viết theo giọng báo cáo, số lấy từ `results/` và W&B). Ghi chú cho người viết nằm ở cuối file, không đưa vào báo cáo. Công thức viết bằng LaTeX (`$...$`); nếu nộp Word thì chèn bằng trình soạn công thức hoặc đổi qua `pandoc`.

---

## 3.1. BiLSTM-CRF

Hướng thứ nhất là mô hình học sâu thuần túy, huấn luyện từ đầu trên 5.027 câu của tập train, theo kiến trúc BiLSTM-CRF của Lample và cộng sự (2016) và Huang và cộng sự (2015). Toàn bộ mô hình, kể cả lớp trường ngẫu nhiên có điều kiện (CRF), được nhóm tự cài đặt bằng PyTorch; lớp CRF được kiểm tra đối chiếu với thư viện `torchcrf` và với phép vét cạn mọi chuỗi nhãn trên bài toán nhỏ (xem phụ lục B).

### 3.1.1. Đầu vào và biểu diễn từ

Mỗi câu gồm $n$ token $x_1, \dots, x_n$ (từ hoặc âm tiết, tuỳ mức token; xem mục 2). Mỗi token được biểu diễn bằng hai véc-tơ rồi nối lại.

**Embedding từ.** Token được chuẩn hoá (Unicode NFC, chữ thường, mọi chữ số đổi thành `0`) rồi tra bảng embedding 100 chiều, khởi tạo ngẫu nhiên và được huấn luyện cùng mô hình. Từ điển chỉ lập từ tập train (3.577 mục ở mức từ, 2.216 mục ở mức âm tiết) và có hai mục đặc biệt: `<PAD>` cho ô đệm và `<UNK>` cho từ lạ. Chuẩn hoá chữ thường và chữ số làm giảm số từ hiếm: 37% từ vựng của tập train chỉ xuất hiện một lần. Để embedding `<UNK>` thực sự được học, khi huấn luyện mỗi từ xuất hiện đúng một lần trong tập train bị thay bằng `<UNK>` với xác suất 0,5; ở tập test có 7,7% token thuộc thực thể là từ lạ, nên bước này cần thiết.

**Véc-tơ ký tự.** Chuẩn hoá ở trên làm mất thông tin chữ hoa và chữ số cụ thể, vốn là dấu hiệu mạnh của tên riêng và mã bệnh nhân. Vì vậy mỗi token còn đi qua một nhánh ký tự: các ký tự (giữ nguyên chữ hoa, sau chuẩn hoá NFC) được tra embedding 30 chiều, đưa vào BiLSTM hai chiều với 50 đơn vị ẩn mỗi chiều; trạng thái ẩn cuối của hai chiều được nối thành véc-tơ 100 chiều. Nhánh này cũng cho ra biểu diễn có nghĩa với từ lạ.

Véc-tơ của token là phép nối $\mathbf{w}_i = [\mathbf{e}_i ; \mathbf{c}_i] \in \mathbb{R}^{200}$ (embedding từ và véc-tơ ký tự).

### 3.1.2. Mã hoá ngữ cảnh và điểm phát xạ

Chuỗi $\mathbf{w}_1,\dots,\mathbf{w}_n$ qua lớp dropout rồi BiLSTM hai chiều mức token với 128 đơn vị ẩn mỗi chiều, cho $\mathbf{h}_i \in \mathbb{R}^{256}$ là phép nối trạng thái ẩn của chiều xuôi và chiều ngược. Nhờ đó mỗi token "nhìn" được cả ngữ cảnh bên trái và bên phải. Sau một lớp dropout nữa, một lớp tuyến tính đưa $\mathbf{h}_i$ về $K = 21$ điểm, gọi là **điểm phát xạ** (emission) $P_{i,k}$ cho từng nhãn BIO $k$: $P_i = W\mathbf{h}_i + b$.

### 3.1.3. Lớp CRF

Nếu mỗi token chỉ lấy nhãn có điểm phát xạ cao nhất thì có thể sinh chuỗi vô lý, ví dụ `O` rồi `I-LOCATION`. CRF chấm điểm **cả chuỗi nhãn** $y = (y_1,\dots,y_n)$:

$$ s(x, y) = a_{y_1} + \sum_{i=1}^{n} P_{i, y_i} + \sum_{i=2}^{n} A_{y_{i-1}, y_i} + b_{y_n}, $$

trong đó $A \in \mathbb{R}^{K \times K}$ là ma trận điểm chuyển nhãn, $a$ và $b$ là điểm bắt đầu và kết thúc; cả ba là tham số học được (CRF có $K^2 + 2K = 483$ tham số). Xác suất của chuỗi nhãn là $p(y \mid x) = \exp s(x,y) / Z(x)$ với $Z(x)=\sum_{y'} \exp s(x,y')$.

**Huấn luyện** cực tiểu hoá hàm mất mát log-khả năng âm $\mathcal{L} = \log Z(x) - s(x, y^{*})$ với $y^{*}$ là chuỗi nhãn đúng. Số chuỗi có thể là $K^n$, nên $\log Z(x)$ được tính bằng thuật toán tiến (forward) theo quy hoạch động với độ phức tạp $O(nK^2)$, dùng phép logsumexp để ổn định số học. **Dự đoán** dùng thuật toán Viterbi, cùng cấu trúc nhưng lấy cực đại thay cho logsumexp, rồi lần ngược để ra chuỗi nhãn điểm cao nhất. Ma trận $A$ học được rằng chuyển từ `O` sang `I-X` gần như không xảy ra, nên các chuỗi vô lý bị loại bỏ.

Các câu trong một lô có độ dài khác nhau nên được đệm; mọi phép tính của BiLSTM và CRF đều dùng mặt nạ (mask) để ô đệm không ảnh hưởng điểm số, và BiLSTM dùng `pack_padded_sequence` để trạng thái cuối của mỗi chuỗi ký tự là ký tự thật.

### 3.1.4. Thiết lập huấn luyện

| Siêu tham số | Giá trị |
|---|---|
| Embedding từ / embedding ký tự | 100 / 30 |
| BiLSTM ký tự (ẩn mỗi chiều) | 50 |
| BiLSTM mức token (ẩn mỗi chiều) | 128 |
| Dropout (sau nối biểu diễn và sau BiLSTM) | 0,5 |
| Xác suất thay từ xuất hiện một lần bằng `<UNK>` | 0,5 |
| Bộ tối ưu | Adam, tốc độ học $10^{-3}$ |
| Kích thước lô | 32 (các câu cùng độ dài được xếp chung lô để giảm đệm) |
| Cắt gradient (chuẩn) | 5,0 |
| Số epoch tối đa / dừng sớm | 50 / 5 epoch liên tiếp không cải thiện |
| Tổng số tham số | 739.400 (mức từ); 603.270 (mức âm tiết) |

**Chọn mô hình.** Sau mỗi epoch, mô hình được chấm bằng micro-F1 mức thực thể trên tập val; checkpoint của epoch tốt nhất được lưu và huấn luyện dừng khi 5 epoch liên tiếp không cải thiện. Ở mức từ, epoch tốt nhất rơi vào 33-37 trong các seed; ở mức âm tiết là 21-30. **Tập test không dùng để chọn bất kỳ thứ gì**; mỗi checkpoint được chấm trên test đúng một lần ở cuối (chương trình `evaluate.py` từ chối chấm lần thứ hai).

**Siêu tham số không được tinh chỉnh.** Các giá trị ở bảng trên lấy theo gợi ý của Lample và cộng sự (2016); nhóm không tìm kiếm siêu tham số (chỉ so sánh bốn cấu hình ở lưới 1, xem mục 4.2). Vì vậy kết quả của BiLSTM-CRF là một cận dưới thận trọng, không phải cấu hình tốt nhất có thể.

**Tái lập.** Mỗi cấu hình chạy 3 lần với seed 42, 43, 44; seed điều khiển khởi tạo trọng số, dropout, thứ tự lô và việc thay `<UNK>`. Báo cáo ghi trung bình và độ lệch chuẩn mẫu qua ba seed. Mỗi epoch mất khoảng 13 giây ở mức từ và 15 giây ở mức âm tiết trên [điền loại GPU]; toàn bộ một lần huấn luyện (khoảng 38 epoch) mất khoảng 8-9 phút.

### 3.1.5. Biến thể dùng cho ablation

Để đo đóng góp của từng thành phần, mức từ có hai biến thể bỏ một thành phần: (a) **bỏ nhánh ký tự** (chỉ còn embedding từ, 599.100 tham số); (b) **bỏ CRF** (mỗi token chọn nhãn có điểm phát xạ cao nhất, huấn luyện bằng hàm mất mát entropy chéo, 738.917 tham số). Ngoài ra nhóm thử khởi tạo embedding từ bằng véc-tơ PhoW2V 100 chiều (Nguyen và cộng sự, 2020), vẫn cho huấn luyện tiếp; kết quả được trình bày ở mục 4.2.

---

## Ghi chú cho người viết (không đưa vào báo cáo)

**Việc cần điền hoặc kiểm tra trước khi nộp**
1. `[điền loại GPU]`: Thuận điền tên GPU đã chạy (xem `nvidia-smi` hoặc W&B, mục System của run).
2. "Toàn bộ một lần huấn luyện khoảng 8-9 phút" là ước tính từ 13 giây/epoch nhân 38-42 epoch (tức 8,3 đến 9,5 phút); nếu muốn con số chắc, tính từ W&B (`_runtime` của run) rồi sửa.
3. "37% từ vựng chỉ xuất hiện một lần" và "7,7% token thực thể ở test là từ lạ" lấy từ phần phân tích dữ liệu (EDA) ghi trong `docs/BILSTM_CRF_HUONG_DAN.md`; kiểm tra lại với notebook EDA trước khi nộp vì tôi chưa tính lại.
4. Dropout: đoạn mô tả "sau nối biểu diễn và sau BiLSTM" khớp với `model.py` (hai chỗ dùng `self.dropout`). Nếu sửa mô hình thì sửa cả đoạn này.
5. Tham chiếu chéo: "mục 2" (dữ liệu), "mục 4.2" (ablation), "phụ lục B" (kiểm tra CRF, siêu tham số) phải khớp với bản ráp cuối. Phụ lục B nên ghi: 3 phép kiểm tra CRF của `tests/test_crf.py` (vét cạn, `torchcrf`, ô đệm).

**Vì sao viết như vậy (để Thuận trả lời được khi bị hỏi)**
- *Vì sao tự cài CRF?* Mục tiêu môn học là hiểu mô hình; đối chiếu với `torchcrf` chứng minh cài đặt đúng.
- *Vì sao nhánh ký tự?* Chuẩn hoá chữ thường và số làm mất dấu hiệu hình thức; ablation cho thấy bỏ nhánh này mất khoảng 0,008 micro-F1 val (0,9409 xuống 0,9325).
- *Vì sao CRF?* Bỏ CRF mất khoảng 0,014 (0,9409 xuống 0,9274), nhiều hơn bỏ nhánh ký tự: ràng buộc chuỗi nhãn quan trọng hơn đặc trưng ký tự trong bài toán này.
- *Vì sao không tinh chỉnh?* Giới hạn thời gian; nêu rõ ở mục hạn chế để người chấm không cho rằng nhóm không biết.
- *Vì sao PhoW2V không giúp?* Giả thuyết (chưa kiểm chứng): embedding huấn luyện sẵn khiến mô hình khớp train nhanh hơn (epoch tốt nhất đến sớm, khoảng 14 so với 26) rồi dừng sớm ở điểm kém hơn; nếu viết giả thuyết thì ghi rõ "chúng tôi cho rằng" và không khẳng định.
