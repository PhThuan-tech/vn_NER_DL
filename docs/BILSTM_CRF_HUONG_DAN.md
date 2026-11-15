# Hướng dẫn đọc code BiLSTM-CRF (theo từng giai đoạn)

Dành cho Thuận (và ai muốn hiểu hướng 1). Code nằm ở `src/bilstm_crf/`. Mỗi giai đoạn có: **làm gì**, **vì sao**, **file cần đọc**, **cách tự kiểm tra**.
Thứ tự đọc nên đi từ giai đoạn 1 đến 5; đọc xong mỗi giai đoạn, chạy lệnh kiểm tra của giai đoạn đó.

## Bức tranh tổng thể

Bài toán: cho câu `Bệnh_nhân 91 ở Hà_Nội`, dự đoán nhãn `O B-PATIENT_ID O B-LOCATION`.

```
chữ ──(1) từ điển──> số ──(3) mô hình──> điểm từng nhãn cho từng từ ──(2) CRF──> chuỗi nhãn tốt nhất
                                  ^                                          ^
                         char-BiLSTM + BiLSTM                     học "O không đi liền I-X"
```

| GĐ | File | Việc | Kiểm tra |
|---|---|---|---|
| 1 | `vocab.py`, `dataset.py` | Chữ thành số, gom câu thành batch có padding + mask | `python -m pytest -q tests/test_bilstm_data.py` |
| 2 | `crf.py` | Lớp CRF tự viết: forward, loss, Viterbi | `python -m pytest -q tests/test_crf.py` |
| 3 | `model.py` | Ghép embedding + BiLSTM + Linear + CRF | `python -m pytest -q tests/test_bilstm_model.py` |
| 4 | `train.py` | Huấn luyện, chấm F1, dừng sớm, lưu kết quả | `python -m src.bilstm_crf.train --overfit 32 --epochs 40 --dropout 0 --lr 0.01` |
| 5 | (chạy) | Baseline đầu tiên và log W&B | xem mục "Chạy baseline" |

## Giai đoạn 1: từ điển và Dataset (`vocab.py`, `dataset.py`)

- **Từ điển** gán mỗi từ/ký tự một số nguyên. Hai id đặc biệt: `<PAD>`=0 (ô đệm) và `<UNK>`=1 (từ lạ).
- **Chỉ lập từ điển từ tập train.** Nếu lập cả từ dev/test thì mô hình đã thấy trước dữ liệu chấm điểm, F1 cao giả tạo.
- **Chuẩn hoá từ:** chữ thường và mọi chữ số thành `0` (EDA: 37% từ vựng chỉ gặp 1 lần). Nhánh ký tự vẫn thấy chữ hoa và chữ số thật, nên mô hình vẫn phân biệt được tên riêng, mã bệnh nhân.
- **Thay từ hiếm bằng `<UNK>` khi huấn luyện** (xác suất 0,5 cho từ chỉ gặp 1 lần): nếu không, embedding `<UNK>` không bao giờ được học, mà ở test có tới 7,7% token thực thể là từ lạ.
- **Padding và mask:** các câu trong batch dài ngắn khác nhau nên câu ngắn bị đệm `<PAD>`. `mask[b,t]=True` nếu là từ thật. Mọi chỗ tính loss/CRF phải dùng mask, nếu quên thì ô đệm làm sai kết quả.
- Hình dạng batch: `words (B,T)`, `chars (B,T,L)`, `char_lens (B,T)`, `tags (B,T)`, `mask (B,T)`, `lengths (B,)`.

## Giai đoạn 2: CRF (`crf.py`), phần quan trọng nhất

**Vấn đề:** nếu mỗi từ chỉ lấy nhãn điểm cao nhất, kết quả có thể vô lý (`O` rồi `I-LOCATION`). CRF chấm điểm **cả chuỗi** bằng:

```
điểm(chuỗi) = start[y1] + Σ P[i, y_i] + Σ A[y_{i-1}, y_i] + end[y_n]
```

- `P[i,k]` = emission: điểm "từ i mang nhãn k" do BiLSTM tính.
- `A[i,j]` = transitions: điểm khi nhãn `i` đứng ngay trước nhãn `j` (**tham số CRF học được**).

Ví dụ minh hoạ (các con số là **bịa ra** để dễ hiểu, không phải số thật của mô hình): hai từ `Bệnh_viện Chợ_Rẫy`, xét hai chuỗi nhãn có thể có:

| Chuỗi | start | P1 | A | P2 | end | Tổng |
|---|---|---|---|---|---|---|
| `B-LOC I-LOC` | 0,5 | 2,0 | **+1,5** (B→I rất hợp lý) | 1,0 | 0,3 | **5,3** |
| `O I-LOC` | 0,2 | 1,0 | **−2,0** (O→I gần như không thể) | 1,0 | 0,3 | **0,5** |

Nhờ `A`, chuỗi vô lý bị trừ điểm nặng dù emission từng từ gần như nhau.

**Huấn luyện** cực tiểu hoá `loss = log Z(x) − điểm(chuỗi đúng)`:
- `Z(x)` = tổng `exp(điểm)` của **mọi** chuỗi nhãn có thể, quá nhiều để liệt kê (K^n). **Thuật toán forward** tính `log Z` bằng quy hoạch động O(n·K²): với mỗi từ và mỗi nhãn, gom (logsumexp) điểm của mọi nhãn trước đó.
- Loss nhỏ nghĩa là chuỗi đúng chiếm gần hết xác suất trong mọi chuỗi có thể.

**Dự đoán** dùng **Viterbi**: giống forward nhưng lấy `max` thay vì `logsumexp`, rồi lần ngược để ra chuỗi tốt nhất.

**Cách tự kiểm tra (đã có trong `tests/test_crf.py`):**
1. Vét cạn mọi chuỗi nhãn trên bài toán nhỏ: `log Z` và chuỗi tốt nhất của ta phải khớp.
2. So với thư viện `torchcrf` cùng tham số: loss và đường đi phải giống.
3. Thêm ô đệm vào cuối câu không được làm đổi kết quả.

## Giai đoạn 3: mô hình (`model.py`)

Mỗi từ có hai biểu diễn rồi nối lại:
1. **Embedding từ** (kích thước 100): đặc trưng ngữ nghĩa của từ (nếu từ có trong từ điển).
2. **Vector ký tự** (BiLSTM chạy trên các ký tự, lấy trạng thái cuối hai chiều, 2×50): bắt dạng chữ như viết hoa, chữ số, `27/7`. Đây là chỗ xử lý từ lạ.

Rồi: nối → dropout → **BiLSTM mức từ** (mỗi từ nhìn cả ngữ cảnh trái và phải, 2×128) → dropout → **Linear** ra `K=21` điểm (emission) → **CRF**.

`pack_padded_sequence` làm LSTM bỏ qua ô đệm; nhờ vậy trạng thái cuối của một từ là ký tự cuối **thật**.

`tests/test_bilstm_model.py` kiểm tra: (a) hình dạng đầu ra; (b) dự đoán một câu không đổi dù đứng chung batch với câu dài hơn; (c) mô hình **học thuộc được 3 câu** (loss giảm mạnh, F1 gần 1).

## Giai đoạn 4: huấn luyện (`train.py`)

Mỗi epoch: train toàn bộ train set (Adam, cắt gradient) → chấm **val** micro-F1 → lưu checkpoint nếu tốt nhất → dừng nếu `patience`=5 epoch liên tiếp không tốt hơn.

- **Chọn checkpoint theo val micro-F1.** Test **không** dùng để chọn gì; chỉ chấm một lần ở cuối bằng `--eval-test`.
- `model.train()` bật dropout, `model.eval()` tắt (dự đoán phải tắt, nếu quên kết quả dao động).
- Seed cố định (`--seed`) cho khởi tạo trọng số, dropout, xáo batch, thay `<UNK>`.
- Kết quả được lưu: checkpoint `checkpoints/<run>.pt`, dự đoán `results/predictions/<run>_val.jsonl` (dùng chung để phân tích lỗi). Cả hai thư mục bị gitignore.

## Giai đoạn 5: chạy baseline và kiểm tra

**Kiểm tra trước (nên làm mỗi khi sửa model/CRF):** học thuộc một ít câu. Nếu loss không về gần 0 và F1 không lên 1 thì có lỗi.

```powershell
python -m src.bilstm_crf.train --overfit 32 --epochs 40 --dropout 0 --lr 0.01 --run-name overfit-check
```

**Chạy baseline mức từ (không W&B):**

```powershell
python -m src.bilstm_crf.train --level word --seed 42
```

**Chạy chính thức có log W&B (run `bilstm-crf-word-seed42`):**

```powershell
python -m src.bilstm_crf.train --level word --seed 42 --wandb
```

**Chạy mức âm tiết:** thêm `--level syllable`. **Chạy test (chỉ ở cuối, sau khi đã chốt siêu tham số):** thêm `--eval-test`.

## Giai đoạn 6 (tuần 3): chạy nhanh, ablation, PhoW2V, chấm test đúng cách

- **Chạy nhanh hơn ~4,6 lần** (`dataset.py`, `crf.py`): xếp các câu cùng độ dài vào một batch nên ít phải đệm; tạo batch bằng numpy; CRF tính điểm chuỗi đúng không còn vòng lặp theo từ. Kết quả huấn luyện không đổi về chất lượng (kiểm tra bằng test và chạy thật).
- **Chuẩn hoá Unicode NFC** (`vocab.to_nfc`): vài token trong dữ liệu có dấu tách rời nên bị coi là từ khác; NFC gộp lại.
- **Ablation** (bỏ từng thành phần để đo nó đóng góp bao nhiêu): `--no-char` bỏ nhánh ký tự, `--no-crf` bỏ CRF (mỗi từ chọn nhãn riêng, có thể ra chuỗi vô lý như `O` rồi `I-X`).
- **PhoW2V** (`embeddings.py`): `--pretrained-emb <file zip>` chép vector Word2Vec huấn luyện sẵn vào bảng embedding từ (vẫn được huấn luyện tiếp). Từ không có trong PhoW2V giữ khởi tạo ngẫu nhiên.
- **Chấm test đúng cách** (`checkpoint.py`, `evaluate.py`): chọn cấu hình theo val, rồi chấm test MỘT lần từ checkpoint tốt nhất đã lưu; lệnh từ chối chấm test lần hai.
- **Chạy cả lưới** (`scripts/run_bilstm_grid.ps1`): chạy lần lượt nhiều cấu hình x nhiều seed, thêm `-DryRun` để chỉ in lệnh.

## Siêu tham số và cách đổi

| Tham số | Mặc định | Ý nghĩa / khi nào đổi |
|---|---|---|
| `--lr` | 1e-3 | Nhỏ hơn nếu loss dao động mạnh |
| `--dropout` | 0.5 | Tăng nếu train F1 cao mà val thấp (overfit), giảm nếu cả hai thấp |
| `--lstm-hidden` | 128 | Kích thước ẩn mỗi chiều BiLSTM từ |
| `--char-hidden` / `--char-dim` | 50 / 30 | Nhánh ký tự |
| `--unk-prob` | 0.5 | Xác suất thay từ hiếm bằng `<UNK>` khi train |
| `--batch-size` | 32 | Tăng nếu GPU còn bộ nhớ |
| `--patience` | 5 | Số epoch chờ trước khi dừng sớm |

Các giá trị mặc định lấy theo gợi ý của Lample et al. (2016) và chưa được tinh chỉnh; tinh chỉnh là việc của tuần 3-4 (dùng val F1 để chọn, không dùng test).

## Nếu có lỗi, kiểm tra theo thứ tự

1. `python -m pytest -q`: test nào đỏ thì sửa trước.
2. `--overfit 32`: không học thuộc được nghĩa là lỗi ở model/CRF/loss, không phải ở dữ liệu.
3. Loss ra `nan`: giảm `--lr`, kiểm tra `--clip`, kiểm tra dữ liệu có câu rỗng không.
4. Val F1 rất thấp trong vài epoch đầu: bình thường (CRF cần thời gian học chuyển nhãn); chờ 10-20 epoch.
5. Train F1 cao nhưng val thấp: overfit, tăng dropout hoặc dùng embedding huấn luyện trước (PhoW2V, việc tuần 3).

## Từ khoá

- **Emission:** điểm mỗi nhãn cho mỗi từ, do BiLSTM + Linear tính. **Transition:** điểm chuyển nhãn A của CRF.
- **logsumexp:** `log(Σ exp(x))`, tính ổn định về số học; thay cho phép cộng xác suất.
- **Mask / padding:** ô đệm để các câu cùng độ dài; mask cho biết đâu là từ thật.
- **Early stopping:** dừng khi val F1 không còn tăng, giữ checkpoint tốt nhất.
- **Micro-F1:** gộp mọi loại rồi tính; **macro-F1:** trung bình F1 từng loại (lộ ra loại hiếm yếu).

## Việc tiếp theo (tuần 3-4, theo `docs/PLAN_TUAN_2.md`)

- Khởi tạo embedding từ bằng PhoW2V (chú ý chuẩn hoá dấu thanh theo README của PhoW2V).
- Chạy mức `syllable`, 3 seed (42, 43, 44), ablation (bỏ nhánh ký tự, bỏ CRF để so sánh).
- Tinh chỉnh siêu tham số theo val F1.
