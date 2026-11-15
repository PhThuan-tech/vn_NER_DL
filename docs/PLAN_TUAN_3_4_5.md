# Kế hoạch tăng tốc tuần 3-5 (hạn nộp 06/12/2026)

Cập nhật 15/11/2026 (bản thay thế bản cũ). **Danh sách việc cụ thể, hạn và ô tích hoàn thành nằm ở [CHECKLIST.md](CHECKLIST.md)**; tài liệu này giải thích lịch, mốc, bàn giao và cách cắt giảm. Quy ước chung (mục 3) và mô tả chi tiết phần việc từng hướng (mục 4-6) vẫn ở [PLAN_TUAN_2.md](PLAN_TUAN_2.md).

**Giả định:** hạn nộp báo cáo cuối là **Chủ nhật 06/12/2026** ("còn 3 tuần" tính từ 15/11), **không còn tuần đệm**. Nếu hạn khác thì dời các mốc theo cùng tỉ lệ. Tuần đánh số: tuần 2 = 12-18/11, **tuần 3 = 19-25/11, tuần 4 = 26/11-02/12, tuần 5 = 03-06/12**.

## 1. Nguyên tắc tăng tốc

1. **Chạy song song.** GPU huấn luyện chạy nền (qua đêm nếu cần) trong lúc làm việc cần API (LLM), viết code công cụ và viết báo cáo.
2. **Dời việc lên sớm.** LLM chạy chính thức ở **tuần 3** (thay vì tuần 4); công cụ phân tích lỗi viết ở **tuần 3** và thử trên dự đoán BiLSTM-CRF, không chờ dự đoán của Phong.
3. **Đóng băng thí nghiệm 29/11.** Sau ngày này không huấn luyện mô hình mới, chỉ phân tích và viết. Chấm test **một lần** cho cấu hình đã chốt theo val.
4. **Viết báo cáo từ tuần 3.** Phần phương pháp và thiết lập không cần số liệu nên viết ngay; chỉ phần kết quả đợi số.
5. **Cắt sớm các việc tuỳ chọn:** tinh chỉnh siêu tham số, ablation syllable, biến thể prompt LLM. Giữ XLM-R chỉ nếu PhoBERT xong đúng hạn.
6. **Một nguồn số liệu:** bảng sinh bằng script từ `results/metrics/*.json` và file dự đoán, không gõ tay số vào báo cáo.

## 2. Mốc thời gian

| Ngày | Mốc | Điều kiện đạt |
|---|---|---|
| 18/11 (Thứ Tư) | BiLSTM-CRF **chốt xong**; Phong có commit đầu | Lưới giai đoạn 2 và 3 xong, PR #2 vào `main`; `feat/pretrained` có code |
| 22/11 (Chủ nhật) | Kiểm tra định dạng dự đoán | Phong gửi `phobert-word-seed42_val.jsonl`, Thuận đọc được bằng `load_predictions` |
| 25/11 (Thứ Tư) | **Cả ba hướng có số liệu** | PhoBERT 3 seed (val); LLM chạy xong 500 câu; công cụ chấm 500 câu, so sánh word/syllable, phân tích lỗi chạy được |
| **29/11 (Chủ nhật)** | **Đóng băng thí nghiệm** | Phong gửi dự đoán val **và test** (3000 câu) mọi seed; mọi test chấm xong |
| 02/12 (Thứ Tư) | **Số liệu, hình, phân tích lỗi xong; các phần đã có bản nháp** | Đủ 8 đầu ra ở mục 3, 10-15 câu ví dụ lỗi, bản nháp phần của mỗi người |
| 03/12 (Thứ Năm) | Bản nháp báo cáo đầy đủ | Đã ráp phần của hai người |
| 05/12 (Thứ Bảy) | Bản cuối | Đã đối chiếu số, review chéo, sửa xong, xuất PDF |
| **06/12 (Chủ nhật)** | **Nộp** | Nên nộp từ sáng, không để sát giờ |

Họp đồng bộ 15-20 phút: 18/11, 25/11, 29/11, 02/12, 04/12.

## 3. Đầu ra cho báo cáo (8 mục)

| Số | Sản phẩm | Người làm | Mức |
|---|---|---|---|
| 1 | Bảng chính: val và test micro/macro-F1 (trung bình ± độ lệch chuẩn 3 seed) cho BiLSTM-CRF (word, syllable), PhoBERT (word), XLM-R (syllable, nếu kịp); LLM k=0, k=5 trên 500 câu | Thuận / Phong | Bắt buộc |
| 2 | Mọi mô hình trên **cùng 500 câu test cố định** (so được với LLM) | Thuận | Bắt buộc |
| 3 | Ablation BiLSTM-CRF mức word: đủ, bỏ ký tự, bỏ CRF; PhoW2V là kết quả âm | Thuận | Bắt buộc |
| 4 | So sánh word với syllable trên cùng đơn vị (`word_to_syllable_tags`) | Thuận (BiLSTM-CRF), Phong (nếu có XLM-R) | Nên có |
| 5 | F1 theo từng loại thực thể, chú ý loại hiếm (JOB, SYMPTOM_AND_DISEASE, ORGANIZATION) | Cả hai | Bắt buộc |
| 6 | Phân tích lỗi cả ba hướng (sai biên, nhầm loại, bỏ sót, thừa) + ví dụ cụ thể | Thuận | Bắt buộc |
| 7 | Biểu đồ: đường học (train/val loss, train/val F1), F1 theo loại, cơ cấu lỗi | Cả hai | Nên có |
| 8 | Chi phí: số tham số, giây/epoch; LLM: thời gian và chi phí mỗi câu | Cả hai | Nên có |

Ba phát hiện đã có, đưa vào báo cáo: (1) **~0,2-0,6% token ở dạng Unicode tách dấu (NFD)**, test nhiều nhất (491/85.678), BiLSTM-CRF đã chuẩn hoá NFC; (2) **PhoW2V không giúp BiLSTM-CRF** (kém ~0,0035 val F1 ở cả hai mức, mọi seed); (3) word ≈ syllable ở BiLSTM-CRF (val 0,9389 so với 0,9390).

## 4. Hiện trạng (15/11)

| Hạng mục | Trạng thái |
|---|---|
| BiLSTM-CRF: code, 64 test, tăng tốc, ablation, PhoW2V, NFC, `evaluate.py`, script lưới | Xong, đã push `origin/feat/bilstm-crf`; **`main` mới có PR #1**, cần PR #2 |
| Lưới giai đoạn 1 (4 cấu hình x 3 seed, val) | Xong 13/11: word 0,9389 ± 0,0009; syllable 0,9390 ± 0,0006; word + PhoW2V 0,9354 ± 0,0014; syllable + PhoW2V 0,9354 ± 0,0006. 5/6 run không PhoW2V chạm trần 30 epoch |
| Lưới giai đoạn 2 (bản đầy đủ chạy lại + ablation, trần 50 epoch) và giai đoạn 3 (chấm test) | **Chưa chạy** |
| PhoBERT / XLM-R | `origin/feat/pretrained` **chưa có commit riêng** |
| LLM few-shot | Chưa bắt đầu (`src/llm/` trống) |
| Công cụ chấm 500 câu, so sánh word/syllable, phân tích lỗi | Chưa có |

## 5. Bàn giao giữa hai người

| Hạn | Từ | Cho | Gì |
|---|---|---|---|
| 17/11 | Thuận | Phong | PR #2 vào `main`; Phong `git merge main` vào `feat/pretrained` |
| 17/11 | Phong | Thuận | Commit đầu trên `feat/pretrained` (dù chưa chạy xong) |
| 22/11 | Phong | Thuận | Dự đoán val của `phobert-word-seed42` |
| 25/11 | Thuận | Phong | Công cụ chấm 500 câu, so sánh word/syllable, phân tích lỗi (Phong dùng cho mô hình của mình) |
| 29/11 | Phong | Thuận | Dự đoán val và test (3000 câu) của mọi seed |
| 03/12 | Cả hai | Cả hai | Phần đã viết, để ráp bản nháp |

## 6. Cắt giảm và điều kiện kích hoạt

**Thứ tự cắt** (từ ít quan trọng nhất): biến thể prompt LLM, ablation syllable, tinh chỉnh siêu tham số, XLM-R (3 seed rồi đến cả XLM-R), ablation `no-crf`. **Luôn giữ:** ba baseline có 3 seed (BiLSTM-CRF, PhoBERT, LLM k=5 trên 500 câu), chấm test một lần, F1 theo loại, phân tích lỗi.

| Nếu đến ngày... | mà chưa có... | thì |
|---|---|---|
| 21/11 | PhoBERT chưa có run nào trên W&B | Họp tháo gỡ ngay; bỏ XLM-R; Thuận hỗ trợ đọc code |
| 25/11 | LLM chưa chạy xong 500 câu | Giảm xuống 200 câu hoặc chỉ k=5; ghi rõ trong báo cáo |
| 29/11 | PhoBERT chưa đủ 3 seed | Dùng số seed hiện có, ghi rõ số seed, không kéo dài đóng băng quá 30/11 |
| 02/12 | Bảng/hình chưa xong | Bỏ đầu ra 4 và 7; tập trung đầu ra 1, 5, 6 |

## 7. Rủi ro

- **Thuận ôm hai hướng và phân tích lỗi:** chạy API song song với GPU; công cụ phân tích lỗi viết sớm; đề xuất để Phong viết script gộp seed và bảng, và tự phân tích lỗi mô hình mình (xem checklist, mục "Chốt ngay", việc 4).
- **Phong chưa có code trên GitHub:** đặt mốc commit 17/11 và kiểm tra 21/11; dự đoán của Phong là đầu vào của phân tích lỗi.
- **LLM chậm hoặc vượt ngân sách:** pilot trước (tuần 3) để đo; điều kiện giảm quy mô ở mục 6.
- **Căn chuỗi thực thể của LLM về span sai:** test bằng đầu ra giả; đối chiếu số thực thể với dữ liệu thật trên vài chục câu.
- **Số liệu không khớp giữa các bảng:** sinh bảng từ script; chấm test một lần mỗi run (`evaluate.py` từ chối lần hai).
- **Mất dữ liệu cục bộ:** `results/` và `checkpoints/` bị gitignore; sao lưu `results/metrics/` và file dự đoán sau mỗi đợt chạy.
- **Máy sleep giữa chừng khi chạy lưới:** cắm điện và tắt chế độ ngủ khi chạy qua đêm.

## 8. Lệnh hay dùng

```powershell
git checkout main; git pull; git checkout feat/bilstm-crf; git merge main   # lấy thay đổi chung (Phong: feat/pretrained)
python -m pytest -q                                                          # 64 test hiện có

# BiLSTM-CRF (Thuận), thư mục gốc, đã bật .venv
powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 2 -Level word -Wandb
powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 2 -Level syllable -Variants baseline -Wandb
powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 3 -Level word        # chấm test MỘT lần (đổi -Level syllable cho mức kia)
python -m src.bilstm_crf.evaluate --run bilstm-crf-word-seed42 --split test                      # chấm test một run (từ chối lần hai)
```
