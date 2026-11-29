# Checklist (hạn nộp báo cáo: Chủ nhật 06/12/2026)

Cập nhật 24/11/2026. Sửa file này trực tiếp rồi commit. Số thứ tự giữ nguyên như bản cũ để khớp với tin nhắn đã gửi. **Mốc cứng: đóng băng thí nghiệm 29/11, nộp 06/12.**

**Sản phẩm duy nhất cần nộp: `paper/main.tex`** (mẫu ACL, tiếng Việt, chỉ bản cuối; 8 trang nội dung, tài liệu tham khảo và phụ lục không tính; biên dịch bằng LuaLaTeX, trên Overleaf chọn Compiler = LuaLaTeX). Tìm `\tbd` (chữ đỏ) trong `main.tex`: mỗi chỗ là một việc còn lại. Bảng và hình sinh bằng script từ `results/`, không gõ tay số.

## Đã xong

Dữ liệu, metric, 500 câu test cố định; BiLSTM-CRF (3 seed, ablation, PhoW2V, chấm test); LLM Gemini k=0 và k=5 trên 500 câu; công cụ chấm điểm, phân tích lỗi, so sánh word/syllable; 9 hình và bảng cho báo cáo; khung `paper/main.tex`; chốt định dạng ACL (việc 1). Phong: code PhoBERT/XLM-R đã lên `main` (việc 18, 19, 29).

Hiện trạng PhoBERT/XLM-R (29/11, **đóng băng**): PhoBERT 3 seed cùng cấu hình batch 2 (seed 42 Thuận chạy lại trên RTX 4060, seed 43 và 44 Phong chạy trên RTX 3050): val 0,9526 ± 0,0004, test micro 0,9457 ± 0,0011, macro 0,9262 ± 0,0028; 500 câu 0,9470 ± 0,0029. XLM-R 1 seed (43): test 0,9365, macro 0,9154. Đủ file dự đoán trong `results/predictions/`; bảng 2 và các hình (thêm PhoBERT; XLM-R chỉ ở bảng vì mức âm tiết) đã cập nhật. W&B: gắn `discard` cho run seed 42 batch 8 cũ.

## Phong

| Số | Việc | Hạn |
|---|---|---|
| 62 | **Xong:** `git merge main` vào `feat/pretrained`; kiểm tra file dự đoán đọc được: `python -m src.common.score table phobert-word xlmr-syllable --split val` | 25/11 |
| 60 | **Xong:** Dọn W&B: gắn tag `final` cho run chính; run lỗi, trùng tên thì gắn `discard` hoặc xoá | 25/11 |
| 59 | **Xong:** PhoBERT: chốt một cấu hình (đề xuất batch 8 theo run 18/11), chạy đủ seed 42, 43, 44 cùng cấu hình; sửa README cho khớp | 28/11 |
| 61 | **Xong:** Chấm test **đúng một lần mỗi run** từ checkpoint (thêm chế độ chỉ chấm, bắt buộc với XLM-R); lưu `<run>_val.jsonl` và `<run>_test.jsonl` (đủ 3000 câu) vào `results/predictions/` | 29/11 |
| 28 | **Xong:** kiểm tra tokenizer trên train/dev/test. NFC giữ nguyên 274.472 token word và 347.220 token syllable; có 1.052 token NFD (0,383% word; 0,303% syllable). Số subword thay đổi: PhoBERT 288.131 → 285.560 (cả 1.052 token NFD đổi segmentation); XLM-R 410.400 → 410.287 (48 token NFD đổi segmentation). Vì vậy chuẩn hoá theo từng token không đổi số token/nhãn gốc, nhưng có thể đổi số subword đầu vào. | 29/11 |
| 38 | **Xong:** khi chạy train với `--wandb`, config lưu tổng/trainable parameters, GPU name/tổng VRAM, bộ nhớ allocated/reserved lúc bắt đầu và peak allocated/reserved (GiB) khi kết thúc run | 29/11 |
| 34, 47 | Viết thẳng vào `paper/main.tex`: mục 3.2 (phương pháp), mục 2 (đoạn NFD), bảng 2 và 4 (số PhoBERT/XLM-R), phụ lục D (siêu tham số) | 02/12 |
| 43 | Tự phân tích lỗi PhoBERT/XLM-R: `python -m src.common.errors phobert-word xlmr-syllable --subset500 --out reports/tables/errors_pretrained.md`; viết một đoạn vào mục 5 | 01/12 |

## Thuận

| Số | Việc | Hạn |
|---|---|---|
| 66 | Biên dịch thử `paper/main.tex` bằng LuaLaTeX, sửa lỗi phông, tên mục tiếng Việt, lề bảng; đếm số trang thân bài (tối đa 8) | 25/11 |
| 69 | **Đã điền sơ bộ 29/11 (a=5, b=21, c=14), Thuận đọc duyệt lại cột Nhóm; mục 5 đã viết.** Kiểm tra thủ công 40 thực thể thừa của Gemini k=5: điền nhóm a (sai thật) / b (trái quy ước) / c (nhãn gốc thiếu) vào `reports/tables/audit_llm_extra.md` (tạo bằng `python scripts/audit_samples.py`, **chạy lại sẽ ghi đè**); điền tỉ lệ vào mục 5 | 01/12 |
| 70 | **Xong sơ bộ 29/11 (quy tắc vai trò: luật khớp 97% trên 77% thực thể); Thuận đọc duyệt lại; mục 5 đã viết.** Đọc 20 + 20 mẫu "Bệnh viện" nhãn LOCATION và ORGANIZATION (`reports/tables/audit_hospital.md`), ghi quy tắc quan sát được | 01/12 |
| 40, 68 | Khi có dự đoán của Phong: thêm PhoBERT/XLM-R vào bảng 2 (`python -m src.common.score table ... --subset500`), `scripts/make_figures.py` rồi vẽ lại hình (`plot --paper`), cắt cho vừa 8 trang | 02/12 |
| 44, 46 | Hoàn thiện mục 4 (kết quả) và mục 5 (phân tích lỗi, gợi ý ở `docs/GOI_Y_PHAN_TICH_LOI.md`), điền các `\tbd` còn lại của Thuận | 02/12 |
| 53 | Dọn repo: README có kết quả và cách tái lập, `main` chạy được `python -m pytest -q` | 05/12 |

## Cả hai

| Số | Việc | Hạn |
|---|---|---|
| 35 | Họp ngắn: kiểm tra Phong đã có số liệu | 25/11 |
| 39 | **Đóng băng thí nghiệm**: từ đây không huấn luyện mô hình mới; họp ngắn | 29/11 |
| 49 | Điền hết `\tbd`, biên dịch, kiểm tra không quá 8 trang nội dung | 03/12 |
| 50 | Đối chiếu từng con số trong báo cáo với W&B và `results/metrics/` (điểm val lấy epoch tốt nhất, không lấy epoch cuối) | 04/12 |
| 51, 67 | Review chéo phần của nhau; kiểm tra `paper/references.bib` (viết từ trí nhớ: đúng tác giả, năm, trang; thêm DOI hoặc đường dẫn ACL Anthology) | 04/12 |
| 52 | Sửa theo review, xuất PDF cuối | 05/12 |
| 54 | **Nộp báo cáo** (nên nộp từ sáng 06/12) | 06/12 |

## Bỏ (không cần cho báo cáo)

Tinh chỉnh siêu tham số, ablation syllable, biến thể prompt LLM, thử lại PhoW2V, XLM-R 3 seed, so sánh word/syllable cho PhoBERT/XLM-R, script gộp seed của Phong, sao lưu tự động (tự chép `reports/` và `results/` ra ổ khác là đủ; hai thư mục này bị gitignore).
