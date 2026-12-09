"""BiLSTM-CRF tự cài đặt cho NER tiếng Việt (hướng 1 của nhóm).

Các file, theo thứ tự nên đọc:
    vocab.py    - từ điển từ và ký tự (chữ -> số)
    dataset.py  - Dataset và collate (gom câu thành batch có padding + mask)
    crf.py      - lớp CRF tự viết (forward, loss, Viterbi)
    model.py    - mô hình: char-BiLSTM + word embedding -> BiLSTM -> Linear -> CRF
    train.py    - vòng huấn luyện, đánh giá, log W&B, lưu dự đoán
    embeddings.py - nạp véc-tơ PhoW2V để khởi tạo embedding từ
    checkpoint.py - lưu và nạp mô hình
    evaluate.py - chấm val/test từ checkpoint đã lưu
"""
