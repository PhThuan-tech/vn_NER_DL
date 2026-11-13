"""BiLSTM-CRF tự cài đặt cho NER tiếng Việt (hướng 1 của nhóm).

Các file, theo thứ tự nên đọc (xem docs/BILSTM_CRF_HUONG_DAN.md):
    vocab.py    - từ điển từ và ký tự (chữ -> số)
    dataset.py  - Dataset và collate (gom câu thành batch có padding + mask)
    crf.py      - lớp CRF tự viết (forward, loss, Viterbi)
    model.py    - mô hình: char-BiLSTM + word embedding -> BiLSTM -> Linear -> CRF
    train.py    - vòng huấn luyện, đánh giá, log W&B, lưu dự đoán
"""
