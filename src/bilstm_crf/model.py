"""Mô hình BiLSTM-CRF với character embedding (theo Lample et al., 2016).

Luồng dữ liệu cho một batch (B câu, T từ mỗi câu, L ký tự mỗi từ, K nhãn):

  chars (B,T,L) --[Embedding ký tự]--> --[BiLSTM mức ký tự, lấy trạng thái cuối 2 chiều]--> c (B,T,2*char_hidden)
  words (B,T)   --[Embedding từ]------------------------------------------------------> w (B,T,word_dim)

  e = nối [w ; c]  (B,T, word_dim + 2*char_hidden)          <- biểu diễn của từng từ
  e --[Dropout]--> --[BiLSTM mức từ, 2 chiều]--> h (B,T,2*lstm_hidden)  <- mỗi từ nhìn thấy cả ngữ cảnh trái lẫn phải
  h --[Dropout]--> --[Linear]--> P (B,T,K)                  <- "emission": điểm từng nhãn cho từng từ
  P --[CRF]--> loss (khi huấn luyện) hoặc chuỗi nhãn tốt nhất (khi dự đoán)

Vì sao cần nhánh ký tự? Từ lạ (không có trong từ điển) không có embedding hữu ích, nhưng các ký tự của nó
vẫn nói lên nhiều điều: viết hoa chữ đầu (tên riêng), toàn chữ số (mã bệnh nhân, tuổi), dạng "27/7" (ngày)...
Ở tập test, 7,7% token thuộc thực thể là từ lạ nếu tính trên từ gốc (EDA), và 4,9% sau khi chuẩn hoá.

Về padding: PyTorch có `pack_padded_sequence` để LSTM không chạy trên ô đệm (nhanh hơn và kết quả đúng hơn:
trạng thái cuối của một từ là ký tự cuối THẬT, không phải ô đệm).
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.bilstm_crf.crf import CRF
from src.bilstm_crf.vocab import PAD_ID


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        n_words: int,
        n_chars: int,
        n_tags: int,
        word_dim: int = 100,
        char_dim: int = 30,
        char_hidden: int = 50,
        lstm_hidden: int = 128,
        dropout: float = 0.5,
        use_char: bool = True,
        use_crf: bool = True,
    ):
        """
        use_char / use_crf: hai công tắc cho thí nghiệm ablation (bỏ từng thành phần để đo nó đóng góp bao nhiêu).
            use_char=False: bỏ nhánh ký tự, chỉ dùng embedding từ.
            use_crf=False : bỏ CRF, mỗi từ chọn nhãn điểm cao nhất độc lập (softmax + cross-entropy từng từ).
        """
        super().__init__()
        self.use_char = use_char
        self.use_crf = use_crf
        # Nhánh ký tự (không tạo khi bỏ, để số tham số và checkpoint phản ánh đúng mô hình)
        char_out = 0
        if use_char:
            self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=PAD_ID)
            self.char_lstm = nn.LSTM(char_dim, char_hidden, batch_first=True, bidirectional=True)
            char_out = 2 * char_hidden
        # Nhánh từ
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_out, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * lstm_hidden, n_tags)
        if use_crf:
            self.crf = CRF(n_tags)

    def load_pretrained_word_embeddings(self, weights: torch.Tensor) -> None:
        """Chép vector huấn luyện trước (n_words, word_dim) vào bảng embedding từ (vẫn được fine-tune tiếp)."""
        if weights.shape != self.word_emb.weight.shape:
            raise ValueError(f"Kích thước {tuple(weights.shape)} không khớp bảng embedding {tuple(self.word_emb.weight.shape)}")
        with torch.no_grad():
            self.word_emb.weight.copy_(weights)
            self.word_emb.weight[PAD_ID].zero_()

    # ------------------------------------------------------------------ nhánh ký tự
    def _char_features(self, chars: torch.Tensor, char_lens: torch.Tensor) -> torch.Tensor:
        """(B,T,L) ký tự -> (B,T,2*char_hidden): mỗi từ một vector rút từ các ký tự của nó."""
        B, T, L = chars.shape
        flat = chars.view(B * T, L)                                   # coi mỗi từ là một "câu" gồm các ký tự
        lens = char_lens.view(B * T).clamp(min=1)                     # ô đệm có độ dài 0 -> đặt 1 để pack không lỗi
        packed = pack_padded_sequence(self.char_emb(flat), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.char_lstm(packed)                          # h_n: (2, B*T, char_hidden)
        feats = torch.cat([h_n[0], h_n[1]], dim=1)                    # nối trạng thái cuối chiều xuôi và chiều ngược
        return feats.view(B, T, -1)

    # ------------------------------------------------------------------ điểm phát xạ (emission)
    def emissions(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Batch -> (B,T,K): điểm của từng nhãn cho từng từ (chưa qua CRF)."""
        e = self.word_emb(batch["words"])
        if self.use_char:
            e = torch.cat([e, self._char_features(batch["chars"], batch["char_lens"])], dim=2)
        e = self.dropout(e)

        packed = pack_padded_sequence(e, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=e.size(1))   # trả về (B,T,2*lstm_hidden)
        return self.proj(self.dropout(h))

    # ------------------------------------------------------------------ huấn luyện / dự đoán
    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Loss trung bình theo câu (dùng khi huấn luyện): NLL của CRF, hoặc (khi bỏ CRF) tổng cross-entropy các từ."""
        emissions = self.emissions(batch)
        if self.use_crf:
            return self.crf.neg_log_likelihood(emissions, batch["tags"], batch["mask"])
        # Không CRF: cross-entropy từng từ, cộng trong câu rồi trung bình theo câu (cùng thang đo với NLL của CRF).
        ce = nn.functional.cross_entropy(emissions.transpose(1, 2), batch["tags"], reduction="none")   # (B, T)
        return (ce * batch["mask"]).sum(dim=1).mean()

    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor]) -> list[list[int]]:
        """Chuỗi id nhãn tốt nhất cho từng câu (độ dài = số từ thật). Nhớ gọi model.eval() trước để tắt dropout."""
        emissions = self.emissions(batch)
        if self.use_crf:
            return self.crf.decode(emissions, batch["mask"])
        best = emissions.argmax(dim=2).tolist()                      # mỗi từ chọn nhãn điểm cao nhất, không xét chuỗi
        return [best[b][:n] for b, n in enumerate(batch["lengths"].tolist())]
