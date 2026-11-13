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
EDA: 7,7% token thuộc thực thể ở tập test là từ lạ.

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
    ):
        super().__init__()
        # Nhánh ký tự
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=PAD_ID)
        self.char_lstm = nn.LSTM(char_dim, char_hidden, batch_first=True, bidirectional=True)
        # Nhánh từ
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + 2 * char_hidden, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * lstm_hidden, n_tags)
        self.crf = CRF(n_tags)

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
        w = self.word_emb(batch["words"])
        c = self._char_features(batch["chars"], batch["char_lens"])
        e = self.dropout(torch.cat([w, c], dim=2))

        packed = pack_padded_sequence(e, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=e.size(1))   # trả về (B,T,2*lstm_hidden)
        return self.proj(self.dropout(h))

    # ------------------------------------------------------------------ huấn luyện / dự đoán
    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """NLL trung bình theo câu (dùng khi huấn luyện)."""
        return self.crf.neg_log_likelihood(self.emissions(batch), batch["tags"], batch["mask"])

    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor]) -> list[list[int]]:
        """Chuỗi id nhãn tốt nhất cho từng câu (độ dài = số từ thật). Nhớ gọi model.eval() trước để tắt dropout."""
        return self.crf.decode(self.emissions(batch), batch["mask"])
