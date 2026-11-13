"""Lớp CRF (Conditional Random Field) tuyến tính, TỰ CÀI ĐẶT bằng PyTorch (không dùng thư viện CRF).

Ý tưởng. BiLSTM cho mỗi từ một vector điểm "từ này mang nhãn k bao nhiêu" (emission, kích thước K).
Nếu mỗi từ chỉ chọn nhãn điểm cao nhất, các nhãn có thể mâu thuẫn nhau (ví dụ `O` rồi `I-LOCATION`).
CRF thêm ma trận chuyển nhãn A: A[i, j] = điểm khi nhãn i đứng NGAY TRƯỚC nhãn j. CRF học được rằng
`B-LOCATION -> I-LOCATION` điểm cao còn `O -> I-LOCATION` điểm rất thấp, rồi chọn CẢ CHUỖI nhãn tốt nhất.

Điểm của một chuỗi nhãn y = (y_1..y_n) cho câu x:

    s(x, y) = start[y_1] + sum_{i=1..n} P[i, y_i] + sum_{i=2..n} A[y_{i-1}, y_i] + end[y_n]

  P[i, k] = emission (từ BiLSTM);  A = transitions;  start/end = điểm khi chuỗi bắt đầu/kết thúc bằng
  nhãn đó (chuẩn của CRF; nếu bỏ start/end thì công thức trùng với công thức trong proposal).

Xác suất của chuỗi y:   p(y | x) = exp(s(x, y)) / Z(x),   Z(x) = sum_{mọi chuỗi y'} exp(s(x, y')).

Huấn luyện: cực đại hoá log p(y_đúng | x), tức cực tiểu hoá  loss = -s(x, y_đúng) + log Z(x).
    - s(x, y_đúng): tính trực tiếp (hàm `_score_gold`).
    - log Z(x): tổng trên K^n chuỗi (quá nhiều để liệt kê) nên dùng THUẬT TOÁN FORWARD, quy hoạch động
      O(n K^2) (hàm `_log_partition`).
Suy luận: tìm chuỗi có điểm cao nhất bằng THUẬT TOÁN VITERBI, cũng O(n K^2) (hàm `decode`).

Quy ước dữ liệu: emissions (B, T, K); tags (B, T); mask (B, T) kiểu bool, True = từ thật, và
mask[:, 0] phải toàn True (mọi câu có ít nhất một từ). Các ô đệm bị mask bỏ qua hoàn toàn.
Tính đúng đắn được kiểm tra bằng cách so với thư viện torchcrf trong tests/test_crf.py.
"""
import torch
from torch import nn


class CRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))            # start[k]
        self.end_transitions = nn.Parameter(torch.empty(num_tags))              # end[k]
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))        # A[i, j]: i -> j
        for p in (self.start_transitions, self.end_transitions, self.transitions):
            nn.init.uniform_(p, -0.1, 0.1)

    # ------------------------------------------------------------------ điểm của chuỗi nhãn ĐÚNG
    def _score_gold(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """s(x, y_đúng) cho từng câu trong batch -> (B,)."""
        B, T, _ = emissions.shape
        mask_f = mask.to(emissions.dtype)

        # Từ đầu tiên: điểm bắt đầu + emission của nhãn đúng.
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)

        for t in range(1, T):
            trans = self.transitions[tags[:, t - 1], tags[:, t]]                      # A[y_{t-1}, y_t]
            emit = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)             # P[t, y_t]
            score = score + (trans + emit) * mask_f[:, t]                              # ô đệm: cộng 0

        # Điểm kết thúc theo nhãn của TỪ CUỐI THẬT (không phải ô đệm cuối).
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    # ------------------------------------------------------------------ log Z(x): thuật toán forward
    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """log Z(x) = log tổng exp(điểm) trên MỌI chuỗi nhãn -> (B,).

        alpha[b, k] = log tổng exp(điểm) của mọi chuỗi nhãn của các từ 1..t mà từ t mang nhãn k.
        Cập nhật từ t-1 sang t: với mỗi nhãn mới j, cộng dồn từ mọi nhãn cũ i:
            alpha_t[j] = logsumexp_i( alpha_{t-1}[i] + A[i, j] ) + P[t, j]
        (logsumexp = log của tổng các exp, tính ổn định về số học để không tràn số.)
        """
        T = emissions.size(1)
        alpha = self.start_transitions + emissions[:, 0]                              # (B, K)
        for t in range(1, T):
            # (B, K, 1) + (1, K, K) + (B, 1, K) -> (B, K, K); logsumexp theo nhãn cũ i (dim=1)
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1), dim=1
            )
            # Câu đã hết (mask False): giữ nguyên alpha, không cập nhật.
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    # ------------------------------------------------------------------ loss
    def neg_log_likelihood(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        """loss = log Z(x) - s(x, y_đúng), luôn >= 0 (càng nhỏ càng tốt).

        reduction: "none" -> (B,), "sum" -> tổng, "mean" -> trung bình theo câu.
        """
        nll = self._log_partition(emissions, mask) - self._score_gold(emissions, tags, mask)
        if reduction == "none":
            return nll
        if reduction == "sum":
            return nll.sum()
        return nll.mean()

    # ------------------------------------------------------------------ suy luận: thuật toán Viterbi
    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """Tìm chuỗi nhãn có điểm cao nhất cho từng câu. Trả về list các list id nhãn (độ dài = số từ thật).

        Giống forward nhưng thay logsumexp bằng max, và nhớ "nhãn trước tốt nhất" để lần ngược lại:
            score_t[j] = max_i( score_{t-1}[i] + A[i, j] ) + P[t, j]       back_t[j] = argmax_i(...)
        Sau đó chọn nhãn cuối có score + end cao nhất và đi ngược theo back_t.
        """
        B, T, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]                              # (B, K)
        history = []                                                                  # back_t, t = 1..T-1

        for t in range(1, T):
            cand = score.unsqueeze(2) + self.transitions.unsqueeze(0)                 # (B, K_cũ, K_mới)
            best_score, best_prev = cand.max(dim=1)                                   # theo nhãn cũ
            nxt = best_score + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)                  # câu đã hết: đứng yên
            history.append(best_prev)

        score = score + self.end_transitions
        lengths = mask.long().sum(dim=1).tolist()
        best_last = score.argmax(dim=1).tolist()
        hist = torch.stack(history).cpu() if history else None                        # (T-1, B, K)

        paths = []
        for b in range(B):
            tag = best_last[b]
            path = [tag]
            for t in range(lengths[b] - 1, 0, -1):                                    # đi ngược từ từ cuối thật
                tag = int(hist[t - 1, b, tag])
                path.append(tag)
            path.reverse()
            paths.append(path)
        return paths
