"""Dataset và collate: biến danh sách câu thành các batch tensor mà mô hình nhận được.

Một câu có dạng (tokens, tags). Với mỗi câu ta cần ba thứ dạng số:
    word_ids : id của từng từ                      -> độ dài n
    char_ids : với mỗi từ, id của từng ký tự        -> n danh sách, mỗi danh sách độ dài = số ký tự
    tag_ids  : id của từng nhãn BIO                 -> độ dài n

Câu trong một batch dài ngắn khác nhau nên `collate_fn` đệm (padding) cho bằng nhau và tạo MASK:
mask[b, t] = True nếu vị trí t của câu b là từ thật, False nếu chỉ là ô đệm. Mọi phép tính loss, CRF và
đánh giá đều phải dùng mask để bỏ qua ô đệm.

Hình dạng tensor trong batch (B = số câu, T = độ dài câu dài nhất, L = số ký tự của từ dài nhất):
    words    (B, T)    chars   (B, T, L)    char_lens (B, T)
    tags     (B, T)    mask    (B, T)       lengths   (B,)
"""
import random

import torch
from torch.utils.data import Dataset

from src.bilstm_crf.vocab import PAD_ID, UNK_ID, Vocab, normalize_word
from src.common.data import Sentence

MAX_CHAR_LEN = 30   # cắt từ dài hơn 30 ký tự (từ dài nhất trong train là 23 ký tự nên thực tế không cắt)


class NERDataset(Dataset):
    def __init__(
        self,
        sentences: list[Sentence],
        word_vocab: Vocab,
        char_vocab: Vocab,
        label2id: dict[str, int],
        train: bool = False,
        word_freq: dict[str, int] | None = None,
        unk_prob: float = 0.5,
    ):
        """
        Args:
            train: True khi dùng để huấn luyện. Khi đó áp dụng "thay từ hiếm bằng <UNK>" (xem dưới).
            word_freq: số lần xuất hiện của từng từ trong train (từ build_word_vocab), chỉ cần khi train=True.
            unk_prob: xác suất thay một từ chỉ xuất hiện 1 lần trong train bằng <UNK>.

        Vì sao thay từ hiếm bằng <UNK> lúc huấn luyện? Từ điển lập từ train nên <UNK> chưa bao giờ xuất hiện
        trong train, vậy embedding của <UNK> sẽ không được học gì. Nhưng ở dev/test lại có nhiều từ lạ
        (EDA: 7,7% token thuộc thực thể ở test không có trong từ điển). Cách chữa của Lample et al. 2016:
        thỉnh thoảng (xác suất unk_prob) coi từ chỉ xuất hiện đúng 1 lần là <UNK> để mô hình học cách
        xử lý từ lạ.
        """
        self.sentences = sentences
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.label2id = label2id
        self.train = train
        self.word_freq = word_freq or {}
        self.unk_prob = unk_prob

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, i: int) -> tuple[list[int], list[list[int]], list[int]]:
        tokens, tags = self.sentences[i]

        word_ids = []
        for w in tokens:
            norm = normalize_word(w)
            wid = self.word_vocab.encode(norm)
            if self.train and self.word_freq.get(norm, 0) == 1 and random.random() < self.unk_prob:
                wid = UNK_ID
            word_ids.append(wid)

        char_ids = [[self.char_vocab.encode(c) for c in w[:MAX_CHAR_LEN]] for w in tokens]
        tag_ids = [self.label2id[t] for t in tags]
        return word_ids, char_ids, tag_ids


def collate_fn(batch: list[tuple[list[int], list[list[int]], list[int]]]) -> dict[str, torch.Tensor]:
    """Gom một danh sách câu thành batch tensor, đệm bằng PAD_ID (=0)."""
    B = len(batch)
    lengths = torch.tensor([len(words) for words, _, _ in batch])
    T = int(lengths.max())
    L = max(len(chars) for _, cs, _ in batch for chars in cs)

    words = torch.full((B, T), PAD_ID, dtype=torch.long)
    chars = torch.full((B, T, L), PAD_ID, dtype=torch.long)
    char_lens = torch.zeros((B, T), dtype=torch.long)     # số ký tự thật của mỗi từ (0 cho ô đệm)
    tags = torch.zeros((B, T), dtype=torch.long)           # nhãn đệm = 0 ("O"); luôn bị mask loại ra
    mask = torch.zeros((B, T), dtype=torch.bool)

    for b, (w_ids, c_ids, t_ids) in enumerate(batch):
        n = len(w_ids)
        words[b, :n] = torch.tensor(w_ids)
        tags[b, :n] = torch.tensor(t_ids)
        mask[b, :n] = True
        for t, cs in enumerate(c_ids):
            chars[b, t, :len(cs)] = torch.tensor(cs)
            char_lens[b, t] = len(cs)

    return {"words": words, "chars": chars, "char_lens": char_lens, "tags": tags, "mask": mask, "lengths": lengths}
