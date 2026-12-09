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

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.bilstm_crf.vocab import PAD_ID, UNK_ID, Vocab, normalize_word, to_nfc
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
        (EDA, tính trên từ gốc: 7,7% token thuộc thực thể ở test không có trong từ điển;
        sau khi chuẩn hoá còn 4,9%). Cách chữa của Lample et al. 2016:
        thỉnh thoảng (xác suất unk_prob) coi từ chỉ xuất hiện đúng 1 lần là <UNK> để mô hình học cách
        xử lý từ lạ.
        """
        self.sentences = sentences
        self.word_vocab = word_vocab
        self.label2id = label2id
        self.train = train
        self.word_freq = word_freq or {}
        self.unk_prob = unk_prob

        # Chỉ có id TỪ là thay đổi giữa các epoch (do thay <UNK> ngẫu nhiên). Ký tự, nhãn và từ đã chuẩn hoá
        # không đổi nên tính MỘT LẦN ở đây thay vì tính lại mỗi lần lấy câu (tiết kiệm vài giây mỗi epoch).
        self.norm_words = [[normalize_word(w) for w in tokens] for tokens, _ in sentences]
        self.char_ids = [[[char_vocab.encode(c) for c in to_nfc(w)[:MAX_CHAR_LEN]] for w in tokens] for tokens, _ in sentences]
        self.tag_ids = [[label2id[t] for t in tags] for _, tags in sentences]
        self.lengths = [len(tokens) for tokens, _ in sentences]       # dùng để xếp câu cùng độ dài vào một batch

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, i: int) -> tuple[list[int], list[list[int]], list[int]]:
        word_ids = []
        for norm in self.norm_words[i]:
            wid = self.word_vocab.encode(norm)
            if self.train and self.word_freq.get(norm, 0) == 1 and random.random() < self.unk_prob:
                wid = UNK_ID
            word_ids.append(wid)
        return word_ids, self.char_ids[i], self.tag_ids[i]


def collate_fn(batch: list[tuple[list[int], list[list[int]], list[int]]]) -> dict[str, torch.Tensor]:
    """Gom một danh sách câu thành batch tensor, đệm bằng PAD_ID (=0)."""
    B = len(batch)
    lengths = torch.tensor([len(words) for words, _, _ in batch])
    T = int(lengths.max())
    L = max(len(chars) for _, cs, _ in batch for chars in cs)

    # Điền bằng numpy (nhanh hơn nhiều so với gán từng phần tử vào tensor), cuối cùng đổi sang tensor một lần.
    words = np.full((B, T), PAD_ID, dtype=np.int64)
    chars = np.full((B, T, L), PAD_ID, dtype=np.int64)
    char_lens = np.zeros((B, T), dtype=np.int64)           # số ký tự thật của mỗi từ (0 cho ô đệm)
    tags = np.zeros((B, T), dtype=np.int64)                 # nhãn đệm = 0 ("O"); luôn bị mask loại ra
    mask = np.zeros((B, T), dtype=bool)

    for b, (w_ids, c_ids, t_ids) in enumerate(batch):
        n = len(w_ids)
        words[b, :n] = w_ids
        tags[b, :n] = t_ids
        mask[b, :n] = True
        for t, cs in enumerate(c_ids):
            chars[b, t, :len(cs)] = cs
            char_lens[b, t] = len(cs)

    return {"words": torch.from_numpy(words), "chars": torch.from_numpy(chars), "char_lens": torch.from_numpy(char_lens),
            "tags": torch.from_numpy(tags), "mask": torch.from_numpy(mask), "lengths": lengths}


# ---------------------------------------------------------------------------------------------- xếp batch theo độ dài
class LengthBucketBatchSampler(Sampler):
    """Xếp các câu CÓ ĐỘ DÀI GẦN NHAU vào cùng một batch, để ít phải đệm và LSTM/CRF đỡ chạy vô ích.

    Vì sao nhanh hơn? Batch ngẫu nhiên thường chứa một câu rất dài (tới 161 từ, trung bình chỉ 26) nên cả batch bị
    đệm lên 161 và CRF phải lặp 161 bước. Xếp theo độ dài thì phần lớn batch chỉ cần ~20-30 bước.

    Vẫn ngẫu nhiên giữa các epoch (để huấn luyện không bị thiên lệch): mỗi epoch
        1. xáo trộn toàn bộ chỉ số câu;
        2. chia thành các "nhóm" `pool_factor * batch_size` câu, trong mỗi nhóm sắp theo độ dài rồi cắt thành batch;
        3. xáo trộn thứ tự các batch.
    Nhóm nhỏ (mặc định 50 batch) giữ được tính ngẫu nhiên, nhóm lớn thì đệm ít hơn.

    `shuffle=False` (dùng khi đánh giá): sắp CẢ tập theo độ dài, không xáo trộn. Khi đó các batch được trả theo
    thứ tự `self.order` (danh sách chỉ số câu gốc), nhớ xếp lại kết quả theo thứ tự này (xem `restore_order`).
    """

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, pool_factor: int = 50):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool = batch_size * pool_factor
        # Thứ tự câu khi duyệt qua các batch của chế độ không xáo trộn
        self.order = sorted(range(len(lengths)), key=lambda i: lengths[i]) if not shuffle else list(range(len(lengths)))

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if not self.shuffle:
            for s in range(0, len(self.order), self.batch_size):
                yield self.order[s:s + self.batch_size]
            return
        idx = torch.randperm(len(self.lengths)).tolist()               # dùng RNG của torch để --seed có tác dụng
        batches = []
        for s in range(0, len(idx), self.pool):
            group = sorted(idx[s:s + self.pool], key=lambda i: self.lengths[i])
            batches += [group[k:k + self.batch_size] for k in range(0, len(group), self.batch_size)]
        for j in torch.randperm(len(batches)).tolist():
            yield batches[j]


def restore_order(pred_in_loader_order: list, order: list[int]) -> list:
    """Đưa kết quả (theo thứ tự batch đã sắp theo độ dài) về đúng thứ tự câu gốc: kết quả thứ k là của câu order[k]."""
    out = [None] * len(order)
    for k, i in enumerate(order):
        out[i] = pred_in_loader_order[k]
    return out
