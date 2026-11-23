"""Dataset và batch collator cho PhoBERT word-level."""
from typing import Iterator, TypedDict

import torch
from torch.utils.data import Dataset, Sampler

from src.common.data import Sentence, tags_to_ids
from src.pretrained.tokenization import TokenizerProtocol, tokenize_and_align_labels


class EncodedSentence(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    word_ids: list[int]
    word_start_positions: list[int]
    word_labels: list[int]
    index: int


class PhoBERTBatch(TypedDict):
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    word_ids: torch.Tensor
    word_start_mask: torch.Tensor
    word_labels: torch.Tensor
    word_attention_mask: torch.Tensor
    word_start_positions: list[list[int]]
    example_indices: list[int]


class PhoBERTDataset(Dataset[EncodedSentence]):
    """Mã hoá và lưu sẵn câu word-level để tránh tokenize lại mỗi epoch."""

    def __init__(
        self,
        sentences: list[Sentence],
        tokenizer: TokenizerProtocol,
        label2id: dict[str, int],
    ) -> None:
        self.examples: list[EncodedSentence] = []
        for tokens, tags in sentences:
            encoded = tokenize_and_align_labels(tokens, tags, tokenizer, label2id)
            self.examples.append(
                {
                    **encoded,
                    "word_labels": tags_to_ids(tags, label2id),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedSentence:
        return {**self.examples[index], "index": index}

    @property
    def lengths(self) -> list[int]:
        return [len(example["input_ids"]) for example in self.examples]


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Gom câu gần độ dài vào cùng batch để giảm padding động."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        *,
        bucket_size_multiplier: int = 100,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")
        if bucket_size_multiplier < 1:
            raise ValueError("bucket_size_multiplier phải >= 1")
        if any(length < 1 for length in lengths):
            raise ValueError("Mọi câu phải có độ dài ít nhất 1")

        self.lengths = lengths
        self.batch_size = batch_size
        self.bucket_size = batch_size * bucket_size_multiplier
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.lengths), generator=generator).tolist()
        else:
            indices = list(range(len(self.lengths)))

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start : start + self.bucket_size]
            bucket.sort(key=self.lengths.__getitem__, reverse=True)
            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        if self.shuffle and batches:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch + 1)
            order = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[index] for index in order]

        yield from batches


class PhoBERTCollator:
    """Padding động cho subword và từ; giữ mask/vị trí để tính metric theo từ."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[EncodedSentence]) -> PhoBERTBatch:
        if not examples:
            raise ValueError("Không thể tạo batch rỗng")

        max_subwords = max(len(example["input_ids"]) for example in examples)
        max_words = max(len(example["word_labels"]) for example in examples)
        batch_size = len(examples)

        input_ids = torch.full(
            (batch_size, max_subwords), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_subwords), dtype=torch.long)
        labels = torch.full((batch_size, max_subwords), -100, dtype=torch.long)
        word_ids = torch.full((batch_size, max_subwords), -1, dtype=torch.long)
        word_start_mask = torch.zeros((batch_size, max_subwords), dtype=torch.bool)
        word_labels = torch.full((batch_size, max_words), -100, dtype=torch.long)
        word_attention_mask = torch.zeros(
            (batch_size, max_words), dtype=torch.bool
        )
        word_start_positions: list[list[int]] = []
        example_indices: list[int] = []

        for row, example in enumerate(examples):
            subword_length = len(example["input_ids"])
            word_length = len(example["word_labels"])
            if not (
                len(example["attention_mask"])
                == len(example["labels"])
                == len(example["word_ids"])
                == subword_length
            ):
                raise ValueError(f"Câu thứ {row}: độ dài các mảng subword không khớp")
            if len(example["word_start_positions"]) != word_length:
                raise ValueError(f"Câu thứ {row}: số vị trí bắt đầu từ không khớp")

            input_ids[row, :subword_length] = torch.tensor(
                example["input_ids"], dtype=torch.long
            )
            attention_mask[row, :subword_length] = torch.tensor(
                example["attention_mask"], dtype=torch.long
            )
            labels[row, :subword_length] = torch.tensor(
                example["labels"], dtype=torch.long
            )
            word_ids[row, :subword_length] = torch.tensor(
                example["word_ids"], dtype=torch.long
            )
            word_start_mask[row, example["word_start_positions"]] = True
            word_labels[row, :word_length] = torch.tensor(
                example["word_labels"], dtype=torch.long
            )
            word_attention_mask[row, :word_length] = True
            word_start_positions.append(example["word_start_positions"])
            example_indices.append(example["index"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "word_ids": word_ids,
            "word_start_mask": word_start_mask,
            "word_labels": word_labels,
            "word_attention_mask": word_attention_mask,
            "word_start_positions": word_start_positions,
            "example_indices": example_indices,
        }
