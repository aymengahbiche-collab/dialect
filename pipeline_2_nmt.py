"""Pipeline 2 - Lightweight local NMT utilities.

The chatbot now relies primarily on semantic NLU and local generation.
This module keeps a compact Transformer-based translation pipeline for
experiments and evaluation.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"


@dataclass
class TranslationArtifacts:
    model: Optional["Seq2SeqTransformer"]
    src_vocab: Optional["Vocabulary"]
    tgt_vocab: Optional["Vocabulary"]


class Vocabulary:
    def __init__(self) -> None:
        self.token2idx = {
            PAD_TOKEN: 0,
            BOS_TOKEN: 1,
            EOS_TOKEN: 2,
            UNK_TOKEN: 3,
        }
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}

    def build(self, sentences: Sequence[str], min_freq: int = 2) -> None:
        counter = Counter(token for sentence in sentences for token in sentence.split())
        for token, freq in counter.items():
            if freq >= min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

    def encode(self, sentence: str) -> List[int]:
        return [self.token2idx.get(token, self.token2idx[UNK_TOKEN]) for token in sentence.split()]

    def decode(self, indices: Sequence[int]) -> str:
        tokens = [self.idx2token.get(index, UNK_TOKEN) for index in indices]
        if EOS_TOKEN in tokens:
            tokens = tokens[: tokens.index(EOS_TOKEN)]
        return " ".join(token for token in tokens if token not in {PAD_TOKEN, BOS_TOKEN, EOS_TOKEN})

    def __len__(self) -> int:
        return len(self.token2idx)


class TranslationDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[Dict[str, object]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 50,
    ) -> None:
        self.samples = [(p["source"], p["target"]) for p in pairs if p.get("source") and p.get("target")]
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def _encode(self, sentence: str, vocab: Vocabulary) -> torch.Tensor:
        ids = [vocab.token2idx[BOS_TOKEN]]
        ids.extend(vocab.encode(sentence)[: self.max_len - 2])
        ids.append(vocab.token2idx[EOS_TOKEN])
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        source, target = self.samples[idx]
        return self._encode(source, self.src_vocab), self._encode(target, self.tgt_vocab)


def collate_fn(batch: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    src_batch, tgt_batch = zip(*batch)
    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    return src_padded, tgt_padded


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        division = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(positions * division)
        pe[:, 1::2] = torch.cos(positions * division)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        self.d_model = d_model

    @staticmethod
    def _pad_mask(sequence: torch.Tensor) -> torch.Tensor:
        return sequence == 0

    def forward(self, src_tokens: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tokens.size(1), device=src_tokens.device)
        src_embeddings = self.positional_encoding(self.src_embedding(src_tokens) * math.sqrt(self.d_model))
        tgt_embeddings = self.positional_encoding(self.tgt_embedding(tgt_tokens) * math.sqrt(self.d_model))
        hidden = self.transformer(
            src_embeddings,
            tgt_embeddings,
            tgt_mask=tgt_mask,
            src_key_padding_mask=self._pad_mask(src_tokens),
            tgt_key_padding_mask=self._pad_mask(tgt_tokens),
            memory_key_padding_mask=self._pad_mask(src_tokens),
        )
        return self.output_projection(hidden)


def train_nmt(
    model: Seq2SeqTransformer,
    dataloader: DataLoader,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Seq2SeqTransformer:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for src_batch, tgt_batch in dataloader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            decoder_input = tgt_batch[:, :-1]
            decoder_target = tgt_batch[:, 1:]
            logits = model(src_batch, decoder_input)
            loss = criterion(logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / max(1, len(dataloader))
        print(f"  [NMT] Epoch {epoch}/{epochs} - loss={mean_loss:.4f}")
    return model


def translate(
    model: Seq2SeqTransformer,
    sentence: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    *,
    max_len: int = 50,
    device: str = "cpu",
) -> str:
    model.eval()
    src_ids = [src_vocab.token2idx[BOS_TOKEN]]
    src_ids.extend(src_vocab.encode(sentence))
    src_ids.append(src_vocab.token2idx[EOS_TOKEN])
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    generated = [tgt_vocab.token2idx[BOS_TOKEN]]
    with torch.no_grad():
        for _ in range(max_len):
            tgt_tensor = torch.tensor([generated], dtype=torch.long, device=device)
            logits = model(src_tensor, tgt_tensor)
            next_id = int(logits[0, -1].argmax().item())
            generated.append(next_id)
            if next_id == tgt_vocab.token2idx[EOS_TOKEN]:
                break
    return tgt_vocab.decode(generated[1:])


def build_nmt_pipeline(
    pairs: Sequence[Dict[str, object]],
    *,
    batch_size: int = 32,
    epochs: int = 5,
    min_freq: int = 2,
    device: str = "cpu",
) -> Tuple[Optional[Seq2SeqTransformer], Optional[Vocabulary], Optional[Vocabulary]]:
    print("[Pipeline 2] Building local NMT pipeline...")
    parallel_pairs = [pair for pair in pairs if pair.get("source") and pair.get("target")]
    if not parallel_pairs:
        print("  [WARN] No parallel pairs found, skipping NMT training")
        return None, None, None

    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    src_vocab.build([pair["source"] for pair in parallel_pairs], min_freq=min_freq)
    tgt_vocab.build([pair["target"] for pair in parallel_pairs], min_freq=min_freq)

    dataset = TranslationDataset(parallel_pairs, src_vocab, tgt_vocab)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    model = Seq2SeqTransformer(len(src_vocab), len(tgt_vocab))
    model = train_nmt(model, dataloader, epochs=epochs, device=device)
    return model, src_vocab, tgt_vocab


if __name__ == "__main__":
    demo_pairs = [
        {"source": "hello how are you", "target": "ahla kifech rak"},
        {"source": "good morning", "target": "sbeh el khir"},
    ] * 20
    nmt_model, source_vocab, target_vocab = build_nmt_pipeline(demo_pairs, batch_size=4, epochs=1)
    if nmt_model and source_vocab and target_vocab:
        print(translate(nmt_model, "hello", source_vocab, target_vocab))
