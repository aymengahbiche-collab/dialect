"""Pipeline 1 - Data acquisition and preprocessing.

This module centralizes corpus loading, text normalization, and corpus
preprocessing for the Tunisian Derja chatbot.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional

from datasets import load_dataset


@dataclass
class CorpusEntry:
    source: str
    target: str = ""
    corpus: str = "unknown"
    intent: Optional[str] = None
    metadata: Optional[Dict[str, str]] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


DatasetLoader = Callable[[], List[CorpusEntry]]


ARABIZI_MAP = {
    "2": "ء",
    "3": "ع",
    "4": "ذ",
    "5": "خ",
    "7": "ح",
    "8": "ق",
    "9": "ق",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
KEEP_RE = re.compile(r"[^\u0600-\u06FF\u0750-\u077Fa-zA-Z0-9\s\.\,\!\?\-\'\"\:\;/]")


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _normalize_arabizi(text: str) -> str:
    for digit, arabic_char in ARABIZI_MAP.items():
        text = text.replace(digit, arabic_char)
    return text


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = _normalize_unicode(text)
    text = _normalize_arabizi(text)
    return _normalize_whitespace(text)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = URL_RE.sub("", text)
    text = EMOJI_RE.sub("", text)
    text = KEEP_RE.sub("", text)
    return _normalize_whitespace(text)


def preprocess_entry(entry: Dict[str, object] | CorpusEntry) -> Dict[str, object]:
    payload = entry.to_dict() if isinstance(entry, CorpusEntry) else dict(entry)
    payload["source"] = clean_text(normalize_text(str(payload.get("source", ""))))
    payload["target"] = clean_text(normalize_text(str(payload.get("target", ""))))
    return payload


def preprocess_corpus(data: Iterable[Dict[str, object] | CorpusEntry]) -> List[Dict[str, object]]:
    print("[Pipeline 1] Preprocessing corpus...")
    cleaned = [preprocess_entry(entry) for entry in data]
    cleaned = [entry for entry in cleaned if entry["source"]]
    print(f"  -> {len(cleaned)} entries kept after cleaning")
    return cleaned


def _safe_load_dataset(
    dataset_name: str,
    *,
    split: Optional[str] = None,
) -> object:
    if split is None:
        return load_dataset(dataset_name)
    return load_dataset(dataset_name, split=split)


def load_derja_ninja() -> List[CorpusEntry]:
    print("[Pipeline 1] Loading Derja Ninja...")
    try:
        ds = _safe_load_dataset("Zaid/derja_ninja", split="train")
        entries = []
        for row in ds:
            source = row.get("english") or row.get("source") or ""
            target = row.get("tunisian") or row.get("target") or ""
            if source and target:
                entries.append(CorpusEntry(source=source, target=target, corpus="derja_ninja"))
        print(f"  -> {len(entries)} parallel pairs")
        return entries
    except Exception as exc:
        print(f"  [WARN] Derja Ninja unavailable: {exc}")
        return []


def load_tarc_corpus() -> List[CorpusEntry]:
    print("[Pipeline 1] Loading TArC...")
    try:
        ds = _safe_load_dataset("ARBML/TArC", split="train")
        entries = []
        for row in ds:
            source = row.get("arabizi") or row.get("text") or ""
            target = row.get("arabic") or row.get("label") or ""
            if source:
                entries.append(CorpusEntry(source=source, target=target, corpus="tarc"))
        print(f"  -> {len(entries)} entries")
        return entries
    except Exception as exc:
        print(f"  [WARN] TArC unavailable: {exc}")
        return []


def load_hamzaoui_corpus() -> List[CorpusEntry]:
    print("[Pipeline 1] Loading Hamzaoui corpus...")
    try:
        ds = _safe_load_dataset("hamzabouajila/tunisian-derja-unified-raw-corpus", split="train")
        entries = []
        for row in ds:
            text = row.get("text") or ""
            if text:
                entries.append(CorpusEntry(source=text, corpus="hamzaoui"))
        print(f"  -> {len(entries)} monolingual utterances")
        return entries
    except Exception as exc:
        print(f"  [WARN] Hamzaoui corpus unavailable: {exc}")
        return []


def load_tunisian_language_dataset() -> List[CorpusEntry]:
    print("[Pipeline 1] Loading Tunisian Language Dataset...")
    try:
        dataset = _safe_load_dataset("AzizBelaweid/Tunisian_Language_Dataset")
        entries: List[CorpusEntry] = []
        for split_name, split_ds in dataset.items():
            for row in split_ds:
                source = (
                    row.get("text")
                    or row.get("input")
                    or row.get("question")
                    or row.get("prompt")
                    or ""
                )
                target = (
                    row.get("output")
                    or row.get("answer")
                    or row.get("response")
                    or row.get("label")
                    or ""
                )
                if source:
                    entries.append(
                        CorpusEntry(
                            source=source,
                            target=target,
                            corpus="tunisian_language_dataset",
                            metadata={"split": split_name},
                        )
                    )
        print(f"  -> {len(entries)} entries across all splits")
        return entries
    except Exception as exc:
        print(f"  [WARN] Tunisian Language Dataset unavailable: {exc}")
        return []


def load_all_corpora() -> List[Dict[str, object]]:
    loaders: List[DatasetLoader] = [
        load_derja_ninja,
        load_tarc_corpus,
        load_hamzaoui_corpus,
        load_tunisian_language_dataset,
    ]
    data: List[CorpusEntry] = []
    for loader in loaders:
        data.extend(loader())
    print(f"[Pipeline 1] Total raw entries: {len(data)}")
    return [entry.to_dict() for entry in data]


if __name__ == "__main__":
    raw_entries = load_all_corpora()
    processed_entries = preprocess_corpus(raw_entries)
    for sample in processed_entries[:3]:
        print(sample)
