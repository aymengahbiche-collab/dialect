"""Pipeline 3 - Semantic NLU for Tunisian Derja chatbot.

Key ideas:
- Transformer embeddings instead of TF-IDF
- Intent prediction via semantic prototypes and cosine similarity
- Optional CAMeL / pyarabic support for Arabic normalization and tokenization
- Regex + lightweight NER-style extraction for dialogue slots
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


CAMEL_AVAILABLE = False
_camel_analyzer = None
_camel_tokenizer = None

try:
    from camel_tools.morphology.analyzer import Analyzer
    from camel_tools.morphology.database import MorphologyDB
    from camel_tools.tokenizers.morphological import MorphologicalTokenizer

    _camel_db = MorphologyDB.builtin_db()
    _camel_analyzer = Analyzer(_camel_db)
    _camel_tokenizer = MorphologicalTokenizer(_camel_analyzer, scheme="atbtok")
    CAMEL_AVAILABLE = True
    print("[NLU] CAMeL Tools ready")
except Exception as exc:
    print(f"[NLU] CAMeL Tools unavailable ({exc})")


PYARABIC_AVAILABLE = False
try:
    import pyarabic.araby as araby

    PYARABIC_AVAILABLE = True
    print("[NLU] pyarabic ready")
except ImportError:
    print("[NLU] pyarabic unavailable")


CITY_RE = re.compile(
    r"\b("
    r"tunis|sfax|sousse|gafsa|monastir|bizerte|nabeul|hammamet|mahdia|kairouan|"
    r"تونس|صفاقس|سوسة|قفصة|المنستير|بنزرت|نابل|الحمامات|المهدية|القيروان"
    r")\b",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b("
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"\d{1,2}\s*(?:janvier|fevrier|février|mars|avril|mai|juin|juillet|aout|août|"
    r"septembre|octobre|novembre|decembre|décembre)|"
    r"aujourd'hui|demain|after tomorrow|tomorrow|today|ghodwa|lyoum|bokra"
    r")\b",
    re.IGNORECASE,
)
PRICE_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:tnd|dt|dinar|dinars|eur|€)?\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b(?:\+216\s?)?\d{2}[\s-]?\d{3}[\s-]?\d{3}\b")


INTENT_EXAMPLES: Dict[str, List[str]] = {
    "greeting": [
        "salam",
        "ahla",
        "labess",
        "bonjour",
        "hello",
        "كيفاش",
        "السلام عليكم",
        "hi there",
    ],
    "farewell": [
        "maa ssalama",
        "yeslam",
        "bye",
        "goodbye",
        "au revoir",
        "بالسلامة",
        "مع السلامة",
        "see you later",
    ],
    "help": [
        "aide moi",
        "help me",
        "saaedni",
        "احتاج مساعدة",
        "je suis bloque",
        "i need assistance",
        "guide me",
    ],
    "booking": [
        "besh nhajez",
        "nheb nhajjez",
        "je veux reserver",
        "i want to book",
        "احب احجز",
        "reserve a place",
        "book a slot",
    ],
    "info_request": [
        "chnowa el prix",
        "what is the price",
        "donne moi des informations",
        "nheb ma3loumet",
        "عطيني معلومات",
        "tell me more",
        "what are the details",
    ],
    "complaint": [
        "famma mochkla",
        "there is a problem",
        "j'ai un probleme",
        "my booking failed",
        "عندي مشكلة",
        "this is not working",
    ],
    "thanks": [
        "merci",
        "thank you",
        "بارك الله فيك",
        "yaatik saha",
        "thanks a lot",
    ],
    "general_response": [
        "who are you",
        "what is this",
        "كيفاش تخدم",
        "tell me about yourself",
        "شنوة هذا",
        "comment ca marche",
        "what do you think",
    ],
}


@dataclass
class SemanticIntentPrediction:
    intent: str
    confidence: float
    similarities: Dict[str, float]


class TransformerEmbedder:
    """Mean-pooled Transformer embeddings with a local-cache-friendly API."""

    def __init__(self, model_name: str = "bert-base-multilingual-cased", device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 8) -> torch.Tensor:
        if not texts:
            return torch.empty((0, self.model.config.hidden_size), dtype=torch.float32)

        batches: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**encoded)
                hidden_states = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1)
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pooled = F.normalize(pooled, p=2, dim=1)
                batches.append(pooled.cpu())
        return torch.cat(batches, dim=0)


class SemanticIntentClassifier:
    def __init__(
        self,
        *,
        model_name: str = "bert-base-multilingual-cased",
        intent_examples: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.model_name = model_name
        self.intent_examples = intent_examples or INTENT_EXAMPLES
        self.embedder = TransformerEmbedder(model_name=model_name)
        self.intent_vectors: Dict[str, torch.Tensor] = {}
        self.classes_: List[str] = []

    def fit(self, extra_examples: Optional[Iterable[Tuple[str, str]]] = None) -> "SemanticIntentClassifier":
        merged_examples = {intent: list(texts) for intent, texts in self.intent_examples.items()}
        if extra_examples:
            for text, intent in extra_examples:
                merged_examples.setdefault(intent, []).append(text)

        self.classes_ = sorted(merged_examples.keys())
        for intent, texts in merged_examples.items():
            embeddings = self.embedder.encode(texts)
            self.intent_vectors[intent] = F.normalize(embeddings.mean(dim=0), p=2, dim=0)
        return self

    def predict_intent(self, text: str) -> SemanticIntentPrediction:
        if not self.intent_vectors:
            raise RuntimeError("SemanticIntentClassifier must be fitted before prediction")

        text_vector = self.embedder.encode([text])[0]
        similarities = {
            intent: float(torch.dot(text_vector, intent_vector).item())
            for intent, intent_vector in self.intent_vectors.items()
        }
        ranked = sorted(similarities.items(), key=lambda item: item[1], reverse=True)
        best_intent, best_score = ranked[0]
        score_tensor = torch.tensor([score for _, score in ranked], dtype=torch.float32)
        confidence = float(torch.softmax(score_tensor, dim=0)[0].item())
        return SemanticIntentPrediction(intent=best_intent, confidence=confidence, similarities=similarities)


def normalize_arabic(text: str) -> str:
    if not text:
        return ""
    if PYARABIC_AVAILABLE:
        text = araby.strip_tashkeel(text)
        text = araby.strip_tatweel(text)
        text = araby.normalize_hamza(text)
        text = araby.normalize_ligature(text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    normalized = normalize_arabic(text)
    if CAMEL_AVAILABLE:
        try:
            return _camel_tokenizer.tokenize(normalized)
        except Exception:
            pass
    if PYARABIC_AVAILABLE:
        try:
            return [token for token in araby.tokenize(normalized) if token.strip()]
        except Exception:
            pass
    return normalized.split()


def pos_tag(tokens: Sequence[str]) -> List[Tuple[str, str]]:
    if CAMEL_AVAILABLE:
        tagged: List[Tuple[str, str]] = []
        for token in tokens:
            try:
                analyses = _camel_analyzer.analyze(token)
                tagged.append((token, analyses[0].get("pos", "UNK") if analyses else "UNK"))
            except Exception:
                tagged.append((token, "UNK"))
        return tagged
    return [(token, "UNK") for token in tokens]


def extract_entities_regex(text: str) -> Dict[str, List[str]]:
    entities: Dict[str, List[str]] = {}
    city_matches = CITY_RE.findall(text)
    date_matches = DATE_RE.findall(text)
    price_matches = PRICE_RE.findall(text)
    phone_matches = PHONE_RE.findall(text)
    if city_matches:
        entities["city"] = sorted({match for match in city_matches})
    if date_matches:
        entities["date"] = sorted({match for match in date_matches})
    if price_matches:
        entities["price"] = sorted({match for match in price_matches})
    if phone_matches:
        entities["phone"] = sorted({match for match in phone_matches})
    return entities


def extract_entities(text: str) -> Dict[str, List[str]]:
    return extract_entities_regex(text)


def build_intent_classifier(
    extra: Optional[Iterable[Tuple[str, str]]] = None,
    *,
    model_name: str = "bert-base-multilingual-cased",
) -> SemanticIntentClassifier:
    print(f"[Pipeline 3] Building semantic intent classifier with {model_name}...")
    classifier = SemanticIntentClassifier(model_name=model_name)
    classifier.fit(extra_examples=extra)
    print(f"  -> {len(classifier.classes_)} intents loaded")
    return classifier


def predict_intent(classifier: SemanticIntentClassifier, text: str) -> Tuple[str, float]:
    prediction = classifier.predict_intent(text)
    return prediction.intent, prediction.confidence


def nlu_parse(text: str, intent_clf: SemanticIntentClassifier) -> Dict[str, object]:
    normalized = normalize_arabic(text)
    tokens = tokenize(normalized)
    pos_tags = pos_tag(tokens)
    prediction = intent_clf.predict_intent(text)
    entities = extract_entities(text)
    return {
        "text": text,
        "normalized": normalized,
        "tokens": tokens,
        "pos_tags": pos_tags,
        "intent": prediction.intent,
        "confidence": prediction.confidence,
        "entities": entities,
        "intent_similarities": prediction.similarities,
    }


def build_nlu_pipeline(
    corpus_pairs: Optional[Sequence[Dict[str, object]]] = None,
    *,
    model_name: str = "bert-base-multilingual-cased",
) -> SemanticIntentClassifier:
    extra_examples: List[Tuple[str, str]] = []
    if corpus_pairs:
        for pair in corpus_pairs:
            source = pair.get("source")
            intent = pair.get("intent")
            if source and intent:
                extra_examples.append((str(source), str(intent)))
    return build_intent_classifier(extra_examples or None, model_name=model_name)


if __name__ == "__main__":
    clf = build_nlu_pipeline()
    examples = [
        "Salam labess",
        "besh nhajez fi Tunis demain",
        "famma mochkla fi reservation",
        "what is the price",
    ]
    for example in examples:
        result = nlu_parse(example, clf)
        print(result["intent"], f"{result['confidence']:.2f}", result["entities"])
