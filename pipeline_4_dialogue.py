"""Pipeline 4 - Dialogue management with context memory, local Mistral generation, and RAG."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from pipeline_2_nmt import Seq2SeqTransformer, Vocabulary, translate
from pipeline_3_nlu import TransformerEmbedder


TEMPLATES: Dict[str, List[str]] = {
    "greeting": [
        "Ahlan! Kifech n9dar n3awnek lyoum?",
        "Salam! Qolli chnoua t7eb.",
        "Marhbe bik. Kifech nfidk?",
    ],
    "farewell": [
        "Maa ssalama! Nchallah nhar zwin.",
        "Y3aychek, maa ssalama.",
        "Take care. Maa ssalama.",
    ],
    "help": [
        "Bien sur. Qolli win t7eb mousa3da bel dhabt.",
        "Ana hne besh n3awnek. Fasrli chwaya akther.",
        "No problem, tell me exactly what you need.",
    ],
    "booking": [
        "D'accord. Najem n3awnek fil reservation. Chnoua el ville w wa9tech?",
        "Bahi, bech nebdew bel 7ajz. Aatini ville w date.",
        "Okay, let's handle the booking. I need the city and the date.",
    ],
    "info_request": [
        "Tawa nfaserlek. Chnoua el ma3louma elli t7eb عليها?",
        "Qolli alech t7eb تستفسر, w njawebek.",
        "Sure, tell me the exact detail you want.",
    ],
    "complaint": [
        "Sama7ni 3al mochkel. Fasrli chnowa saret bech n9dar n3awnek.",
        "Mafhemtek. Qolli chnoua el mochkel bel dhabt.",
        "I'm sorry. Describe the issue and I'll help you fix it.",
    ],
    "thanks": [
        "3la rassi. Ken fama haja okhra ana hne.",
        "Y3aychek. Dima hne lel mousa3da.",
        "You're welcome. I can still help if you need more.",
    ],
    "general_response": [
        "Fhemtk. Qolli akther bech njawebek b tare9a ad9.",
        "Interesting. Give me a bit more context.",
        "Najem n3awnek akther ken tzid toudhah.",
    ],
    "fallback": [
        "Ma fhemtch mli7. Aawed sough lekher marra b tare9a okhra.",
        "Najem t9oulha b kalem akther tawdhi7?",
        "I did not catch the request clearly. Can you rephrase it?",
    ],
}

REQUIRED_SLOTS = {
    "booking": ["city", "date"],
}


@dataclass
class DialogueTurn:
    role: str
    text: str


@dataclass
class DialogueState:
    history: List[DialogueTurn] = field(default_factory=list)
    slots: Dict[str, Any] = field(default_factory=dict)
    intent: Optional[str] = None
    turn_count: int = 0

    def update(self, nlu_result: Dict[str, Any]) -> None:
        self.turn_count += 1
        self.intent = nlu_result.get("intent")
        for entity_type, values in nlu_result.get("entities", {}).items():
            if values:
                self.slots[entity_type] = values[0]
        self.history.append(DialogueTurn(role="user", text=nlu_result.get("text", "")))

    def add_bot_turn(self, response: str) -> None:
        self.history.append(DialogueTurn(role="assistant", text=response))

    def missing_slots(self) -> List[str]:
        required = REQUIRED_SLOTS.get(self.intent or "", [])
        return [slot for slot in required if slot not in self.slots]

    def reset(self) -> None:
        self.history.clear()
        self.slots.clear()
        self.intent = None
        self.turn_count = 0

    def recent_history(self, max_turns: int = 6) -> List[DialogueTurn]:
        return self.history[-max_turns:]


@dataclass
class RetrievedDocument:
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class RagRetriever:
    """Dense retrieval over local corpus snippets using the existing Transformer embedder."""

    def __init__(
        self,
        documents: Sequence[Dict[str, Any]],
        *,
        embedding_model_name: str = "bert-base-multilingual-cased",
        top_k: int = 3,
    ) -> None:
        self.documents = [doc for doc in documents if doc.get("source") or doc.get("target")]
        self.top_k = top_k
        self.embedder = TransformerEmbedder(model_name=embedding_model_name)
        self.doc_texts = [
            self._serialize_document(doc)
            for doc in self.documents
        ]
        self.doc_vectors = self.embedder.encode(self.doc_texts) if self.doc_texts else torch.empty((0, 1))

    @staticmethod
    def _serialize_document(doc: Dict[str, Any]) -> str:
        source = str(doc.get("source", "")).strip()
        target = str(doc.get("target", "")).strip()
        corpus = str(doc.get("corpus", "unknown")).strip()
        if target:
            return f"[{corpus}] source: {source}\nanswer: {target}"
        return f"[{corpus}] source: {source}"

    def retrieve(self, query: str) -> List[RetrievedDocument]:
        if not self.doc_texts:
            return []
        query_vector = self.embedder.encode([query])[0]
        scores = torch.mv(self.doc_vectors, query_vector)
        top_k = min(self.top_k, scores.numel())
        values, indices = torch.topk(scores, k=top_k)
        results: List[RetrievedDocument] = []
        for value, idx in zip(values.tolist(), indices.tolist()):
            results.append(
                RetrievedDocument(
                    text=self.doc_texts[idx],
                    score=float(value),
                    metadata=self.documents[idx],
                )
            )
        return results


def get_template_response(action: str, slots: Dict[str, Any]) -> str:
    template = random.choice(TEMPLATES.get(action, TEMPLATES["fallback"]))
    for key, value in slots.items():
        template = template.replace(f"{{{key}}}", str(value))
    return template


def select_action(state: DialogueState) -> str:
    intent = state.intent or "fallback"
    if intent == "booking" and state.missing_slots():
        return "booking"
    if intent in TEMPLATES:
        return intent
    return "general_response"


class LocalResponseGenerator:
    """Local Mistral-based generator."""

    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2", max_new_tokens: int = 192) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.backend = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
        )

    def build_prompt(
        self,
        state: DialogueState,
        nlu_result: Dict[str, Any],
        retrieved_docs: Optional[Sequence[RetrievedDocument]] = None,
    ) -> str:
        recent_turns = state.recent_history()
        history_lines = [f"{turn.role}: {turn.text}" for turn in recent_turns]
        slots_json = json.dumps(state.slots, ensure_ascii=False)
        similarities = nlu_result.get("intent_similarities", {})
        top_intents = sorted(similarities.items(), key=lambda item: item[1], reverse=True)[:3]
        top_intents_text = ", ".join(f"{intent}={score:.2f}" for intent, score in top_intents)
        retrieved_context = "\n\n".join(
            f"[doc score={doc.score:.2f}]\n{doc.text}" for doc in (retrieved_docs or [])
        )
        return (
            "<s>[INST] You are a highly capable Tunisian Derja assistant.\n"
            "Answer naturally, keep context from the conversation, and prefer Tunisian Derja.\n"
            "Use the retrieved knowledge when relevant. If the answer is not grounded in the retrieved context,"
            " say what is known and ask a clarifying question instead of inventing facts.\n\n"
            f"Dialogue state slots: {slots_json}\n"
            f"Detected intent: {nlu_result.get('intent')} (confidence={nlu_result.get('confidence', 0.0):.2f})\n"
            f"Top semantic intents: {top_intents_text}\n"
            f"Conversation history:\n" + "\n".join(history_lines[-6:]) + "\n\n"
            f"Retrieved knowledge:\n{retrieved_context or 'No retrieved context'}\n\n"
            f"User: {nlu_result.get('text', '')}\n"
            "Answer in a concise, helpful way.[/INST]"
        )

    def generate(
        self,
        state: DialogueState,
        nlu_result: Dict[str, Any],
        retrieved_docs: Optional[Sequence[RetrievedDocument]] = None,
    ) -> str:
        prompt = self.build_prompt(state, nlu_result, retrieved_docs=retrieved_docs)
        output = self.backend(
            prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            return_full_text=False,
        )
        text = output[0]["generated_text"].strip()
        return text


def generate_response(
    action: str,
    state: DialogueState,
    *,
    local_generator: Optional[LocalResponseGenerator] = None,
    retriever: Optional[RagRetriever] = None,
    nlu_result: Optional[Dict[str, Any]] = None,
    nmt_model: Optional[Seq2SeqTransformer] = None,
    src_vocab: Optional[Vocabulary] = None,
    tgt_vocab: Optional[Vocabulary] = None,
) -> Dict[str, Any]:
    if action == "booking":
        missing = state.missing_slots()
        if missing:
            missing_text = ", ".join(missing)
            return {
                "response": f"Besh nkammel el reservation, n7eb {missing_text}.",
                "retrieved_docs": [],
                "latency_ms": 0.0,
            }

    retrieved_docs = retriever.retrieve(nlu_result.get("text", "")) if (retriever and nlu_result) else []
    started = time.perf_counter()

    if local_generator and nlu_result:
        try:
            response = local_generator.generate(state, nlu_result, retrieved_docs=retrieved_docs)
            if response:
                return {
                    "response": response,
                    "retrieved_docs": retrieved_docs,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                }
        except Exception as exc:
            print(f"[Dialogue] Local generator fallback: {exc}")

    response = get_template_response(action, state.slots)
    if action == "fallback" and nmt_model and src_vocab and tgt_vocab:
        try:
            translated = translate(
                nmt_model,
                "I did not understand your request. Can you rephrase it?",
                src_vocab,
                tgt_vocab,
            )
            if translated.strip():
                return {
                    "response": translated,
                    "retrieved_docs": retrieved_docs,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                }
        except Exception:
            pass
    return {
        "response": response,
        "retrieved_docs": retrieved_docs,
        "latency_ms": (time.perf_counter() - started) * 1000.0,
    }


class DialogueManager:
    def __init__(
        self,
        nmt_model: Optional[Seq2SeqTransformer] = None,
        src_vocab: Optional[Vocabulary] = None,
        tgt_vocab: Optional[Vocabulary] = None,
        *,
        use_local_generation: bool = True,
        generator_model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        embedding_model_name: str = "bert-base-multilingual-cased",
        rag_documents: Optional[Sequence[Dict[str, Any]]] = None,
        rag_top_k: int = 3,
    ) -> None:
        self.state = DialogueState()
        self.nmt_model = nmt_model
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.use_local_generation = use_local_generation
        self.local_generator: Optional[LocalResponseGenerator] = None
        self.retriever = RagRetriever(
            rag_documents or [],
            embedding_model_name=embedding_model_name,
            top_k=rag_top_k,
        )
        self.last_trace: Dict[str, Any] = {}

        if use_local_generation:
            try:
                self.local_generator = LocalResponseGenerator(model_name=generator_model_name)
                print(f"[Dialogue] Local generator ready: {generator_model_name}")
            except Exception as exc:
                print(f"[Dialogue] Could not load local generator ({exc})")
                print("[Dialogue] Falling back to structured templates")

    def respond(self, nlu_result: Dict[str, Any]) -> str:
        self.state.update(nlu_result)
        action = select_action(self.state)
        generation = generate_response(
            action,
            self.state,
            local_generator=self.local_generator,
            retriever=self.retriever,
            nlu_result=nlu_result,
            nmt_model=self.nmt_model,
            src_vocab=self.src_vocab,
            tgt_vocab=self.tgt_vocab,
        )
        response = generation["response"]
        self.last_trace = {
            "action": action,
            "latency_ms": generation.get("latency_ms", 0.0),
            "retrieved_docs": [
                {"text": doc.text, "score": doc.score, "metadata": doc.metadata}
                for doc in generation.get("retrieved_docs", [])
            ],
        }
        self.state.add_bot_turn(response)
        return response

    def reset(self) -> None:
        self.state.reset()


if __name__ == "__main__":
    from pipeline_3_nlu import build_nlu_pipeline, nlu_parse

    classifier = build_nlu_pipeline()
    manager = DialogueManager(use_local_generation=False)
    for utterance in ["salam", "besh nhajez fi Tunis", "ghodwa", "merci", "bye"]:
        result = nlu_parse(utterance, classifier)
        print("User:", utterance)
        print("Bot :", manager.respond(result))
