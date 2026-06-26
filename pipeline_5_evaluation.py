"""Pipeline 5 - Evaluation utilities."""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline_2_nmt import Seq2SeqTransformer, Vocabulary, translate
from pipeline_3_nlu import SemanticIntentClassifier, nlu_parse
from pipeline_4_dialogue import DialogueManager, select_action


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(hypothesis: str, reference: str, max_n: int = 4) -> float:
    hyp_tokens = hypothesis.split()
    ref_tokens = reference.split()
    if not hyp_tokens:
        return 0.0

    brevity_penalty = 1.0 if len(hyp_tokens) >= len(ref_tokens) else math.exp(1 - len(ref_tokens) / len(hyp_tokens))
    log_precision = 0.0
    for n in range(1, max_n + 1):
        hyp_ngrams = _ngrams(hyp_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        if not hyp_ngrams:
            return 0.0
        clipped = sum(min(count, ref_ngrams[ngram]) for ngram, count in hyp_ngrams.items())
        total = sum(hyp_ngrams.values())
        precision = clipped / total if total else 0.0
        if precision <= 0:
            return 0.0
        log_precision += math.log(precision)
    return brevity_penalty * math.exp(log_precision / max_n)


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    scores = [sentence_bleu(hyp, ref) for hyp, ref in zip(hypotheses, references)]
    return sum(scores) / len(scores) if scores else 0.0


def evaluate_nmt(
    model: Seq2SeqTransformer,
    test_pairs: Sequence[Dict[str, object]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    *,
    max_samples: int = 100,
) -> Dict[str, object]:
    parallel = [pair for pair in test_pairs if pair.get("source") and pair.get("target")][:max_samples]
    if not parallel:
        return {"bleu": None, "samples": []}

    hypotheses: List[str] = []
    references: List[str] = []
    samples: List[Dict[str, str]] = []
    for pair in parallel:
        hyp = translate(model, pair["source"], src_vocab, tgt_vocab)
        ref = pair["target"]
        hypotheses.append(hyp)
        references.append(ref)
        if len(samples) < 5:
            samples.append({"source": pair["source"], "hypothesis": hyp, "reference": ref})

    return {"bleu": corpus_bleu(hypotheses, references), "samples": samples}


def evaluate_nlu(classifier: SemanticIntentClassifier, test_examples: Sequence[Tuple[str, str]]) -> Dict[str, object]:
    if not test_examples:
        return {"intent_accuracy": None, "errors": []}

    correct = 0
    errors: List[Dict[str, str]] = []
    for text, gold_intent in test_examples:
        prediction = nlu_parse(text, classifier)
        if prediction["intent"] == gold_intent:
            correct += 1
        else:
            errors.append({"text": text, "gold": gold_intent, "predicted": prediction["intent"]})

    accuracy = correct / len(test_examples)
    confidences = [nlu_parse(text, classifier)["confidence"] for text, _ in test_examples]
    return {
        "intent_accuracy": accuracy,
        "errors": errors,
        "avg_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
    }


SCRIPTED_DIALOGUES = [
    {"turns": ["salam", "besh nhajez fi Tunis", "demain"], "goal": "booking"},
    {"turns": ["famma mochkla fi reservation"], "goal": "complaint"},
    {"turns": ["aide moi"], "goal": "help"},
    {"turns": ["what is the price"], "goal": "info_request"},
]


def evaluate_dialogue(
    manager: DialogueManager,
    classifier: SemanticIntentClassifier,
    dialogues: Optional[Sequence[Dict[str, object]]] = None,
) -> Dict[str, object]:
    evaluation_set = dialogues or SCRIPTED_DIALOGUES
    successes = 0
    trace: List[Dict[str, object]] = []
    latencies_ms: List[float] = []
    retrieval_hit_scores: List[float] = []
    slot_completion_scores: List[float] = []
    for dialogue in evaluation_set:
        manager.reset()
        reached_goal = False
        for turn in dialogue["turns"]:
            result = nlu_parse(turn, classifier)
            started = time.perf_counter()
            manager.state.update(result)
            action = select_action(manager.state)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            retrieved_docs = manager.retriever.retrieve(turn) if manager.retriever else []
            retrieval_hit_scores.append(retrieved_docs[0].score if retrieved_docs else 0.0)
            required_slots = manager.state.missing_slots()
            total_required = len(required_slots) + len([slot for slot in manager.state.slots if slot in {"city", "date"}])
            if total_required:
                slot_completion_scores.append(len(manager.state.slots) / max(1, total_required))
            if action == dialogue["goal"]:
                reached_goal = True
                break
        if reached_goal:
            successes += 1
        trace.append({"turns": dialogue["turns"], "goal": dialogue["goal"], "success": reached_goal})
    return {
        "success_rate": successes / len(evaluation_set),
        "trace": trace,
        "avg_policy_latency_ms": sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0,
        "avg_retrieval_score": sum(retrieval_hit_scores) / len(retrieval_hit_scores) if retrieval_hit_scores else 0.0,
        "avg_slot_completion": sum(slot_completion_scores) / len(slot_completion_scores) if slot_completion_scores else 0.0,
    }


def evaluate_response_quality(
    manager: DialogueManager,
    classifier: SemanticIntentClassifier,
    evaluation_examples: Sequence[str],
) -> Dict[str, object]:
    latencies_ms: List[float] = []
    grounding_scores: List[float] = []
    retrieval_counts: List[int] = []
    responses: List[Dict[str, object]] = []

    for text in evaluation_examples:
        manager.reset()
        parsed = nlu_parse(text, classifier)
        started = time.perf_counter()
        response = manager.respond(parsed)
        elapsed = (time.perf_counter() - started) * 1000.0
        trace = manager.last_trace
        retrieved_docs = trace.get("retrieved_docs", [])
        latencies_ms.append(elapsed)
        retrieval_counts.append(len(retrieved_docs))

        grounding = 0.0
        if retrieved_docs:
            response_lower = response.lower()
            overlaps = []
            for doc in retrieved_docs:
                doc_text = str(doc.get("text", "")).lower()
                doc_tokens = {token for token in doc_text.split() if len(token) > 3}
                if doc_tokens:
                    overlaps.append(sum(1 for token in doc_tokens if token in response_lower) / len(doc_tokens))
            grounding = max(overlaps) if overlaps else 0.0
        grounding_scores.append(grounding)
        responses.append(
            {
                "input": text,
                "response": response,
                "latency_ms": elapsed,
                "retrieval_count": len(retrieved_docs),
                "grounding_score": grounding,
            }
        )

    return {
        "avg_generation_latency_ms": sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0,
        "avg_grounding_score": sum(grounding_scores) / len(grounding_scores) if grounding_scores else 0.0,
        "avg_retrieval_count": sum(retrieval_counts) / len(retrieval_counts) if retrieval_counts else 0.0,
        "samples": responses[:5],
    }


def sample_for_human_eval(
    manager: DialogueManager,
    classifier: SemanticIntentClassifier,
    corpus_pairs: Sequence[Dict[str, object]],
    *,
    n_samples: int = 50,
    output_file: str = "human_eval_sheet.json",
) -> str:
    utterances = [pair["source"] for pair in corpus_pairs if pair.get("source")]
    random.shuffle(utterances)
    sheet: List[Dict[str, object]] = []
    for utterance in utterances[:n_samples]:
        manager.reset()
        result = nlu_parse(utterance, classifier)
        response = manager.respond(result)
        sheet.append(
            {
                "user_input": utterance,
                "bot_response": response,
                "fluency_rating": None,
                "adequacy_rating": None,
                "rater_notes": "",
            }
        )
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(sheet, handle, ensure_ascii=False, indent=2)
    return output_file


def run_all_evaluations(
    nmt_model: Optional[Seq2SeqTransformer],
    src_vocab: Optional[Vocabulary],
    tgt_vocab: Optional[Vocabulary],
    classifier: SemanticIntentClassifier,
    corpus_pairs: Sequence[Dict[str, object]],
    *,
    nlu_test_examples: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, object]:
    results: Dict[str, object] = {}
    if nmt_model and src_vocab and tgt_vocab:
        parallel_pairs = [pair for pair in corpus_pairs if pair.get("source") and pair.get("target")]
        split = int(0.8 * len(parallel_pairs))
        results["nmt"] = evaluate_nmt(nmt_model, parallel_pairs[split:], src_vocab, tgt_vocab)
    else:
        results["nmt"] = {"bleu": None, "samples": []}

    results["nlu"] = evaluate_nlu(classifier, nlu_test_examples or [])
    manager = DialogueManager(use_local_generation=False)
    results["dialogue"] = evaluate_dialogue(manager, classifier)
    quality_manager = DialogueManager(use_local_generation=False, rag_documents=corpus_pairs)
    quality_examples = [pair["source"] for pair in corpus_pairs if pair.get("source")][:20]
    results["response_quality"] = evaluate_response_quality(quality_manager, classifier, quality_examples)
    results["human_eval_file"] = sample_for_human_eval(manager, classifier, corpus_pairs)
    return results


if __name__ == "__main__":
    from pipeline_3_nlu import build_nlu_pipeline

    classifier = build_nlu_pipeline()
    manager = DialogueManager(use_local_generation=False)
    print(evaluate_dialogue(manager, classifier))
