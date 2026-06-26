"""CLI entrypoint for the local Derja chatbot."""

from __future__ import annotations

import argparse

from pipeline_1_data import load_all_corpora, preprocess_corpus
from pipeline_2_nmt import build_nmt_pipeline
from pipeline_3_nlu import build_nlu_pipeline, nlu_parse
from pipeline_4_dialogue import DialogueManager
from pipeline_5_evaluation import run_all_evaluations


DUMMY_PAIRS = [
    {"source": "hello how are you", "target": "ahla kifech rak", "corpus": "dummy", "intent": "greeting"},
    {"source": "good morning", "target": "sbeh el khir", "corpus": "dummy", "intent": "greeting"},
    {"source": "i want to book", "target": "nheb nhajjez", "corpus": "dummy", "intent": "booking"},
    {"source": "what is the price", "target": "chnowa el soum", "corpus": "dummy", "intent": "info_request"},
    {"source": "there is a problem", "target": "famma mochkla", "corpus": "dummy", "intent": "complaint"},
    {"source": "help me please", "target": "saaedni aaychek", "corpus": "dummy", "intent": "help"},
] * 20


def chat_loop(classifier, dialogue_manager: DialogueManager) -> None:
    print("\n" + "=" * 60)
    print("Local Derja chatbot - type 'quit' to exit")
    print("=" * 60)
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Maa ssalama!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Bot: Maa ssalama!")
            break

        nlu_result = nlu_parse(user_input, classifier)
        response = dialogue_manager.respond(nlu_result)
        print(f"Bot [{nlu_result['intent']} {nlu_result['confidence']:.2f}]: {response}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Tunisian Derja chatbot")
    parser.add_argument("--quick", action="store_true", help="Use bundled dummy data")
    parser.add_argument("--epochs", type=int, default=1, help="NMT training epochs")
    parser.add_argument("--no-chat", action="store_true", help="Skip interactive chat")
    parser.add_argument("--embedding-model", default="bert-base-multilingual-cased")
    parser.add_argument("--generator-model", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--disable-generator", action="store_true", help="Use only structured responses")
    parser.add_argument("--disable-rag", action="store_true", help="Disable retrieval augmentation")
    args = parser.parse_args()

    if args.quick:
        corpus = DUMMY_PAIRS
    else:
        corpus = preprocess_corpus(load_all_corpora())

    print(f"[Main] Corpus size: {len(corpus)}")

    nmt_model, src_vocab, tgt_vocab = build_nmt_pipeline(corpus, epochs=args.epochs)
    classifier = build_nlu_pipeline(corpus_pairs=corpus, model_name=args.embedding_model)
    dialogue_manager = DialogueManager(
        nmt_model=nmt_model,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        use_local_generation=not args.disable_generator,
        generator_model_name=args.generator_model,
        embedding_model_name=args.embedding_model,
        rag_documents=[] if args.disable_rag else corpus,
    )

    print("\n[Main] Demo")
    for utterance in ["salam", "besh nhajez fi Tunis", "demain", "merci"]:
        result = nlu_parse(utterance, classifier)
        response = dialogue_manager.respond(result)
        print(f"User: {utterance}")
        print(f"Bot : {response}")
        print(f"Trace: {dialogue_manager.last_trace}")

    print("\n[Main] Running evaluation")
    results = run_all_evaluations(nmt_model, src_vocab, tgt_vocab, classifier, corpus)
    print(results)

    if not args.no_chat:
        chat_loop(classifier, dialogue_manager)


if __name__ == "__main__":
    main()
