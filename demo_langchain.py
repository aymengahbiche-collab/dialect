"""
Exemple d'utilisation du chatbot avec LangChain + LLM
======================================================

Ce script montre comment utiliser le mode intelligent du chatbot
avec LangChain pour des réponses plus naturelles et contextuelles.
"""

import os
from pipeline_3_nlu import build_intent_classifier, nlu_parse
from pipeline_4_dialogue import DialogueManager

def demo_langchain_chatbot():
    """
    Démonstration du chatbot en mode LangChain
    """

    # Vérifier la clé API
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ Erreur : OPENAI_API_KEY non définie")
        print("   Obtenez une clé sur https://platform.openai.com/api-keys")
        print("   Puis : export OPENAI_API_KEY='votre-clé'")
        return

    print("🤖 Initialisation du chatbot intelligent...")

    # Initialiser les composants
    intent_clf = build_intent_classifier()

    # Mode LangChain activé
    dialogue_manager = DialogueManager(
        use_langchain=True,
        openai_api_key=api_key,
        model_name="gpt-3.5-turbo"  # ou "gpt-4" pour plus de qualité
    )

    print("✅ Chatbot prêt ! Tapez vos messages (ou 'quit' pour quitter)")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nVous : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n🤖 Bot : مع السلامة !")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye", "yeslam", "maa ssalama"):
            print("🤖 Bot : مع السلامة ! يسلم !")
            break

        # Analyser avec NLU (optionnel, enrichit le contexte)
        nlu_result = nlu_parse(user_input, intent_clf)

        # Générer réponse intelligente
        response = dialogue_manager.respond(nlu_result)

        # Afficher avec contexte NLU
        intent = nlu_result.get("intent", "unknown")
        confidence = nlu_result.get("confidence", 0)
        print(f"🤖 Bot [{intent} {confidence:.0%}] : {response}")

def demo_traditional_vs_langchain():
    """
    Comparaison entre mode traditionnel et mode LangChain
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️ OPENAI_API_KEY non définie - comparaison partielle seulement")
        api_key = None

    intent_clf = build_intent_classifier()

    # Mode traditionnel
    traditional_dm = DialogueManager(use_langchain=False)

    # Mode LangChain (si disponible)
    langchain_dm = None
    if api_key:
        try:
            langchain_dm = DialogueManager(use_langchain=True, openai_api_key=api_key)
        except Exception as e:
            print(f"❌ Impossible d'initialiser LangChain : {e}")

    # Messages de test
    test_messages = [
        "Salam, labess ?",
        "شنوة أخبارك اليوم ؟",
        "Je voudrais savoir comment ça marche",
        "Parle-moi de la Tunisie",
        "Quel temps fait-il aujourd'hui ?",
        "Raconte-moi une blague",
    ]

    print("\n" + "="*80)
    print("COMPARAISON : MODE TRADITIONNEL vs MODE LANGCHAIN")
    print("="*80)

    for msg in test_messages:
        print(f"\n📝 Message : '{msg}'")

        # Analyse NLU
        nlu_result = nlu_parse(msg, intent_clf)
        intent = nlu_result.get("intent", "unknown")
        confidence = nlu_result.get("confidence", 0)
        print(f"🔍 NLU : {intent} ({confidence:.0%})")

        # Mode traditionnel
        traditional_response = traditional_dm.respond(nlu_result.copy())
        print(f"📜 Traditionnel : {traditional_response}")

        # Mode LangChain
        if langchain_dm:
            langchain_response = langchain_dm.respond(nlu_result.copy())
            print(f"🧠 LangChain : {langchain_response}")
        else:
            print("🧠 LangChain : Non disponible (clé API manquante)")

        print("-" * 80)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        demo_traditional_vs_langchain()
    else:
        demo_langchain_chatbot()