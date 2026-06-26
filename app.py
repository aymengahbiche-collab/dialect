"""Streamlit app for the local Derja chatbot."""

from __future__ import annotations

import json

import streamlit as st

from pipeline_1_data import load_all_corpora, preprocess_corpus
from pipeline_3_nlu import build_nlu_pipeline, nlu_parse
from pipeline_4_dialogue import DialogueManager


@st.cache_resource
def init_components(
    embedding_model_name: str,
    generator_model_name: str,
    use_local_generation: bool,
    use_rag: bool,
):
    corpus = preprocess_corpus(load_all_corpora()) if use_rag else []
    intent_classifier = build_nlu_pipeline(model_name=embedding_model_name)
    dialogue_manager = DialogueManager(
        use_local_generation=use_local_generation,
        generator_model_name=generator_model_name,
        embedding_model_name=embedding_model_name,
        rag_documents=corpus,
    )
    return intent_classifier, dialogue_manager, corpus


st.set_page_config(page_title="Derja Chatbot", page_icon="💬", layout="wide")
st.title("Chatbot Derja - Local Semantic Assistant")

st.sidebar.header("Configuration")
embedding_model_name = st.sidebar.selectbox(
    "Embedding / BERT model",
    [
        "bert-base-multilingual-cased",
        "xlm-roberta-base",
    ],
)
use_local_generation = st.sidebar.toggle("Use local text generation", value=True)
use_rag = st.sidebar.toggle("Use RAG retrieval", value=True)
generator_model_name = st.sidebar.selectbox(
    "Local generator model",
    [
        "mistralai/Mistral-7B-Instruct-v0.2",
        "mistralai/Mistral-7B-Instruct-v0.1",
    ],
    disabled=not use_local_generation,
)

intent_classifier, dialogue_manager, corpus = init_components(
    embedding_model_name=embedding_model_name,
    generator_model_name=generator_model_name,
    use_local_generation=use_local_generation,
    use_rag=use_rag,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])

prompt = st.chat_input("Write in Derja, French, Arabic, or English...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    nlu_result = nlu_parse(prompt, intent_classifier)
    response = dialogue_manager.respond(nlu_result)
    trace = dialogue_manager.last_trace
    retrieved = trace.get("retrieved_docs", [])
    meta = (
        f"intent={nlu_result['intent']} | confidence={nlu_result['confidence']:.2f} "
        f"| entities={nlu_result['entities']} | latency_ms={trace.get('latency_ms', 0.0):.1f} "
        f"| rag_docs={len(retrieved)}"
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "meta": meta,
            "trace": trace,
        }
    )
    with st.chat_message("assistant"):
        st.markdown(response)
        st.caption(meta)
        if retrieved:
            with st.expander("Retrieved context"):
                st.code(json.dumps(retrieved, ensure_ascii=False, indent=2), language="json")

if st.button("Reset conversation"):
    dialogue_manager.reset()
    st.session_state.messages = []
    st.rerun()
