
import json
from pathlib import Path

import streamlit as st

from src.vector_store import (
    get_client,
    COLLECTION_NAME
)

from src.retrieval import retrieve
from src.hybrid_retrieval import hybrid_retrieve
from src.reranker import advanced_retrieve
from src.rag_pipeline import rag_pipeline


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FinCommerce AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_PATH = Path(__file__).resolve().parent

CHUNKS_PATH = (
    BASE_PATH / "data" / "processed"
    / "embedding_chunks.json"
)


# ==========================================
# RETRIEVAL STRATEGIES
# ==========================================

RETRIEVERS = {
    "Baseline RAG": retrieve,
    "Hybrid RAG": hybrid_retrieve,
    "Advanced RAG": advanced_retrieve
}


STRATEGY_DESCRIPTIONS = {
    "Baseline RAG":
        "BGE embeddings + Qdrant semantic search",

    "Hybrid RAG":
        "Dense retrieval + BM25 + RRF",

    "Advanced RAG":
        "Hybrid retrieval + Cross-encoder reranking"
}


SCORE_LABELS = {
    "Baseline RAG": "Cosine similarity",
    "Hybrid RAG": "RRF score",
    "Advanced RAG": "Cross-encoder score"
}


# ==========================================
# LOAD RESEARCH PAPER METADATA
# ==========================================

@st.cache_data
def load_corpus_metadata():

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    sources = sorted({
        chunk["source"]
        for chunk in chunks
    })

    return sources, len(chunks)


try:

    sources, total_chunks = load_corpus_metadata()

except (OSError, ValueError, KeyError):

    st.error(
        "Unable to load research metadata. "
        "Check your embedding_chunks.json file."
    )

    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("FinCommerce AI")

    st.caption("Research Intelligence Platform")

    st.divider()

    st.subheader("Retrieval Configuration")

    strategy = st.selectbox(
        "Retrieval architecture",
        options=list(RETRIEVERS.keys()),
        index=2
    )

    st.info(
        STRATEGY_DESCRIPTIONS[strategy]
    )

    top_k = st.slider(
        "Number of retrieved passages",
        min_value=1,
        max_value=10,
        value=5
    )

    selected_source = st.selectbox(
        "Filter by research paper",
        options=["All research papers"] + sources
    )

    source_filter = (
        None
        if selected_source == "All research papers"
        else selected_source
    )

    show_evidence = st.checkbox(
        "Show retrieved research evidence",
        value=True
    )

    show_metrics = st.checkbox(
        "Show performance metrics",
        value=True
    )

    st.divider()

    st.subheader("Knowledge Base")

    st.metric(
        "Research papers",
        len(sources)
    )

    st.metric(
        "Indexed corpus chunks",
        total_chunks
    )

    st.caption("Embedding dimensions: 384")

    with st.expander("Available research papers"):

        for source in sources:

            st.write(source)

    st.divider()

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.caption(
        "Built with Python, Qdrant, "
        "Sentence Transformers and Streamlit."
    )


# ==========================================
# MAIN PAGE
# ==========================================

st.title("🧠 FinCommerce AI")

st.subheader(
    "Advanced Hybrid RAG Research Assistant"
)

st.caption(
    "Explore research across Artificial Intelligence, "
    "E-commerce, Finance, Digital Payments "
    "and Financial Risk Management."
)

st.divider()


# ==========================================
# DISPLAY GENERATED RESPONSES
# ==========================================

def display_response(response, used_strategy):

    st.markdown(response["answer"])

    st.caption(
        f"Retrieval architecture: {used_strategy}"
    )

    if response["status"] == "insufficient_evidence":

        st.warning(
            "The available research evidence "
            "was insufficient."
        )

    elif response["status"] == "citation_validation_failed":

        st.warning(
            "The answer did not pass citation validation."
        )

    # Display cited sources
    if response["sources"]:

        with st.expander(
            "📚 Source citations",
            expanded=True
        ):

            for source in response["sources"]:

                st.write(
                    f"[{source['citation_id']}] "
                    f"{source['source']}"
                )

                st.caption(
                    f"PDF page: {source['page']} | "
                    f"{SCORE_LABELS[used_strategy]}: "
                    f"{source['score']:.4f}"
                )

                st.caption(
                    f"Chunk ID: {source['chunk_id']}"
                )

    # Display retrieved passages
    if show_evidence:

        with st.expander(
            "🔍 Inspect retrieved research evidence"
        ):

            for rank, chunk in enumerate(
                response["retrieved_chunks"],
                start=1
            ):

                st.markdown(
                    f"**Passage {rank} — [S{rank}]**"
                )

                st.write(chunk["source"])

                st.caption(
                    f"PDF page: {chunk['page']}"
                )

                st.caption(
                    f"{SCORE_LABELS[used_strategy]}: "
                    f"{chunk['score']:.4f}"
                )

                if "previous_rank" in chunk:

                    st.caption(
                        f"Previous RRF rank: "
                        f"{chunk['previous_rank']}"
                    )

                if "dense_rank" in chunk:

                    st.caption(
                        f"Dense rank: "
                        f"{chunk['dense_rank']} | "
                        f"BM25 rank: "
                        f"{chunk['sparse_rank']}"
                    )

                st.write(chunk["text"])

                st.divider()

    # Display performance metrics
    if show_metrics:

        metrics = response["metrics"]

        with st.expander(
            "📊 Performance metrics",
            expanded=True
        ):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Retrieved chunks",
                metrics["retrieved_count"]
            )

            col2.metric(
                "Citations",
                metrics["citation_count"]
            )

            col3.metric(
                "Response time",
                f"{metrics['total_time_ms'] / 1000:.2f}s"
            )

            st.caption(
                f"Retrieval: "
                f"{metrics['retrieval_time_ms']:.2f} ms"
            )

            st.caption(
                f"Generation: "
                f"{metrics['generation_time_ms']:.2f} ms"
            )

            st.caption(
                f"Status: {response['status']}"
            )


# ==========================================
# DISPLAY CONVERSATION HISTORY
# ==========================================

if not st.session_state.messages:

    with st.chat_message("assistant"):

        st.markdown(
            """
            Welcome to **FinCommerce AI**.

            I can help you explore research papers,
            compare methodologies and understand
            findings across AI, e-commerce and finance.

            **Example questions:**

            - How does BNPL influence consumer spending?
            - How can machine learning improve credit scoring?
            - How does dynamic pricing optimise revenue?
            - How do graph neural networks detect fraud?
            - Compare RAG-Sequence and RAG-Token.

            Select a retrieval architecture from the
            sidebar and ask a research question.
            """
        )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            display_response(
                message["response"],
                message["strategy"]
            )


# ==========================================
# HANDLE USER QUESTIONS
# ==========================================

question = st.chat_input(
    "Ask a research question..."
)


if question and question.strip():

    question = question.strip()

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving and analysing research..."
            ):

                client = get_client()

                try:

                    if not client.collection_exists(
                        COLLECTION_NAME
                    ):

                        raise RuntimeError(
                            "Qdrant collection not found."
                        )

                    response = rag_pipeline(
                        client=client,
                        question=question,
                        top_k=top_k,
                        source=source_filter,
                        retriever=RETRIEVERS[strategy]
                    )

                finally:

                    client.close()

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            st.session_state.messages.append({
                "role": "assistant",
                "response": response,
                "strategy": strategy
            })

            display_response(
                response,
                strategy
            )

        except Exception as error:

            st.error(
                f"Request failed: {type(error).__name__}. "
                "Check your database, model and LLM configuration."
            )

            st.info(
                "Ensure no other Qdrant scripts are running, "
                "and check your API or local Ollama connection."
            )
