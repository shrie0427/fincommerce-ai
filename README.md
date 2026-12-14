
# FinCommerce AI

## Advanced Hybrid RAG Research Intelligence Assistant

An AI-powered research assistant that retrieves,
reranks and synthesises information from academic
research papers across Artificial Intelligence,
E-commerce and Finance.

## Features

- Research PDF ingestion using PyMuPDF
- Overlapping text chunking
- BGE semantic embeddings (384 dimensions)
- Persistent Qdrant vector database
- BM25 sparse keyword retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking using MiniLM
- Grounded LLM answer generation
- Source citations with PDF page numbers
- Insufficient-evidence handling
- Interactive Streamlit frontend
- Research paper filtering
- Retrieval and generation latency metrics
- Automated knowledge base updates

## Architecture

User Query
    |
    +-- Dense Retrieval (BGE + Qdrant)
    |
    +-- Sparse Retrieval (BM25)
    |
Reciprocal Rank Fusion
    |
Cross-Encoder Reranking
    |
Context Construction
    |
LLM Answer Generation
    |
Citation Validation
    |
Streamlit Interface

## Technology Stack

- Python
- PyMuPDF
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- Qdrant
- BM25
- NumPy
- MiniLM Cross-Encoder
- OpenAI API / Ollama
- Streamlit
- Pytest

## Installation

Clone this repository and enter its directory.

Create a virtual environment:

    python3 -m venv .venv

Activate the environment on macOS/Linux:

    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

## Configuration

Copy .env.example to .env and configure your
LLM provider, model name and API credentials.

For local inference, Ollama is also supported.

## Build the Knowledge Base

Create the data/documents directory and add
research papers in PDF format.

Run:

    python update_knowledge_base.py

## Launch the Application

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

## Retrieval Strategies

1. Baseline RAG: Dense vector retrieval
2. Hybrid RAG: Dense + BM25 + RRF
3. Advanced RAG: Hybrid + Cross-Encoder

## Evaluation

Planned comparative evaluation includes:

- Precision@K
- Recall@K
- Mean Reciprocal Rank
- NDCG@K
- Answer faithfulness
- Citation accuracy
- Retrieval latency
- End-to-end latency

Systematic evaluation is currently in progress.

## Future Improvements

- Dynamic PDF uploads
- Incremental indexing
- Conversational query rewriting
- User authentication
- Docker containerisation
- Cloud deployment
- Production monitoring

## Author

Developed as an AI Engineering portfolio project.
