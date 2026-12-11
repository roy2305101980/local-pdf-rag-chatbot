# DocuMind AI Pro — Privacy-First Hybrid RAG & Evaluation Pipeline

A local Retrieval-Augmented Generation (RAG) system built with **Python**, **LangChain**, **Ollama (Llama 3.2)**, **HuggingFace Transformers**, **NumPy**, and **Streamlit**. Designed to query multi-PDF documents completely offline without external API keys or heavy vector database dependencies.

---

## Key Features & Architecture

* **Hybrid Retrieval (`EnsembleRetriever`):** Combines sparse keyword matching (**BM25**) with dense semantic vector search (`sentence-transformers/all-MiniLM-L6-v2` + custom zero-dependency **NumPy Cosine Similarity Retriever**) with adjustable retrieval weights.
* **Two-Stage Cross-Encoder Reranking:** Re-scores candidate chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2` to filter noise and surface the most contextually relevant top-$k$ passages.
* **100% Local & Privacy-First Generation:** Powered by **Ollama (`Llama 3.2`)** with streaming responses and page-level source citations (document name and exact page number).
* **Real-Time RAG Evaluation:** Computes **Faithfulness (Groundedness)** via LLM-as-a-Judge and **Answer Relevancy** via embedding cosine similarity on demand.

---

## System Pipeline

```text
PDF Upload ──► PyPDFLoader & Recursive Chunking
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
  BM25 Retriever        NumPy Vector Retriever
 (Keyword Search)         (Semantic Search)
        └────────────┬────────────┘
                     ▼
        Hybrid Ensemble Retriever
                     │
                     ▼
     Cross-Encoder Reranker (Top-k)
                     │
                     ▼
     Ollama (Llama 3.2) + Citations + Live Eval
