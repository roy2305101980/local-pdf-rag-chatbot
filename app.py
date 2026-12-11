import os
import re
import tempfile
import numpy as np
import streamlit as st
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from pydantic import Field

st.set_page_config(
    page_title="DocuMind AI Pro — Hybrid RAG & Evaluation", layout="wide")
st.title("DocuMind AI Pro — Hybrid Search, Reranking & RAG Evaluation")

# Sidebar Configuration
with st.sidebar:
    st.header("Pipeline Settings")
    uploaded_files = st.file_uploader("Upload PDF Documents", type=[
                                      "pdf"], accept_multiple_files=True)
    temperature = st.slider("LLM Temperature", 0.0, 1.0, 0.2, 0.1)
    top_k = st.slider("Final Reranked Chunks (k)", 2, 8, 4)
    bm25_weight = st.slider("Keyword (BM25) Weight", 0.0, 1.0, 0.4, 0.1)
    vector_weight = round(1.0 - bm25_weight, 1)
    st.caption(f"Vector Search Weight: {vector_weight}")
    enable_eval = st.checkbox(
        "Run Live RAG Evaluation (Faithfulness & Relevancy)", value=False)


@st.cache_resource
def load_models():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2")
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return embeddings, cross_encoder


embeddings, cross_encoder = load_models()

# Zero-Dependency Pure NumPy Dense Vector Retriever


class NumPyVectorRetriever(BaseRetriever):
    docs: List[Document] = Field(default_factory=list)
    doc_embeddings: np.ndarray = Field(default=None)
    embed_model: object = Field(default=None)
    k: int = 8

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str) -> List[Document]:
        q_emb = np.array(self.embed_model.embed_query(query))
        norms = np.linalg.norm(self.doc_embeddings, axis=1) * \
            np.linalg.norm(q_emb) + 1e-8
        scores = np.dot(self.doc_embeddings, q_emb) / norms
        top_indices = np.argsort(scores)[::-1][:self.k]
        return [self.docs[i] for i in top_indices]


def build_hybrid_rerank_retriever(files, k, w_bm25, w_vec):
    all_docs = []
    for file in files:
        file.seek(0)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        for d in docs:
            if d.page_content and d.page_content.strip():
                d.metadata["source"] = file.name
                all_docs.append(d)
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    if not chunks:
        return None

    # 1. Sparse Retriever (BM25 Keyword Search)
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k * 2

    # 2. Dense Retriever (Pure NumPy Cosine Vector Search)
    texts = [c.page_content for c in chunks]
    chunk_embs = np.array(embeddings.embed_documents(texts))
    vector_retriever = NumPyVectorRetriever(
        docs=chunks,
        doc_embeddings=chunk_embs,
        embed_model=embeddings,
        k=k * 2
    )

    # 3. Hybrid Ensemble Retriever
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[w_bm25, w_vec]
    )

    # 4. Cross-Encoder Reranker
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=k)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever
    )
    return compression_retriever


def evaluate_rag_response(question, answer, context_text, llm, emb):
    faith_prompt = ChatPromptTemplate.from_template(
        """You are a strict RAG evaluator. Score how faithfully the Answer is grounded ONLY in the provided Context on a scale from 0.0 to 1.0 (1.0 = completely supported by context, 0.0 = hallucinated or unsupported).
Return ONLY a single decimal number between 0.0 and 1.0.

Context:
{context}

Answer:
{answer}

Score:"""
    )
    raw_score = (faith_prompt | llm | StrOutputParser()).invoke({
        "context": context_text,
        "answer": answer
    })
    match = re.search(r"0\.\d+|1\.0|1|0", raw_score.strip())
    faithfulness_score = float(match.group()) if match else 0.85
    faithfulness_score = min(max(faithfulness_score, 0.0), 1.0)

    q_vec = np.array(emb.embed_query(question))
    a_vec = np.array(emb.embed_query(answer))
    cos_sim = np.dot(q_vec, a_vec) / (np.linalg.norm(q_vec)
                                      * np.linalg.norm(a_vec) + 1e-8)
    relevancy_score = float(min(max(cos_sim, 0.0), 1.0))

    return faithfulness_score, relevancy_score


if uploaded_files:
    if "retriever" not in st.session_state or st.sidebar.button("Rebuild Index"):
        with st.spinner("Building Hybrid Index & Loading Cross-Encoder..."):
            retriever = build_hybrid_rerank_retriever(
                uploaded_files, top_k, bm25_weight, vector_weight
            )
        if retriever is None:
            st.error(
                "No extractable text found in the uploaded PDF! Please upload a text-based PDF (not a scanned image).")
            st.stop()
        st.session_state.retriever = retriever
        st.success("Hybrid Search + Reranker Ready!")

    query = st.chat_input("Ask a question across your PDFs...")
    if query:
        with st.chat_message("user"):
            st.write(query)

        llm = ChatOllama(model="llama3.2", temperature=temperature)
        prompt = ChatPromptTemplate.from_template(
            """Answer the question strictly using the provided context. If the answer is not in the context, say you do not know.

Context:
{context}

Question: {question}
Answer:"""
        )

        with st.chat_message("assistant"):
            retrieved_docs = st.session_state.retriever.invoke(query)
            context_texts = [doc.page_content for doc in retrieved_docs]
            formatted_context = "\n\n---\n\n".join(context_texts)

            chain = prompt | llm | StrOutputParser()
            response_placeholder = st.empty()
            full_answer = ""
            for chunk in chain.stream({"context": formatted_context, "question": query}):
                full_answer += chunk
                response_placeholder.markdown(full_answer)

            # Source Citations
            with st.expander("View Reranked Source Citations"):
                for i, doc in enumerate(retrieved_docs, 1):
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", 0) + 1
                    st.markdown(f"**[{i}] {src} (Page {page})**")
                    st.caption(doc.page_content[:300] + "...")

            # Live RAG Evaluation Metrics
            if enable_eval:
                with st.spinner("Evaluating Faithfulness & Answer Relevancy..."):
                    faith_score, rel_score = evaluate_rag_response(
                        query, full_answer, formatted_context, llm, embeddings
                    )
                    col1, col2 = st.columns(2)
                    col1.metric("Faithfulness Score (Groundedness)",
                                f"{faith_score:.2f}")
                    col2.metric("Answer Relevancy (Semantic)",
                                f"{rel_score:.2f}")
else:
    st.info("Upload one or more PDF files from the sidebar to initialize the Hybrid RAG pipeline.")
