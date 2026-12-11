import os
import tempfile
import streamlit as st
from datasets import Dataset

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# RAGAS Imports
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

st.set_page_config(
    page_title="DocuMind AI Pro — Hybrid RAG & Evaluation", layout="wide")
st.title("DocuMind AI Pro — Hybrid Search, Reranking & RAGAS Eval")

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
    enable_ragas = st.checkbox(
        "Run Live RAGAS Evaluation (Slower)", value=False)


@st.cache_resource
def load_models():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2")
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return embeddings, cross_encoder


embeddings, cross_encoder = load_models()


def build_hybrid_rerank_retriever(files, k, w_bm25, w_vec):
    all_docs = []
    for file in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = file.name
        all_docs.extend(docs)
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    # 1. Sparse Retriever (BM25)
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k * 2

    # 2. Dense Retriever (Vector Search)
    vectorstore = Chroma.from_documents(chunks, embeddings)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k * 2})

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


def compute_ragas_scores(question, answer, contexts, llm, emb):
    eval_data = Dataset.from_dict({
        "question": [question],
        "answer": [answer],
        "contexts": [contexts]
    })
    evaluator_llm = LangchainLLMWrapper(llm)
    evaluator_emb = LangchainEmbeddingsWrapper(emb)
    result = evaluate(
        dataset=eval_data,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_emb
    )
    return result.to_pandas().iloc[0]


if uploaded_files:
    if "retriever" not in st.session_state or st.sidebar.button("Rebuild Index"):
        with st.spinner("Building Hybrid Index & Loading Cross-Encoder..."):
            st.session_state.retriever = build_hybrid_rerank_retriever(
                uploaded_files, top_k, bm25_weight, vector_weight
            )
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

            # RAGAS Evaluation
            if enable_ragas:
                with st.spinner("Calculating RAGAS Faithfulness & Answer Relevancy..."):
                    scores = compute_ragas_scores(
                        query, full_answer, context_texts, llm, embeddings)
                    col1, col2 = st.columns(2)
                    col1.metric("Faithfulness Score",
                                f"{scores['faithfulness']:.2f}")
                    col2.metric("Answer Relevancy",
                                f"{scores['answer_relevancy']:.2f}")
else:
    st.info("Upload one or more PDF files from the sidebar to initialize the Hybrid RAG pipeline.")
