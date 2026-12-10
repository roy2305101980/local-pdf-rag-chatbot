import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate

# Page Configuration
st.set_page_config(
    page_title="DocuMind AI • Local PDF RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for cleaner UI
st.markdown("""
<style>
    .stChatMessage {
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 10px;
    }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🧠 DocuMind AI — Local Multi-PDF Assistant")
st.caption("100% Offline RAG powered by Llama 3.2, HuggingFace & LangChain")

# Sidebar
with st.sidebar:
    st.header("📂 Document Center")
    uploaded_files = st.file_uploader(
        "Upload PDF files", type="pdf", accept_multiple_files=True
    )

    st.divider()
    st.subheader("⚙️ Model Settings")
    temperature = st.slider(
        "Temperature (Creativity)", min_value=0.0, max_value=1.0, value=0.3, step=0.1,
        help="Lower values give more factual answers strictly from the PDF."
    )
    chunk_k = st.slider(
        "Context Chunks (k)", min_value=2, max_value=6, value=4,
        help="Number of document sections retrieved per question."
    )

    if uploaded_files and "total_pages" in st.session_state:
        st.divider()
        st.subheader("📊 Knowledge Base Stats")
        col1, col2 = st.columns(2)
        col1.metric("Files", len(uploaded_files))
        col2.metric("Total Pages", st.session_state.total_pages)

    st.divider()
    col_clear, col_dl = st.columns(2)
    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col_dl:
        if st.session_state.get("messages"):
            chat_export = "\n\n".join(
                f"**{m['role'].upper()}:** {m['content']}" for m in st.session_state.messages
            )
            st.download_button(
                "💾 Export",
                data=chat_export,
                file_name="rag_chat_history.md",
                mime="text/markdown",
                use_container_width=True
            )

# Helper function to handle query generation


def generate_response(query_text):
    st.session_state.messages.append({"role": "user", "content": query_text})
    with st.chat_message("user"):
        st.markdown(query_text)

    with st.chat_message("assistant"):
        retrieved_docs = st.session_state.vector_store.similarity_search(
            query_text, k=chunk_k)
        context_text = "\n\n".join(
            f"[File: {d.metadata.get('source_file', 'Unknown')}, Page: {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
            for d in retrieved_docs
        )

        prompt = ChatPromptTemplate.from_template("""You are a precise research assistant. Answer the question based strictly on the provided context. If the answer is not in the context, say so clearly.

Context:
{context}

Question: {question}
Answer:""")

        llm = ChatOllama(model="llama3.2", temperature=temperature)
        chain = prompt | llm

        # Stream response live
        answer = st.write_stream(
            chunk.content for chunk in chain.stream({"context": context_text, "question": query_text})
        )

        # Extract unique source citations
        sources = []
        seen = set()
        for d in retrieved_docs:
            file_name = d.metadata.get("source_file", "Unknown")
            page_num = d.metadata.get("page", 0) + 1
            key = (file_name, page_num)
            if key not in seen:
                seen.add(key)
                sources.append({"file": file_name, "page": page_num})

        if sources:
            with st.expander("📚 View Source Citations"):
                for src in sources:
                    st.markdown(
                        f"- **{src['file']}** — Page **{src['page']}**")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })


# Main App Logic
if uploaded_files:
    current_files = sorted([f.name for f in uploaded_files])

    if "vector_store" not in st.session_state or st.session_state.get("file_names") != current_files:
        with st.spinner("Indexing PDFs into local vector store..."):
            all_docs = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source_file"] = uploaded_file.name
                all_docs.extend(docs)
                os.remove(tmp_path)

            texts = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200
            ).split_documents(all_docs)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2")
            st.session_state.vector_store = InMemoryVectorStore.from_documents(
                texts, embeddings)
            st.session_state.file_names = current_files
            st.session_state.total_pages = len(all_docs)
            st.session_state.messages = []
        st.rerun()

    # Quick Prompt Suggestions when chat is empty
    if not st.session_state.messages:
        st.markdown("#### ✨ Quick Prompts")
        q_col1, q_col2, q_col3 = st.columns(3)
        selected_prompt = None
        if q_col1.button("📝 Summarize the key points", use_container_width=True):
            selected_prompt = "Provide a clear, structured summary of the key points in these documents."
        if q_col2.button("🔬 Extract methodology & findings", use_container_width=True):
            selected_prompt = "What are the main methodologies, experiments, or findings discussed?"
        if q_col3.button("📌 List 5 important takeaways", use_container_width=True):
            selected_prompt = "List the 5 most important takeaways or facts from the text."

        if selected_prompt:
            generate_response(selected_prompt)
            st.rerun()

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📚 View Source Citations"):
                    for src in message["sources"]:
                        st.markdown(
                            f"- **{src['file']}** — Page **{src['page']}**")

    # Chat Input
    if query := st.chat_input("Ask anything about your PDFs..."):
        generate_response(query)
else:
    st.info("👈 Upload one or more PDF files from the **Document Center** on the left to start chatting.")
