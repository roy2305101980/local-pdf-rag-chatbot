# DocuMind AI — Local Multi-PDF RAG Chatbot

A privacy-first, offline Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **Ollama (`llama3.2`)**, **HuggingFace Embeddings**, and **Streamlit**. Upload multiple PDF documents and ask questions with exact file and page-level source citations.

## Features
- **Local & Offline:** Runs locally via Ollama with zero external API costs.
- **Multi-PDF Support:** Query across multiple research papers, lecture slides, or reports simultaneously.
- **Live Streaming & Citations:** Real-time token streaming with exact source filenames and page numbers.
- **Customizable & Exportable:** Adjustable temperature, context chunks (`k`), and one-click Markdown chat export.

## Setup & Installation
1. Install [Ollama](https://ollama.com) and pull the model:
   ```bash
   ollama pull llama3.2