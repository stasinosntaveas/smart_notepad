# Smart RAG Notepad

![Python](https://img.shields.io/badge/python-3.10+-blue)
![FAISS](https://img.shields.io/badge/vector%20search-FAISS-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![OpenAI](https://img.shields.io/badge/LLM-OpenAI-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

A local hybrid Retrieval-Augmented Generation (RAG) system that lets you store notes, retrieve them using TF-IDF and semantic embeddings, and generate grounded answers with citations using an LLM.

---

## Features

- Add and persist notes locally
- Hybrid search (TF-IDF + semantic similarity)
- FAISS vector database for fast retrieval
- LLM-powered question answering (RAG pipeline)
- Source citations for transparency
- Streamlit web UI + CLI interface
- Persistent storage (JSON + NumPy + FAISS index)

---

## How it works

1. Notes are split into chunks
2. Each chunk is embedded using SentenceTransformers
3. Embeddings are stored in FAISS for similarity search
4. TF-IDF is used for keyword-based retrieval
5. Hybrid scoring combines semantic + lexical relevance
6. Top results are sent to an LLM
7. The LLM generates a grounded response using retrieved context
8. Citations are returned alongside the answer

---

## Architecture

User Query → Hybrid Retriever (FAISS + TF-IDF) → Top-K Relevant Notes → LLM (OpenAI GPT) → Answer + Citations

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Setup
You must set your OpenAI API key before running the project.
### Windows (PowerShell)
```bash
$env:OPENAI_API_KEY="your-api-key"
```
### macOS / Linux
```bash
export OPENAI_API_KEY="your-api-key"
```

---

## Run CLI version
```bash
python main.py
```

---

## Run Streamlit UI
```bash
streamlit run streamlit_app.py
```

---

## Tech Stack
- Python
- FAISS (vector search)
- SentenceTransformers (embeddings)
- Scikit-learn (TF-IDF)
- OpenAI GPT (generation)
- Streamlit (UI)
- NumPy (vector operations)

