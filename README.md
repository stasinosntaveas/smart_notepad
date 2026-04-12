# Smart Notepad

A lightweight search engine for personal notes that combines keyword-based search and semantic understanding.

This project demonstrates how modern search systems work by integrating:
- TF-IDF (keyword relevance)
- Sentence embeddings (semantic similarity)
- FAISS (fast vector search)

---

## Features

- Add and store notes persistently
- Hybrid search (keyword + semantic)
- Fast similarity search using FAISS
- Automatic text chunking
- Incremental indexing (no full rebuild required)
- Local storage (no external database)

---

## How It Works

1. Notes are stored in `data/notes.json`
2. Each note is split into chunks
3. Chunks are:
   - stored in `data/chunks.json`
   - converted into embeddings
4. Embeddings are:
   - saved in `data/embeddings.npy`
   - indexed using FAISS
5. Search combines:
   - TF-IDF (exact keyword match)
   - Semantic similarity (meaning)

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/smart-notepad.git
cd smart-notepad

pip install -r requirements.txt
```

