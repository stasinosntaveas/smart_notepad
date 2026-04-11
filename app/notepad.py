import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import chunk_text
from .storage import (
    load_notes, save_note,
    load_chunks, save_chunks,
    load_embeddings, save_embeddings
)
from .semantic_embeddings import SemanticEmbedder
from .vector_index import VectorIndex


class SmartNotepad:
    def __init__(self):
        # Load data
        self.notes = load_notes()
        self.chunk_objs = load_chunks()
        self.chunks = [c["text"] for c in self.chunk_objs]

        try:
            self.embeddings = load_embeddings()
        except:
            self.embeddings = None

        # Models
        self.semantic = SemanticEmbedder()
        self.tfidf = TfidfVectorizer()

        # Build TF-IDF
        if self.chunks:
            self.tfidf_matrix = self.tfidf.fit_transform(self.chunks)
        else:
            self.tfidf_matrix = None

        # FAISS index
        self.vector_index = None
        if self.embeddings is not None:
            dim = self.embeddings.shape[1]
            self.vector_index = VectorIndex(dim)
            self.vector_index.add(self.embeddings)

    # -------------------------

    def add_note(self, text):
        note_id = len(self.notes)

        # 1. Save note
        note = {"note_id": note_id, "text": text}
        save_note(note)
        self.notes.append(note)

        # 2. Chunk
        chunks = chunk_text(text)

        start_idx = len(self.chunk_objs)
        new_chunk_objs = []

        for i, chunk in enumerate(chunks):
            obj = {
                "chunk_id": start_idx + i,
                "note_id": note_id,
                "text": chunk
            }
            new_chunk_objs.append(obj)

        save_chunks(new_chunk_objs)

        self.chunk_objs.extend(new_chunk_objs)
        self.chunks.extend([c["text"] for c in new_chunk_objs])

        # 3. Embeddings
        new_embeddings = self.semantic.encode(chunks)
        save_embeddings(new_embeddings)

        if self.embeddings is not None:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        else:
            self.embeddings = new_embeddings

        # 4. Update FAISS
        if self.vector_index is None:
            dim = new_embeddings.shape[1]
            self.vector_index = VectorIndex(dim)

        self.vector_index.add(new_embeddings)

        # 5. Rebuild TF-IDF
        self.tfidf_matrix = self.tfidf.fit_transform(self.chunks)

    # -------------------------

    def search(self, query, k=3):
        if not self.chunks:
            return []

        # --- TF-IDF ---
        q_tfidf = self.tfidf.transform([query])
        tfidf_scores = cosine_similarity(q_tfidf, self.tfidf_matrix)[0]

        # --- Semantic via FAISS ---
        q_sem = self.semantic.encode([query])

        idxs_sem, dists = self.vector_index.search(q_sem, k=len(self.chunks))

        sem_scores = np.zeros(len(self.chunks))
        for idx, dist in zip(idxs_sem, dists):
            sem_scores[idx] = 1 / (1 + dist)

        # --- Hybrid ---
        alpha = 0.5
        scores = alpha * sem_scores + (1 - alpha) * tfidf_scores

        idxs = np.argsort(scores)[::-1]

        # --- Return FULL notes ---
        results = []
        seen_notes = set()

        for i in idxs:
            note_id = self.chunk_objs[i]["note_id"]

            if note_id in seen_notes:
                continue

            seen_notes.add(note_id)

            full_note = self.notes[note_id]["text"]
            results.append((scores[i], full_note))

            if len(results) >= k:
                break

        return results

    # -------------------------

    def reset(self):
        for f in ["data/notes.json", "data/chunks.json", "data/embeddings.npy", "data/faiss.index"]:
            if os.path.exists(f):
                os.remove(f)

        self.notes = []
        self.chunk_objs = []
        self.chunks = []
        self.embeddings = None
        self.vector_index = None
