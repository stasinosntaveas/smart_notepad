from .chunking import chunk_text
from .embeddings import Embedder
from .semantic_embeddings import SemanticEmbedder
from .search import cosine_similarity, get_top_k


class SmartNotepad:
    def __init__(self, mode="tfidf"):
        self.chunks = []
        self.metadata = []
        self.embeddings = None

        self.mode = mode

        self.tfidf = Embedder()
        self.semantic = SemanticEmbedder()

    def set_mode(self, mode):
        if mode not in ["tfidf", "semantic"]:
            raise ValueError("mode must be 'tfidf' or 'semantic'")
        self.mode = mode
        self._rebuild()

    def add_note(self, note_id, text):
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            self.chunks.append(chunk)
            self.metadata.append({
                "note_id": note_id,
                "chunk_id": i
            })

        self._rebuild()

    def _rebuild(self):
        if not self.chunks:
            return

        if self.mode == "tfidf":
            self.embeddings = self.tfidf.fit_transform(self.chunks)
        else:
            self.embeddings = self.semantic.fit_transform(self.chunks)

    def search(self, query, k=5):
        if self.embeddings is None:
            return []

        if self.mode == "tfidf":
            q_vec = self.tfidf.embed_query(query)
        else:
            q_vec = self.semantic.embed_query(query)

        scores = cosine_similarity(self.embeddings, q_vec)
        idxs = get_top_k(scores, k=k)

        results = []
        for i in idxs:
            results.append({
                "text": self.chunks[i],
                "score": float(scores[i]),
                "meta": self.metadata[i],
                "mode": self.mode
            })

        return results
