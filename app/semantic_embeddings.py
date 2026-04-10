import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def fit_transform(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)

    def transform(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0]
