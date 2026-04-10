import numpy as np


def cosine_similarity(matrix, vector):
    matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    vector = vector / (np.linalg.norm(vector) + 1e-10)
    return np.dot(matrix, vector)


def get_top_k(scores, k=5):
    return np.argsort(scores)[::-1][:k]
