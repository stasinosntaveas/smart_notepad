import json
import os
import numpy as np

DATA_DIR = "data"
NOTES_PATH = os.path.join(DATA_DIR, "notes.json")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
EMBED_PATH = os.path.join(DATA_DIR, "embeddings.npy")


def _ensure():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    if not os.path.exists(NOTES_PATH):
        with open(NOTES_PATH, "w") as f:
            json.dump([], f)

    if not os.path.exists(CHUNKS_PATH):
        with open(CHUNKS_PATH, "w") as f:
            json.dump([], f)


# -------- NOTES --------

def load_notes():
    _ensure()
    with open(NOTES_PATH, "r") as f:
        return json.load(f)


def save_note(note):
    notes = load_notes()
    notes.append(note)
    with open(NOTES_PATH, "w") as f:
        json.dump(notes, f, indent=2)


# -------- CHUNKS --------

def load_chunks():
    _ensure()
    with open(CHUNKS_PATH, "r") as f:
        return json.load(f)


def save_chunks(new_chunks):
    chunks = load_chunks()
    chunks.extend(new_chunks)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(chunks, f, indent=2)


# -------- EMBEDDINGS --------

def load_embeddings():
    return np.load(EMBED_PATH)


def save_embeddings(new_embeddings):
    if os.path.exists(EMBED_PATH):
        old = np.load(EMBED_PATH)
        combined = np.vstack([old, new_embeddings])
    else:
        combined = new_embeddings

    np.save(EMBED_PATH, combined)

