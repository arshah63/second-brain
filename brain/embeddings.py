"""Fast, local semantic embeddings for Second Brain.

The production/default model is all-MiniLM-L6-v2. It is intentionally kept
small and stable for a personal knowledge base: fast local inference, 384-D
normalized vectors, and no custom remote model code.
"""
import os

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
_model = None
_model_name = None

def get_model_name() -> str:
    return os.environ.get("BRAIN_EMBEDDING_MODEL", MODEL_NAME)

def get_embedding_dim() -> int:
    return EMBEDDING_DIM

def _get_local_model():
    global _model, _model_name
    name = get_model_name()
    if _model is None or _model_name != name:
        from sentence_transformers import SentenceTransformer
        try:
            # Use the downloaded copy without contacting Hugging Face: faster
            # startup, and it works offline.
            _model = SentenceTransformer(name, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(name)  # first run: download once
        _model_name = name
    return _model

def embed(text: str) -> list[float]:
    return embed_batch([text])[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed many texts in one model call. Batching is dramatically faster
    than one-by-one encoding when (re)indexing large vaults."""
    if not texts:
        return []
    model = _get_local_model()
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                           batch_size=32, show_progress_bar=False)
    # encode() normally returns a numpy array, but tolerate list-of-lists
    # backends too (dimension check must happen before tolist()).
    actual = int(vectors.shape[-1]) if hasattr(vectors, "shape") else len(vectors[0])
    if actual != EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding model '{get_model_name()}' returned {actual} dimensions; "
            f"Second Brain requires {EMBEDDING_DIM}. Use all-MiniLM-L6-v2."
        )
    return vectors.tolist() if hasattr(vectors, "tolist") else [list(map(float, v)) for v in vectors]
