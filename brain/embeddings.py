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
        _model = SentenceTransformer(name)
        _model_name = name
    return _model

def embed(text: str) -> list[float]:
    model = _get_local_model()
    vector = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
    actual = int(vector.shape[-1])
    if actual != EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding model '{get_model_name()}' returned {actual} dimensions; "
            f"Second Brain requires {EMBEDDING_DIM}. Use all-MiniLM-L6-v2."
        )
    return vector.tolist()
