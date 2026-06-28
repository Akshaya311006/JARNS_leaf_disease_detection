# # vectorizer/utils.py
# import json
# import os
# import hashlib
# from typing import List, Optional, Iterable, Union

# from .config import BASE_DIR, INDEX_TRACKER



# #import json
# from typing import Any, Dict

# def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Remove keys with None values and convert dict/list values to JSON strings.
#     Ensure values are bool/int/float/str only (Chroma metadata requirement).
#     """
#     out: Dict[str, Any] = {}
#     for k, v in (meta or {}).items():
#         if v is None:
#             # skip None values entirely (or set to "" if you prefer)
#             continue
#         # for complex objects, store as JSON string
#         if isinstance(v, (dict, list)):
#             try:
#                 out[k] = json.dumps(v, ensure_ascii=False)
#             except Exception:
#                 out[k] = str(v)
#             continue
#         # for primitive types, coerce bool/int/float/str
#         if isinstance(v, (bool, int, float, str)):
#             out[k] = v
#         else:
#             # fallback to string representation
#             out[k] = str(v)
#     return out


# # ---------------- existing helpers ----------------
# def sha256_text(s: str) -> str:
#     return hashlib.sha256(s.encode("utf-8")).hexdigest()

# def load_json_file(path: str) -> dict:
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)

# def save_json_file(path: str, obj):
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(obj, f, ensure_ascii=False, indent=2)

# def iter_json_files(base_dir: str = BASE_DIR):
#     for crop in os.listdir(base_dir):
#         crop_path = os.path.join(base_dir, crop)
#         if not os.path.isdir(crop_path):
#             continue
#         for fname in os.listdir(crop_path):
#             if fname.endswith(".json"):
#                 yield os.path.join(crop_path, fname)

# def full_json_text(json_data: dict) -> str:
#     """
#     Return the complete JSON file as a pretty-printed string for embedding.
#     This ensures the entire curated JSON content (cures, triggers, RSS, metadata)
#     is present in the vector store.
#     """
#     return json.dumps(json_data, ensure_ascii=False, indent=2)

# def chunk_text(text: str, size: int, overlap: int) -> List[str]:
#     if not text:
#         return []
#     chunks = []
#     start = 0
#     length = len(text)
#     while start < length:
#         end = min(start + size, length)
#         chunk = text[start:end]
#         chunks.append(chunk)
#         if end == length:
#             break
#         start = end - overlap
#     return chunks

# # simple index tracker for file -> last_hash, doc_ids
# def load_index_tracker(path: str = INDEX_TRACKER) -> dict:
#     if os.path.exists(path):
#         with open(path, "r", encoding="utf-8") as f:
#             return json.load(f)
#     return {}

# def save_index_tracker(idx: dict, path: str = INDEX_TRACKER):
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(idx, f, ensure_ascii=False, indent=2)



# # ---------------- metadata sanitizer (Chroma-safe) ----------------
# import json
# from typing import Any, Dict

# def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Remove keys with None values and convert dict/list values to JSON strings.
#     Ensure values are only bool/int/float/str types (Chroma requirement).
#     """
#     if not meta:
#         return {}
#     cleaned: Dict[str, Any] = {}
#     for key, val in meta.items():
#         if val is None:
#             # skip None values entirely
#             continue
#         # convert dict or list to JSON string
#         if isinstance(val, (dict, list)):
#             try:
#                 cleaned[key] = json.dumps(val, ensure_ascii=False)
#             except Exception:
#                 cleaned[key] = str(val)
#             continue
#         # allow only primitive types
#         if isinstance(val, (bool, int, float, str)):
#             cleaned[key] = val
#         else:
#             # fallback: convert to string
#             cleaned[key] = str(val)
#     return cleaned
# # -------------------------------------------------------------------


# # ---------------- local embedding implementation ----------------
# # Uses intfloat/e5-small-v2 via sentence-transformers (runs locally, offline)
# try:
#     from sentence_transformers import SentenceTransformer
#     import numpy as np
# except Exception as e:
#     # If imports fail, give a clear error when generate_embedding is called
#     SentenceTransformer = None
#     np = None
#     _import_error = e
# else:
#     _import_error = None

# # load the model once
# _EMBED_MODEL_NAME = "intfloat/e5-small-v2"
# _embedding_model: Optional[SentenceTransformer] = None

# def _ensure_embedding_model():
#     global _embedding_model, _import_error
#     if _import_error:
#         raise RuntimeError(
#             "Missing dependency for local embeddings. Run: pip install sentence-transformers torch\n"
#             f"Import error: {_import_error}"
#         )
#     if _embedding_model is None:
#         # instantiate model (will download first-time)
#         _embedding_model = SentenceTransformer(_EMBED_MODEL_NAME)

# def generate_embedding(text: str) -> List[float]:
#     """
#     Generate a single embedding (Python list) for `text` using intfloat/e5-small-v2.
#     Returns an empty list for empty input.
#     """
#     if not text:
#         return []
#     _ensure_embedding_model()
#     emb = _embedding_model.encode(text, convert_to_numpy=True, show_progress_bar=False)
#     # numpy -> native python list for JSON/Chroma compatibility
#     return emb.astype(float).tolist()

# def generate_embeddings_batch(texts: Iterable[str], batch_size: int = 64) -> List[List[float]]:
#     """
#     Encode a list/iterable of texts in batches. Returns list of embeddings (lists).
#     Use this when you have many chunks to speed up processing.
#     """
#     texts = list(texts)
#     if not texts:
#         return []
#     _ensure_embedding_model()
#     embeddings = []
#     # the SentenceTransformer encode supports batching internally, but we chunk externally for memory control
#     for i in range(0, len(texts), batch_size):
#         batch = texts[i : i + batch_size]
#         embs = _embedding_model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
#         for e in embs:
#             embeddings.append(e.astype(float).tolist())
#     return embeddings

# # ---------------- fallback / compatibility helpers ----------------
# def embed_text_safe(text: str) -> List[float]:
#     """
#     Compatibility wrapper other modules can call. Internally uses generate_embedding.
#     """
#     return generate_embedding(text)





# vectorizer/utils.py
import json  # for JSON load/dump operations
import os  # filesystem ops
import hashlib  # sha256 hashing
from typing import List, Iterable, Dict, Any  # typing hints
import logging  # logging for debug/info
import re  # regex for sentence splitting

# import configuration constants (EMBEDDING_MODEL, directories, etc.)
from .config import BASE_DIR, INDEX_TRACKER, EMBEDDING_MODEL, CHUNK_SIZE_CHARS, CHUNK_OVERLAP, EMBED_BATCH_SIZE, DEBUG_SANITIZE

# try to import sentence_transformers; provide graceful error if unavailable
try:
    from sentence_transformers import SentenceTransformer  # local embedding model
    import numpy as np
except Exception as e:
    SentenceTransformer = None  # mark as unavailable
    np = None
    _import_error = e  # capture import error to show later
else:
    _import_error = None  # no import error

# --------------------- low-level file + index helpers ---------------------
def load_json_file(path: str) -> dict:
    """Open and parse a JSON file and return the object."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json_file(path: str, obj: Any) -> None:
    """Save a Python object as pretty JSON at the given path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def sha256_text(s: str) -> str:
    """Return a hex SHA256 digest for an input string (deterministic)."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def iter_json_files(base_dir: str = BASE_DIR):
    """Yield all JSON file paths under base_dir/<crop>/*.json (same behavior as original)."""
    if not os.path.exists(base_dir):
        return  # nothing to iterate if base dir missing
    for crop in os.listdir(base_dir):
        crop_path = os.path.join(base_dir, crop)
        if not os.path.isdir(crop_path):
            continue
        for fname in os.listdir(crop_path):
            if fname.endswith(".json"):
                yield os.path.join(crop_path, fname)

def full_json_text(json_data: dict) -> str:
    """Convert JSON dict into a normalized compact string used for hashing and embedding."""
    # Use separators to keep stable JSON layout (avoid trivial whitespace-only diffs)
    return json.dumps(json_data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

# --------------------- index tracker (atomic-ish) ---------------------
def load_index_tracker(path: str = INDEX_TRACKER) -> dict:
    """Load the small JSON file that maps file_path -> {hash, doc_ids, last_upserted}."""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except Exception:
                logging.exception("Index tracker corrupted; returning empty index.")
                return {}
    return {}

def save_index_tracker(idx: dict, path: str = INDEX_TRACKER) -> None:
    """Save index tracker to disk (overwrites)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)

# --------------------- metadata sanitizer (Chroma-safe) ---------------------
def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert arbitrary metadata values into Chroma-safe primitives:
    - Keep str/int/float/bool as-is
    - Convert dict/list/complex types to compact JSON string
    - Drop None values entirely
    """
    if not meta:
        return {}
    cleaned: Dict[str, Any] = {}
    for key, val in meta.items():
        if val is None:  # drop None values
            continue
        if isinstance(val, (str, bool, int, float)):  # allowed primitives
            cleaned[key] = val
            continue
        # for dict/list/etc, convert to compact JSON string
        try:
            cleaned[key] = json.dumps(val, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        except Exception:
            cleaned[key] = str(val)
    if DEBUG_SANITIZE:
        # if debugging, log keys that were removed or converted
        removed = [k for k, v in meta.items() if v is None]
        if removed:
            logging.debug("sanitize_metadata removed keys: %s", removed)
    return cleaned

# --------------------- sentence-aware chunker ---------------------
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?。！？])\s+')  # split on sentence end punctuation + whitespace

def sentence_split(text: str) -> List[str]:
    """Split text into sentences using a simple regex (works for many languages)."""
    if not text:
        return []
    return _SENTENCE_SPLIT_RE.split(text)

def chunk_text_semantic(text: str, size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Create chunks with approximate target size `size` using sentence boundaries and `overlap`.
    This helps keep semantic units intact compared to raw character slicing.
    """
    if not text:
        return []
    sentences = sentence_split(text)
    chunks: List[str] = []
    current = []
    current_len = 0
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        s_len = len(s)
        # if adding this sentence would exceed size and current not empty, flush current chunk
        if current and current_len + s_len > size:
            chunks.append(" ".join(current))
            # start new chunk with overlap from last few sentences
            if overlap > 0:
                # try to keep last sentences totaling approx overlap as the start
                acc = []
                acc_len = 0
                # iterate backwards collecting sentences until ~overlap
                for part in reversed(current):
                    acc.insert(0, part)
                    acc_len += len(part)
                    if acc_len >= overlap:
                        break
                current = acc.copy()
                current_len = sum(len(x) for x in current) + len(current) - 1 if current else 0
            else:
                current = []
                current_len = 0
        # Append current sentence
        current.append(s)
        current_len += s_len + 1  # add 1 for space
    # append any residual chunk
    if current:
        chunks.append(" ".join(current))
    # fallback: if no sentences produced or a chunk is still larger than size, fall back to character chunking
    final_chunks = []
    for c in chunks:
        if len(c) <= size:
            final_chunks.append(c)
        else:
            # char fallback with overlap
            start = 0
            L = len(c)
            while start < L:
                end = min(start + size, L)
                final_chunks.append(c[start:end])
                if end == L:
                    break
                start = end - overlap
    return final_chunks

# --------------------- embedding helpers (batched, config-driven) ---------------------
_EMBED_MODEL = None  # cached model instance

def _ensure_embedding_model():
    """Ensure the SentenceTransformer model is loaded; raise informative error if missing."""
    global _EMBED_MODEL, _import_error
    if _import_error:
        raise RuntimeError(
            "Missing dependencies for embeddings. Install: pip install sentence-transformers torch\n"
            f"Original import error: {_import_error}"
        )
    if _EMBED_MODEL is None:
        # instantiate model using EMBEDDING_MODEL from config
        _EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL)

def generate_embedding(text: str) -> List[float]:
    """Single-text embedding via model (returns Python list of floats)."""
    if not text:
        return []
    _ensure_embedding_model()
    arr = _EMBED_MODEL.encode(text, convert_to_numpy=True, show_progress_bar=False)  # numpy array
    return arr.astype(float).tolist()

def generate_embeddings_batch(texts: Iterable[str], batch_size: int = EMBED_BATCH_SIZE) -> List[List[float]]:
    """
    Batch encode an iterable of texts, returning list of embeddings (as lists).
    This reduces overhead compared to per-chunk encode calls.
    """
    texts = list(texts)
    if not texts:
        return []
    _ensure_embedding_model()
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embs = _EMBED_MODEL.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        for e in embs:
            embeddings.append(e.astype(float).tolist())
    return embeddings

