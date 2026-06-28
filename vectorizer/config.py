# # vectorizer/config.py
# import os
# from dotenv import load_dotenv
# load_dotenv()

# BASE_DIR = os.getenv("CROP_JSON_DIR", "./crop_diseases")
# CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
# EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")
# VECTOR_ID_PREFIX = os.getenv("VECTOR_ID_PREFIX", "cd")
# INDEX_TRACKER = os.getenv("INDEX_TRACKER", "./vectorizer/embedding_index.json")
# CHUNK_SIZE_CHARS = int(os.getenv("CHUNK_SIZE_CHARS", "3000"))  # chunk text roughly by chars
# CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))


# vectorizer/config.py
import os  # read environment variables and path operations
from dotenv import load_dotenv  # load .env file if present

load_dotenv()  # load environment variables from .env into os.environ

# base directory where crop JSON files live (default ./crop_diseases)
BASE_DIR = os.getenv("CROP_JSON_DIR", "./json_disease")

# directory where Chroma persistent DB should be stored (default ./chroma_store)
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")

# embedding model id (can be swapped via env var)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")

# prefix for vector document ids (helps avoid collisions across projects)
VECTOR_ID_PREFIX = os.getenv("VECTOR_ID_PREFIX", "cd")

# location of the small JSON index tracker that stores file -> hash/doc_ids
INDEX_TRACKER = os.getenv("INDEX_TRACKER", "./vectorizer/embedding_index.json")

# desired target chunk size in characters (approximate)
CHUNK_SIZE_CHARS = int(os.getenv("CHUNK_SIZE_CHARS", "3000"))

# desired overlap between chunks to preserve context
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))

# how many texts to embed per batch (tune for memory / GPU/CPU)
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

# Safety: validate directories on import and ensure parent exists for index file
os.makedirs(os.path.dirname(INDEX_TRACKER) or ".", exist_ok=True)  # ensure index dir exists
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)  # ensure chroma persistence dir exists

# Optional: allow debug toggles via env
DEBUG_SANITIZE = os.getenv("DEBUG_SANITIZE", "false").lower() in ("1", "true", "yes")
