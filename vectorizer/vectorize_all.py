# # vectorizer/vectorize_all.py
# import os
# from tqdm import tqdm
# from chromadb.config import Settings
# from chromadb import PersistentClient
# from .utils import sanitize_metadata  

# from .config import BASE_DIR, CHROMA_PERSIST_DIR, VECTOR_ID_PREFIX, CHUNK_SIZE_CHARS, CHUNK_OVERLAP
# from .utils import iter_json_files, load_json_file, full_json_text, chunk_text, sha256_text, load_index_tracker, save_index_tracker, generate_embedding

# def create_clients():
#     """
#     Create and return a Chroma collection using the PersistentClient (new Chroma API).
#     """
#     # PersistentClient stores DB at CHROMA_PERSIST_DIR
#     chroma_client = PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(allow_reset=True))
#     collection = chroma_client.get_or_create_collection(name="crop_disease_embeddings")
#     return collection

# def embed_text(text: str):
#     """
#     Local embedding wrapper (uses vectorizer.utils.generate_embedding)
#     """
#     return generate_embedding(text)

# def upsert_chunks(collection, file_path, json_text, metadata, index_tracker):
#     chunks = chunk_text(json_text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP)
#     ids = []
#     for i, chunk in enumerate(chunks):
#         base_name = os.path.basename(file_path)
#         doc_id = f"{VECTOR_ID_PREFIX}::{base_name}::chunk-{i}"
#         embedding = embed_text(chunk)
#         # Add chunk-level metadata but keep path so original JSON is authoritative
        
        
#         chunk_metadata = sanitize_metadata(metadata)
#         chunk_metadata["chunk_index"] = i
#         collection.add(ids=[doc_id], embeddings=[embedding], metadatas=[chunk_metadata], documents=[chunk])

#         ids.append(doc_id)
#     index_tracker[file_path] = {
#         "hash": sha256_text(json_text),
#         "doc_ids": ids,
#         "last_upserted": __import__("datetime").datetime.utcnow().isoformat() + "Z"
#     }

# def vectorize_all():
#     collection = create_clients()
#     index_tracker = load_index_tracker()
#     for file_path in tqdm(list(iter_json_files()), desc="Vectorizing JSON files (full JSON)"):
#         try:
#             j = load_json_file(file_path)
#             json_text = full_json_text(j)
#             if not json_text.strip():
#                 print("Skipping (empty JSON):", file_path)
#                 continue
#             text_hash = sha256_text(json_text)
#             prev = index_tracker.get(file_path)
#             if prev and prev.get("hash") == text_hash:
#                 # unchanged, skip
#                 continue
#             metadata = {
#                 "crop": j.get("crop"),
#                 "disease_name": j.get("disease_name"),
#                 "file_name": os.path.basename(file_path),
#                 "path": file_path,
#                 "last_updated": j.get("metadata", {}).get("last_updated")
#             }
#             # If previous doc_ids exist, attempt to delete them first
#             if prev and prev.get("doc_ids"):
#                 try:
#                     collection.delete(ids=prev.get("doc_ids"))
#                 except Exception:
#                     pass
#             upsert_chunks(collection, file_path, json_text, metadata, index_tracker)
#         except Exception as e:
#             print("Error vectorizing", file_path, e)
#     save_index_tracker(index_tracker)
#     print("Done.")

# if __name__ == "__main__":
#     vectorize_all()







# vectorizer/vectorize_all.py
import os  # for os.path and file ops
from tqdm import tqdm  # progress bar for long runs
import logging  # logging
from chromadb.config import Settings  # Chromadb settings class
from chromadb import PersistentClient  # Chroma persistent client

# import helpers from utils + config constants
from vectorizer.utils import (
    sanitize_metadata,
    iter_json_files,
    load_json_file,
    full_json_text,
    chunk_text_semantic,
    sha256_text,
    load_index_tracker,
    save_index_tracker,
    generate_embeddings_batch
)

from vectorizer.config import CHROMA_PERSIST_DIR, VECTOR_ID_PREFIX, EMBED_BATCH_SIZE

# configure basic logging
logging.basicConfig(level=logging.INFO)

def create_clients():
    """Create and return a Chroma collection backed by PersistentClient on CHROMA_PERSIST_DIR."""
    chroma_client = PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(allow_reset=True))
    collection = chroma_client.get_or_create_collection(name="crop_disease_embeddings")
    return collection

def upsert_file(collection, file_path, index_tracker):
    """Vectorize a single file (full JSON) and upsert chunks in batches safely.

    Strategy:
    - Build textual chunks with semantic chunker
    - Generate IDs for new chunks (stable deterministic naming)
    - Batch-embed chunks for speed
    - Add new chunks first, then delete previous doc_ids on success
    - Update index_tracker with new hash/doc_ids
    """
    # load JSON file content
    j = load_json_file(file_path)
    # create canonical text for hashing and embedding (compact sorted JSON)
    json_text = full_json_text(j)
    # create metadata dict used for chunk-level metadata
    metadata = {
        "crop": j.get("crop"),
        "disease_name": j.get("disease_name"),
        "file_name": os.path.basename(file_path),
        "path": file_path,
        "last_updated": j.get("metadata", {}).get("last_updated")
    }
    # create chunks using sentence-aware chunker (returns list of strings)
    chunks = chunk_text_semantic(json_text)
    if not chunks:
        logging.info("No chunks for file %s (empty after chunking)", file_path)
        return
    # generate stable doc ids (doc id pattern remains deterministic per chunk index)
    new_ids = [f"{VECTOR_ID_PREFIX}::{os.path.basename(file_path)}::chunk-{i}" for i in range(len(chunks))]
    # generate embeddings in batches for all chunks
    embeddings = generate_embeddings_batch(chunks, batch_size=EMBED_BATCH_SIZE)
    # add in batches to Chroma (avoid huge single add)
    batch_size = EMBED_BATCH_SIZE
    for i in range(0, len(chunks), batch_size):
        batch_ids = new_ids[i : i + batch_size]
        batch_embs = embeddings[i : i + batch_size]
        batch_docs = chunks[i : i + batch_size]
        # sanitize metadata per-chunk and attach chunk_index
        for jdx, doc in enumerate(batch_docs):
            cm = sanitize_metadata(metadata)
            cm["chunk_index"] = i + jdx
            # add to collection (safe: we add new entries before deleting old ids)
            collection.add(ids=[batch_ids[jdx]], embeddings=[batch_embs[jdx]], metadatas=[cm], documents=[doc])
    # if all adds succeeded, now delete old doc_ids to reclaim space
    prev = index_tracker.get(file_path)
    if prev and prev.get("doc_ids"):
        try:
            collection.delete(ids=prev.get("doc_ids"))
        except Exception:
            logging.exception("Failed to delete previous doc_ids for %s; continuing", file_path)
    # update index tracker with new hash and ids
    index_tracker[file_path] = {
        "hash": sha256_text(json_text),
        "doc_ids": new_ids,
        "last_upserted": __import__("datetime").datetime.utcnow().isoformat() + "Z"
    }

def vectorize_all():
    """Walk dataset and upsert files that changed (skip unchanged)."""
    collection = create_clients()
    index_tracker = load_index_tracker()
    # iterate files with progress bar
    for file_path in tqdm(list(iter_json_files()), desc="Vectorizing JSON files (full JSON)"):
        try:
            j = load_json_file(file_path)
            json_text = full_json_text(j)
            if not json_text:
                logging.info("Skipping empty JSON: %s", file_path)
                continue
            text_hash = sha256_text(json_text)
            prev = index_tracker.get(file_path)
            # skip if unchanged
            if prev and prev.get("hash") == text_hash:
                continue
            # upsert chunks for this file
            upsert_file(collection, file_path, index_tracker)
        except Exception:
            logging.exception("Error vectorizing %s", file_path)
    # save index tracker when done
    save_index_tracker(index_tracker)
    logging.info("Vectorize_all done.")

print("USING CHROMA PERSIST PATH:", CHROMA_PERSIST_DIR)

if __name__ == "__main__":
    vectorize_all()
