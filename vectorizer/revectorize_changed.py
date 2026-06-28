# # vectorizer/revectorize_changed.py
# import os
# from .utils import (
#     iter_json_files,
#     load_index_tracker,
#     save_index_tracker,
#     load_json_file,
#     full_json_text,
#     sha256_text,
#     sanitize_metadata,
# )
# from .vectorize_all import create_clients, embed_text
# from .config import CHUNK_SIZE_CHARS, CHUNK_OVERLAP, VECTOR_ID_PREFIX

# # Toggle to True to print metadata sanitization debug info (noisy)
# DEBUG_SANITIZE = False

# def revectorize_changed():
#     collection = create_clients()
#     index_tracker = load_index_tracker()
#     changed = []
#     for file_path in iter_json_files():
#         try:
#             j = load_json_file(file_path)
#             text = full_json_text(j)
#             if not text or not text.strip():
#                 continue
#             h = sha256_text(text)
#             prev = index_tracker.get(file_path)
#             if not prev or prev.get("hash") != h:
#                 # delete previous doc_ids if exist
#                 if prev and prev.get("doc_ids"):
#                     try:
#                         collection.delete(ids=prev.get("doc_ids"))
#                     except Exception:
#                         pass
#                 # chunk and upsert
#                 chunks = []
#                 start = 0
#                 L = len(text)
#                 while start < L:
#                     end = min(start + CHUNK_SIZE_CHARS, L)
#                     chunks.append(text[start:end])
#                     if end == L:
#                         break
#                     start = end - CHUNK_OVERLAP
#                 new_ids = []
#                 for i, chunk in enumerate(chunks):
#                     doc_id = f"{VECTOR_ID_PREFIX}::{os.path.basename(file_path)}::chunk-{i}"
#                     emb = embed_text(chunk)
#                     metadata = {
#                         "crop": j.get("crop"),
#                         "disease_name": j.get("disease_name"),
#                         "file_name": os.path.basename(file_path),
#                         "path": file_path,
#                         "last_updated": j.get("metadata", {}).get("last_updated")
#                     }
#                     # sanitize metadata to remove None and convert complex values
#                     clean_meta = sanitize_metadata(metadata)
#                     if DEBUG_SANITIZE:
#                         # show what keys were removed (if any)
#                         removed = [k for k, v in metadata.items() if v is None]
#                         if removed:
#                             print(f"[sanitize] removed None keys from {file_path}: {removed}")
#                     collection.add(ids=[doc_id], embeddings=[emb], metadatas=[clean_meta], documents=[chunk])
#                     new_ids.append(doc_id)
#                 index_tracker[file_path] = {"hash": h, "doc_ids": new_ids, "last_upserted": __import__("datetime").datetime.utcnow().isoformat()+"Z"}
#                 changed.append(file_path)
#         except Exception as e:
#             print("Error processing", file_path, e)
#     if changed:
#         save_index_tracker(index_tracker)
#     print("Revectorize complete. Changed files:", len(changed))

# if __name__ == "__main__":
#     revectorize_changed()













# vectorizer/revectorize_changed.py
import os
import logging
from chromadb.config import Settings
from chromadb import PersistentClient

# import shared helpers
from .utils import iter_json_files, load_json_file, full_json_text, sha256_text, sanitize_metadata, generate_embeddings_batch, chunk_text_semantic, load_index_tracker, save_index_tracker
from .config import CHROMA_PERSIST_DIR, VECTOR_ID_PREFIX, EMBED_BATCH_SIZE

logging.basicConfig(level=logging.INFO)

def create_clients():
    """Create and return chroma collection (same helper as vectorize_all)."""
    chroma_client = PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(allow_reset=True))
    collection = chroma_client.get_or_create_collection(name="crop_disease_embeddings")
    return collection

def revectorize_changed():
    """Re-embed only those files whose hash changed since last run (safe add-then-delete strategy)."""
    collection = create_clients()
    index_tracker = load_index_tracker()
    changed = []
    # iterate dataset files
    for file_path in iter_json_files():
        try:
            j = load_json_file(file_path)  # load JSON
            text = full_json_text(j)  # canonical form
            if not text:
                continue
            h = sha256_text(text)  # compute hash
            prev = index_tracker.get(file_path)
            # if unchanged, skip
            if prev and prev.get("hash") == h:
                continue
            # create new chunks semantically
            chunks = chunk_text_semantic(text)
            if not chunks:
                continue
            new_ids = [f"{VECTOR_ID_PREFIX}::{os.path.basename(file_path)}::chunk-{i}" for i in range(len(chunks))]
            # generate embeddings in batches
            embeddings = generate_embeddings_batch(chunks, batch_size=EMBED_BATCH_SIZE)
            # add new chunks in batches
            batch_size = EMBED_BATCH_SIZE
            for i in range(0, len(chunks), batch_size):
                batch_ids = new_ids[i : i + batch_size]
                batch_embs = embeddings[i : i + batch_size]
                batch_docs = chunks[i : i + batch_size]
                for jdx, doc in enumerate(batch_docs):
                    meta = sanitize_metadata({
                        "crop": j.get("crop"),
                        "disease_name": j.get("disease_name"),
                        "file_name": os.path.basename(file_path),
                        "path": file_path,
                        "last_updated": j.get("metadata", {}).get("last_updated")
                    })
                    meta["chunk_index"] = i + jdx
                    collection.add(ids=[batch_ids[jdx]], embeddings=[batch_embs[jdx]], metadatas=[meta], documents=[doc])
            # only after successful adds, delete previous ids to avoid data loss on failures
            if prev and prev.get("doc_ids"):
                try:
                    collection.delete(ids=prev.get("doc_ids"))
                except Exception:
                    logging.exception("Failed deleting old ids for %s", file_path)
            # update index tracker for this file
            index_tracker[file_path] = {"hash": h, "doc_ids": new_ids, "last_upserted": __import__("datetime").datetime.utcnow().isoformat()+"Z"}
            changed.append(file_path)
        except Exception:
            logging.exception("Error processing %s", file_path)
    # persist tracker if changes happened
    if changed:
        save_index_tracker(index_tracker)
    logging.info("Revectorize complete. Changed files: %d", len(changed))

if __name__ == "__main__":
    revectorize_changed()
