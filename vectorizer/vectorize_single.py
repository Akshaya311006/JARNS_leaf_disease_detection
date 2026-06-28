# # vectorizer/vectorize_single.py
# import argparse
# import os
# from chromadb.config import Settings
# from chromadb import PersistentClient
# from .utils import sanitize_metadata  
# from .config import CHROMA_PERSIST_DIR, VECTOR_ID_PREFIX, CHUNK_SIZE_CHARS, CHUNK_OVERLAP
# from .utils import load_json_file, full_json_text, chunk_text, sha256_text, load_index_tracker, save_index_tracker, generate_embedding

# def create_clients():
#     chroma_client = PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(allow_reset=True))
#     collection = chroma_client.get_or_create_collection(name="crop_disease_embeddings")
#     return collection

# def embed_text(text: str):
#     return generate_embedding(text)

# def upsert_file(collection, file_path):
#     j = load_json_file(file_path)
#     json_text = full_json_text(j)
#     if not json_text.strip():
#         print("No text to embed for", file_path)
#         return
#     index_tracker = load_index_tracker()
#     prev = index_tracker.get(file_path)
#     if prev:
#         try:
#             collection.delete(ids=prev.get("doc_ids", []))
#         except Exception:
#             pass
#     chunks = chunk_text(json_text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP)
#     ids = []
#     metadata = {
#         "crop": j.get("crop"),
#         "disease_name": j.get("disease_name"),
#         "file_name": os.path.basename(file_path),
#         "path": file_path,
#         "last_updated": j.get("metadata", {}).get("last_updated")
#     }
#     for i, chunk in enumerate(chunks):
#         doc_id = f"{VECTOR_ID_PREFIX}::{os.path.basename(file_path)}::chunk-{i}"
#         emb = embed_text(chunk)
        

#         chunk_meta = sanitize_metadata(metadata)
#         chunk_meta["chunk_index"] = i
#         collection.add(ids=[doc_id], embeddings=[emb], metadatas=[chunk_meta], documents=[chunk])

#         ids.append(doc_id)
#     index_tracker[file_path] = {
#         "hash": sha256_text(json_text),
#         "doc_ids": ids,
#         "last_upserted": __import__("datetime").datetime.utcnow().isoformat() + "Z"
#     }
#     save_index_tracker(index_tracker)
#     print("Upserted", file_path, "chunks:", len(ids))

# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--file", required=True, help="Path to the JSON file to vectorize")
#     args = p.parse_args()
#     collection = create_clients()
#     upsert_file(collection, args.file)
















# vectorizer/vectorize_single.py
import argparse  # parse CLI arguments
import os
import logging
from chromadb.config import Settings
from chromadb import PersistentClient

from .utils import load_json_file, full_json_text, sha256_text, chunk_text_semantic, sanitize_metadata, load_index_tracker, save_index_tracker, generate_embeddings_batch
from .config import CHROMA_PERSIST_DIR, VECTOR_ID_PREFIX, EMBED_BATCH_SIZE

logging.basicConfig(level=logging.INFO)

def create_clients():
    """Create chroma persistent client and get collection."""
    chroma_client = PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(allow_reset=True))
    collection = chroma_client.get_or_create_collection(name="crop_disease_embeddings")
    return collection

def upsert_file(collection, file_path):
    """Upsert a single file using safe add-first-then-delete strategy and update index tracker."""
    j = load_json_file(file_path)
    json_text = full_json_text(j)
    if not json_text:
        logging.info("No text to embed for %s", file_path)
        return
    index_tracker = load_index_tracker()
    prev = index_tracker.get(file_path)
    # create chunks semantically
    chunks = chunk_text_semantic(json_text)
    ids = [f"{VECTOR_ID_PREFIX}::{os.path.basename(file_path)}::chunk-{i}" for i in range(len(chunks))]
    # batch embeddings
    embeddings = generate_embeddings_batch(chunks, batch_size=EMBED_BATCH_SIZE)
    # add new chunks in batches
    batch_size = EMBED_BATCH_SIZE
    for i in range(0, len(chunks), batch_size):
        batch_ids = ids[i : i + batch_size]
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
    # after successful adds, delete previous
    if prev and prev.get("doc_ids"):
        try:
            collection.delete(ids=prev.get("doc_ids"))
        except Exception:
            logging.exception("Failed to delete previous ids for %s", file_path)
    # record tracker info
    index_tracker[file_path] = {"hash": sha256_text(json_text), "doc_ids": ids, "last_upserted": __import__("datetime").datetime.utcnow().isoformat()+"Z"}
    save_index_tracker(index_tracker)
    logging.info("Upserted %s chunks: %d", file_path, len(ids))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True, help="Path to the JSON file to vectorize")
    args = p.parse_args()
    coll = create_clients()
    upsert_file(coll, args.file)

