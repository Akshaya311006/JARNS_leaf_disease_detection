import os
import json
import hashlib
import chromadb
from sentence_transformers import SentenceTransformer

# ===========================
# CONFIG
# ===========================
BASE_DIR = "E:/streamrag/json_disease"
CHROMA_PATH = "E:/streamrag/chroma_store"
COLLECTION_NAME = "crop_disease_embeddings"
MODEL_NAME = "intfloat/e5-small-v2"

CHUNK_SIZE = 3000  # max characters per chunk


# ===========================
# SHA-256 FOR UNIQUE CHUNK IDs
# ===========================
def sha256_hash(text: str):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ===========================
# STREAMING JSON → SMALL TEXT CHUNKS (NO MEMORY EXPLOSION)
# ===========================
def json_to_text_chunks(data, prefix="", chunk_size=CHUNK_SIZE):
    """
    Convert JSON into small text chunks WITHOUT building a giant string.
    Each leaf becomes "path.to.key: value"
    """
    if isinstance(data, dict):
        for key, value in data.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            yield from json_to_text_chunks(value, new_prefix, chunk_size)

    elif isinstance(data, list):
        for i, item in enumerate(data):
            new_prefix = f"{prefix}[{i}]"
            yield from json_to_text_chunks(item, new_prefix, chunk_size)

    else:
        text = f"{prefix}: {str(data)}"
        # split long leaf text safely
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]


# ===========================
# LOAD MODEL
# ===========================
print("[INFO] Loading embedding model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)


# ===========================
# CONNECT TO CHROMA
# ===========================
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print("\n[INFO] Connected to Chroma:", CHROMA_PATH)
print("[INFO] Collection:", COLLECTION_NAME)
print("[INFO] Existing documents:", collection.count())


# ===========================
# VECTORIZE A SINGLE JSON FILE (Memory Safe)
# ===========================
def vectorize_json(file_path, crop_name):
    print(f"\n[INFO] Processing file: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        raw_json = json.load(f)

    disease_name = raw_json.get("disease_name", "unknown_disease")

    # Generate safe chunks
    chunks = list(json_to_text_chunks(raw_json, prefix=disease_name))
    print(f"[INFO] Total chunks: {len(chunks)}")

    if not chunks:
        print("[SKIPPED] No chunks generated.")
        return

    # Encode chunks in small batches (8)
    embeddings = model.encode(chunks, batch_size=8).tolist()

    # Prepare IDs + metadata
    ids = []
    metas = []
    for i, chunk in enumerate(chunks):
        cid = sha256_hash(chunk)
        ids.append(cid)
        metas.append({
            "source_file": os.path.basename(file_path),
            "crop": crop_name,
            "disease": disease_name,
            "chunk_index": i
        })

    # Dedup: check existing IDs
    existing = set(collection.get(ids=ids).get("ids") or [])

    new_ids, new_docs, new_embeds, new_metas = [], [], [], []
    for i, cid in enumerate(ids):
        if cid not in existing:
            new_ids.append(cid)
            new_docs.append(chunks[i])
            new_embeds.append(embeddings[i])
            new_metas.append(metas[i])

    if new_ids:
        collection.add(
            documents=new_docs,
            embeddings=new_embeds,
            metadatas=new_metas,
            ids=new_ids
        )
        print(f"[✔] Added {len(new_ids)} new chunks")
    else:
        print("[SKIPPED] All chunks already exist")


# ===========================
# PROCESS ALL CROP FOLDERS
# ===========================
print("\n[INFO] Scanning directory:", BASE_DIR)

for crop_folder in os.listdir(BASE_DIR):
    crop_path = os.path.join(BASE_DIR, crop_folder)

    if not os.path.isdir(crop_path):
        continue

    print(f"\n=== Processing Crop: {crop_folder} ===")

    for file in os.listdir(crop_path):
        if file.endswith(".json"):
            file_path = os.path.join(crop_path, file)
            vectorize_json(file_path, crop_folder)


# ===========================
# DONE
# ===========================
print("\n====================================")
print("[INFO] Vectorization Completed!")
print("[INFO] Final document count:", collection.count())
print("====================================")
