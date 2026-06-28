import os
import json
import hashlib
import requests
import feedparser
import chromadb
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from io import BytesIO
from sentence_transformers import SentenceTransformer

# =====================================================
# CONFIG
# =====================================================

RSS_FEEDS = {
    "rice": "https://icar-crri.in/feed/",
    "wheat": "https://iiwbr.org.in/feed/",
}

CHROMA_PATH = "E:/streamrag/chroma_store"
COLLECTION_NAME = "crop_disease_embeddings"
MODEL_NAME = "intfloat/e5-small-v2"

CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300
STATE_FILE = "rss_state.json"


# =====================================================
# UTILS: SHA-256 + STREAMING CHUNKING
# =====================================================

def sha256_hash(text: str):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -----------------------------------------------------
# STREAMED HTML TEXT EXTRACTION (NO FULL STRING)
# -----------------------------------------------------
def extract_html_text_stream(html_str: str):
    soup = BeautifulSoup(html_str, "lxml")

    # Clean noise
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Yield small text fragments
    for piece in soup.stripped_strings:
        yield piece


# -----------------------------------------------------
# STREAMED CHUNK BUILDER (Sliding Window)
# -----------------------------------------------------
def stream_chunks_from_html(html_str: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    buffer = ""

    for piece in extract_html_text_stream(html_str):
        buffer += piece + "\n"

        if len(buffer) >= chunk_size:
            yield buffer[:chunk_size]
            buffer = buffer[chunk_size - overlap:]

    if buffer.strip():
        yield buffer


# -----------------------------------------------------
# PDF EXTRACTION (safe)
# -----------------------------------------------------
def extract_pdf_text_stream(pdf_bytes: bytes, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    reader = PdfReader(BytesIO(pdf_bytes))
    buffer = ""

    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except:
            text = ""

        buffer += text + "\n"

        while len(buffer) >= chunk_size:
            yield buffer[:chunk_size]
            buffer = buffer[chunk_size - overlap:]

    if buffer.strip():
        yield buffer


# =====================================================
# LOAD MODEL + CHROMA
# =====================================================

print("[INFO] Loading embedding model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print("\n[INFO] Connected to Chroma:", CHROMA_PATH)
print("[INFO] Collection:", COLLECTION_NAME)
print("[INFO] Current documents:", collection.count())


# =====================================================
# STATE MANAGEMENT
# =====================================================

def load_state():
    if not os.path.exists(STATE_FILE):
        return {"processed_urls": {}}
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# =====================================================
# PROCESS A SINGLE URL
# =====================================================

def process_entry(url, crop, title="", published=""):
    print(f"\n[INFO] Fetching: {url}")

    try:
        resp = requests.get(url, timeout=30)
    except Exception as e:
        print(f"[ERROR] Failed to fetch: {e}")
        return

    ctype = resp.headers.get("Content-Type", "").lower()

    # Streamed chunk extraction depending on format
    if "pdf" in ctype:
        print("[INFO] Detected PDF")
        chunk_generator = extract_pdf_text_stream(resp.content)

    elif "html" in ctype or "text" in ctype:
        print("[INFO] Streaming HTML Content")
        chunk_generator = stream_chunks_from_html(resp.text)

    else:
        print("[WARN] Unsupported content-type:", ctype)
        return

    # Collect streamed chunks (small memory footprint)
    chunks = [c for c in chunk_generator if c.strip()]
    if not chunks:
        print("[WARN] Empty after extraction")
        return

    print(f"[INFO] Generated {len(chunks)} chunks")

    # Encode in small batches
    embeds = model.encode(chunks, batch_size=8).tolist()

    ids, metas = [], []

    for i, chunk in enumerate(chunks):
        cid = sha256_hash(chunk)
        ids.append(cid)
        metas.append({
            "crop": crop,
            "source_url": url,
            "title": title,
            "published": published,
            "chunk_index": i
        })

    # Dedup
    existing = set(collection.get(ids=ids).get("ids") or [])

    new_ids, new_docs, new_embeds, new_metas = [], [], [], []

    for i, cid in enumerate(ids):
        if cid not in existing:
            new_ids.append(cid)
            new_docs.append(chunks[i])
            new_embeds.append(embeds[i])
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
        print("[INFO] No new chunks (all duplicates)")


# =====================================================
# MAIN RSS UPDATER
# =====================================================

def run_rss_update():
    print("\n[INFO] Starting RSS update...")
    state = load_state()

    if "processed_urls" not in state:
        state["processed_urls"] = {}

    total_new = 0

    for crop, feed_url in RSS_FEEDS.items():
        print(f"\n==============================")
        print(f"[INFO] Checking feed for: {crop}")
        print("==============================")

        parsed = feedparser.parse(feed_url)

        if crop not in state["processed_urls"]:
            state["processed_urls"][crop] = []

        for entry in parsed.entries:
            link = entry.get("link", "").strip()
            title = entry.get("title", "")
            published = entry.get("published", "")

            if not link:
                continue

            if link in state["processed_urls"][crop]:
                print(f"[SKIP] {link}")
                continue

            print(f"[NEW] {link}")

            # Process and store
            process_entry(link, crop, title, published)

            # Remember URL
            state["processed_urls"][crop].append(link)
            total_new += 1

    save_state(state)

    print("\n[INFO] RSS update completed!")
    print("[INFO] New items added:", total_new)
    print("[INFO] Total documents in Chroma:", collection.count())


# =====================================================
# ENTRYPOINT
# =====================================================

if __name__ == "__main__":
    run_rss_update()
