import chromadb
from sentence_transformers import SentenceTransformer
import json
import os
import hashlib
from chromadb.config import Settings

# Configuration
CHROMA_PERSIST_DIR = "./chroma_store"
EMBEDDING_MODEL = "intfloat/e5-small-v2"
CROP_JSON_BASE = "./json_disease"

def generate_doc_id(file_path: str) -> str:
    """Generate SHA256 ID for a document"""
    return hashlib.sha256(file_path.encode()).hexdigest()

def chunk_text(text: str, max_length: int = 500) -> list:
    """Split long text into smaller chunks"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) > max_length:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = len(word)
        else:
            current_chunk.append(word)
            current_length += len(word) + 1
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def vectorize_all_disease_data():
    """Main vectorization function"""
    print("🚀 Starting vectorization process...")
    
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings())
    
    # Delete existing collection if it exists (to avoid duplicates)
    try:
        client.delete_collection(name="crop_disease_embeddings")
        print("🗑️ Deleted existing collection")
    except:
        pass
    
    # Create fresh collection
    collection = client.create_collection(
        name="crop_disease_embeddings",
        metadata={"description": "Disease recommendations and management"}
    )
    
    # Load embedding model
    print(f"📦 Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Process all JSON files
    total_chunks = 0
    total_files = 0
    
    for crop_folder in os.listdir(CROP_JSON_BASE):
        crop_path = os.path.join(CROP_JSON_BASE, crop_folder)
        
        if not os.path.isdir(crop_path):
            continue
        
        print(f"\n📁 Processing crop: {crop_folder}")
        
        for json_file in os.listdir(crop_path):
            if not json_file.endswith(".json"):
                continue
            
            file_path = os.path.join(crop_path, json_file)
            
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                # Extract disease name
                disease_name = data.get("disease_name", json_file.replace(".json", ""))
                
                # Create searchable text from JSON
                text_parts = [
                    f"Disease: {disease_name}",
                    f"Crop: {crop_folder}",
                ]
                
                # Add symptoms
                if "symptoms" in data:
                    symptoms = data["symptoms"]
                    if isinstance(symptoms, list):
                        text_parts.append(f"Symptoms: {', '.join(symptoms)}")
                    elif isinstance(symptoms, dict):
                        for key, val in symptoms.items():
                            if isinstance(val, list):
                                text_parts.append(f"{key}: {', '.join(val)}")
                            else:
                                text_parts.append(f"{key}: {val}")
                
                # Add management strategies
                if "management" in data:
                    mgmt = data["management"]
                    for strategy_type in ["chemical_control", "biological_control", "cultural_management"]:
                        if strategy_type in mgmt:
                            items = mgmt[strategy_type]
                            if isinstance(items, list):
                                for item in items:
                                    if isinstance(item, dict):
                                        text_parts.append(json.dumps(item))
                                    else:
                                        text_parts.append(str(item))
                
                # Add prevention steps
                if "prevention" in data:
                    prevention = data["prevention"]
                    if isinstance(prevention, list):
                        text_parts.append(f"Prevention: {', '.join(prevention)}")
                
                # Combine all text
                full_text = " | ".join(text_parts)
                
                # Chunk the text
                chunks = chunk_text(full_text, max_length=500)
                
                # Generate embeddings and add to ChromaDB
                for idx, chunk in enumerate(chunks):
                    chunk_id = f"{generate_doc_id(file_path)}_{idx}"
                    embedding = model.encode(chunk).tolist()
                    
                    collection.add(
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{
                            "file": json_file,
                            "crop": crop_folder,
                            "disease": disease_name,
                            "chunk_index": idx,
                            "source_path": file_path
                        }],
                        ids=[chunk_id]
                    )
                    
                    total_chunks += 1
                
                total_files += 1
                print(f"  ✅ {json_file}: {len(chunks)} chunks")
                
            except Exception as e:
                print(f"  ❌ Error processing {json_file}: {e}")
                continue
    
    print(f"\n🎉 Vectorization complete!")
    print(f"   📊 Files processed: {total_files}")
    print(f"   📄 Total chunks: {total_chunks}")
    print(f"   💾 Collection count: {collection.count()}")

if __name__ == "__main__":
    vectorize_all_disease_data()