# # chroma_connector.py

# from chromadb import PersistentClient
# from transformers import AutoModel, AutoTokenizer
# import numpy as np

# class ChromaConnector:
#     def __init__(self, persist_dir, collection_name, embedding_model):
#         self.client = PersistentClient(path=persist_dir)
#         self.collection = self.client.get_collection(collection_name)

#         # Load embedding model
#         self.tokenizer = AutoTokenizer.from_pretrained(embedding_model)
#         self.model = AutoModel.from_pretrained(embedding_model)

#     def embed(self, text: str):
#         tokens = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
#         with torch.no_grad():
#             emb = self.model(**tokens).pooler_output[0].numpy()
#         return emb.tolist()

#     def query(self, text: str, top_k: int = 4):
#         q_emb = self.embed(text)

#         results = self.collection.query(
#             query_embeddings=[q_emb],
#             n_results=top_k
#         )

#         # Flatten lists
#         return {
#             "documents": results["documents"][0],
#             "metadatas": results["metadatas"][0],
#             "distances": results["distances"][0],
#         }




# chroma_connector.py

from chromadb import PersistentClient
from transformers import AutoModel, AutoTokenizer
import torch
import numpy as np

class ChromaConnector:
    def __init__(self, persist_dir, collection_name, embedding_model):
        try:
            # Try loading Chroma normally
            self.client = PersistentClient(path=persist_dir)
            self.collection = self.client.get_collection(collection_name)

            # Load embedding model
            self.tokenizer = AutoTokenizer.from_pretrained(embedding_model)
            self.model = AutoModel.from_pretrained(embedding_model)

            print("Vector DB loaded successfully.")

        except Exception as e:
            # Fallback mode: No Vector DB
            print("Vector DB disabled:", e)

            self.client = None
            self.collection = None
            self.tokenizer = None
            self.model = None


    def embed(self, text: str):
        tokens = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            emb = self.model(**tokens).pooler_output[0].numpy()
        return emb.tolist()

    def query(self, text: str, top_k: int = 4):
        q_emb = self.embed(text)

        results = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k
        )

        # Flatten lists
        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }