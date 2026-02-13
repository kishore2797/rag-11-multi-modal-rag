#!/usr/bin/env python3
"""
RAG Tutorial 11 — Multi-Modal RAG
Minimal example: store text and image descriptions in one vector store; same embedding space
for text. (Full multi-modal uses CLIP for image embeddings — here we use text surrogates.)
Run: pip install -r requirements.txt && python example.py
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# Simulate mixed content: text chunks + descriptions of images/tables
ITEMS = [
    {"text": "RAG can use both text and images. CLIP embeds text and images in the same space.", "modality": "text"},
    {"text": "A chart showing revenue growth in Q3 2024.", "modality": "image"},
    {"text": "Table: Product A 100 units, Product B 200 units.", "modality": "table"},
]
TEXTS = [x["text"] for x in ITEMS]


def main():
    client = chromadb.Client(Settings(anonymized_telemetry=False))
    coll = client.get_or_create_collection("multimodal_example")
    coll.add(
        ids=[f"item_{i}" for i in range(len(ITEMS))],
        embeddings=model.encode(TEXTS).tolist(),
        documents=TEXTS,
        metadatas=[{"modality": x["modality"]} for x in ITEMS],
    )
    # Text query that targets "chart" content
    query = "Show me the revenue chart"
    results = coll.query(
        query_embeddings=model.encode([query]).tolist(),
        n_results=2,
        include=["documents", "metadatas"],
    )
    print("Query:", query)
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"  [{meta['modality']}] {doc}")
    print("\n→ Full multi-modal RAG uses CLIP to embed real images; here we use text descriptions.")


if __name__ == "__main__":
    main()
