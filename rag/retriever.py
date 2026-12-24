import os
import yaml
import logging
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder

logger = logging.getLogger(__name__)


class FinancialRetriever:
    def __init__(self, config_path: str = "configs/rag_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        device = os.getenv(
            "EMBEDDING_DEVICE", self.config["embeddings"].get("device", "cpu")
        )
        self.embedder = SentenceTransformer(
            self.config["embeddings"]["model_name"],
            device=device,
        )

        self.reranker = None
        if self.config["retrieval"].get("rerank", False):
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        client = chromadb.PersistentClient(
            path=self.config["chroma"]["persist_directory"],
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_or_create_collection(
            name=self.config["chroma"]["collection_name"],
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        top_k = top_k or self.config["retrieval"]["top_k"]
        query_embedding = self.embedder.encode(query).tolist()

        fetch_k = top_k * 3 if self.reranker else top_k

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(fetch_k, self.collection.count()),
            where=filters,
            include=["documents", "metadatas", "distances"],
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        threshold = self.config["retrieval"]["score_threshold"]
        candidates = [
            {
                "content": doc,
                "metadata": meta,
                "score": 1 - dist,
            }
            for doc, meta, dist in zip(documents, metadatas, distances)
            if (1 - dist) >= threshold
        ]

        if self.reranker and candidates:
            pairs = [[query, c["content"]] for c in candidates]
            rerank_scores = self.reranker.predict(pairs)
            for i, score in enumerate(rerank_scores):
                candidates[i]["rerank_score"] = float(score)
            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        return candidates[:top_k]

    def get_collection_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": self.collection.count(),
            "collection_name": self.config["chroma"]["collection_name"],
        }
