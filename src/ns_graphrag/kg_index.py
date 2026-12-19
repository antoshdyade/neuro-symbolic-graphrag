"""Dual-store Knowledge Graph + Dense Vector Index (Eq. 1)."""

import unicodedata
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np


def normalize_text(text: str) -> str:
    """Unicode NFKC normalization supporting English, Hindi, and Marathi."""
    return unicodedata.normalize("NFKC", text).strip()


class DualStoreIndex:
    """Stores typed triples (u, r, v) alongside normalized dense entity embeddings."""

    def __init__(self, embedder_name: str = "BAAI/bge-m3"):
        self.graph = nx.DiGraph()
        self.entity_texts: Dict[str, str] = {}
        self.provenance: Dict[Tuple[str, str], str] = {}
        self.embedder_name = embedder_name
        self._model = None
        self._index = None
        self._entity_ids: List[str] = []

    def add_triple(self, head: str, relation: str, tail: str, weight: float = 1.0, source_snippet: str = ""):
        h, r, t = normalize_text(head), normalize_text(relation), normalize_text(tail)
        self.graph.add_edge(h, t, relation=r, weight=weight)
        self.entity_texts.setdefault(h, h)
        self.entity_texts.setdefault(t, t)
        if source_snippet:
            self.provenance[(h, t)] = normalize_text(source_snippet)

    def build_dense_index(self):
        """Builds an inner-product FAISS index over entity embeddings."""
        import faiss
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.embedder_name)
        self._entity_ids = list(self.entity_texts.keys())
        vectors = self._model.encode(
            [self.entity_texts[e] for e in self._entity_ids],
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def search_seeds(self, query: str, top_k: int = 5) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Returns temperature-scaled personalization dict S_0 and all dense similarities."""
        if self._model is None or self._index is None:
            raise RuntimeError("Call build_dense_index() before search_seeds().")
        q_vec = self._model.encode([normalize_text(query)], normalize_embeddings=True).astype(np.float32)
        sims, idxs = self._index.search(q_vec, len(self._entity_ids))
        dense_sim = {self._entity_ids[i]: float(s) for s, i in zip(sims[0], idxs[0])}
        top_items = sorted(dense_sim.items(), key=lambda x: x[1], reverse=True)[:top_k]
        tau_s = 0.2
        exps = {k: float(np.exp(v / tau_s)) for k, v in top_items}
        denom = sum(exps.values()) or 1.0
        seed_personalization = {k: v / denom for k, v in exps.items()}
        return seed_personalization, dense_sim
