"""Algorithm 1: Hybrid PPR + Semantic Similarity Subgraph Pruning (Eqs. 2-5)."""

from typing import Dict, List, Set, Tuple
import networkx as nx


def ns_prune_subgraph(
    graph: nx.DiGraph,
    seed_personalization: Dict[str, float],
    dense_sim: Dict[str, float],
    alpha: float = 0.25,
    lam: float = 0.60,
    max_hops: int = 3,
    token_budget: int = 1024,
    max_iter: int = 20,
    delta_min: float = 0.05,
) -> Tuple[nx.DiGraph, List[str], int]:
    """
    Runs relation-weighted Personalized PageRank, fuses scores with dense
    similarity, and prunes to a minimal connected subgraph under token_budget.
    """
    if not seed_personalization or graph.number_of_nodes() == 0:
        return nx.DiGraph(), [], 0

    ppr = nx.pagerank(
        graph,
        alpha=1.0 - alpha,
        personalization=seed_personalization,
        weight="weight",
        max_iter=max_iter,
    )
    max_p = max(ppr.values()) if ppr else 1.0
    relevance = {
        v: lam * (ppr.get(v, 0.0) / max_p) + (1.0 - lam) * max(0.0, dense_sim.get(v, 0.0))
        for v in graph.nodes()
    }

    # Gather h-hop candidate ball around seeds
    candidates: Set[str] = set(seed_personalization.keys())
    frontier: Set[str] = set(seed_personalization.keys())
    for _ in range(max_hops):
        nxt: Set[str] = set()
        for u in frontier:
            if u in graph:
                nxt.update(graph.successors(u))
                nxt.update(graph.predecessors(u))
        candidates.update(nxt)
        frontier = nxt

    ranked = sorted(
        [v for v in candidates if relevance.get(v, 0.0) >= delta_min or v in seed_personalization],
        key=lambda v: relevance.get(v, 0.0),
        reverse=True,
    )

    selected: List[str] = []
    used_tokens = 0
    for node in ranked:
        est_tok = max(8, len(str(node).split()) * 2 + 4)
        if used_tokens + est_tok > token_budget and selected:
            break
        selected.append(node)
        used_tokens += est_tok

    sub = graph.subgraph(selected).copy()
    triples = [
        f"({u}, {d.get('relation', 'related_to')}, {v})"
        for u, v, d in sub.edges(data=True)
    ]
    return sub, triples, used_tokens
