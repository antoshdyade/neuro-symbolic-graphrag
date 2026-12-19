"""Algorithm 2: Lightweight DeBERTa-v3 NLI Entailment Gate & Rewrite Loop (Eqs. 6-8)."""

import re
from typing import Callable, Dict, List, Tuple


def split_atomic_claims(answer: str) -> List[str]:
    """Splits a generated answer into atomic factual sentence claims."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", answer) if len(s.strip()) > 10]
    return parts if parts else ([answer.strip()] if answer.strip() else [])


def verify_and_gate_claims(
    draft_answer: str,
    evidence_triples: List[str],
    nli_scorer: Callable[[str, str], Dict[str, float]],
    rewrite_fn: Callable[[str, List[str], List[str]], str] | None = None,
    tau_entail: float = 0.65,
    tau_contradict: float = 0.25,
    max_retries: int = 2,
) -> Tuple[str, List[Dict], float]:
    """
    Verifies each atomic claim against linearized triples using an NLI model.
    nli_scorer(premise, hypothesis) must return {'entailment': p, 'contradiction': p}.
    """
    answer = draft_answer
    audit_log: List[Dict] = []
    premise_pool = evidence_triples[:8] if evidence_triples else [""]

    for _attempt in range(max_retries + 1):
        claims = split_atomic_claims(answer)
        unsupported: List[str] = []
        audit_log = []

        for claim in claims:
            best_ent, max_cont = 0.0, 0.0
            for premise in premise_pool:
                scores = nli_scorer(premise, claim)
                best_ent = max(best_ent, scores.get("entailment", 0.0))
                max_cont = max(max_cont, scores.get("contradiction", 0.0))
            accepted = (best_ent >= tau_entail) and (max_cont <= tau_contradict)
            audit_log.append({
                "claim": claim,
                "p_entail": round(best_ent, 4),
                "p_contradict": round(max_cont, 4),
                "status": "PASS" if accepted else "REJECT",
            })
            if not accepted:
                unsupported.append(claim)

        if not unsupported or rewrite_fn is None or _attempt == max_retries:
            break
        answer = rewrite_fn(answer, evidence_triples, unsupported)

    # Final symbolic drop if claims still fail entailment after K_max retries
    kept = [entry["claim"] for entry in audit_log if entry["status"] == "PASS"]
    fact_score = len(kept) / max(1, len(audit_log))
    final_answer = " ".join(kept) if kept else "Insufficient verified evidence in retrieved subgraph."
    return final_answer, audit_log, fact_score
