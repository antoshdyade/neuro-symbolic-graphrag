# Neuro-Symbolic GraphRAG (NS-GraphRAG)

> **Neuro-Symbolic GraphRAG: Mitigating Multi-Hop Hallucinations in Domain-Specific Question Answering via Subgraph Pruning and Entailment Verification**

## Authors
- **Antosh Madappa Dyade** (Corresponding Author) — *Assistant Professor, Shri Vithal Education & Research Institute, Pandharpur, MH, India* (antosh@dyade.in)
- **Maheshwari Antosh Dyade** — *Assistant Professor, Shri Vithal Education & Research Institute, Pandharpur, MH, India* (maheshwari@dyade.in)
- **Krishna Antosh Dyade** — *Student, Karnataka Government School, Aurad, KA, India* (krishna@dyade.in)

## Overview
**NS-GraphRAG** mitigates multi-hop hallucinations in domain-specific Question Answering using quantized open-weights 7B–9B LLMs on a single consumer or Colab GPU (16–24 GB VRAM). It combines:

1. **Dual-Store Multilingual Indexing** (`src/ns_graphrag/kg_index.py`): Typed Knowledge Graph + FAISS dense index (`BAAI/bge-m3`) with Unicode NFKC Devanagari normalization for Hindi/Marathi IndicQA.
2. **Hybrid PPR–Semantic Subgraph Pruning (NS-Prune)** (`src/ns_graphrag/ns_prune.py`): Relation-weighted Personalized PageRank fused with cosine similarity and greedy bridge retention under a strict token budget $B$.
3. **Lightweight NLI Entailment Verification Loop** (`src/ns_graphrag/nli_verifier.py`): DeBERTa-v3 cross-encoder enforcing dual entailment/contradiction thresholds $(\tau_e, \tau_c)$ with bounded evidence-conditioned rewriting.
4. **SCIE Evaluation Suite** (`run_experiments.py` & `src/ns_graphrag/metrics.py`): 5-seed evaluation across PubMedQA, MedMCQA, LegalBench, and IndicQA with Wilcoxon signed-rank tests, Holm–Bonferroni correction, Cohen's $d$, and Fleiss' $\kappa$.

## Repository Structure
```text
neuro-symbolic-graphrag/
├── README.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── .gitignore
├── run_experiments.py
├── live_lab_gradio.py
└── src/
    └── ns_graphrag/
        ├── __init__.py
        ├── kg_index.py
        ├── ns_prune.py
        ├── nli_verifier.py
        └── metrics.py
```

## Quick Start (Google Colab T4/L4 GPU)
```bash
git clone https://github.com/antoshdyade/neuro-symbolic-graphrag.git
cd neuro-symbolic-graphrag
pip install -r requirements.txt

# Run 5-seed evaluation
python run_experiments.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset pubmedqa \
  --seeds "42, 123, 456, 789, 2025" \
  --out ns_graphrag_results.json

# Launch interactive Live Lab UI (Gradio)
python live_lab_gradio.py
```

## Re-Importing Results into the Manuscript
Upload `ns_graphrag_results.json` inside the **Benchmarks** tab of the NS-GraphRAG Manuscript Studio to automatically refresh Tables 5–8, Figures 3–4, and regenerate the submission-ready `.DOCX`.

## Citation
```bibtex
@article{dyade2026nsgraphrag,
  title   = {Neuro-Symbolic GraphRAG: Mitigating Multi-Hop Hallucinations in Domain-Specific Question Answering via Subgraph Pruning and Entailment Verification},
  author  = {Antosh Madappa Dyade, Maheshwari Antosh Dyade, Krishna Antosh Dyade},
  year    = {2026},
  note    = {Manuscript prepared for Knowledge-Based Systems / Expert Systems with Applications / IEEE Access},
  url     = {https://github.com/antoshdyade/neuro-symbolic-graphrag}
}
```

## License
Released under the MIT License. See `LICENSE` for details.
