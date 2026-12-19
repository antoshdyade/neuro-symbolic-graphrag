"""Standalone Gradio Live Lab for HuggingFace Spaces or Google Colab."""

import gradio as gr
from src.ns_graphrag import DualStoreIndex, ns_prune_subgraph, verify_and_gate_claims


def build_demo_graph():
    idx = DualStoreIndex()
    idx.add_triple("Warfarin", "metabolized_by", "CYP2C9 Enzyme", 1.0)
    idx.add_triple("Fluconazole", "strongly_inhibits", "CYP2C9 Enzyme", 1.0)
    idx.add_triple("CYP2C9 Enzyme", "elevates", "INR Level", 0.95)
    idx.add_triple("INR Level", "increases", "Hemorrhage Risk", 0.95)
    idx.add_triple("INR Level", "requires", "25-50% Dose Reduction", 0.9)
    idx.add_triple("Warfarin", "prescribed_to", "Patient Hub", 0.25)
    idx.add_triple("Patient Hub", "attends", "Outpatient Clinic", 0.2)
    return idx


INDEX = build_demo_graph()


def run_lab(query: str, alpha: float, lam: float, budget: int):
    seed_p = {"Warfarin": 0.5, "Fluconazole": 0.5}
    dense_sim = {
        "Warfarin": 0.94,
        "Fluconazole": 0.91,
        "CYP2C9 Enzyme": 0.65,
        "INR Level": 0.78,
        "Hemorrhage Risk": 0.62,
        "25-50% Dose Reduction": 0.59,
        "Patient Hub": 0.48,
        "Outpatient Clinic": 0.3,
    }
    _, triples, tok = ns_prune_subgraph(INDEX.graph, seed_p, dense_sim, alpha=alpha, lam=lam, token_budget=budget)
    return f"Query: {query}\nUsed Tokens: {tok}/{budget}\n\nPruned Evidence Subgraph G*:\n" + "\n".join(triples)


demo = gr.Interface(
    fn=run_lab,
    inputs=[
        gr.Textbox(value="Can warfarin be combined with fluconazole without INR monitoring?", label="Multi-Hop Query"),
        gr.Slider(0.1, 0.5, value=0.25, step=0.05, label="PPR Damping (alpha)"),
        gr.Slider(0.0, 1.0, value=0.60, step=0.05, label="Hybrid Fusion Weight (lambda)"),
        gr.Slider(32, 200, value=96, step=8, label="Subgraph Token Budget (B)"),
    ],
    outputs=gr.Textbox(lines=10, label="NS-Prune Output"),
    title="Neuro-Symbolic GraphRAG Live Lab",
    description="By Antosh Madappa Dyade, Maheshwari Antosh Dyade, Krishna Antosh Dyade",
)

if __name__ == "__main__":
    demo.launch(share=True)
