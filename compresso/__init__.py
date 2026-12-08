"""
Compresso — Minimal Finite Covering (MFC) dataset pruning.

Public API (numpy + torch only; heavier pieces load lazily):

    from compresso import select_coreset, budget_to_num_examples
    result = select_coreset(embeddings, budget=100_000)   # → SelectionResult
    result.indices                                        # rows to keep

    # HuggingFace datasets (pip install "compresso[hf,text]")
    from compresso import prune_dataset
    pruned, report, indices = prune_dataset(ds, keep_fraction=0.25, text_columns="text")

The Streamlit UI (main.py) and REST API (api.py) are optional extras and are
never imported from here.
"""

from .selection import (
    SelectionResult,
    budget_to_num_examples,
    compute_mfc,
    compute_mfc_fixed_k,
    pairwise_dists,
    select_by_budget,
    select_coreset,
)

__version__ = "0.2.0"

__all__ = [
    "SelectionResult",
    "budget_to_num_examples",
    "compute_mfc",
    "compute_mfc_fixed_k",
    "dataset_texts",
    "embed_texts",
    "pairwise_dists",
    "prune_dataset",
    "save_pruned",
    "select_by_budget",
    "select_coreset",
]

_LAZY = {
    "embed_texts": ".embed",
    "prune_dataset": ".hf",
    "save_pruned": ".hf",
    "dataset_texts": ".hf",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module 'compresso' has no attribute {name!r}")
