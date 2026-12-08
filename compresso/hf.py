"""
compresso.hf — prune a HuggingFace `datasets.Dataset` with MFC.

Requires the `hf` and `text` extras:  pip install "compresso[hf,text]"

    from datasets import load_dataset
    from compresso import prune_dataset

    ds = load_dataset("allenai/wildguardmix", "wildguardtrain", split="train")
    pruned, report, indices = prune_dataset(ds, budget=20_000, text_columns="prompt",
                                   stratify_column="prompt_harm_label")
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence, Union

import numpy as np

from .embed import DEFAULT_MODEL, embed_texts, rows_to_texts
from .selection import SelectionResult, log_terminal, select_coreset


def dataset_texts(dataset, text_columns: Union[str, Sequence[str]],
                  batch_size: int = 50_000) -> list:
    """Read the text to embed from `dataset`, batch by batch (memory-friendly)."""
    if isinstance(text_columns, str):
        text_columns = [text_columns]
    missing = [c for c in text_columns if c not in dataset.column_names]
    if missing:
        raise ValueError(f"Columns {missing} not in dataset; available: {dataset.column_names}")
    view = dataset.select_columns(list(text_columns))
    texts = []
    for lo in range(0, len(view), batch_size):
        batch = view[lo:lo + batch_size]
        texts.extend(rows_to_texts(batch, text_columns))
    return texts


def prune_dataset(dataset, *, budget: Optional[int] = None, keep_fraction: Optional[float] = None,
                  eta: Optional[float] = None,
                  text_columns: Union[str, Sequence[str], None] = None,
                  embeddings: Optional[np.ndarray] = None,
                  stratify_column: Optional[str] = None,
                  model_name: str = DEFAULT_MODEL, devices: Optional[Sequence[str]] = None,
                  embed_batch_size: int = 128, cache_dir: Optional[str] = None,
                  metric: str = "L2", partition_size: int = 50_000,
                  device: str = "auto", seed: int = 0, verbose: bool = True):
    """
    Return `(pruned_dataset, report, indices)`.

    Give one of `budget` (rows to keep), `keep_fraction` (0–1) or `eta`
    (covering radius). Give either `text_columns` (embedded with SBERT) or
    precomputed `embeddings` (one row per dataset row).

    `stratify_column` covers each label separately so the pruned set keeps
    the label distribution. `report` is a JSON-serialisable dict with sizes,
    covering radius and timings; `indices` are the kept row positions in
    `dataset` (sorted).
    """
    if sum(x is not None for x in (budget, keep_fraction, eta)) != 1:
        raise ValueError("Give exactly one of budget, keep_fraction or eta.")
    n = len(dataset)
    if keep_fraction is not None:
        if not 0 < keep_fraction <= 1:
            raise ValueError("keep_fraction must be in (0, 1].")
        budget = max(1, int(round(keep_fraction * n)))

    timings = {}
    if embeddings is None:
        if text_columns is None:
            raise ValueError("Give text_columns or embeddings.")
        t = time.time()
        texts = dataset_texts(dataset, text_columns)
        embeddings = embed_texts(texts, model_name=model_name, batch_size=embed_batch_size,
                                 devices=devices, cache_dir=cache_dir)
        del texts
        timings["embed_seconds"] = time.time() - t
    elif len(embeddings) != n:
        raise ValueError(f"embeddings has {len(embeddings)} rows, dataset has {n}.")

    groups = None
    if stratify_column is not None:
        groups = np.asarray([str(v) for v in dataset[stratify_column]])

    result: SelectionResult = select_coreset(
        embeddings, budget=budget, eta=eta, metric=metric, groups=groups,
        partition_size=partition_size, device=device, seed=seed, verbose=verbose,
    )
    timings["select_seconds"] = result.seconds
    pruned = dataset.select(result.indices.tolist())

    report = result.to_dict()
    report.update(timings)
    report["embedding_model"] = None if text_columns is None else model_name
    report["text_columns"] = text_columns
    report["stratify_column"] = stratify_column
    if verbose:
        log_terminal(f"prune_dataset: {n} → {len(pruned)} rows")
    return pruned, report, result.indices


def save_pruned(pruned, report, indices, output_dir: str):
    """Write `pruned` with `save_to_disk`, plus `compresso_report.json` and
    `compresso_indices.npy` (row positions in the original dataset)."""
    pruned.save_to_disk(output_dir)
    with open(os.path.join(output_dir, "compresso_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    np.save(os.path.join(output_dir, "compresso_indices.npy"), np.asarray(indices))
    log_terminal(f"Saved pruned dataset ({len(pruned)} rows) to {output_dir}")
