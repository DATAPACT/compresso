"""
compresso.embed — text → vector embeddings for MFC selection.

Requires the `text` extra:  pip install "compresso[text]"

For large datasets (millions of rows) use `embed_texts(..., cache_dir=...)`:
embeddings are written chunk by chunk, so an interrupted job resumes where it
stopped instead of re-encoding everything.
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional, Sequence

import numpy as np

from .selection import log_terminal

# transformers logs [ERROR]-level docstring warnings on import; silence them.
logging.getLogger("transformers").setLevel(logging.CRITICAL)
logging.getLogger("transformers.modeling_utils").setLevel(logging.CRITICAL)

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

_model_cache: dict = {}


def _load_model(model_name, device=None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "sentence-transformers is not installed. "
            'Run: pip install "compresso[text]"'
        ) from exc
    key = (model_name, device)
    if key not in _model_cache:
        log_terminal(f"Loading SBERT model '{model_name}'…")
        _model_cache[key] = SentenceTransformer(model_name, device=device)
    return _model_cache[key]


def _encode(model, texts, batch_size, devices, show_progress):
    """Encode on one device, or on several with a multi-process pool."""
    if devices and len(devices) > 1:
        pool = model.start_multi_process_pool(target_devices=list(devices))
        try:
            try:
                vecs = model.encode(texts, pool=pool, batch_size=batch_size,
                                    normalize_embeddings=True,
                                    show_progress_bar=show_progress)
            except TypeError:  # sentence-transformers < 5
                vecs = model.encode_multi_process(texts, pool, batch_size=batch_size,
                                                  normalize_embeddings=True)
        finally:
            model.stop_multi_process_pool(pool)
        return np.asarray(vecs, dtype=np.float32)
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=show_progress).astype(np.float32)


def embed_texts(texts: Sequence[str], model_name: str = DEFAULT_MODEL,
                batch_size: int = 128, devices: Optional[Sequence[str]] = None,
                cache_dir: Optional[str] = None, chunk_size: int = 100_000,
                max_chars: Optional[int] = 4_000) -> np.ndarray:
    """
    Encode texts with a SentenceTransformer into L2-normalised float32 vectors
    (distances in [0, √2], so η values transfer between models).

    Parameters
    ----------
    devices    : e.g. ["cuda:0", "cuda:1", "cuda:2", "cuda:3"] to encode on
                 several GPUs; None = the model's default device.
    cache_dir  : directory for resumable chunked caching (chunk_XXXXX.npy).
    chunk_size : rows per cached chunk.
    max_chars  : texts are clipped to this many characters before encoding
                 (the model truncates to its own token limit anyway; clipping
                 just avoids tokenising megabyte-long rows). None = no clip.
    """
    n = len(texts)
    device = devices[0] if devices and len(devices) == 1 else None
    model = _load_model(model_name, device)

    def clip(batch):
        if max_chars is None:
            return [str(t) for t in batch]
        return [str(t)[:max_chars] for t in batch]

    if cache_dir is None:
        log_terminal(f"Encoding {n} texts with '{model_name}'…")
        vecs = _encode(model, clip(texts), batch_size, devices, n > 1_000)
        log_terminal(f"  done — embedding matrix {vecs.shape}")
        return vecs

    os.makedirs(cache_dir, exist_ok=True)
    n_chunks = max(1, -(-n // chunk_size))
    out = []
    for c in range(n_chunks):
        path = os.path.join(cache_dir, f"chunk_{c:05d}.npy")
        lo, hi = c * chunk_size, min(n, (c + 1) * chunk_size)
        if os.path.exists(path):
            arr = np.load(path)
            if arr.shape[0] == hi - lo:
                out.append(arr)
                continue
        log_terminal(f"Encoding chunk {c+1}/{n_chunks} (rows {lo}–{hi})…")
        arr = _encode(model, clip(texts[lo:hi]), batch_size, devices, True)
        np.save(path, arr)
        out.append(arr)
    vecs = np.concatenate(out, axis=0)
    log_terminal(f"  done — embedding matrix {vecs.shape} (cache: {cache_dir})")
    return vecs


# ── Row → text ────────────────────────────────────────────────────────────────

def row_to_text(value) -> str:
    """
    Flatten one dataset cell into a string for embedding.

    Handles plain strings, chat conversations (list of {"role", "content"}
    or ShareGPT {"from", "value"} dicts) and lists of strings.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        role = value.get("role", value.get("from", ""))
        content = value.get("content", value.get("value", ""))
        if isinstance(content, list):  # multimodal content parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        return f"{role}: {content}" if role else str(content)
    if isinstance(value, (list, tuple)):
        return "\n".join(row_to_text(v) for v in value)
    return str(value)


def rows_to_texts(columns: dict, text_columns: Iterable[str]) -> list:
    """Batched: join the given columns of a column→list mapping into one text per row."""
    text_columns = list(text_columns)
    n = len(columns[text_columns[0]])
    return [
        "\n".join(row_to_text(columns[c][i]) for c in text_columns)
        for i in range(n)
    ]
