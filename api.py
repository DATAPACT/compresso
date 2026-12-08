"""
api.py — FastAPI REST server for Compresso.

Run alongside the Streamlit UI:
    uvicorn api:app --port 8000 --reload

Or together (one-liner):
    uvicorn api:app --port 8000 & streamlit run main.py

Install extra deps:
    pip install fastapi uvicorn
"""

from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from compresso import __version__
from compresso.core import (
    compute_mfc,
    compute_mfc_fixed_k,
    compute_pareto_front,
    get_projection,
    load_dataset,
    train_model,
)

app = FastAPI(
    title="Compresso API",
    description=(
        "RESTful API for Minimal Finite Covering (MFC) dataset condensation. "
        "Based on 'Is Adversarial Training with Compressed Datasets Effective?' "
        "(Chen & Selvan, 2025)."
    ),
    version=__version__,
)

Metric = Literal["L2", "L1", "L∞"]


# ── Request / Response models ─────────────────────────────────────────────────

class MFCRadiusRequest(BaseModel):
    vectors: list[list[float]] = Field(
        ..., description="N×D data matrix as a nested list of floats."
    )
    eta: float = Field(..., gt=0, description="Covering radius η.")
    metric: Metric = "L2"

    model_config = {"json_schema_extra": {
        "example": {
            "vectors": [[0.1, 0.2], [0.9, 0.8], [0.5, 0.5]],
            "eta": 0.5,
            "metric": "L2",
        }
    }}


class MFCBudgetRequest(BaseModel):
    vectors: list[list[float]] = Field(..., description="N×D data matrix.")
    k: int = Field(..., ge=1, description="Coreset budget k.")
    metric: Metric = "L2"

    model_config = {"json_schema_extra": {
        "example": {
            "vectors": [[0.1, 0.2], [0.9, 0.8], [0.5, 0.5]],
            "k": 2,
            "metric": "L2",
        }
    }}


class ProjectionRequest(BaseModel):
    vectors: list[list[float]] = Field(..., description="N×D data matrix.")
    method: Literal["PCA", "t-SNE"] = "PCA"


class ParetoRequest(BaseModel):
    scores: list[list[float]] = Field(
        ...,
        description=(
            "N×M score matrix. Each row is one configuration; each column is "
            "an objective to maximise (e.g. clean_acc, robust_acc, compression)."
        ),
    )


class DatasetRequest(BaseModel):
    dataset_name: str = Field(
        ...,
        description=(
            "One of: '2D Toy Manifold', 'MNIST', 'FashionMNIST', 'CIFAR-10', "
            "'20 Newsgroups (toy)', 'Custom Text', 'HuggingFace Dataset'."
        ),
    )
    n_samples: int = Field(1000, ge=10, le=50_000,
                           description="Max samples to load. Up to 50 000 for HuggingFace datasets.")
    custom_text: Optional[str] = Field(
        None, description="Raw text for 'Custom Text' mode (split on punctuation)."
    )
    n_clusters: int = Field(3, ge=1, le=20,
                            description="KMeans / MiniBatchKMeans clusters.")
    embedding: Literal["tfidf", "sbert"] = Field(
        "tfidf",
        description=(
            "Text vectorisation method. 'tfidf' is fast and stateless; "
            "'sbert' uses a SentenceTransformer for semantic embeddings "
            "(requires sentence-transformers; first call downloads the model). "
            "HuggingFace datasets always use 'sbert'."
        ),
    )
    sbert_model: str = Field(
        "paraphrase-multilingual-MiniLM-L12-v2",
        description=(
            "HuggingFace model name when embedding='sbert'. "
            "Multilingual default supports Chinese and 50+ languages. "
            "Use 'all-MiniLM-L6-v2' for English-only, faster inference."
        ),
    )
    hf_dataset_name: str = Field(
        "",
        description=(
            "HuggingFace Hub dataset name for 'HuggingFace Dataset' mode. "
            "Examples: 'ag_news', 'imdb', 'yelp_review_full', 'banking77'."
        ),
    )
    hf_text_column: str = Field(
        "text",
        description="Column in the HF dataset that holds the paragraph/document text.",
    )
    hf_split: str = Field(
        "train",
        description="Dataset split to load — 'train', 'test', or 'validation'.",
    )


class TrainRequest(BaseModel):
    vectors: list[list[float]] = Field(..., description="Training vectors (coreset).")
    labels: list[int] = Field(..., description="Integer class labels, one per vector.")
    n_classes: int = Field(..., ge=2, description="Total number of classes.")
    epochs: int = Field(20, ge=1, le=500)
    lr: float = Field(0.01, gt=0, description="Adam learning rate.")
    fgsm_eps: float = Field(0.1, gt=0, le=1.0, description="FGSM perturbation budget ε.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_array(nested: list[list[float]], dtype=np.float32) -> np.ndarray:
    try:
        return np.array(nested, dtype=dtype)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric data: {exc}")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Meta"])
def health():
    """Service liveness check."""
    return {"status": "ok", "version": __version__}


@app.post("/mfc/fixed-radius", tags=["MFC"])
def mfc_fixed_radius(req: MFCRadiusRequest):
    """
    Greedy set-cover MFC for a fixed covering radius η.

    Finds the smallest coreset C ⊆ X such that every point is within
    distance η of some anchor in C.
    """
    vecs = _to_array(req.vectors)
    indices = compute_mfc(vecs, req.eta, req.metric)
    return {
        "coreset_indices": indices,
        "coreset_size": len(indices),
        "total_size": len(vecs),
        "compression": round(1 - len(indices) / len(vecs), 4),
    }


@app.post("/mfc/fixed-budget", tags=["MFC"])
def mfc_fixed_budget(req: MFCBudgetRequest):
    """
    Greedy k-center MFC for a fixed coreset budget k.

    Selects k anchors via farthest-point sampling, then reports the
    resulting effective covering radius η.
    """
    vecs = _to_array(req.vectors)
    indices, effective_eta = compute_mfc_fixed_k(vecs, req.k, req.metric)
    return {
        "coreset_indices": indices,
        "effective_eta": round(effective_eta, 6),
        "coreset_size": len(indices),
        "total_size": len(vecs),
        "compression": round(1 - len(indices) / len(vecs), 4),
    }


@app.post("/project", tags=["Visualisation"])
def project(req: ProjectionRequest):
    """
    Project N×D vectors to 2-D via PCA or t-SNE for visualisation.
    """
    vecs = _to_array(req.vectors)
    proj, variance = get_projection(vecs, req.method)
    return {
        "projections": proj.tolist(),
        "variance": [float(v) for v in variance],
        "method": req.method,
    }


@app.post("/pareto", tags=["POT"])
def pareto(req: ParetoRequest):
    """
    Identify Pareto-optimal configurations from an N×M score matrix.

    All M objectives are treated as higher-is-better.
    Common columns: clean_acc, robust_acc, worst_class_acc, compression.
    """
    scores = _to_array(req.scores, dtype=np.float64)
    if scores.ndim != 2:
        raise HTTPException(400, "scores must be a 2-D matrix (N configs × M objectives).")
    mask = compute_pareto_front(scores)
    return {
        "is_pareto": mask.tolist(),
        "n_pareto": int(mask.sum()),
        "n_total": len(mask),
    }


@app.post("/datasets/load", tags=["Data"])
def dataset_load(req: DatasetRequest):
    """
    Load a built-in dataset server-side and return vectors + labels.

    Image base64 data is omitted to keep response sizes manageable.
    For image datasets, use the Streamlit UI or supply your own vectors.
    Text datasets include the raw fragment strings.

    Supported: 2D Toy Manifold, MNIST, FashionMNIST, CIFAR-10,
               20 Newsgroups (toy), Custom Text.
    """
    try:
        vecs, labels, img_shape, sample_data, class_names = load_dataset(
            req.dataset_name,
            n_samples=req.n_samples,
            custom_text=req.custom_text,
            n_clusters=req.n_clusters,
            embedding=req.embedding,
            sbert_model=req.sbert_model,
            hf_dataset_name=req.hf_dataset_name,
            hf_text_column=req.hf_text_column,
            hf_split=req.hf_split,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Dataset loading failed: {exc}")

    is_text = img_shape is None
    resp = {
        "dataset_name": req.dataset_name,
        "n_samples": len(vecs),
        "n_features": vecs.shape[1],
        "vectors": vecs.tolist(),
        "labels": labels.tolist(),
        "class_names": class_names,
        "img_shape": list(img_shape) if img_shape else None,
        "is_text": is_text,
    }
    if is_text:
        resp["texts"] = sample_data   # raw fragments; no large blobs
    return resp


@app.post("/train", tags=["Training"])
def train(req: TrainRequest):
    """
    Train a RobustClassifier on the provided (coreset) vectors and labels.

    Uses an internal 80/20 train/test split and evaluates:
    - Clean accuracy
    - Robust accuracy under FGSM(ε)
    - Worst-class accuracy (fairness proxy)

    Typically called after /mfc/* to evaluate a specific coreset.
    """
    if len(req.vectors) != len(req.labels):
        raise HTTPException(400, "vectors and labels must have equal length.")
    vecs = _to_array(req.vectors)
    lbls = np.array(req.labels, dtype=np.int64)

    try:
        metrics, loss_history = train_model(
            vecs, lbls,
            n_classes=req.n_classes,
            epochs=req.epochs,
            lr=req.lr,
            fgsm_eps=req.fgsm_eps,
        )
    except Exception as exc:
        raise HTTPException(500, f"Training failed: {exc}")

    return {
        "clean_acc":       metrics["clean_acc"],
        "robust_acc":      metrics["robust_acc"],
        "worst_class_acc": metrics["worst_class_acc"],
        "loss_history":    loss_history,
        "n_train":         vecs.shape[0],
        "fgsm_eps":        req.fgsm_eps,
    }
