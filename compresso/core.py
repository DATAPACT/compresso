"""
compresso.core — computation layer for the Compresso UI and REST API.

No Streamlit imports. Used by main.py (Streamlit UI) and api.py (FastAPI).
Needs the `ui` extra (torchvision, pillow). Library users who only want MFC
selection should import from `compresso` / `compresso.selection` instead.
"""

import base64
import datetime
import io
import logging
import os
import re
import time

# ── Silence transformers [ERROR] docstring warnings ───────────────────────────
# The transformers library emits [ERROR]-level log messages for undocumented
# image-processor kwargs (DeepseekVL, Kimi_K25, PaddleOCR, etc.) whenever the
# library is first imported. These come through Python's standard logging, not
# the warnings module, so warnings.filterwarnings() has no effect. Raising the
# logger threshold to CRITICAL here — before any sentence_transformers import —
# suppresses them at the source.
logging.getLogger("transformers").setLevel(logging.CRITICAL)
logging.getLogger("transformers.modeling_utils").setLevel(logging.CRITICAL)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ── Shared MFC primitives (single source of truth: compresso.selection) ─────

from .selection import (  # noqa: E402,F401  (re-exported for main.py / api.py)
    compute_mfc,
    compute_mfc_fixed_k,
    log_terminal,
    pairwise_dists,
)


# ── Image utilities ───────────────────────────────────────────────────────────

def vector_to_base64(vector, shape=(28, 28, 1)):
    """Convert a flat image vector (CHW order for RGB) to a base64-encoded PNG."""
    if len(shape) == 3 and shape[2] == 3:
        # PyTorch ToTensor stores CHW; PIL needs HWC.
        img_array = (vector.reshape(3, shape[0], shape[1]) * 255).astype(np.uint8)
        img_array = np.transpose(img_array, (1, 2, 0))
        img = Image.fromarray(img_array, 'RGB')
    else:
        img_array = (vector.reshape(shape[0], shape[1]) * 255).astype(np.uint8)
        img = Image.fromarray(img_array, 'L')
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── Model ─────────────────────────────────────────────────────────────────────

class RobustClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ── Adversarial attack ────────────────────────────────────────────────────────

def fgsm_attack(model, X, y, eps, criterion):
    """Single-step FGSM adversarial perturbation."""
    model.eval()
    X_adv = X.clone().detach().requires_grad_(True)
    loss = criterion(model(X_adv), y)
    loss.backward()
    with torch.no_grad():
        X_adv = torch.clamp(X + eps * X_adv.grad.sign(), 0, 1)
    return X_adv


# ── Pareto front ──────────────────────────────────────────────────────────────

def compute_pareto_front(scores):
    """
    Return a boolean mask of Pareto-optimal rows.
    All objectives are assumed to be maximised.

    Parameters
    ----------
    scores : np.ndarray, shape (N, M)
    """
    n = len(scores)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(scores[j] >= scores[i]) and np.any(scores[j] > scores[i]):
                is_pareto[i] = False
                break
    return is_pareto


# ── SBERT embeddings ──────────────────────────────────────────────────────────

# Module-level model cache so the transformer is loaded once per process.
_sbert_model_cache: dict = {}

def get_sbert_embeddings(texts, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
    """
    Encode texts with a SentenceTransformer model.

    Vectors are L2-normalised → distances live in [0, √2], same scale as
    TF-IDF with norm='l2', so existing η defaults transfer directly.

    The model is cached in memory after the first load.
    For batches > 1 000 texts a tqdm progress bar is printed to the terminal.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers"
        )
    if model_name not in _sbert_model_cache:
        log_terminal(f"Loading SBERT model '{model_name}' (first run downloads ~90–500 MB)…")
        _sbert_model_cache[model_name] = SentenceTransformer(model_name)
    model = _sbert_model_cache[model_name]
    n = len(texts)
    log_terminal(f"Encoding {n} texts with SBERT '{model_name}' (batch_size=64)…")
    vecs = model.encode(
        texts,
        normalize_embeddings=True,   # unit vectors → L2 ∈ [0, √2]
        show_progress_bar=n > 1_000,  # tqdm in terminal for large batches
        batch_size=64,
    )
    log_terminal(f"  done — embedding matrix {vecs.shape}")
    return vecs.astype(np.float32)


# ── SBERT-paper dataset configs ──────────────────────────────────────────────
# Each entry maps a UI name → HF Hub details + label metadata.
# text_col   : column that holds the sentence/paragraph
# label_col  : integer class column (None = derive from score_col)
# score_col  : float similarity score (STS-B only); bucketised into 6 bins
# hf_config  : datasets load_dataset() config argument (optional)

_SBERT_DATASETS: dict = {
    # ── STS Benchmark ────────────────────────────────────────────────────────
    "STS Benchmark": {
        "hf_name":    "sentence-transformers/stsb",
        "split":      "train",
        "text_col":   "sentence1",
        "label_col":  None,
        "score_col":  "score",   # float 0–5, bucketed into 6 bins
        "class_names": ["0–1", "1–2", "2–3", "3–4", "4–5", "5"],
    },
    # ── SentEval tasks ───────────────────────────────────────────────────────
    "SST-2": {
        "hf_name":    "stanfordnlp/sst2",
        "split":      "train",
        "text_col":   "sentence",
        "label_col":  "label",
        "class_names": ["Negative", "Positive"],
    },
    "TREC": {
        "hf_name":    None,   # loaded directly from cogcomp — Hub version uses deprecated script
        "split":      "train",
        "text_col":   "text",
        "label_col":  "coarse_label",
        "class_names": ["Abbrev.", "Entity", "Description", "Human", "Location", "Numeric"],
    },
    "MR": {
        "hf_name":    "cornell-movie-review-data/rotten_tomatoes",
        "split":      "train",
        "text_col":   "text",
        "label_col":  "label",
        "class_names": ["Negative", "Positive"],
    },
    "MRPC": {
        "hf_name":    "nyu-mll/glue",
        "hf_config":  "mrpc",
        "split":      "train",
        "text_col":   "sentence1",
        "label_col":  "label",
        "class_names": ["Not Paraphrase", "Paraphrase"],
    },
}


def _load_trec_direct():
    """
    Download the TREC question-classification training set directly from the
    original cogcomp source (same data used in SentEval / SBERT paper).
    Returns (texts, int_labels) with 6 coarse classes:
        0=Abbrev.  1=Entity  2=Description  3=Human  4=Location  5=Numeric
    """
    import urllib.request
    COARSE = {"ABBR": 0, "ENTY": 1, "DESC": 2, "HUM": 3, "LOC": 4, "NUM": 5}
    url = "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label"
    log_terminal("Downloading TREC train_5500.label from cogcomp.seas.upenn.edu…")
    texts, labels = [], []
    with urllib.request.urlopen(url, timeout=30) as resp:
        for raw in resp:
            line = raw.decode("latin-1").strip()
            if not line:
                continue
            tag, text = line.split(" ", 1)
            coarse = tag.split(":")[0]
            if coarse in COARSE:
                texts.append(text.strip())
                labels.append(COARSE[coarse])
    log_terminal(f"  done — {len(texts)} questions loaded")
    return texts, labels


def _load_sbert_paper_dataset(task_name, n_samples, embedding, sbert_model):
    """
    Load one of the datasets from the SBERT paper (STS-B or SentEval tasks).

    Returns (vectors, labels, None, texts, class_names)
    """
    cfg = _SBERT_DATASETS[task_name]

    # TREC: Hub version uses a deprecated .py script — download directly instead
    if task_name == "TREC":
        all_texts, int_labels = _load_trec_direct()
        all_labels = int_labels
    else:
        try:
            from datasets import load_dataset as _hf_load
        except ImportError:
            raise ImportError("Run: pip install datasets")

        log_terminal(f"Loading '{task_name}' ({cfg['hf_name']}) from HuggingFace Hub…")
        hf_kwargs = {"split": cfg["split"], "trust_remote_code": True}
        if "hf_config" in cfg:
            hf_kwargs["name"] = cfg["hf_config"]
        ds = _hf_load(cfg["hf_name"], **hf_kwargs)

    # Build texts + labels (TREC already set all_texts/all_labels above)
    if task_name != "TREC":
        all_texts = [str(t).strip() for t in ds[cfg["text_col"]] if str(t).strip()]
        if cfg["label_col"] is not None:
            all_labels = list(ds[cfg["label_col"]])
        else:
            # STS-B: bucketise continuous score 0–5 into 6 integer bins
            scores = list(ds[cfg["score_col"]])
            all_labels = [min(int(s), 5) for s in scores]

    # Align lengths (text_col may be shorter than dataset if we stripped empties)
    min_len = min(len(all_texts), len(all_labels))
    all_texts  = all_texts[:min_len]
    all_labels = all_labels[:min_len]

    # Sample
    n_actual = min(n_samples, len(all_texts))
    idx = np.random.choice(len(all_texts), n_actual, replace=False)
    texts      = [all_texts[i]  for i in sorted(idx)]
    raw_labels = np.array([all_labels[i] for i in sorted(idx)])

    if embedding == "sbert":
        vecs = get_sbert_embeddings(texts, sbert_model)
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=500, stop_words='english', norm='l2')
        vecs = vectorizer.fit_transform(texts).toarray().astype(np.float32)

    log_terminal(f"{task_name}: {n_actual} docs, {embedding.upper()} {vecs.shape}")
    return vecs, raw_labels.astype(np.int64), None, texts, cfg["class_names"]


# ── HuggingFace dataset loader ────────────────────────────────────────────────

def _load_hf_dataset(hf_name, text_column, split="train", max_samples=None,
                     sbert_model="paraphrase-multilingual-MiniLM-L12-v2",
                     n_clusters=5):
    """
    Stream a dataset from HuggingFace Hub, embed with SBERT, cluster with KMeans.

    Works with any public HF dataset that has a plain-text column.
    Examples:
        hf_name="ag_news",      text_column="text"
        hf_name="imdb",         text_column="text"
        hf_name="yelp_review_full", text_column="text"

    Parameters
    ----------
    hf_name     : str   HuggingFace dataset name (e.g. "ag_news")
    text_column : str   Name of the column that holds the paragraph text
    split       : str   Dataset split — "train" | "test" | "validation"
    max_samples : int | None   Cap on examples to embed (None = all)
    sbert_model : str   sentence-transformers model name
    n_clusters  : int   Number of KMeans / MiniBatchKMeans clusters

    Returns
    -------
    (vectors, labels, None, texts, class_names)
    """
    try:
        from datasets import load_dataset as _hf_load
    except ImportError:
        raise ImportError(
            "'datasets' is not installed. "
            "Run: pip install datasets"
        )

    log_terminal(f"Downloading HF dataset '{hf_name}' split='{split}'…")
    ds = _hf_load(hf_name, split=split)

    if text_column not in ds.column_names:
        raise ValueError(
            f"Column '{text_column}' not found in '{hf_name}'. "
            f"Available columns: {ds.column_names}"
        )

    # Collect non-empty text strings
    all_texts = [str(t).strip() for t in ds[text_column] if str(t).strip()]
    log_terminal(f"  {len(all_texts)} non-empty rows in dataset")

    if max_samples and max_samples < len(all_texts):
        idx = np.random.choice(len(all_texts), max_samples, replace=False)
        texts = [all_texts[i] for i in sorted(idx)]
        log_terminal(f"  sampled {len(texts)} / {len(all_texts)} rows")
    else:
        texts = all_texts

    # SBERT embedding — progress bar printed to terminal for large batches
    vecs = get_sbert_embeddings(texts, sbert_model)

    # Cluster in embedding space
    from sklearn.cluster import KMeans, MiniBatchKMeans
    n_clusters = min(n_clusters, len(texts))
    if len(texts) > 10_000:
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42,
                             n_init=5, batch_size=4096)
        log_terminal(f"  MiniBatchKMeans with k={n_clusters} on {len(texts)} vectors…")
    else:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        log_terminal(f"  KMeans with k={n_clusters} on {len(texts)} vectors…")
    labels = km.fit_predict(vecs)
    class_names = [f"Topic {i + 1}" for i in range(n_clusters)]
    log_terminal(f"  clustered — {n_clusters} topics")

    return vecs, labels.astype(np.int64), None, texts, class_names


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(dataset_name, n_samples=1000, local_path=None, custom_text=None,
                 n_clusters=3, embedding="tfidf",
                 sbert_model="paraphrase-multilingual-MiniLM-L12-v2",
                 hf_dataset_name="", hf_text_column="text", hf_split="train"):
    """
    Load and vectorise a dataset.

    Parameters
    ----------
    embedding        : "tfidf" | "sbert"   (text datasets only)
    sbert_model      : HuggingFace model name used when embedding="sbert"
    hf_dataset_name  : str   HF Hub dataset name (used when dataset_name="HuggingFace Dataset")
    hf_text_column   : str   column name containing the text
    hf_split         : str   dataset split ("train" | "test" | "validation")

    Returns
    -------
    vectors     : np.ndarray (N, D)  float32
    labels      : np.ndarray (N,)    int
    img_shape   : tuple | None       (H, W, C) for image datasets; None for text
    sample_data : list               base64 PNG strings (images) or raw texts
    class_names : list[str]
    """
    # ── HuggingFace Hub dataset ───────────────────────────────────────────────
    if dataset_name == "HuggingFace Dataset":
        if not hf_dataset_name:
            raise ValueError("Please enter a HuggingFace dataset name (e.g. 'ag_news').")
        return _load_hf_dataset(
            hf_dataset_name, hf_text_column, hf_split,
            max_samples=n_samples,
            sbert_model=sbert_model,
            n_clusters=n_clusters,
        )

    log_terminal(f"Loading dataset: {dataset_name}")
    data_list, label_list, class_names = [], [], []
    img_shape = (28, 28, 1)

    # ── 2-D toy ──────────────────────────────────────────────────────────────
    if dataset_name == "2D Toy Manifold":
        centers = np.array([[2, 2], [-2, -2], [2, -2], [-2, 2]])
        class_names = ["Cluster A", "Cluster B", "Cluster C", "Cluster D"]
        for i in range(n_samples):
            label = i % 4
            data_list.append(centers[label] + np.random.normal(0, 0.6, size=2))
            label_list.append(label)
        return (np.array(data_list), np.array(label_list),
                (1, 1, 1), [""] * n_samples, class_names)

    # ── Image datasets ────────────────────────────────────────────────────────
    os.makedirs('./data', exist_ok=True)
    ds = None

    if dataset_name == "MNIST":
        ds = torchvision.datasets.MNIST(root='./data', train=True, download=True,
                                         transform=transforms.ToTensor())
        class_names = [str(i) for i in range(10)]

    elif dataset_name == "FashionMNIST":
        ds = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True,
                                                 transform=transforms.ToTensor())
        class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                       "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

    elif dataset_name == "CIFAR-10":
        ds = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                           transform=transforms.ToTensor())
        img_shape = (32, 32, 3)
        class_names = ["airplane", "automobile", "bird", "cat", "deer",
                       "dog", "frog", "horse", "ship", "truck"]

    elif dataset_name == "Local Folder" and local_path:
        valid_ext = ('.png', '.jpg', '.jpeg', '.bmp')
        subfolders = sorted(d for d in os.listdir(local_path)
                            if os.path.isdir(os.path.join(local_path, d)))
        if not subfolders:
            raise ValueError("Directory must contain class subfolders.")
        class_names = subfolders
        all_paths = []
        for i, folder in enumerate(class_names):
            fp = os.path.join(local_path, folder)
            for f in os.listdir(fp):
                if f.lower().endswith(valid_ext):
                    all_paths.append((os.path.join(fp, f), i))
        n_samples = min(n_samples, len(all_paths))
        sel = np.random.choice(len(all_paths), n_samples, replace=False)
        b64s = []
        for idx in sel:
            path, label = all_paths[idx]
            img = Image.open(path).convert('L').resize((28, 28))
            vec = np.array(img).flatten() / 255.0
            data_list.append(vec)
            label_list.append(label)
            b64s.append(vector_to_base64(vec, (28, 28, 1)))
        return np.array(data_list), np.array(label_list), (28, 28, 1), b64s, class_names

    # ── Text datasets ─────────────────────────────────────────────────────────
    elif dataset_name == "20 Newsgroups (toy)":
        from sklearn.datasets import fetch_20newsgroups
        cats = ['sci.med', 'sci.space', 'rec.sport.baseball', 'talk.politics.guns']
        news = fetch_20newsgroups(subset='train', categories=cats,
                                  remove=('headers', 'footers', 'quotes'))
        n_actual = min(n_samples, len(news.data))
        sel = np.random.choice(len(news.data), n_actual, replace=False)
        texts = [news.data[i] for i in sel]
        raw_labels = np.array([news.target[i] for i in sel])
        class_names = ['sci.med', 'sci.space', 'sport.baseball', 'politics.guns']

        if embedding == "sbert":
            vecs = get_sbert_embeddings(texts, sbert_model)
            log_terminal(f"20 Newsgroups: {n_actual} docs, SBERT {vecs.shape}")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=500, stop_words='english', norm='l2')
            vecs = vectorizer.fit_transform(texts).toarray().astype(np.float32)
            log_terminal(f"20 Newsgroups: {n_actual} docs, TF-IDF {vecs.shape}")

        return vecs, raw_labels, None, texts, class_names

    elif dataset_name == "AG News":
        try:
            from datasets import load_dataset as _hf_load
        except ImportError:
            raise ImportError("Run: pip install datasets")
        log_terminal("Loading AG News from HuggingFace Hub…")
        ds = _hf_load("fancyzhx/ag_news", split="train")
        all_texts  = [str(t) for t in ds["text"]]
        all_labels = list(ds["label"])  # 0=World 1=Sports 2=Business 3=Sci/Tech
        n_actual = min(n_samples, len(all_texts))
        idx = np.random.choice(len(all_texts), n_actual, replace=False)
        texts      = [all_texts[i]  for i in sorted(idx)]
        raw_labels = np.array([all_labels[i] for i in sorted(idx)])
        class_names = ["World", "Sports", "Business", "Sci/Tech"]

        if embedding == "sbert":
            vecs = get_sbert_embeddings(texts, sbert_model)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=500, stop_words='english', norm='l2')
            vecs = vectorizer.fit_transform(texts).toarray().astype(np.float32)
        log_terminal(f"AG News: {n_actual} docs, {embedding.upper()} {vecs.shape}")
        return vecs, raw_labels, None, texts, class_names

    elif dataset_name in _SBERT_DATASETS:
        return _load_sbert_paper_dataset(dataset_name, n_samples, embedding, sbert_model)

    elif dataset_name == "Custom Text" and custom_text:
        from sklearn.cluster import KMeans
        has_cjk = bool(re.search(r'[一-鿿぀-ゟ゠-ヿ가-힯]', custom_text))
        split_pat = r'[.,。，！？!?；;、]'
        min_len = 2 if has_cjk else 5
        texts = [f.strip() for f in re.split(split_pat, custom_text)
                 if len(f.strip()) > min_len]
        if len(texts) < max(1, n_clusters):
            raise ValueError(
                f"Too few fragments ({len(texts)}) for {n_clusters} clusters. "
                "Add more text or reduce clusters."
            )

        if embedding == "sbert":
            # SBERT handles CJK natively — no special tokenizer needed
            vecs = get_sbert_embeddings(texts, sbert_model)
            log_terminal(f"Custom Text: {len(texts)} fragments, SBERT {vecs.shape}")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            n_features = min(500, max(50, len(texts) * 10))
            if has_cjk:
                vectorizer = TfidfVectorizer(max_features=n_features,
                                              analyzer='char', ngram_range=(1, 2), norm='l2')
            else:
                vectorizer = TfidfVectorizer(max_features=n_features,
                                              stop_words='english', norm='l2')
            vecs = vectorizer.fit_transform(texts).toarray().astype(np.float32)
            log_terminal(f"Custom Text: {len(texts)} fragments, TF-IDF {vecs.shape}")

        # Cluster in the chosen embedding space (same regardless of method)
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        raw_labels = km.fit_predict(vecs)
        class_names = [f"Cluster {i + 1}" for i in range(n_clusters)]
        return vecs, raw_labels.astype(np.int64), None, texts, class_names

    # ── Torchvision image dataset (MNIST / FashionMNIST / CIFAR-10) ──────────
    if ds is not None:
        indices = np.random.choice(len(ds), n_samples, replace=False)
        b64s = []
        for idx in indices:
            img, label = ds[idx]
            vec = img.view(-1).numpy()
            data_list.append(vec)
            label_list.append(label)
            b64s.append(vector_to_base64(vec, img_shape))
        return np.array(data_list), np.array(label_list), img_shape, b64s, class_names

    raise ValueError(f"Unknown dataset '{dataset_name}' or missing required arguments.")


# ── Dimensionality reduction ──────────────────────────────────────────────────

def get_projection(vectors, method="PCA"):
    """
    Project vectors to 2-D for visualisation.

    Returns
    -------
    proj     : np.ndarray (N, 2)
    variance : list[float]   explained variance (PCA) or [100, 100] (t-SNE)
    """
    if vectors.shape[1] == 2:
        return vectors, [1.0, 1.0]

    log_terminal(f"Computing {method} projection…")
    max_comp = min(vectors.shape[0] - 1, vectors.shape[1])
    if max_comp < 2:
        proj = np.zeros((vectors.shape[0], 2), dtype=np.float32)
        if max_comp >= 1:
            proj[:, 0] = PCA(n_components=1).fit_transform(vectors)[:, 0]
        return proj, [1.0, 1.0]

    if method == "PCA":
        model = PCA(n_components=2)
        proj = model.fit_transform(vectors)
        variance = list(model.explained_variance_)
    else:
        perp = min(30, vectors.shape[0] - 1)
        model = TSNE(n_components=2, perplexity=perp, init='pca', learning_rate='auto')
        proj = model.fit_transform(vectors)
        variance = [100.0, 100.0]

    return proj, variance


# ── Training helper ───────────────────────────────────────────────────────────

def train_model(vectors, labels, n_classes, epochs=20, lr=0.01, fgsm_eps=0.1):
    """
    Train a RobustClassifier on (vectors, labels) with an 80/20 train/test split.

    Returns
    -------
    metrics      : dict  {clean_acc, robust_acc, worst_class_acc}  (percentages)
    loss_history : list[float]
    """
    X = torch.tensor(vectors, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    perm = np.random.permutation(len(vectors))
    split = int(0.8 * len(perm))
    X_train, y_train = X[perm[:split]], y[perm[:split]]
    X_test,  y_test  = X[perm[split:]], y[perm[split:]]

    model = RobustClassifier(input_dim=vectors.shape[1], num_classes=n_classes)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loss_history = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
    clean_acc = float((preds == y_test).float().mean().item() * 100)

    X_adv = fgsm_attack(model, X_test, y_test, fgsm_eps, criterion)
    with torch.no_grad():
        rob_preds = model(X_adv).argmax(dim=1)
    robust_acc = float((rob_preds == y_test).float().mean().item() * 100)

    with torch.no_grad():
        all_preds = model(X_test).argmax(dim=1)
    per_class = [
        float((all_preds[y_test == c] == y_test[y_test == c]).float().mean().item() * 100)
        for c in range(n_classes) if (y_test == c).sum() > 0
    ]
    worst_class_acc = float(min(per_class)) if per_class else 0.0

    return {
        "clean_acc":       clean_acc,
        "robust_acc":      robust_acc,
        "worst_class_acc": worst_class_acc,
    }, loss_history


# ── Default custom text ───────────────────────────────────────────────────────

_DEFAULT_CUSTOM_TEXT = """\
The universe is estimated to be 13.8 billion years old. Light travels at approximately 300,000 kilometres per second in a vacuum. DNA carries the genetic blueprint for all known living organisms. Quantum mechanics describes the behaviour of particles at the subatomic scale. The periodic table organises all known chemical elements by atomic number. Black holes form when massive stars collapse under their own gravity.

The team scored three goals in the final ten minutes of the match. An athlete must train consistently over many years to reach peak performance. Basketball requires precise coordination between all five players on the court. The marathon is a road race covering exactly 42.195 kilometres. Cycling demands both aerobic endurance and explosive sprint power. Tennis scoring uses a unique system of love, fifteen, thirty, and forty.

Artificial intelligence is rapidly transforming industries worldwide. Machine learning models improve by learning patterns from large datasets. The internet connects billions of devices across the globe. Semiconductor chips have doubled in transistor density roughly every two years. Cloud computing allows organisations to scale infrastructure on demand. Open-source software is developed collaboratively by global communities.
"""
