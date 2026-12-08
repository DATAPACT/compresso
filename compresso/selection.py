"""
compresso.selection — Minimal Finite Covering (MFC) coreset selection.

Depends only on numpy and torch (scikit-learn only for partitioning very large
inputs). No UI, no dataset loaders: this is the part SPEFTR and other
libraries import.

Two MFC variants
----------------
* fixed radius η  → greedy set cover: the smallest set C such that every
  point lies within η of some anchor in C (`compute_mfc`).
* fixed budget k  → greedy k-center (farthest-point sampling): k anchors
  minimising the covering radius (`compute_mfc_fixed_k`).

`select_coreset` wraps both and scales them to millions of points by
splitting the data into partitions (optionally per label first, then with
k-means) and covering each partition with its share of the budget.
"""

from __future__ import annotations

import datetime
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

Metric = str  # "L2" | "L1" | "L∞" (alias "Linf")


# ── Logging ───────────────────────────────────────────────────────────────────

def log_terminal(message, level="INFO"):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}", flush=True)


# ── Distance ──────────────────────────────────────────────────────────────────

def pairwise_dists(v_torch, anchor_vec, metric="L2"):
    """Distances from every row of v_torch to anchor_vec under the given metric."""
    diff = v_torch - anchor_vec
    if metric == "L1":
        return diff.abs().sum(dim=1)
    elif metric in ("L∞", "Linf", "LINF"):
        return diff.abs().amax(dim=1)
    else:  # L2
        return torch.norm(diff, dim=1)


def _resolve_device(device):
    if device in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def _to_tensor(vectors, device):
    if isinstance(vectors, torch.Tensor):
        return vectors.to(device=device, dtype=torch.float32)
    return torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float32)).to(device)


# ── MFC algorithms ────────────────────────────────────────────────────────────

def compute_mfc(vectors, eta, metric="L2", device="cpu", verbose=True):
    """
    Greedy set cover: find a small coreset C such that every point
    is within radius eta of some anchor in C.

    Returns
    -------
    covering_indices : list[int]
    """
    if verbose:
        log_terminal(f"MFC fixed-radius (N={vectors.shape[0]}, η={eta}, metric={metric})")
    start = time.time()
    dev = _resolve_device(device)
    v_torch = _to_tensor(vectors, dev)
    n = v_torch.shape[0]
    covered = torch.zeros(n, dtype=torch.bool, device=dev)
    covering_indices = []
    iteration = 0

    while True:
        uncovered = torch.nonzero(~covered, as_tuple=False)
        if uncovered.numel() == 0:
            break
        anchor_idx = int(uncovered[0, 0].item())
        covering_indices.append(anchor_idx)
        dists = pairwise_dists(v_torch, v_torch[anchor_idx].unsqueeze(0), metric)
        covered |= dists <= eta
        iteration += 1
        if verbose and iteration % 50 == 0:
            pct = covered.float().mean().item() * 100
            log_terminal(f"  iter {iteration}: {pct:.1f}% covered")

    if verbose:
        log_terminal(f"MFC done — {len(covering_indices)} anchors in {time.time()-start:.2f}s")
    return covering_indices


def compute_mfc_fixed_k(vectors, k, metric="L2", device="cpu", start_index=0,
                        verbose=True):
    """
    Greedy k-center: pick k anchors that minimise the maximum distance
    from any point to its nearest anchor (farthest-point sampling).

    Returns
    -------
    covering_indices : list[int]
    effective_eta    : float   (the resulting covering radius)
    """
    if verbose:
        log_terminal(f"MFC fixed-k (N={vectors.shape[0]}, k={k}, metric={metric})")
    start = time.time()
    dev = _resolve_device(device)
    v_torch = _to_tensor(vectors, dev)
    n = v_torch.shape[0]
    k = max(0, min(int(k), n))
    if k == 0:
        return [], float("inf")

    covering_indices = [int(start_index)]
    min_dists = pairwise_dists(v_torch, v_torch[start_index].unsqueeze(0), metric)
    log_every = max(10, k // 20)

    for i in range(1, k):
        next_anchor = int(torch.argmax(min_dists).item())
        covering_indices.append(next_anchor)
        dists = pairwise_dists(v_torch, v_torch[next_anchor].unsqueeze(0), metric)
        min_dists = torch.minimum(min_dists, dists)
        if verbose and i % log_every == 0:
            log_terminal(f"  anchor {i+1}/{k}, radius so far: {min_dists.max().item():.3f}")

    effective_eta = float(min_dists.max().item())
    if verbose:
        log_terminal(f"k-center done — η={effective_eta:.3f} in {time.time()-start:.2f}s")
    return covering_indices, effective_eta


# ── Compute budget → number of training examples ─────────────────────────────

def budget_to_num_examples(wall_clock_hours, samples_per_second, num_epochs=1,
                           overhead_fraction=0.1):
    """
    Convert a training compute budget into the number of examples that fit.

    Parameters
    ----------
    wall_clock_hours   : hours available for training (the whole job).
    samples_per_second : measured training throughput *of the whole job*
                         (all GPUs together), e.g. ``train_samples_per_second``
                         from a short SPEFTR pilot run on the same hardware.
    num_epochs         : planned epochs over the pruned set.
    overhead_fraction  : share of the budget reserved for model loading,
                         evaluation, checkpointing and the Compresso step
                         itself (default 10 %).

    Returns
    -------
    int — the maximum number of training examples.
    """
    if wall_clock_hours <= 0 or samples_per_second <= 0 or num_epochs <= 0:
        raise ValueError("wall_clock_hours, samples_per_second and num_epochs must be > 0")
    if not 0 <= overhead_fraction < 1:
        raise ValueError("overhead_fraction must be in [0, 1)")
    seconds = wall_clock_hours * 3600 * (1 - overhead_fraction)
    return int(seconds * samples_per_second / num_epochs)


# ── Scalable selection ────────────────────────────────────────────────────────

@dataclass
class SelectionResult:
    """Output of `select_coreset`. `indices` are sorted row positions."""
    indices: np.ndarray
    n_total: int
    n_selected: int
    mode: str                      # "budget" | "radius"
    metric: str
    effective_eta: Optional[float]  # max covering radius over all partitions
    n_partitions: int
    seconds: float
    partition_sizes: list = field(default_factory=list)

    @property
    def keep_fraction(self) -> float:
        return self.n_selected / self.n_total if self.n_total else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("indices")  # too large for JSON reports; saved separately
        d["keep_fraction"] = self.keep_fraction
        return d


def _allocate_budget(sizes, budget):
    """Split `budget` over partitions proportional to size (largest remainder),
    at least 1 per non-empty partition while the budget allows it."""
    sizes = np.asarray(sizes, dtype=np.int64)
    total = int(sizes.sum())
    budget = min(int(budget), total)
    raw = sizes * budget / max(total, 1)
    alloc = np.floor(raw).astype(np.int64)
    if budget >= np.count_nonzero(sizes):
        alloc = np.maximum(alloc, (sizes > 0).astype(np.int64))
    alloc = np.minimum(alloc, sizes)
    # Fix rounding: add/remove one at a time by remainder order.
    diff = budget - int(alloc.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    i = 0
    while diff != 0 and i < 10 * len(sizes) + abs(diff) * 2:
        j = order[i % len(order)]
        if diff > 0 and alloc[j] < sizes[j]:
            alloc[j] += 1
            diff -= 1
        elif diff < 0 and alloc[j] > 1:
            alloc[j] -= 1
            diff += 1
        i += 1
    return alloc


def _partition(vectors, groups, partition_size, seed, verbose):
    """Return a list of index arrays: first by `groups` (labels), then
    k-means inside any group larger than `partition_size`."""
    n = vectors.shape[0]
    if groups is None:
        base = [np.arange(n)]
    else:
        groups = np.asarray(groups)
        if groups.shape[0] != n:
            raise ValueError("groups must have one entry per row")
        base = [np.flatnonzero(groups == g) for g in np.unique(groups)]

    parts = []
    for idx in base:
        if len(idx) <= partition_size:
            parts.append(idx)
            continue
        from sklearn.cluster import MiniBatchKMeans
        n_clusters = math.ceil(len(idx) / partition_size)
        if verbose:
            log_terminal(f"  partitioning {len(idx)} rows into {n_clusters} k-means cells…")
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed,
                             batch_size=min(len(idx), 16_384), n_init=3)
        cell = km.fit_predict(vectors[idx])
        for c in range(n_clusters):
            sub = idx[cell == c]
            if len(sub):
                parts.append(sub)
    return parts


def select_coreset(embeddings, budget=None, eta=None, metric="L2", groups=None,
                   partition_size=50_000, device="auto", seed=0, verbose=True):
    """
    Select an MFC coreset from an (N, D) embedding matrix.

    Give exactly one of
      budget : int   — number of rows to keep (greedy k-center per partition)
      eta    : float — covering radius (greedy set cover per partition)

    Parameters
    ----------
    embeddings     : np.ndarray | torch.Tensor, shape (N, D)
    metric         : "L2" (default) | "L1" | "L∞"
    groups         : optional per-row labels; each label is covered separately
                     so the class balance of the full set is kept.
    partition_size : inputs (or groups) larger than this are split with
                     k-means into cells of about this size. Greedy MFC costs
                     O(|C|·N·D), so partitioning is what makes millions of rows
                     tractable. The covering guarantee then holds per cell.
    device         : "auto" (CUDA if available), "cpu", "cuda", "cuda:1", …
    seed           : seeds k-means and the first anchor of each k-center run.

    Returns
    -------
    SelectionResult
    """
    if (budget is None) == (eta is None):
        raise ValueError("Give exactly one of `budget` or `eta`.")
    t0 = time.time()
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = embeddings.shape[0]
    mode = "budget" if budget is not None else "radius"
    if verbose:
        target = f"budget={budget}" if mode == "budget" else f"η={eta}"
        log_terminal(f"select_coreset: N={n}, D={embeddings.shape[1]}, {target}, metric={metric}")

    if mode == "budget" and budget >= n:
        idx = np.arange(n)
        return SelectionResult(idx, n, n, mode, metric, 0.0, 1, time.time() - t0, [n])

    parts = _partition(embeddings, groups, partition_size, seed, verbose)
    sizes = [len(p) for p in parts]
    rng = np.random.default_rng(seed)
    selected, radii = [], []
    allocations = _allocate_budget(sizes, budget) if mode == "budget" else [None] * len(parts)
    log_parts = verbose and len(parts) <= 20

    for i, (idx, k) in enumerate(zip(parts, allocations)):
        sub = embeddings[idx]
        if mode == "budget":
            if k == 0:
                continue
            local, r = compute_mfc_fixed_k(sub, int(k), metric, device=device,
                                           start_index=int(rng.integers(len(idx))),
                                           verbose=log_parts)
            radii.append(r)
        else:
            local = compute_mfc(sub, eta, metric, device=device, verbose=log_parts)
            radii.append(float(eta))
        selected.append(idx[np.asarray(local, dtype=np.int64)])
        if verbose and not log_parts and (i + 1) % max(1, len(parts) // 10) == 0:
            log_terminal(f"  covered {i+1}/{len(parts)} partitions")

    indices = np.sort(np.concatenate(selected)) if selected else np.array([], dtype=np.int64)
    result = SelectionResult(
        indices=indices, n_total=n, n_selected=len(indices), mode=mode,
        metric=metric, effective_eta=max(radii) if radii else None,
        n_partitions=len(parts), seconds=time.time() - t0, partition_sizes=sizes,
    )
    if verbose:
        log_terminal(
            f"select_coreset done — kept {result.n_selected}/{n} "
            f"({100*result.keep_fraction:.2f}%), η={result.effective_eta}, "
            f"{len(parts)} partitions, {result.seconds:.1f}s"
        )
    return result


def select_by_budget(embeddings, budget, **kwargs) -> np.ndarray:
    """Shortcut: sorted indices of a `budget`-sized MFC coreset."""
    return select_coreset(embeddings, budget=budget, **kwargs).indices
