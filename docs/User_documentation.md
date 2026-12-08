# Compresso — User documentation (v0.2.0)

Compresso keeps a small, representative subset (a *coreset*) of a dataset by
solving a **Minimal Finite Covering (MFC)**: every example of the full
dataset lies within a radius η of a kept example. Training on the coreset
costs less compute while the training data still covers the full set
([Chen & Selvan, 2025](https://arxiv.org/abs/2402.05675)).

Contents

1. [Installation](#1-installation)
2. [Concepts](#2-concepts)
3. [Python library](#3-python-library)
4. [Command line: `compresso-prune`](#4-command-line-compresso-prune)
5. [Pruning for a compute budget](#5-pruning-for-a-compute-budget)
6. [Fine-tuning with SPEFTR](#6-fine-tuning-with-speftr)
7. [Interactive UI](#7-interactive-ui)
8. [REST API](#8-rest-api)
9. [Performance](#9-performance)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Installation

Python 3.9 or newer.

| What you need | Command |
|---|---|
| MFC selection on your own vectors | `pip install "compresso @ git+https://github.com/DATAPACT/compresso@v0.2.0"` |
| + HuggingFace datasets, SBERT text embeddings, `compresso-prune` | `pip install "compresso[hf] @ git+https://github.com/DATAPACT/compresso@v0.2.0"` |
| Streamlit UI and REST API | `git clone https://github.com/DATAPACT/compresso && cd compresso && pip install -e ".[ui,api]"` |

The core depends only on NumPy, PyTorch and Scikit-learn. A CUDA GPU is
optional; it speeds up both embedding and selection.

## 2. Concepts

| Term | Meaning |
|---|---|
| Embedding | A vector per example. Distances between vectors measure similarity. Text is embedded with a SentenceTransformer (SBERT) model; the vectors are L2-normalised, so distances lie in [0, √2]. |
| Covering radius η | Every example of the full dataset is within η of a kept example. A smaller η keeps more examples. |
| Fixed-radius mode | You give η; Compresso keeps as few examples as it can (greedy set cover). |
| Fixed-budget mode | You give the number of examples k; Compresso picks k examples that minimise η (greedy k-center). |
| Partition | For large datasets, the data are split into k-means cells of about `partition_size` rows, and each cell receives budget in proportion to its size. The radius guarantee then holds within each cell. |
| Stratification | With a label column, each label is covered separately so the label proportions of the full dataset are kept. |

## 3. Python library

### Select from vectors

```python
import numpy as np
from compresso import select_coreset

embeddings = np.load("embeddings.npy")            # shape (N, D)
result = select_coreset(embeddings, budget=100_000, device="auto")

result.indices          # sorted positions of the kept rows
result.effective_eta    # covering radius achieved
result.keep_fraction    # kept / total
```

Main arguments of `select_coreset`:

| Argument | Default | Meaning |
|---|---|---|
| `budget` / `eta` | – | Exactly one: rows to keep, or covering radius |
| `metric` | `"L2"` | `"L2"`, `"L1"` or `"L∞"` |
| `groups` | `None` | Per-row labels for stratification |
| `partition_size` | 50,000 | Cell size for large inputs |
| `device` | `"auto"` | `"auto"` (CUDA if available), `"cpu"`, `"cuda"`, `"mps"`, … |
| `seed` | 0 | Seeds the partitioning and the first anchor of each cell |

`compute_mfc(vectors, eta)` and `compute_mfc_fixed_k(vectors, k)` are the
underlying algorithms, without partitioning.

### Prune a HuggingFace dataset

```python
from datasets import load_dataset
from compresso import prune_dataset, save_pruned

ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")
pruned, report, indices = prune_dataset(
    ds,
    keep_fraction=0.25,            # or budget=..., or eta=...
    text_columns="messages",       # plain text or chat conversations
    stratify_column="source",      # optional: keep the mixture proportions
    devices=["cuda:0", "cuda:1"],  # optional: multi-GPU embedding
    cache_dir="./emb_cache",       # optional: resumable embedding cache
)
save_pruned(pruned, report, indices, "./tulu-pruned")
```

Text columns may hold strings, chat messages (`role`/`content`) or
ShareGPT turns (`from`/`value`). Precomputed vectors can be passed with
`embeddings=` instead of `text_columns=`. The default embedding model is
`paraphrase-multilingual-MiniLM-L12-v2` (50+ languages); choose another
with `model_name=`.

`report` records sizes, η, the number of partitions and the embedding and
selection times.

## 4. Command line: `compresso-prune`

```bash
compresso-prune --dataset allenai/tulu-3-sft-mixture \
    --text_columns messages --stratify_column source \
    --keep_fraction 0.25 --output_dir ./tulu-pruned
```

| Option | Meaning |
|---|---|
| `--dataset` | Hub id, local `.json`/`.jsonl`/`.parquet`/`.csv`/`.tsv` file, or a `save_to_disk` directory |
| `--dataset_config`, `--split` | Hub config and split (default `train`) |
| `--text_columns` / `--embeddings` | Columns to embed, or a precomputed `.npy` |
| `--budget` / `--keep_fraction` / `--eta` / `--wall_clock_hours` | Target size (exactly one) |
| `--samples_per_second`, `--num_epochs`, `--overhead_fraction` | Used with `--wall_clock_hours` (section 5) |
| `--model_name`, `--devices`, `--embed_batch_size`, `--cache_dir` | Embedding |
| `--metric`, `--partition_size`, `--device`, `--seed` | Selection |

The output directory holds the pruned dataset (load it with
`datasets.load_from_disk`), `compresso_report.json` and
`compresso_indices.npy` (kept row positions in the input).

## 5. Pruning for a compute budget

When the training time is fixed, Compresso computes how many examples fit:

```text
rows = hours × 3600 × (1 − overhead_fraction) × samples_per_second / epochs
```

Measure `samples_per_second` with a short pilot training run on the same
hardware and settings (for SPEFTR and other Hugging Face trainers, it is
`train_samples_per_second` in the run's metrics). `overhead_fraction`
(default 0.1) reserves time for loading, evaluation and checkpoints.

```python
from compresso import budget_to_num_examples
budget_to_num_examples(48, samples_per_second=40, num_epochs=1)   # 6,220,800
```

```bash
compresso-prune --dataset my/data --text_columns messages \
    --wall_clock_hours 48 --samples_per_second 40 --output_dir ./pruned
```

## 6. Fine-tuning with SPEFTR

`integrations/speftr/examples/compresso/` is a recipe for
[SPEFTR](https://github.com/lrei/simple_peft_recipe): it holds out
evaluation rows, prunes the rest with Compresso to fit a training budget,
trains a LoRA adapter with `PESFT`, and prints a before/after table of
training time, GPU-hours, peak memory and evaluation loss. A Slurm template
covers a 3–4M-row dataset on 4× A100 GPUs for 2 days.

Step-by-step instructions: [recipe README](../integrations/speftr/examples/compresso/README.md).

## 7. Interactive UI

```bash
streamlit run main.py
```

1. **Data source**: choose an image dataset (2D toy manifold, MNIST,
   FashionMNIST, CIFAR-10, or a local folder with one subfolder per class),
   a text dataset (AG News, STS Benchmark, SentEval: SST-2, TREC, MR, MRPC)
   or *Custom Text* (pasted text, split into sentences and clustered), and
   the number of samples. Datasets are downloaded on first use.
2. **Text embedding** (text datasets): TF-IDF, or SBERT with a choice of
   SentenceTransformer models.
3. **Parameters**: metric (L2, L1, L∞), mode (*Fixed Radius η* or *Fixed
   Budget k*) and its value, projection (PCA or t-SNE) and the opacity of
   the drawn η-balls.
4. The coreset is drawn over the data, with a gallery of kept examples
   (images or text) and, for text, a word cloud per class.
5. **Training**: set epochs and learning rate and press **Execute
   Training** to train a classifier on the coreset and follow its loss
   curve.
6. **POT analysis**: sweep several coreset sizes, train one model per
   size and report clean accuracy, robust accuracy under an FGSM attack,
   worst-class accuracy and compression, with the Pareto front between any
   two of them.

Progress and compression statistics are also logged in the terminal.

## 8. REST API

```bash
uvicorn api:app --port 8000
```

Interactive documentation: `http://localhost:8000/docs`; OpenAPI
specification: `http://localhost:8000/openapi.json`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /mfc/fixed-radius` | Coreset for a covering radius η (`vectors`, `eta`, `metric`) |
| `POST /mfc/fixed-budget` | Coreset of k rows (`vectors`, `k`, `metric`) |
| `POST /project` | 2-D PCA or t-SNE projection |
| `POST /pareto` | Pareto-optimal rows of a score matrix |
| `POST /datasets/load` | Load and embed a built-in or HuggingFace dataset server-side |
| `POST /train` | Train a classifier on given vectors and labels; returns clean, FGSM-robust and worst-class accuracy |

Example:

```bash
curl -X POST localhost:8000/mfc/fixed-budget -H 'Content-Type: application/json' \
     -d '{"vectors": [[0.1, 0.2], [0.9, 0.8], [0.5, 0.5]], "k": 2}'
```

The API has no authentication. Run it on a trusted network or behind
your own gateway.

## 9. Performance

Measured selection time (random unit vectors, D = 384, keeping 10%,
`partition_size` 50,000; `benchmarks/benchmark_selection.py`):

| Rows | Device | Time |
|---|---|---|
| 50,000 | Apple M3 Max CPU | 16.6 s |
| 200,000 | Apple M3 Max CPU | 65.5 s |
| 200,000 | Apple M3 Max GPU (MPS) | 37.8 s |

Time grows about linearly with the number of rows at a fixed keep
fraction, and with the keep fraction itself. Run the benchmark on your own
hardware with
`python benchmarks/benchmark_selection.py --sizes 200000 1000000 --device cuda`.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `sentence-transformers is not installed` | `pip install "compresso[hf]"` |
| Selection is slow on millions of rows | Use a GPU (`--device cuda`), or lower `--partition_size` |
| Embedding job interrupted | Rerun with the same `--cache_dir`; finished chunks are reused |
| Out of RAM while embedding | Texts of all rows are held in memory; use a machine with more RAM or prune a shard at a time |
| Coreset loses a rare label | Pass `--stratify_column` / `stratify_column=` |
| Want a fixed quality level rather than a size | Use `--eta`; check `effective_eta` in the report to compare runs |

Contact: Tong Chen, University of Copenhagen — [toch@di.ku.dk](mailto:toch@di.ku.dk)
