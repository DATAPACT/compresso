### Compresso 0.2.0

- Release date: 2026-12-09
- Repository: https://github.com/DATAPACT/compresso
- Release/tag: https://github.com/DATAPACT/compresso/releases/tag/v0.2.0
- Release owner/contact: Tong Chen, University of Copenhagen (UCPH)
- Previous version: N/A (first versioned release; the year-1 release was an untagged Streamlit application)
- Status: beta

### Summary
Compresso 0.2.0 turns the year-1 Streamlit demonstrator into an installable
Python library for Minimal Finite Covering (MFC) dataset pruning that runs on
datasets with millions of rows. It adds text dataset support, a command-line
tool, a way to size the pruned dataset from a compute budget, and an
integration with SPEFTR (Simple Parameter-Efficient Fine-Tuning Recipe, JSI).
It benefits teams that fine-tune models under a limited compute budget, and
DataPACT partners who want to add a pruning step to their training pipelines.

### Tool update
New:
- **Python package `compresso`**, installable with pip from the repository
  (`pyproject.toml`). Its core (`compresso.selection`) depends only on NumPy,
  PyTorch and Scikit-learn. The Streamlit UI and the other front ends are
  optional extras.
- **Scalable selection** (`select_coreset`): fixed-budget (greedy k-center)
  or fixed-radius (greedy set cover) MFC. Large inputs are split into
  k-means cells that share the budget in proportion to their size. Optional
  stratification per label, and CPU, CUDA or Apple MPS execution.
- **Text embeddings** (`compresso.embed`): SentenceTransformer encoding,
  multilingual by default, on one or several GPUs, with a chunked cache that
  lets interrupted jobs resume. Supports plain text, chat messages and
  ShareGPT conversations.
- **HuggingFace datasets integration** (`prune_dataset`, `save_pruned`):
  prune a `datasets.Dataset` and save it with a JSON report (sizes,
  covering radius, timings) and the kept row indices.
- **Command-line tool `compresso-prune`**.
- **Compute budget sizing** (`budget_to_num_examples`, `--wall_clock_hours`):
  converts training hours and measured throughput into a row count.
- **SPEFTR recipe** (`integrations/speftr/examples/compresso/`): prune →
  LoRA training with `PESFT` → before/after compute table, with a Slurm
  template for 3–4M rows on 4× A100 over 2 days.
- **Selection benchmark** (`benchmarks/benchmark_selection.py`).
- **Streamlit UI extended**: text datasets (AG News, STS Benchmark, SentEval
  SST-2/TREC/MR/MRPC, custom text) with TF-IDF or SBERT embeddings; L1/L2/L∞
  metrics; fixed-budget mode next to fixed-radius; word clouds of the kept
  text; POT (Pareto Optimal Trade-off) analysis across coreset sizes, with
  clean, FGSM-robust and worst-class accuracy.
- **REST API** (`api.py`, FastAPI) with an OpenAPI specification: MFC
  selection, projection, Pareto front, dataset loading and training
  endpoints.

Changed:
- The MFC algorithms run on any PyTorch device. The fixed-budget mode can
  start from a seeded random anchor.

Performance (measured, Apple M3 Max, D = 384, keeping 10%): 200,000 rows are
selected in 65.5 s on CPU and 37.8 s on the GPU (MPS). The cost grows about
linearly with the number of rows.

Removed/deprecated: none.

### Requirements and compatibility
- Supported platforms/runtimes: Python ≥ 3.9 with CPU, NVIDIA CUDA or Apple
  MPS. Tested on macOS (Python 3.13, CPU and MPS). The package is pure
  Python, so it should also run on Linux and Windows, but this has not been
  tested yet. The SPEFTR recipe follows SPEFTR's own
  requirements (Linux, NVIDIA GPU, Python 3.13/3.14, `uv`).
- Dependencies/integrations: NumPy ≥ 1.24, PyTorch ≥ 2.0, Scikit-learn ≥ 1.2;
  optional `datasets` ≥ 2.16 and `sentence-transformers` ≥ 2.6 (`[hf]`);
  Streamlit, Plotly, Pandas, Torchvision, Pillow, Matplotlib, WordCloud
  (`[ui]`); FastAPI, Uvicorn, Pydantic (`[api]`); SPEFTR
  (https://github.com/lrei/simple_peft_recipe).
- Compatibility with previous versions: the Streamlit UI (`main.py`) is
  launched as before (`streamlit run main.py`).
- Known limitations:
  - The SPEFTR recipe's pruning and comparison steps are tested on CPU. The
    training step and the 4× A100 Slurm pipeline have not yet been run, so
    the before/after training compute table is not yet filled.
  - Selection time on large datasets has been measured up to 200,000 rows
    on an Apple M3 Max. Figures for millions of rows and for A100 GPUs are
    extrapolations until measured.
  - With partitioning, the covering-radius guarantee holds within each
    k-means cell. The report gives the largest cell radius.
  - Text pruning holds all texts in memory while embedding.

### Upgrade and migration
No migration is needed. Users of the year-1 application can keep running
`streamlit run main.py`; install the UI dependencies with `pip install -e ".[ui]"`
(add `api` for the REST server).

### Installation and deployment
Requires Python 3.9 or newer.

```bash
# Library: MFC selection only (NumPy, PyTorch, Scikit-learn)
pip install "compresso @ git+https://github.com/DATAPACT/compresso@v0.2.0"
# + HuggingFace datasets, SBERT embeddings and the compresso-prune CLI
pip install "compresso[hf] @ git+https://github.com/DATAPACT/compresso@v0.2.0"
# Streamlit UI and REST API: clone the repository, then
pip install -e ".[ui,api]"
streamlit run main.py          # UI
uvicorn api:app --port 8000    # REST API, docs at http://localhost:8000/docs
```

### Security, privacy, and data handling
- All processing (embedding, selection, training) runs locally on the
  operator's machine or cluster. Compresso sends no data to external
  services.
- Network access is needed only to download public models and datasets from
  the Hugging Face Hub (and torchvision datasets in the UI). It can be
  avoided by pre-downloading them and setting `HF_HUB_OFFLINE=1`.
- Written outputs: the pruned dataset, `compresso_report.json`,
  `compresso_indices.npy` and, when `cache_dir` is set, embedding vectors.
  Embeddings are derived from the dataset's text and should be stored and
  deleted under the same rules as the dataset itself.
- The REST API has no authentication or access control. Operators should
  expose it only on a trusted network or behind their own gateway.
- Gated datasets require the operator's own Hugging Face credentials, which
  Compresso does not store.

### Documentation
- Tool description: [docs/README.md](README.md)
- User guide: [docs/User_documentation.md](User_documentation.md)
- API/technical reference: REST API OpenAPI specification at `/openapi.json` (`/docs` when running `uvicorn api:app`); Python docstrings in `compresso/`; `compresso-prune --help`; SPEFTR recipe: [integrations/speftr/examples/compresso/README.md](../integrations/speftr/examples/compresso/README.md)

### Demo and media (if available)
- Demo video: N/A

## Acknowledgements
The development and integration of this tool was funded by the DataPACT project, EC Horizon Europe Grant Agreement No. 101189771 (https://cordis.europa.eu/project/id/101189771)
