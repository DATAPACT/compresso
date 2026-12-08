# Compresso: Minimal Finite Covering for Robust Dataset Condensation

Compresso is an analytical tool designed to facilitate the exploration of Minimal Finite Covering (MFC) as a rigorous framework for dataset condensation. Unlike standard dataset distillation methods that prioritize empirical performance at the cost of adversarial stability, this tool implements a robustness-aware approach by identifying a discrete skeleton $\mathcal{C}$ that forms an $\epsilon$-covering of the high-dimensional manifold $\mathcal{X}$. The theoretical foundation of Compresso ensures that models trained on the condensed set optimize a provable lower bound of the generalized adversarial loss.

<p float="left">
  <img src="overview.png" width="800" height="" />
</p>

## Installation and Environment Configuration

To deploy Compresso on a local system, a Python 3.8+ environment is required alongside several scientific computing libraries. Users should first clone the repository and navigate into the project directory to initialize the environment. The primary dependencies include PyTorch and Torchvision for model architecture and data ingestion, Streamlit for the interactive interface, Scikit-learn for manifold projections, and Plotly for geometric visualization. These can be installed by executing a single command through the package manager using pip install streamlit torch torchvision scikit-learn plotly pandas numpy pillow. It is recommended to perform this installation within a dedicated virtual environment to prevent dependency conflicts with existing system-level libraries.

## Operational Workflow and Data Ingestion

The application is executed by running the command streamlit ```streamlit run main.py``` in a terminal. Upon initialization, the user is presented with a sidebar for data ingestion where they can select from standard manifolds such as MNIST, FashionMNIST, and CIFAR-10. These datasets are automatically downloaded and cached locally to ensure efficient subsequent access. For researchers working with proprietary data, the tool supports a local folder mode where subdirectories within a specified path are treated as independent class labels. The ingestion pipeline flattens images into their high-dimensional feature representations for metric consistency.

## MFC Computation and Manifold Visualization

The core logic of Compresso resides in its greedy set-cover approximation algorithm which operates directly in the native high-dimensional space of the selected manifold. Users can adjust the covering radius $\epsilon$ to observe the phase transition between dense population and sparse skeletal representation. To visualize this high-dimensional covering, the tool offers both linear PCA and non-linear t-SNE projections. The visualization layer overlays the original manifold distribution with the selected MFC anchors and approximates the $\epsilon$-balls in the projected 2D plane. A live gallery of the core samples is provided to allow for semantic inspection of the anchors, ensuring that the selected subset captures the characteristic topology of each class.

## Robust Optimization and Terminal Monitoring

Compresso includes an integrated PyTorch training session that enables users to execute robust optimization sequences on the condensed set. By adjusting the learning rate and epoch count, researchers can monitor the convergence of a robust classifier trained exclusively on the MFC anchors. Throughout the entire process, the tool provides real-time feedback via timestamped logs in the terminal console. These logs detail the progress of the manifold covering, the percentage of data accounted for in each iteration, and the final compression efficiency. This transparency allows for a granular understanding of the computational cost and the mathematical guarantees associated with the resulting condensed dataset.

## Python Library (pip install)

The MFC selection logic is packaged as the `compresso` library. Its core needs only numpy, torch and scikit-learn. The Streamlit UI and the REST API are optional extras.

```bash
pip install "compresso @ git+https://github.com/DATAPACT/compresso"            # core: MFC selection
pip install "compresso[hf] @ git+https://github.com/DATAPACT/compresso"        # + HuggingFace datasets, SBERT, CLI
pip install "compresso[ui,api] @ git+https://github.com/DATAPACT/compresso"    # + Streamlit UI and FastAPI server
```

```python
from compresso import select_coreset, budget_to_num_examples, prune_dataset

# Any (N, D) embedding matrix -> coreset of 100k rows (greedy k-center per partition)
result = select_coreset(embeddings, budget=100_000, device="auto")
keep = result.indices            # sorted row positions; result.effective_eta = covering radius

# A HuggingFace dataset, embedded with SBERT, label balance preserved
pruned, report, indices = prune_dataset(ds, keep_fraction=0.25, text_columns="text",
                                        stratify_column="label")

# Compute budget -> rows: 48 h at a measured 40 samples/s, 1 epoch
n = budget_to_num_examples(48, 40, num_epochs=1)
```

The same pruning is available from the command line as `compresso-prune --help`. For millions of rows, `select_coreset` splits the data into k-means cells (`partition_size`, default 50,000) and covers each one with its share of the budget. Embeddings can be computed on several GPUs and cached so an interrupted job can resume (`--devices`, `--cache_dir`). `benchmarks/benchmark_selection.py` measures selection time. On an Apple M3 Max CPU, 200,000 rows reduced to 10% took 65 s.

### SPEFTR integration

`integrations/speftr/examples/compresso/` is a recipe for [SPEFTR](https://github.com/lrei/simple_peft_recipe). It takes a HuggingFace dataset and a compute budget, runs Compresso to produce the pruned dataset, and then trains it with `PESFT` (LoRA). It includes a Slurm template for a 3–4M-row dataset on 4× A100 for 2 days, and a before/after compute table. See its [README](integrations/speftr/examples/compresso/README.md).

## Source Work

This repository implements the minimal finite covering problem and its application, and is the official source code for paper "[Is Adversarial Training with Compressed Datasets Effective?](https://arxiv.org/abs/2402.05675)" (Chen & Selvan. 2025).

## Compresso -> POT

Pareto Optimal Tradeoff (POT) is a tool built on top of the Compresso toolset that add features to consider also fairness, and identify solutions that balance fairness, robustness, and quality requirements in the dataset. [Ongoing research](https://arxiv.org/abs/2602.23192) is steering methodology development to operationalize resource efficiency (by quantization or pruning) while maintaining algorithmic fairness of models. 
