# Compresso

Powered by

[![UCPH](./images/ucph.jpg)](https://www.ku.dk/en)

## **General Description**
Compresso functions as an analytical instrument designed to operationalize Minimal Finite Covering (MFC) as a rigorous mathematical framework for dataset condensation. Unlike conventional dataset distillation techniques that often prioritize empirical accuracy at the expense of adversarial stability, this tool enforces a robustness-aware methodology by identifying a discrete skeleton that constitutes an epsilon-covering of the high-dimensional data manifold. By focusing on the geometric properties of the data distribution, Compresso ensures that models trained on the resulting condensed subset optimize a provable lower bound of the generalized adversarial loss, thereby providing theoretical guarantees that are frequently absent in heuristic condensation methods.

## **Related Compliance Aspects**
The software adheres to rigorous theoretical standards regarding adversarial robustness and manifold approximation. 

- It ensures that the data coresets preserve the geometric integrity of the original high-dimensional distribution within a specified covering radius. 
- Can be coupled with adversarial robustness guarantees

## **Main Goal/Functionalities**
The primary objective of Compresso is to reduce training data to a smaller, representative subset (coreset) with a guaranteed covering radius, so that models can be trained under a limited compute budget while keeping performance and robustness. Its functionalities are:

- **MFC coreset selection** in two modes: a fixed covering radius η (greedy set cover) or a fixed budget k (greedy k-center).
- **Scalable selection for large datasets** (millions of rows): the data are split into k-means cells, optionally per label, and each cell is covered with its share of the budget. Computation runs on CPU or GPU.
- **Text dataset pruning**: rows of a HuggingFace dataset (plain text or chat conversations) are embedded with a SentenceTransformer (SBERT) model, then pruned. Embedding can run on several GPUs, with a resumable cache.
- **Compute budget to dataset size**: converts training hours and a measured training throughput into the number of examples to keep.
- **Integration with SPEFTR** (Simple Parameter-Efficient Fine-Tuning Recipe): a recipe that prunes a dataset with Compresso before LoRA fine-tuning, with a before/after compute comparison.
- **Interactive exploration (Streamlit UI)**: image benchmarks (MNIST, FashionMNIST, CIFAR-10, local folders), text benchmarks (AG News, STS Benchmark, SentEval tasks) and custom text, with TF-IDF or SBERT embeddings. Choose the metric (L2, L1, L∞) and the mode (fixed radius η or fixed budget k), visualise the covering with PCA or t-SNE, inspect the kept examples (gallery, word cloud), and train a classifier on the condensed set.
- **Pareto Optimal Trade-off (POT) analysis**: in the UI, sweep the coreset size, measure clean accuracy, FGSM-robust accuracy and worst-class accuracy for each size, and plot the Pareto front against compression.
- **REST API (FastAPI)**: MFC selection, projection, Pareto front, dataset loading and training as HTTP endpoints, with an OpenAPI specification.


## **Architecture**
Compresso is a Python package (`compresso`) with optional front ends:

- `compresso.selection`: the MFC algorithms and the scalable partitioned selection (depends only on NumPy, PyTorch and Scikit-learn).
- `compresso.embed`: SentenceTransformer text embeddings with multi-GPU encoding and chunked caching.
- `compresso.hf`: pruning of HuggingFace `datasets.Dataset` objects.
- `compresso.cli`: the `compresso-prune` command-line tool.
- `integrations/speftr/`: the SPEFTR recipe (prune → train with `PESFT` → compare).
- `compresso.core`: dataset loaders, projections, training and Pareto computations shared by the UI and the API.
- `main.py`: the Streamlit application, using Scikit-learn for projections and Plotly for rendering.
- `api.py`: the FastAPI REST server.

The library core never imports the UI, so it can be installed and used on its own in training pipelines.


## **Screenshots**
<p float="left">
  <img src="images/overview.png" width="800" height="" />
</p>



## **Commercial Information**
The software is developed and maintained by UCPH and is distributed as an Open Source project under the MIT License.

## **Expected KPIs**
The evaluation framework quantifies the algorithmic success in balancing dataset sparsity with model fidelity. The specific performance benchmarks and optimization targets are detailed below:

| Optimization Objective | | Target Benchmark |
| :--- | :--- | :--- |
| Trade-off between efficiency (data budget), performance (ex: accuracy), and robustness (adversarial perturbation)	| Accuracy, efficiency (resource consumption), and robustness (adversarial accuracy)	| Reduction in resource consumption by 50% with <5% drop in robust accuracy |

## **Related Project Links**
- Source code: https://github.com/DATAPACT/compresso (upstream research repository: https://github.com/saintslab/compresso)
- SPEFTR (Simple Parameter-Efficient Fine-Tuning Recipe): https://github.com/lrei/simple_peft_recipe
- SPEFTR recipe for Compresso: [integrations/speftr/examples/compresso](../integrations/speftr/examples/compresso/README.md)


## **How To Install**
Requires Python 3.9 or newer.

```bash
# Library: MFC selection only (NumPy, PyTorch, Scikit-learn)
pip install "compresso @ git+https://github.com/DATAPACT/compresso@v0.2.0"
# + HuggingFace datasets, SBERT embeddings and the compresso-prune CLI
pip install "compresso[hf] @ git+https://github.com/DATAPACT/compresso@v0.2.0"
# Streamlit UI and REST API: clone the repository, then
pip install -e ".[ui,api]"
```


## **How To Use**
**As a library**

```python
from compresso import select_coreset, prune_dataset

result = select_coreset(embeddings, budget=100_000)   # (N, D) array -> 100k rows
pruned, report, indices = prune_dataset(ds, keep_fraction=0.25, text_columns="text")
```

**From the command line**

```bash
compresso-prune --dataset <hub id or file> --text_columns text \
    --keep_fraction 0.25 --output_dir ./pruned
```

**With SPEFTR**: see the [recipe README](../integrations/speftr/examples/compresso/README.md).

**Interactive UI**: run `streamlit run main.py`, choose a dataset, embedding, metric and covering radius or budget in the sidebar, inspect the covering in PCA or t-SNE, launch the training session to evaluate the condensed set, and run the POT analysis.

**REST API**: run `uvicorn api:app --port 8000`; the interactive documentation is served at `http://localhost:8000/docs`.

Full guide: [User documentation](User_documentation.md).


## **Other Information**
Current version: 0.2.0 (end-of-year 2 release). Release notes: [2nd Year Technical Release](2nd_Year_Technical_Release.md).


## **OpenAPI Specification**
The REST API (`api.py`, FastAPI) publishes its OpenAPI specification at `/openapi.json` and interactive documentation at `/docs` once started with `uvicorn api:app --port 8000`. Endpoints: `GET /health`, `POST /mfc/fixed-radius`, `POST /mfc/fixed-budget`, `POST /project`, `POST /pareto`, `POST /datasets/load`, `POST /train`.


## **Additional Links**
This repository implements the minimal finite covering problem and its application, and is the official source code for paper "[Is Adversarial Training with Compressed Datasets Effective?](https://arxiv.org/abs/2402.05675)" (Chen & Selvan. 2025).

## Compresso -> POT 
 
Pareto Optimal Tradeoff (POT) is a tool built on top of the Compresso toolset that add features to consider also fairness, and identify solutions that balance fairness, robustness, and quality requirements in the dataset. [Ongoing research](https://arxiv.org/abs/2602.23192) is steering methodology development to operationalize resource efficiency (by quantization or pruning) while maintaining algorithmic fairness of models.
## **Expected KPIs for POT**
The evaluation framework quantifies the trade-off between efficiency, performance and fairness of models.

| Optimization Objective | | Target Benchmark |
| :--- | :--- | :--- |
|Trade-off between efficiency (model capacity), performance (ex: accuracy), and fairness| Accuracy, efficiency (resource consumption), and fairness	| Reduction in resource consumption by 50% with < 10% drop in fairness metrics like accuracy gap|

