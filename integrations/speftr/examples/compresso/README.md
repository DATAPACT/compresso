# Compresso: prune a large SFT set to fit a compute budget (SFT)

With a fixed compute budget (here 4× A100 for 2 days), a 3–4M-row
instruction set is often more than one epoch can cover. Rather than a
random subset, this example keeps a **Minimal Finite Covering (MFC)**
coreset ([Compresso](https://github.com/DATAPACT/compresso);
[Chen & Selvan, 2025](https://arxiv.org/abs/2402.05675)): rows chosen so
that every row of the full set lies within a small radius η of a kept row
in sentence-embedding space. Near-duplicates are dropped first and rare
regions are kept. Training itself is the plain `PESFT` recipe. Compresso
only decides which rows are trained on.

Status: the Compresso steps (`compresso_prune`, `compresso_compare`) are
tested on CPU with a small chat dataset. `compresso_train` and the Slurm
template follow `examples/big` but **have not yet been run on the 4× A100
setup**, so the before/after table below has no numbers yet.

## Files and speftr APIs

| File | What it does | speftr API |
|------|--------------|------------|
| `compresso_prune.py` | Holds out eval rows, embeds every train row (SentenceTransformer, multi-GPU, resumable cache), keeps an MFC coreset sized by the budget, `save_to_disk` | none (`compresso.prune_dataset`) |
| `compresso_train.py` | LoRA SFT on the coreset; `messages` or ShareGPT `conversations` rows | `PESFTConfig.get_argument_parser()` + example defaults, `PESFT(config)`, `load_model()`, `train(...)`, `save_model()` |
| `compresso_compare.py` | Before/after table from each run's `train_metrics.json` and `compresso_report.json` | none |
| `compresso.sbatch` | Full pipeline on one 4-GPU node: full split → pilot → prune → train → table | as above |

## Install

In the speftr clone, add Compresso's data extras to the environment:

```bash
uv pip install "compresso[speftr] @ git+https://github.com/DATAPACT/compresso"
```

Copy this directory to `examples/compresso/`. Compresso's core needs only
numpy, torch and scikit-learn; the `speftr` extra adds `datasets` and
`sentence-transformers`. It does not import Unsloth, so `compresso_prune`
runs before (and apart from) training.

## Data

Default: [`BAAI/Infinity-Instruct`](https://huggingface.co/datasets/BAAI/Infinity-Instruct),
config `3M`, ShareGPT `conversations` (gated with automatic approval:
accept the terms, then `hf auth login`). Any dataset with a `messages`
(role/content) or `conversations` (from/value) column works with
`--dataset`/`--dataset_config`. A smaller ungated alternative is
`allenai/tulu-3-sft-mixture` (939k rows, `messages`, `--dataset_config ''`;
`--stratify_column source` keeps the mixture proportions).

Rows are embedded as `role: content` lines (texts clipped to 4,000
characters; the default `paraphrase-multilingual-MiniLM-L12-v2` reads its
first 128 tokens). `--eval_size` rows (default 2,000) are held out *before*
pruning so every run is scored on the same eval rows.

## How the budget becomes a row count

```text
rows = wall_clock_hours × 3600 × (1 − overhead_fraction) × samples_per_second / epochs
```

`samples_per_second` is `train_samples_per_second` from the
`train_metrics.json` of a pilot run with the same GPUs and settings
(`--pilot_metrics`), so it already includes DDP, sequence lengths and
batching. `overhead_fraction` (default 0.1) leaves room for loading, eval,
checkpoints and the Compresso step. Rows are spread over k-means cells of
about `--partition_size` rows (and over `--stratify_column` labels) in
proportion to their size; each cell is covered by greedy k-center.

## Run

From the speftr repo root:

```bash
# 1. eval hold-out + full train split (baseline data, no pruning)
uv run python -m examples.compresso.compresso_prune --keep_fraction 1 \
    --output_dir ./data/compresso-full
# 2. pilot: 100 steps on the full data to measure throughput
uv run torchrun --standalone --nproc_per_node 4 -m examples.compresso.compresso_train \
    --data_dir ./data/compresso-full --max_steps 100 \
    --eval_strategy no --save_strategy no --output_dir ./models/compresso-pilot
# 3. prune to what 44 h of training can cover
uv run python -m examples.compresso.compresso_prune --wall_clock_hours 44 \
    --pilot_metrics ./models/compresso-pilot/train_metrics.json \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 --cache_dir ./cache/compresso-emb \
    --output_dir ./data/compresso-pruned
# 4. train on the coreset
uv run torchrun --standalone --nproc_per_node 4 -m examples.compresso.compresso_train \
    --data_dir ./data/compresso-pruned
# 5. before/after table
uv run python -m examples.compresso.compresso_compare --n_gpus 4 \
    --run "Full data (projected)=./models/compresso-pilot:./data/compresso-full" \
    --run "Compresso MFC=./models/speftr-compresso:./data/compresso-pruned"
```

Or all five steps in one job: `sbatch examples/compresso/compresso.sbatch`.
It works out the hours left after the pilot itself.

A fixed size instead of a budget: `--keep_fraction 0.1` or `--budget 300000`.
Quick test: `--max_rows 20000 --keep_fraction 0.1`.

Training defaults (`EXAMPLE_DEFAULTS`): `Qwen/Qwen3.5-4B` in bf16,
ChatML markers, response-only loss, `max_seq_length` 2048,
`max_batch_tokens` 16384, 8 rows × 4 GPUs = 32 rows per step, 1 epoch.
Every `PESFTConfig` flag still works. Check the rank for the pruned set
with [`speftr.lora_budget`](https://github.com/lrei/simple_peft_recipe/blob/main/docs/guide.md#7-checking-the-rank) on
`./data/compresso-pruned/train`.

## Hardware and results

### Compresso selection step (measured)

`benchmarks/benchmark_selection.py` in the Compresso repo, unit vectors
with D = 384 (the embedding size), keeping 10%, `partition_size` 50,000:

| Rows | Kept | Partitions | Device | Selection time |
|------|------|------------|--------|----------------|
| 50,000 | 5,000 | 1 | Apple M3 Max CPU | 16.6 s |
| 200,000 | 20,000 | 4 | Apple M3 Max CPU | 65.5 s |
| 200,000 | 20,000 | 4 | Apple M3 Max GPU (MPS) | 37.8 s |

The cost per row stays about the same as rows grow (each cell costs
`kept_in_cell × cell_size × D`). At 10% the CPU rate projects to about
20 minutes for 3.4M rows. Time grows with the kept fraction. Embedding
time is recorded in `compresso_report.json` (`embed_seconds`); it has not
been measured on A100 yet.

### Before/after training compute (to be filled from `compresso.sbatch`)

| Run | Train rows | Kept | Epochs | Train time (h) | GPU-hours | Peak mem (GiB) | Eval loss | Selection time (min) |
|-----|-----------|------|--------|----------------|-----------|----------------|-----------|----------------------|
| Full data (projected from pilot) | – | 100% | 1 | –\* | –\* | – | – | – |
| Random subset, same size | – | – | 1 | – | – | – | – | – |
| Compresso MFC | – | – | 1 | – | – | – | – | – |

\* The full 3–4M rows do not fit the 48 h budget, so that row is
projected from the pilot throughput (`compresso_compare` marks projected
cells). For the random baseline, run `compresso_train` on
`dataset.shuffle(seed).select(range(n))` of `./data/compresso-full/train`
with the same `n`. Peak memory should hardly change, because pruning
changes how many rows are trained and not the batch shape. What Compresso
cuts is training time and GPU-hours.

## Outputs

`compresso_prune --output_dir` holds a `DatasetDict` (`train`, `eval`),
`compresso_report.json` (sizes, covering radius η, partitions, budget
arguments, `embed_seconds`, `select_seconds`) and `compresso_indices.npy`
(kept positions in the post-hold-out train split). `compresso_train`
writes the usual PESFT outputs ([guard README](https://github.com/lrei/simple_peft_recipe/blob/main/examples/guard/README.md#outputs)).

## Pitfalls

- **The pilot must match the real run**: same GPUs, `--nproc_per_node`,
  batch size, `max_seq_length` and `max_batch_tokens`. Otherwise
  `samples_per_second`, and with it the row budget, is wrong.
- Pilot throughput includes warm-up, so the budget is slightly
  conservative. A longer pilot (`--max_steps`, `PILOT_STEPS`) gives a closer estimate.
- Coreset rows may be longer on average than random rows, because rare
  regions are kept. If the real run is slower than the pilot, lower
  `--wall_clock_hours` or set `max_steps`.
- The covering guarantee (every row within η of a kept row) holds per
  k-means cell. `effective_eta` in the report is the largest cell radius.
- `compresso_prune` loads all texts to embed them; 3.4M chat rows need
  tens of GB of RAM (the sbatch asks for 256 GB).
- Under `torchrun`, only `compresso_train` runs per rank. Run
  `compresso_prune` once, as a plain process.
