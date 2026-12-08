r"""Prune a large SFT dataset with Compresso (MFC) to fit a training budget.

Step 1 of the Compresso recipe. Runs without Unsloth or ``speftr``: it only
reads the dataset, embeds every row with a SentenceTransformer, keeps an MFC
coreset and writes a ``DatasetDict`` (``train`` = coreset, ``eval`` = rows
held out *before* pruning, so the eval loss stays comparable across runs)
for ``compresso_train`` to load.

The coreset size comes from one of:

- ``--wall_clock_hours`` and the throughput of a short pilot run
  (``--pilot_metrics <pilot output_dir>/train_metrics.json``, or
  ``--samples_per_second``): as many rows as the training job can see in
  that time, for ``--num_train_epochs`` epochs;
- ``--budget`` rows, or ``--keep_fraction`` of the train rows.

``--keep_fraction 1`` skips Compresso and writes the full split, for a
baseline run with the same eval rows.

Usage:
    uv run python -m examples.compresso.compresso_prune --keep_fraction 0.1
    uv run python -m examples.compresso.compresso_prune \
        --wall_clock_hours 40 --pilot_metrics ./models/compresso-pilot/train_metrics.json \
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --cache_dir ./cache/compresso-emb

Recipe, timings and the before/after table: ``examples/compresso/README.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Final

import numpy as np
from datasets import DatasetDict, load_dataset

from compresso import budget_to_num_examples, prune_dataset


DEFAULT_DATASET: Final[str] = "BAAI/Infinity-Instruct"
DEFAULT_DATASET_CONFIG: Final[str] = "3M"
DEFAULT_EVAL_SIZE: Final[int] = 2000
# Columns tried in order when --text_columns is not given.
CONVERSATION_COLUMNS: Final[tuple[str, ...]] = ("messages", "conversations")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser.

    Returns:
        Parser for data, budget, embedding and output options.
    """
    parser = argparse.ArgumentParser(
        description="Prune an SFT dataset with Compresso (MFC) for PESFT."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help=f"Hub id or local data file (default: {DEFAULT_DATASET})")
    parser.add_argument("--dataset_config", default=DEFAULT_DATASET_CONFIG,
                        help=f"Hub config (default: {DEFAULT_DATASET_CONFIG}; '' for none)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text_columns", nargs="+", default=None,
                        help="Columns embedded for selection (default: messages or conversations)")
    parser.add_argument("--stratify_column", default=None,
                        help="Keep this column's label balance (e.g. 'source' of a mixture)")
    parser.add_argument("--eval_size", type=int, default=DEFAULT_EVAL_SIZE,
                        help=f"Rows held out for the eval loss (default: {DEFAULT_EVAL_SIZE})")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Use only the first N rows (quick tests)")

    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--wall_clock_hours", type=float,
                        help="Hours of training the pruned set must fit in")
    target.add_argument("--budget", type=int, help="Rows to keep")
    target.add_argument("--keep_fraction", type=float, help="Fraction of rows to keep; 1 = no pruning")
    parser.add_argument("--pilot_metrics", default=None,
                        help="train_metrics.json of a pilot run on the same GPUs")
    parser.add_argument("--samples_per_second", type=float, default=None,
                        help="Training throughput of the whole job, instead of --pilot_metrics")
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--overhead_fraction", type=float, default=0.1,
                        help="Share of --wall_clock_hours kept for loading, eval, saving (default: 0.1)")

    parser.add_argument("--embedding_model", default="paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--devices", nargs="+", default=None,
                        help="GPUs for embedding, e.g. cuda:0 cuda:1 cuda:2 cuda:3")
    parser.add_argument("--embed_batch_size", type=int, default=256)
    parser.add_argument("--cache_dir", default=None,
                        help="Resumable embedding cache (recommended for millions of rows)")
    parser.add_argument("--partition_size", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output_dir", default="./data/compresso-pruned")
    return parser


def target_rows(args: argparse.Namespace, n_train: int) -> int:
    """Number of train rows to keep, from the budget options.

    Args:
        args: Parsed options.
        n_train: Train rows available after the eval hold-out.

    Returns:
        Row count, at most ``n_train``.
    """
    if args.budget is not None:
        return min(args.budget, n_train)
    if args.keep_fraction is not None:
        return max(1, min(n_train, round(args.keep_fraction * n_train)))
    throughput = args.samples_per_second
    if args.pilot_metrics:
        with Path(args.pilot_metrics).open(encoding="utf-8") as handle:
            throughput = float(json.load(handle)["train_samples_per_second"])
    if throughput is None:
        raise SystemExit("--wall_clock_hours needs --pilot_metrics or --samples_per_second")
    rows = budget_to_num_examples(args.wall_clock_hours, throughput,
                                  args.num_train_epochs, args.overhead_fraction)
    print(f"Budget: {args.wall_clock_hours} h x {throughput:.2f} samples/s "
          f"/ {args.num_train_epochs} epochs -> {rows} rows")
    return min(rows, n_train)


def main() -> None:
    """Hold out eval rows, prune the rest, save both with a report.

    Returns:
        None. ``--output_dir`` gets a ``DatasetDict`` (``train``, ``eval``),
        ``compresso_report.json`` and ``compresso_indices.npy``.
    """
    args = build_parser().parse_args()
    start = time.time()
    if Path(args.dataset).is_file():
        kind = Path(args.dataset).suffix.lstrip(".").replace("jsonl", "json")
        dataset = load_dataset(kind, data_files=args.dataset, split="train")
    else:
        dataset = load_dataset(args.dataset, args.dataset_config or None, split=args.split)
    if args.max_rows:
        dataset = dataset.select(range(min(args.max_rows, len(dataset))))
    split = dataset.train_test_split(test_size=args.eval_size, seed=args.seed)
    train, eval_rows = split["train"], split["test"]
    load_seconds = time.time() - start

    text_columns = args.text_columns or [
        next(c for c in CONVERSATION_COLUMNS if c in train.column_names)
    ]
    keep = target_rows(args, len(train))

    report: dict[str, object]
    indices = None
    if keep >= len(train):
        print(f"Keeping all {len(train)} train rows (no pruning).")
        pruned = train
        report = {"n_total": len(train), "n_selected": len(train), "keep_fraction": 1.0}
    else:
        pruned, report, indices = prune_dataset(
            train, budget=keep, text_columns=text_columns,
            stratify_column=args.stratify_column, model_name=args.embedding_model,
            devices=args.devices, embed_batch_size=args.embed_batch_size,
            cache_dir=args.cache_dir, partition_size=args.partition_size, seed=args.seed,
        )

    report.update({
        "dataset": args.dataset, "dataset_config": args.dataset_config,
        "eval_size": len(eval_rows), "load_seconds": load_seconds,
        "total_seconds": time.time() - start, "seed": args.seed,
        "budget_args": {k: getattr(args, k) for k in (
            "wall_clock_hours", "budget", "keep_fraction", "pilot_metrics",
            "samples_per_second", "num_train_epochs", "overhead_fraction")},
    })
    DatasetDict({"train": pruned, "eval": eval_rows}).save_to_disk(args.output_dir)
    if indices is not None:  # positions in the post-hold-out train split
        np.save(Path(args.output_dir) / "compresso_indices.npy", indices)
    with (Path(args.output_dir) / "compresso_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(f"Saved {len(pruned)} train / {len(eval_rows)} eval rows to {args.output_dir} "
          f"in {report['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
