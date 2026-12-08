"""
compresso-prune — command-line MFC pruning of a HuggingFace dataset.

    compresso-prune --dataset allenai/wildguardmix --dataset_config wildguardtrain \
        --text_columns prompt --stratify_column prompt_harm_label \
        --keep_fraction 0.25 --output_dir ./data/wildguard-mfc25

Budget from compute instead of a fraction:

    compresso-prune --dataset my/sft-4M --text_columns messages \
        --wall_clock_hours 48 --samples_per_second 40 --num_epochs 1 \
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --cache_dir ./emb_cache \
        --output_dir ./data/sft-mfc
"""

from __future__ import annotations

import argparse
import json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="compresso-prune",
        description="Prune a HuggingFace dataset to an MFC coreset (Compresso).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_argument_group("data")
    src.add_argument("--dataset", required=True,
                     help="Hub id, local data file (.json/.jsonl/.parquet/.csv) or save_to_disk dir")
    src.add_argument("--dataset_config", default=None)
    src.add_argument("--split", default="train")
    src.add_argument("--text_columns", nargs="+", required=False,
                     help="Column(s) embedded for selection (strings or chat message lists)")
    src.add_argument("--embeddings", default=None,
                     help="Precomputed (N, D) .npy embeddings instead of --text_columns")
    src.add_argument("--stratify_column", default=None,
                     help="Cover each label separately to keep the label balance")

    tgt = p.add_argument_group("target size (pick one)")
    g = tgt.add_mutually_exclusive_group(required=True)
    g.add_argument("--budget", type=int, help="Rows to keep")
    g.add_argument("--keep_fraction", type=float, help="Fraction of rows to keep (0–1]")
    g.add_argument("--eta", type=float, help="Covering radius (keeps as many rows as needed)")
    g.add_argument("--wall_clock_hours", type=float,
                   help="Training budget in hours; needs --samples_per_second")
    tgt.add_argument("--samples_per_second", type=float,
                     help="Measured training throughput of the whole job (all GPUs)")
    tgt.add_argument("--num_epochs", type=float, default=1)
    tgt.add_argument("--overhead_fraction", type=float, default=0.1)

    emb = p.add_argument_group("embedding / selection")
    emb.add_argument("--model_name", default="paraphrase-multilingual-MiniLM-L12-v2")
    emb.add_argument("--devices", nargs="+", default=None, help="e.g. cuda:0 cuda:1")
    emb.add_argument("--embed_batch_size", type=int, default=128)
    emb.add_argument("--cache_dir", default=None, help="Resumable embedding cache")
    emb.add_argument("--metric", default="L2", choices=["L2", "L1", "Linf"])
    emb.add_argument("--partition_size", type=int, default=50_000)
    emb.add_argument("--device", default="auto", help="Device for the covering step")
    emb.add_argument("--seed", type=int, default=0)

    p.add_argument("--output_dir", required=True, help="Where to save_to_disk the pruned dataset")
    return p


def load_any(path, config=None, split="train"):
    import os
    from datasets import load_dataset, load_from_disk
    if os.path.isdir(path) and os.path.exists(os.path.join(path, "dataset_info.json")):
        return load_from_disk(path)
    if os.path.isdir(path) and os.path.exists(os.path.join(path, "dataset_dict.json")):
        return load_from_disk(path)[split]
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if os.path.isfile(path) and ext in {"json", "jsonl", "parquet", "csv", "tsv", "arrow"}:
        kind = {"jsonl": "json", "tsv": "csv"}.get(ext, ext)
        kwargs = {"delimiter": "\t"} if ext == "tsv" else {}
        return load_dataset(kind, data_files=path, split="train", **kwargs)
    return load_dataset(path, config, split=split)


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    from .hf import prune_dataset, save_pruned
    from .selection import budget_to_num_examples, log_terminal

    if args.text_columns is None and args.embeddings is None:
        raise SystemExit("Give --text_columns or --embeddings.")

    budget = args.budget
    if args.wall_clock_hours is not None:
        if args.samples_per_second is None:
            raise SystemExit("--wall_clock_hours needs --samples_per_second.")
        budget = budget_to_num_examples(args.wall_clock_hours, args.samples_per_second,
                                        args.num_epochs, args.overhead_fraction)
        log_terminal(f"Compute budget → {budget} training examples")

    ds = load_any(args.dataset, args.dataset_config, args.split)
    embeddings = np.load(args.embeddings, mmap_mode="r") if args.embeddings else None
    pruned, report, indices = prune_dataset(
        ds, budget=budget, keep_fraction=args.keep_fraction, eta=args.eta,
        text_columns=args.text_columns, embeddings=embeddings,
        stratify_column=args.stratify_column, model_name=args.model_name,
        devices=args.devices, embed_batch_size=args.embed_batch_size,
        cache_dir=args.cache_dir, metric=args.metric,
        partition_size=args.partition_size, device=args.device, seed=args.seed,
    )
    report["source"] = {"dataset": args.dataset, "config": args.dataset_config,
                        "split": args.split}
    if args.wall_clock_hours is not None:
        report["compute_budget"] = {
            "wall_clock_hours": args.wall_clock_hours,
            "samples_per_second": args.samples_per_second,
            "num_epochs": args.num_epochs,
            "overhead_fraction": args.overhead_fraction,
        }
    save_pruned(pruned, report, indices, args.output_dir)
    print(json.dumps({k: report[k] for k in ("n_total", "n_selected", "keep_fraction",
                                              "effective_eta")}, default=str))


if __name__ == "__main__":
    main()
