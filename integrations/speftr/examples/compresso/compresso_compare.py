r"""Before/after table: training compute with and without Compresso.

Reads the ``train_metrics.json`` that ``PESFT`` writes for each run and the
``compresso_report.json`` of each data directory, and prints a Markdown
table (rows trained, wall time, samples/s, GPU-hours, peak memory, eval
loss). A run that was not trained to the end (e.g. the full 3-4M rows do
not fit the budget) can be given as a pilot: its full-data time is then
*projected* from the pilot throughput and marked as such.

Usage:
    uv run python -m examples.compresso.compresso_compare \
        --run "full (pilot)=./models/compresso-pilot:./data/compresso-full" \
        --run "MFC 10%=./models/speftr-compresso:./data/compresso-pruned" \
        --n_gpus 4

No GPU and no speftr import needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


COLUMNS = (
    "Run", "Train rows", "Kept", "Epochs", "Train time (h)", "Samples/s",
    "GPU-hours", "Peak mem (GiB)", "Eval loss", "Selection time (min)",
)


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _rows_in(data_dir: Path) -> int | None:
    info = _load(data_dir / "train" / "state.json")
    if not info:
        return None
    from datasets import load_from_disk  # only when needed
    return len(load_from_disk(str(data_dir / "train")))


def row(name: str, model_dir: Path, data_dir: Path, n_gpus: int, epochs: float) -> list[str]:
    """One table row from a run's metrics and its data's Compresso report."""
    metrics = _load(model_dir / "train_metrics.json")
    report = _load(data_dir / "compresso_report.json")
    n_rows = report.get("n_selected") or _rows_in(data_dir)
    n_total = report.get("n_total")
    sps = metrics.get("train_samples_per_second")
    runtime = metrics.get("train_runtime")
    trained_epochs = metrics.get("epoch")
    projected = False
    if sps and n_rows and (trained_epochs is None or trained_epochs < 0.99 * epochs):
        runtime = n_rows * epochs / sps  # pilot: project the full run
        projected = True
    hours = runtime / 3600 if runtime else None
    select_s = (report.get("embed_seconds") or 0) + (report.get("select_seconds") or 0)

    def fmt(value: object, spec: str) -> str:
        return "–" if value is None else format(value, spec)

    star = "*" if projected else ""
    return [
        name,
        fmt(n_rows, ","),
        "–" if not (n_rows and n_total) else f"{100 * n_rows / n_total:.1f}%",
        fmt(epochs if projected else trained_epochs, ".2g"),
        fmt(hours, ".2f") + star,
        fmt(sps, ".2f"),
        (fmt(hours * n_gpus, ".1f") + star) if hours else "–",
        fmt(metrics.get("peak_memory_allocated_gib"), ".1f"),
        "–" if projected else fmt(metrics.get("eval_loss"), ".4f"),
        fmt(select_s / 60 if select_s else None, ".1f"),
    ]


def main() -> None:
    """Print the comparison table."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True,
                        help="NAME=MODEL_DIR:DATA_DIR (repeatable)")
    parser.add_argument("--n_gpus", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=float, default=1.0,
                        help="Epochs a pilot run is projected to (default: 1)")
    args = parser.parse_args()

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for spec in args.run:
        name, _, dirs = spec.partition("=")
        model_dir, _, data_dir = dirs.partition(":")
        cells = row(name, Path(model_dir), Path(data_dir), args.n_gpus, args.num_train_epochs)
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("\n\\* projected from pilot throughput (rows x epochs / samples/s), not measured.")


if __name__ == "__main__":
    main()
