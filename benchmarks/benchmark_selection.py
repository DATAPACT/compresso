"""
Time Compresso's MFC selection step at increasing dataset sizes.

Uses random unit vectors of SBERT size (D=384) so the numbers isolate the
covering step (embedding time is model/GPU-bound and reported separately by
compresso_prune). Prints a Markdown table and, with --json, raw results.

    python benchmarks/benchmark_selection.py --sizes 50000 200000 1000000 --device cpu
    python benchmarks/benchmark_selection.py --sizes 1000000 4000000 --device cuda
"""

import argparse
import json
import platform
import time

import numpy as np
import torch

from compresso import select_coreset


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[50_000, 200_000])
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--keep_fraction", type=float, default=0.1)
    p.add_argument("--partition_size", type=int, default=50_000)
    p.add_argument("--device", default="auto")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    hw = torch.cuda.get_device_name(0) if dev.startswith("cuda") else platform.processor() or platform.machine()
    rows, raw = [], []
    for n in args.sizes:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((n, args.dim), dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        budget = int(args.keep_fraction * n)
        t = time.time()
        r = select_coreset(x, budget=budget, partition_size=args.partition_size,
                           device=dev, verbose=False)
        secs = time.time() - t
        raw.append({"n": n, "budget": budget, "seconds": secs, "partitions": r.n_partitions,
                    "eta": r.effective_eta, "device": dev, "hardware": hw})
        rows.append(f"| {n:,} | {budget:,} | {r.n_partitions} | {secs:.1f} | {r.effective_eta:.3f} |")
        print(f"N={n:,} done in {secs:.1f}s", flush=True)

    print(f"\nHardware: {hw} ({dev}), D={args.dim}, keep={args.keep_fraction:.0%}, "
          f"partition_size={args.partition_size:,}\n")
    print("| Rows | Kept | Partitions | Selection time (s) | Covering radius η |")
    print("|---|---|---|---|---|")
    print("\n".join(rows))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(raw, fh, indent=2)


if __name__ == "__main__":
    main()
