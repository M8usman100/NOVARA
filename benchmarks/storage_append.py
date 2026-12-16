"""Measure SQLite append scaling for one context/action pair.

Run with: python -m benchmarks.storage_append --observations 20000
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from time import perf_counter

from novara_storage import SQLiteExperienceStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=int, default=20_000)
    parser.add_argument("--interval", type=int, default=1_000)
    args = parser.parse_args()
    if args.observations < 1 or args.interval < 1:
        parser.error("observations and interval must be positive")

    with tempfile.TemporaryDirectory() as directory:
        store = SQLiteExperienceStore(Path(directory) / "storage-benchmark.sqlite3")
        started = previous = perf_counter()
        for index in range(1, args.observations + 1):
            store.append("single-context", "single-action", float(index % 7))
            if index % args.interval == 0 or index == args.observations:
                now = perf_counter()
                elapsed = now - previous
                total = now - started
                batch = min(args.interval, index)
                print(
                    f"observations={index} batch_seconds={elapsed:.6f} "
                    f"batch_ms_per_write={elapsed * 1000 / batch:.4f} "
                    f"total_seconds={total:.3f}",
                    flush=True,
                )
                previous = now


if __name__ == "__main__":
    main()
