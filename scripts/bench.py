#!/usr/bin/env python3
"""Benchmark the Rust ONNX Privacy Filter forward pass.

This mirrors the shape of localai-org/privacy-filter.cpp's `bench_torch.py`:
the Rust binary loads the model once, builds exact token-count inputs from a
PII-shaped seed paragraph, runs warmups, times repeated forward passes, and
prints a markdown table with forward latency and tokens/sec.

Examples:
  python3 scripts/bench.py
  python3 scripts/bench.py --lengths 189,756 --warmup 1 --iters 3
  python3 scripts/bench.py --release
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_LENGTHS = "189,756,2898,11403"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--lengths",
        default=DEFAULT_LENGTHS,
        help="comma-separated token counts",
    )
    parser.add_argument("--iters", type=int, default=10, help="timed iterations")
    parser.add_argument("--warmup", type=int, default=3, help="untimed warmup iterations")
    parser.add_argument(
        "--release",
        action="store_true",
        help="benchmark the optimized release binary",
    )
    parser.add_argument(
        "--cargo-home",
        default=None,
        help="optional CARGO_HOME override; defaults to .cargo-cache if present",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    cargo_home = args.cargo_home
    if cargo_home is None and (repo / ".cargo-cache").exists():
        cargo_home = str(repo / ".cargo-cache")
    if cargo_home is not None:
        env["CARGO_HOME"] = cargo_home

    command = ["cargo", "run", "-p", "privacy-filter-cli"]
    if args.release:
        command.append("--release")
    command.extend(
        [
            "--",
            "--bench",
            "--lengths",
            args.lengths,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
    )

    return subprocess.run(command, cwd=repo, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
