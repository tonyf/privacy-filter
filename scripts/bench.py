#!/usr/bin/env python3
"""Benchmark the Rust ONNX Privacy Filter forward pass.

This mirrors the shape of localai-org/privacy-filter.cpp's `bench_torch.py`:
the Rust binary loads the model once, builds exact token-count inputs from a
PII-shaped seed paragraph, runs warmups, times repeated forward passes, and
prints a markdown table with forward latency and tokens/sec.

Examples:
  python3 scripts/bench.py
  python3 scripts/bench.py --lengths 128,512 --warmup 1 --iters 3
  python3 scripts/bench.py --release
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


DEFAULT_LENGTHS = "128,256,512"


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
    parser.add_argument(
        "--model",
        default=None,
        help="model path; defaults to repo-root model_q4.onnx if present",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="tokenizer path; defaults to repo-root tokenizer.json if present",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    model = args.model
    if model is None and (repo / "model_q4.onnx").exists():
        model = str(repo / "model_q4.onnx")
    tokenizer = args.tokenizer
    if tokenizer is None and (repo / "tokenizer.json").exists():
        tokenizer = str(repo / "tokenizer.json")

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
    if model is not None:
        command.extend(["--model", model])
    if tokenizer is not None:
        command.extend(["--tokenizer", tokenizer])

    return subprocess.run(command, cwd=repo, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
