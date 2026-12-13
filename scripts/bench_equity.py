"""Throughput benchmark for the Monte Carlo engine.

    python scripts/bench_equity.py --iterations 1000000 --opponents 1
    python scripts/bench_equity.py --iterations 100000000 --opponents 1   # ~100M

Reports hands/s and a projected wall-clock for 100M iterations so the number in
the README can be reproduced on your own CPU.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pokerquant.engine.equity import calculate_equity  # noqa: E402
from pokerquant.engine.hand_eval import backend_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hero", default="Ah Kh")
    parser.add_argument("--board", default="Qh Jh 2c")
    parser.add_argument("--opponents", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    print(f"backend: {backend_report()}")
    board = [] if args.board.strip() in {"-", "none", ""} else args.board.split()
    result = calculate_equity(
        args.hero.split(),
        board,
        args.opponents,
        iterations=args.iterations,
        seed=args.seed,
    )
    rate = result.iterations_per_second
    print(
        f"hero {' '.join(args.hero.split())} | board {' '.join(board) or '-'} | "
        f"opponents {args.opponents}"
    )
    print(
        f"{result.iterations:,} iterations in {result.elapsed:.2f}s -> "
        f"{rate:,.0f} deals/s ({rate * (args.opponents + 1):,.0f} hand evals/s)"
    )
    print(f"equity {result.equity:.2%} ±{result.ci95:.2%}")
    if args.iterations < 100_000_000:
        estimate = 100_000_000 / rate
        print(
            f"projected 100,000,000 deals: {estimate:,.0f}s "
            f"({estimate / 60:.1f} min) at this rate"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
