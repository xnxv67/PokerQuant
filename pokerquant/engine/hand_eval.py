"""Evaluator backend selection.

PokerQuant prefers the native ``eval7`` extension (Cython, ~10-20M evals/s).
When the extension cannot be installed -- no C++ toolchain, Windows/CPython
without a prebuilt wheel -- the NumPy implementation in :mod:`eval7_compat`
takes over with the same API and the same "lower score is stronger" contract.

Batch evaluation always goes through the vectorised path, because the native
``eval7.evaluate`` is a scalar function and calling it per simulation would
destroy throughput.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import eval7_compat
from .cards import card_name, parse_cards, rank_of, suit_of

try:  # pragma: no cover - depends on the local toolchain
    import eval7 as _native

    HAS_NATIVE_EVAL7 = True
except Exception:  # ImportError or a broken extension build
    _native = None
    HAS_NATIVE_EVAL7 = False

BACKEND = "eval7" if HAS_NATIVE_EVAL7 else "numpy"
CATEGORY_NAMES = eval7_compat.CATEGORY_NAMES


def evaluate(cards: Sequence[str | int]) -> int:
    """Scalar evaluation of 5-7 cards. Lower is a stronger hand."""
    codes = parse_cards(list(cards))
    if HAS_NATIVE_EVAL7:
        return int(_native.evaluate([_native.Card(card_name(c)) for c in codes]))
    return eval7_compat.evaluate([card_name(c) for c in codes])


def evaluate_batch(
    rank_arr: np.ndarray, suit_arr: np.ndarray, with_category: bool = False
):
    """Vectorised evaluation for Monte Carlo batches."""
    return eval7_compat.evaluate_batch(rank_arr, suit_arr, with_category=with_category)


def category_of(cards: Sequence[str | int]) -> int:
    codes = parse_cards(list(cards))
    ranks = np.asarray([[rank_of(c) for c in codes]], dtype=np.int64)
    suits = np.asarray([[suit_of(c) for c in codes]], dtype=np.int64)
    _, cat = evaluate_batch(ranks, suits, with_category=True)
    return int(cat[0])


def category_name(category: int) -> str:
    return CATEGORY_NAMES[int(category)]


def backend_report() -> str:
    if HAS_NATIVE_EVAL7:
        return "eval7 (native Cython)"
    return "eval7_compat (NumPy, C toolchain not available)"


def backend_short() -> str:
    return "eval7" if HAS_NATIVE_EVAL7 else "numpy"
