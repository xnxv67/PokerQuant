"""Evaluator correctness: exact category frequencies and hand ordering."""

from __future__ import annotations

import itertools

import numpy as np

from pokerquant.engine import eval7_compat as E
from pokerquant.engine.cards import card_name
from pokerquant.engine.hand_eval import evaluate, evaluate_batch


def test_royal_flush_is_best():
    royal = evaluate(["Ah", "Kh", "Qh", "Jh", "Th"])
    quads = evaluate(["Ah", "Ad", "Ac", "As", "Kh"])
    assert royal < quads


def test_wheel_straight_is_weakest_straight():
    six_high = evaluate(["6h", "5d", "4c", "3s", "2h"])
    wheel = evaluate(["Ah", "2d", "3c", "4s", "5h"])
    assert six_high < wheel


def test_straight_flush_beats_quads():
    sf = evaluate(["9h", "8h", "7h", "6h", "5h"])
    quads = evaluate(["Ah", "Ad", "Ac", "As", "Kh"])
    assert sf < quads


def test_seven_card_categories():
    cases = {
        "Ah Kh Qh Jh Th 2c 3d": (8, "straight_flush"),
        "Ah Ad Ac As Kd Qc 2h": (7, "quads"),
        "Ah Ad Ac Ks Kd Qc 2h": (6, "full_house"),
        "Ah Kh Qh Jh 8h 2c 2d": (5, "flush"),
        "9h 8d 7c 6s 5h Kc 2d": (4, "straight"),
        "Ah Kh Qh Jh 2c 2s 2d": (3, "trips"),
        "Ah Kh Qh Jh 2c 2s Kd": (2, "two_pair"),
        "Ah Kh Qh Jh 2c 2s 3d": (1, "pair"),
        "2c 3d 5h 9s Jc Qd Kd": (0, "high_card"),
    }
    for text, (expected_cat, expected_name) in cases.items():
        cards = text.split()
        ranks = np.asarray([[E.Card(c).rank for c in cards]])
        suits = np.asarray([[E.Card(c).suit for c in cards]])
        _, cat = E.evaluate_batch(ranks, suits, with_category=True)
        assert int(cat[0]) == expected_cat, text
        assert E.CATEGORY_NAMES[expected_cat] == expected_name


def test_all_five_card_hands_match_theory():
    deck = list(itertools.combinations([(r, s) for r in range(13) for s in range(4)], 5))
    ranks = np.asarray([[c[0] for c in hand] for hand in deck], dtype=np.int64)
    suits = np.asarray([[c[1] for c in hand] for hand in deck], dtype=np.int64)
    scores, cats = evaluate_batch(ranks, suits, with_category=True)
    counts = np.bincount(cats, minlength=9)

    expected = [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]
    assert counts.tolist() == expected
    # 7462 distinct five-card hand classes: the classic number.
    assert len(np.unique(scores)) == 7462
    assert scores.min() < scores.max()


def test_batch_and_scalar_agree():
    rng = np.random.default_rng(11)
    for _ in range(25):
        codes = rng.choice(52, size=7, replace=False)
        names = [card_name(int(c)) for c in codes]
        ranks = np.asarray([[int(c) // 4 for c in codes]])
        suits = np.asarray([[int(c) % 4 for c in codes]])
        batch_score = int(evaluate_batch(ranks, suits)[0])
        assert batch_score == evaluate(names)


def test_category_from_score_roundtrip():
    for score in (0, 1487750, 2972951):
        cat = E.category_from_score(score)
        assert 0 <= cat <= 8
