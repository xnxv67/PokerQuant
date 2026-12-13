"""Card encoding helpers shared by the vision, engine and HUD layers.

Internally a card is an ``int`` in ``0..51``:

    code = rank * 4 + suit        rank 0..12 == 2..A, suit 0..3 == c,d,h,s

Strings use the usual ``"Ah"`` / ``"Td"`` notation.  Everything accepts either
form, so a Vision payload (strings) can flow into the simulator without an
intermediate conversion layer.
"""

from __future__ import annotations

from typing import Iterable, Sequence

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_CHARS = {ch: i for i, ch in enumerate(RANKS)}
SUIT_CHARS = {ch: i for i, ch in enumerate(SUITS)}

FULL_DECK: tuple[int, ...] = tuple(range(52))


def parse_card(card: str | int) -> int:
    if isinstance(card, int):
        if not 0 <= card < 52:
            raise ValueError(f"card code out of range: {card}")
        return card
    text = str(card).strip()
    if len(text) != 2:
        raise ValueError(f"not a card: {card!r}")
    rank = RANK_CHARS.get(text[0].upper())
    suit = SUIT_CHARS.get(text[1].lower())
    if rank is None or suit is None:
        raise ValueError(f"not a card: {card!r}")
    return rank * 4 + suit


def parse_cards(cards: str | int | Iterable[str | int] | None) -> tuple[int, ...]:
    if cards is None:
        return ()
    if isinstance(cards, (str, int)):
        text = str(cards).replace(",", " ").replace("/", " ")
        if isinstance(cards, str) and len(cards.strip()) == 2:
            return (parse_card(cards),)
        return tuple(parse_card(tok) for tok in text.split() if tok)
    return tuple(parse_card(c) for c in cards)


def card_name(code: int) -> str:
    return RANKS[code // 4] + SUITS[code % 4]


def cards_str(cards: Sequence[int]) -> str:
    return " ".join(card_name(c) for c in cards)


def rank_of(code: int) -> int:
    return code // 4


def suit_of(code: int) -> int:
    return code % 4


def ranks_suits(cards: Sequence[int]) -> tuple[list[int], list[int]]:
    return [rank_of(c) for c in cards], [suit_of(c) for c in cards]


def remaining_deck(known: Iterable[int]) -> list[int]:
    known_set = set(known)
    return [c for c in FULL_DECK if c not in known_set]


def validate_unique(cards: Iterable[int], what: str = "cards") -> tuple[int, ...]:
    values = tuple(cards)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {what}: {cards_str(values)}")
    return values


def hand_label(cards: Sequence[int]) -> str:
    """'Ah Kh' -> 'AKs', 'Ah Kd' -> 'AKo', pairs -> 'QQ'."""
    if len(cards) != 2:
        return cards_str(cards)
    a, b = cards
    ra, rb = rank_of(a), rank_of(b)
    suits_equal = suit_of(a) == suit_of(b)
    hi, lo = max(ra, rb), min(ra, rb)
    if hi == lo:
        return RANKS[hi] * 2
    return f"{RANKS[hi]}{RANKS[lo]}{'s' if suits_equal else 'o'}"
