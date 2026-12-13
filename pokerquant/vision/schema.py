"""The table-state contract between Vision and the math engine.

The Vision LLM is asked for one JSON object and nothing else.  This module owns
the schema, the prompt and a forgiving but strict validator: cards are
normalised (``"10h"`` -> ``"Th"``, ``"??"`` dropped), numbers are parsed out of
strings like ``"$12.50"``, illegal actions are mapped to ``"none"`` and an
"unknown" answer produces a low-confidence state instead of an exception.

No image cropping, no colour thresholds, no template matching: the model sees
the full screenshot and returns coordinates-free semantics.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..engine.cards import card_name, parse_card
from ..engine.ranges import normalize_position
from ..engine.timing import normalize_action

VALID_ACTIONS = {
    "fold",
    "check",
    "call",
    "bet",
    "raise",
    "allin",
    "post",
    "none",
}
VALID_STREETS = {"preflop", "flop", "turn", "river", "showdown"}


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if not text:
        return default
    text = text.replace(",", ".")
    text = re.sub(r"[^0-9.\-]", "", text)
    try:
        return float(text)
    except ValueError:
        return default


def _clean_card(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().replace(" ", "")
    if not text or text.lower() in {"??", "xx", "unknown", "none", "hidden"}:
        return None
    text = re.sub(r"^10", "T", text, flags=re.IGNORECASE)
    if len(text) != 2:
        return None
    try:
        return card_name(parse_card(text))
    except ValueError:
        return None


def _clean_cards(values: Any, limit: int) -> tuple[str, ...]:
    if isinstance(values, str):
        tokens = re.split(r"[,\s/]+", values.strip())
    elif isinstance(values, Iterable):
        tokens = list(values)
    else:
        return ()
    out: list[str] = []
    for token in tokens:
        card = _clean_card(token)
        if card and card not in out:
            out.append(card)
        if len(out) == limit:
            break
    return tuple(out)


@dataclass(frozen=True)
class PlayerState:
    seat: int
    name: str = ""
    stack: float | None = None
    bet: float = 0.0
    action: str = "none"
    is_hero: bool = False
    is_to_act: bool = False
    think_time: float | None = None
    cards_visible: bool = False
    position: str | None = None

    def describe(self) -> str:
        bits = [self.name or f"seat {self.seat}"]
        if self.action and self.action != "none":
            bits.append(self.action)
        if self.bet:
            bits.append(f"{self.bet:g}")
        if self.think_time is not None:
            bits.append(f"{self.think_time:.1f}s")
        return " · ".join(bits)


@dataclass(frozen=True)
class TableState:
    hero_cards: tuple[str, ...] = ()
    board: tuple[str, ...] = ()
    pot: float = 0.0
    to_call: float = 0.0
    hero_stack: float = 0.0
    players: tuple[PlayerState, ...] = ()
    street: str = "preflop"
    big_blind: float = 1.0
    confidence: float = 0.0
    table_found: bool = True
    notes: str = ""
    captured_at: float = field(default_factory=time.time)
    raw: Mapping[str, Any] = field(default_factory=dict)
    hero_position: str | None = None
    villain_position: str | None = None
    dealer_seat: int | None = None
    limpers: int = 0

    @property
    def hero(self) -> PlayerState | None:
        return next((p for p in self.players if p.is_hero), None)

    @property
    def live_opponents(self) -> tuple[PlayerState, ...]:
        return tuple(
            p for p in self.players if not p.is_hero and p.action != "fold"
        )

    @property
    def first_limper_count(self) -> int:
        """Players who only called the big blind before the current decision."""
        if self.street != "preflop":
            return 0
        return sum(
            1
            for p in self.players
            if not p.is_hero and p.action == "call" and p.bet <= self.big_blind * 1.5
        )

    @property
    def num_opponents(self) -> int:
        return max(1, len(self.live_opponents))

    @property
    def last_aggressor(self) -> PlayerState | None:
        aggressive = {"bet", "raise", "allin"}
        return next(
            (p for p in reversed(self.players) if p.action in aggressive), None
        )

    def signature(self) -> tuple:
        """Cheap identity used to detect a new decision point."""
        return (
            self.street,
            self.hero_cards,
            self.board,
            round(self.pot, 2),
            round(self.to_call, 2),
            tuple((p.seat, p.action, round(p.bet, 2)) for p in self.players),
        )


PROMPT = """You are a poker table reader. Look at the FULL screenshot and extract
the current state of the online poker table. Do not crop, do not guess suits you
cannot see, do not describe pixels.

Return ONE strict JSON object, no markdown, no prose:

{
  "table_found": true,
  "street": "preflop|flop|turn|river",
  "hero_cards": ["Ah", "Kh"],
  "board": ["Qh", "Jh", "2c"],
  "pot": 24.5,
  "to_call": 4.0,
  "hero_stack": 96.0,
  "big_blind": 1.0,
  "hero_position": "BTN",
  "dealer_seat": 4,
  "limpers": 0,
  "players": [
    {"seat": 1, "name": "Hero", "stack": 96.0, "bet": 0.0,
     "action": "check|fold|call|bet|raise|allin|none",
     "is_hero": true, "is_to_act": false,
     "think_time": null, "cards_visible": false,
     "position": "BTN"}
  ],
  "confidence": 0.0,
  "notes": ""
}

Rules:
- Two-character cards only: rank 23456789TJQKA + suit cdhs. If a card is hidden
  use "??" and it will be ignored.
- board must be [] preflop, 3 cards on flop, 4 on turn, 5 on river.
- hero_cards are ONLY the cards in front of the hero seat.
- pot and bets are numeric in table chips, no currency symbols.
- action is the LAST action of that player on the current street ("none" if they
  have not acted yet).
- is_to_act marks the player whose turn it is now (there is at most one).
- think_time is the seconds shown by the table timer, else null.
- hero_position is hero's seat name (UTG|MP|CO|BTN|SB|BB) inferred from where
  the dealer button sits relative to the hero avatar. Use null if the button or
  the hero avatar is not visible -- never guess.
- dealer_seat is the seat number that carries the dealer button, else null.
- limpers counts players who called the big blind before hero's decision.
- confidence is your own 0..1 estimate of extraction accuracy.
- If this is not a poker table, return {"table_found": false} and nothing else.
"""


ADVICE_PROMPT = """You are a poker decision formatter. You receive precomputed
numbers from a Monte Carlo engine. Do not recompute equity, do not add caveats.

Return ONE strict JSON object:

{"action": "raise|call|fold", "size": 0.0, "reason": "max 12 words"}

Rules:
- action must be exactly one of the three words.
- size is the raise-to amount in table chips when action is raise, else null.
- pick the action with the highest EV from the "options" list unless the hand
  notes clearly contradict it; never invent a size outside "legal_raise_to".
- reason is a single short phrase, no hedging, no sentences with commas.
"""


def parse_table_state(payload: Mapping[str, Any]) -> TableState:
    """Validate a raw Vision JSON payload into a :class:`TableState`."""
    if not isinstance(payload, Mapping):
        raise TypeError("vision payload must be a mapping")

    table_found = bool(payload.get("table_found", True))
    street = str(payload.get("street", "preflop")).strip().lower()
    if street not in VALID_STREETS:
        street = "preflop"

    hero_cards = _clean_cards(payload.get("hero_cards"), 2)
    board = _clean_cards(payload.get("board"), 5)
    if len(board) < 3:
        board = ()
        if street in {"flop", "turn", "river"}:
            street = "preflop"

    pot = max(0.0, _coerce_float(payload.get("pot"), 0.0))
    to_call = max(0.0, _coerce_float(payload.get("to_call"), 0.0))
    hero_stack = max(0.0, _coerce_float(payload.get("hero_stack"), 0.0))
    big_blind = max(0.0, _coerce_float(payload.get("big_blind"), 1.0)) or 1.0

    players: list[PlayerState] = []
    raw_players = payload.get("players") or []
    if isinstance(raw_players, Mapping):
        raw_players = list(raw_players.values())
    for index, raw in enumerate(raw_players if isinstance(raw_players, list) else []):
        if not isinstance(raw, Mapping):
            continue
        action = normalize_action(str(raw.get("action", "none")))
        if action not in VALID_ACTIONS:
            action = "none"
        think_raw = raw.get("think_time")
        think = _coerce_float(think_raw, -1.0)
        players.append(
            PlayerState(
                seat=int(_coerce_float(raw.get("seat"), index + 1) or index + 1),
                name=str(raw.get("name") or f"Seat {index + 1}")[:24],
                stack=(
                    None
                    if raw.get("stack") in (None, "", "null")
                    else max(0.0, _coerce_float(raw.get("stack"), 0.0))
                ),
                bet=max(0.0, _coerce_float(raw.get("bet"), 0.0)),
                action=action,
                is_hero=bool(raw.get("is_hero", False)),
                is_to_act=bool(raw.get("is_to_act", False)),
                think_time=think if think >= 0 else None,
                cards_visible=bool(raw.get("cards_visible", False)),
                position=normalize_position(raw.get("position")),
            )
        )

    confidence = max(0.0, min(1.0, _coerce_float(payload.get("confidence"), 0.5)))
    if not hero_cards:
        confidence = min(confidence, 0.2)
    if not players:
        confidence = min(confidence, 0.4)

    hero_position = normalize_position(payload.get("hero_position"))
    villain_position = normalize_position(payload.get("villain_position"))
    if villain_position is None:
        aggressor = next(
            (
                p
                for p in reversed(players)
                if p.action in {"bet", "raise", "allin"}
            ),
            None,
        )
        if aggressor is not None:
            villain_position = aggressor.position
    dealer_raw = payload.get("dealer_seat")
    dealer_seat: int | None = None
    if dealer_raw not in (None, "", "null"):
        try:
            dealer_seat = int(_coerce_float(dealer_raw, -1))
        except (TypeError, ValueError):
            dealer_seat = None
        if dealer_seat is not None and dealer_seat < 0:
            dealer_seat = None
    limpers_raw = payload.get("limpers")
    limpers = int(max(0.0, _coerce_float(limpers_raw, 0.0)))
    if limpers == 0 and street == "preflop":
        limpers = sum(
            1
            for p in players
            if not p.is_hero and p.action == "call" and p.bet <= big_blind * 1.5
        )

    return TableState(
        hero_cards=hero_cards,
        board=board,
        pot=pot,
        to_call=to_call,
        hero_stack=hero_stack or (players[0].stack if players and players[0].stack else 0.0),
        players=tuple(players),
        street=street,
        big_blind=big_blind,
        confidence=confidence,
        table_found=table_found,
        notes=str(payload.get("notes") or "")[:200],
        raw=payload,
        hero_position=hero_position,
        villain_position=villain_position,
        dealer_seat=dealer_seat,
        limpers=limpers,
    )


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply, fences and all."""
    import json

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("no JSON object in model reply")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : index + 1]
                candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
                return json.loads(candidate)
    raise ValueError("unterminated JSON object in model reply")
