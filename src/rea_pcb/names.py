"""Assign unique, evidence-backed names to electrical pad groups."""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from rea_pcb.model import Board, Groups, PadKey
from rea_pcb.symbols import Choice, Level

logger = logging.getLogger(__name__)

_NATURAL_CHUNK_RE = re.compile(r"(\d+)")
_AUTO_NET_RE = re.compile(r"^Net[A-Za-z0-9]+_[A-Za-z0-9]+$")
_POWER_PIN_PRIORITY = ("VCC", "VDD", "VIN", "VOUT", "+VS")
_POWER_PIN_SET = frozenset(_POWER_PIN_PRIORITY)


@dataclass(frozen=True)
class NetName:
    """Named electrical net with confidence level and reason."""

    group: frozenset[PadKey]
    name: str
    level: Level
    reason: str


def _natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    parts: list[tuple[int, int | str]] = []
    for chunk in _NATURAL_CHUNK_RE.split(text):
        if not chunk:
            continue
        if chunk.isdigit():
            parts.append((0, int(chunk)))
        else:
            parts.append((1, chunk.upper()))
    return tuple(parts)


def _pad_sort_key(pad: PadKey) -> tuple[tuple[tuple[int, int | str], ...], ...]:
    return (_natural_key(pad[0]), _natural_key(pad[1]))


def _first_pad(group: frozenset[PadKey]) -> PadKey:
    return min(group, key=_pad_sort_key)


def _is_meaningful_net(name: str) -> bool:
    s = name.strip()
    if not s:
        return False
    if s.lower().startswith("unnamednet"):
        return False
    if _AUTO_NET_RE.match(s):
        return False
    return True


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    candidate = f"{base}_{suffix}"
    used.add(candidate)
    return candidate


def _declared_net_by_pad(board: Board) -> dict[PadKey, list[str]]:
    by_pad: dict[PadKey, list[str]] = defaultdict(list)
    for item in board.copper:
        if item.pad is not None and item.net is not None:
            by_pad[item.pad].append(item.net.strip())
    return by_pad


def name_nets(
    board: Board,
    groups: Groups,
    choices: Mapping[str, Choice],
    answers: Mapping[str, str],
) -> tuple[NetName, ...]:
    """Assign a unique NetName to every pad group in deterministic priority order."""
    declared_by_pad = _declared_net_by_pad(board)
    ordered = sorted(groups, key=lambda g: (-len(g), _pad_sort_key(_first_pad(g))))
    multi_groups = [g for g in ordered if len(g) > 1]
    largest_group = multi_groups[0] if multi_groups else None

    used_names: set[str] = set()
    assigned: dict[frozenset[PadKey], NetName] = {}

    # Pass 1: User answers and meaningful declared PCB names (reserved first so they win).
    for grp in ordered:
        ans_matches = [
            (pad, answers[f"{pad[0]}.{pad[1]}"].strip())
            for pad in sorted(grp, key=_pad_sort_key)
            if f"{pad[0]}.{pad[1]}" in answers and answers[f"{pad[0]}.{pad[1]}"].strip()
        ]
        if ans_matches:
            pad, raw_name = ans_matches[0]
            name = _unique_name(raw_name, used_names)
            assigned[grp] = NetName(
                group=grp,
                name=name,
                level=Level.STRONG,
                reason=f"User answer for {pad[0]}.{pad[1]}",
            )
            continue

        if len(grp) > 1:
            meaningful = Counter(
                net
                for pad in grp
                for net in declared_by_pad.get(pad, ())
                if _is_meaningful_net(net)
            )
            if meaningful:
                best_net = min(meaningful.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                name = _unique_name(best_net, used_names)
                assigned[grp] = NetName(
                    group=grp,
                    name=name,
                    level=Level.PROVEN,
                    reason="Declared on PCB",
                )

    # Pass 2: Largest unnamed multi-pin group -> GND (Likely).
    if largest_group is not None and largest_group not in assigned and "GND" not in used_names:
        name = _unique_name("GND", used_names)
        assigned[largest_group] = NetName(
            group=largest_group,
            name=name,
            level=Level.LIKELY,
            reason=f"Largest net ({len(largest_group)} pads)",
        )

    # Pass 3: Power-pin suggestions and fallback Net<ref>_<pad>.
    for grp in ordered:
        if grp in assigned:
            continue

        if len(grp) > 1:
            power_hits: list[tuple[int, PadKey, str]] = []
            for pad in sorted(grp, key=_pad_sort_key):
                choice = choices.get(pad[0])
                if choice is None or choice.symbol is None:
                    continue
                pin_name = choice.symbol.pins.get(pad[1], "").strip().upper()
                if pin_name in _POWER_PIN_SET:
                    prio = _POWER_PIN_PRIORITY.index(pin_name)
                    power_hits.append((prio, pad, pin_name))

            if power_hits:
                power_hits.sort(key=lambda item: (item[0], _pad_sort_key(item[1])))
                _, pad, pin_name = power_hits[0]
                name = _unique_name(pin_name, used_names)
                assigned[grp] = NetName(
                    group=grp,
                    name=name,
                    level=Level.LIKELY,
                    reason=f"Connected to power pin {pad[0]}.{pad[1]} ({pin_name})",
                )
                continue

        first = _first_pad(grp)
        name = _unique_name(f"Net{first[0]}_{first[1]}", used_names)
        reason = "Unconnected pin" if len(grp) == 1 else "Auto-named from first pad"
        assigned[grp] = NetName(group=grp, name=name, level=Level.PROVEN, reason=reason)

    result = tuple(assigned[grp] for grp in ordered)
    logger.debug("Named %d nets on %s", len(result), board.name)
    return result
