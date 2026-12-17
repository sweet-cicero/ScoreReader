"""Read a beat unit and a numeric tempo as one score direction."""
from __future__ import annotations

import re
from fractions import Fraction

_BEATS = {'𝅝': ('whole', 1), '𝅗𝅥': ('half', 2), '♩': ('quarter', 4), '♪': ('eighth', 8)}


def tempo(text: str) -> tuple[str, bool, Fraction, str]:
    """Return the beat name, dot, duration in whole notes, and beats per minute."""
    match = re.fullmatch(r'([𝅝𝅗𝅥♩♪])(\.?) = ([1-9][0-9]{0,2}(?:[-–][1-9][0-9]{0,2})?)', text)
    if not match:
        raise ValueError(f'Invalid metronome mark {text!r}. Give the beat and a positive tempo.')
    name, denominator = _BEATS[match[1]]
    dotted = bool(match[2])
    beat = Fraction(3, 2 * denominator) if dotted else Fraction(1, denominator)
    return name, dotted, beat, match[3]
