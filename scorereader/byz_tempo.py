"""Read numeric tempo signs in Byzantine PDF headers."""
from __future__ import annotations

import re


def _tempo_sign(char: dict) -> bool:
    font = char['fontname'].split('+')[-1].replace(' ', '').replace('-', '')
    text = char['text']
    if font == 'EZSpecialI':
        # The EZ font maps the four tempo signs to letter keys in the private use area.
        return text in {'\uf061', '\uf073', '\uf078', '\uf07a', 'a', 's', 'x', 'z'}
    # Some PDFs replace the EZ font name and omit its Unicode map.
    # Check the width of the two-stroke sign before accepting its character ID.
    return (text == '(cid:89)' and re.fullmatch(r'X[0-9A-Fa-f]{8}', font) is not None
            and 0.69 * char['size'] <= char['x1'] - char['x0'] <= 0.73 * char['size'])


def words(chars: list[dict]) -> list[dict]:
    """Pair each tempo sign with the small raised digits on its right."""
    signs = [c for c in chars if _tempo_sign(c)]
    if not signs:
        return []
    digits = sorted((c for c in chars if re.fullmatch('[0-9]', c['text'])), key=lambda c: c['x0'])
    result = []
    for sign in signs:
        size = sign['size']
        near = [c for c in digits if 0.4 * size <= c['size'] <= 0.85 * size
                and -0.05 * size <= sign['top'] - c['top'] <= 0.6 * size
                and -0.05 * size <= c['x0'] - sign['x1'] <= 2.5 * size]
        if not near or near[0]['x0'] - sign['x1'] > 0.6 * size:
            continue
        first = last = near[0]
        speed = first['text']
        for digit in near[1:]:
            if digit['fontname'] != first['fontname'] or abs(digit['top'] - first['top']) > 0.1 * size:
                continue
            if abs(digit['x0'] - last['x0']) <= 0.05 * size and last['text'] == digit['text']:
                continue
            if abs(digit['x0'] - last['x1']) > 0.12 * size:
                break
            speed += digit['text']
            last = digit
        if re.fullmatch('[1-9][0-9]{1,2}', speed):
            # The melody uses one quarter note for one chronos.
            result.append(dict(text=f'♩ = {speed}', x0=sign['x0'], x1=last['x1'],
                               top=first['top'] - 0.3 * size, bottom=first['bottom'] + 0.3 * size))
    return result


def directions(printed: list[dict], rows: list[dict], events: list[dict]) -> list[dict]:
    """Use the first melody row below each tempo sign. Skip rows with only a mode signature."""
    tempos = {}
    for word in printed:
        if not re.fullmatch('♩ = [1-9][0-9]{1,2}', word['text']):
            continue
        y = (word['top'] + word['bottom']) / 2
        row = min((e['row'] for e in events if rows[e['row']]['y'] > y), default=None)
        if row is None:
            continue
        box = [word['x0'], word['top'], word['x1'], word['bottom']]
        tempos[row] = dict(mark='metronome', text=word['text'], staff=row, placement='above',
                           x=(word['x0'] + word['x1']) / 2, y=y, box=box)
    return list(tempos.values())
