"""Read a scanned verse and its repeat before digital Byzantine music."""
from __future__ import annotations

import re

import numpy as np

from . import expression, ocr
from .music import musicxml


def find(words: list[dict], rows: list[dict]):
    """Check for a repeat label far above the first digital row."""
    if not rows:
        return None
    first = rows[0].get('top', rows[0]['y'])
    for word in words:
        height = word['bottom'] - word['top']
        if word['text'].lower() != '(repeat' or first - word['bottom'] < 12 * height:
            continue
        line = sorted((w for w in words if w['x0'] >= word['x0']
                       and abs(w['bottom'] - word['bottom']) < 0.25 * height), key=lambda w: w['x0'])
        text = ' '.join(w['text'] for w in line)
        if re.fullmatch(r'\(repeat (?:stichera|sticheron|troparion) [a-z]\)', text, re.I):
            return (word['x0'], word['top'], line[-1]['x1'], word['bottom'], first - 6 * height, text)
    return None


def _title(grey, cue, scale):
    """Verify the scanned title against the shorter label in the PDF text layer."""
    left, top, right, bottom, _, label = cue
    height = bottom - top
    x = max(0, round((left - 6 * height) * scale))
    y = max(0, round((top - height) * scale))
    crop = grey[y:round((bottom + 3.5 * height) * scale), x:round((right + height) * scale)]
    pixels = np.flatnonzero((crop < 160).any(axis=1))
    lines = []
    pad = round(0.15 * height * scale)
    for group in np.split(pixels, np.where(np.diff(pixels) > 1)[0] + 1):
        if not 0.5 * height * scale < len(group) < 1.25 * height * scale:
            continue
        a, b = int(group[0]), int(group[-1]) + 1
        try:
            words = ocr._line(crop[max(0, a - pad):b + pad], lang='eng', psm='7')
        except OSError:
            return None
        if not words:
            continue
        lines.append((' '.join(w[0] for w in words), x + words[0][1], x + words[-1][2], y + a, y + b))
    for first, second in zip(lines, lines[1:]):
        if first[0].lower() != label[:-1].lower():
            continue
        text = expression._quotes(first[0] + ' ' + second[0])
        if expression.normalize(text) == 'repeat':
            return dict(text=text, x0=min(first[1], second[1]), top=first[3],
                        x1=max(first[2], second[2]), bottom=second[4])


def _join(prefix, score, title, scale):
    """Keep the digital notes, voices, and markings. Offset their bar and row numbers."""
    bars = len(prefix['parts'][0])
    rows = prefix['staves']
    parts = []
    for index, part in enumerate(score['parts']):
        if index < len(prefix['parts']):
            intro = prefix['parts'][index]
            for bar in intro:
                for note in bar['notes']:
                    note['x'] /= scale
        else:
            # The digital ison can start after a verse for solo voice.
            intro = [dict(notes=[], key=bar['key'], clef=part[0]['clef']) for bar in prefix['parts'][0]]
        parts.append(intro + part)
    notes = [dict(n, x=n['x'] / scale) for n in prefix['notes']]
    result = dict(score, parts=parts, staves=rows + score['staves'], systems=prefix['systems'] + score['systems'],
                  clefs=prefix['clefs'] + score['clefs'], keys=prefix['keys'] + score['keys'])
    for field, prior in (('notes', notes), ('markings', prefix['markings'])):
        result[field] = prior + [dict(m, staff=m['staff'] + rows, bar=m['bar'] + bars) for m in score[field]]
    result['musicxml'] = musicxml(parts, title, score['names'])
    return result


def read(grey, cue, score, title, state_before):
    """Keep the digital score if the image does not confirm both the music and the repeat."""
    from .byz_scan import read_byzantine_image

    scale = 300 / 72
    word = _title(grey, cue, scale)
    if not word:
        return score
    prefix = read_byzantine_image(grey[:round(cue[4] * scale)], title=title, state_before=state_before,
                                  pdf_words=[word])
    if (not prefix or len(prefix['parts']) > len(score['parts'])
            or not any(m['text'] == word['text'] for m in prefix['markings'])):
        return score
    return _join(prefix, score, title, scale)
