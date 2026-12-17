"""Read a scanned verse or ending next to digital Byzantine music."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from . import expression, ocr
from .music import musicxml


@dataclass(frozen=True)
class _Ending:
    text: str
    box: tuple
    image: tuple


def _ending(words, last, page):
    """Look for a single image below an ending label after the last digital row."""
    for word in words:
        height = word['bottom'] - word['top']
        if word['top'] <= last or height <= 0 or expression._key(word['text']) not in expression._ENDING_STARTS:
            continue
        line = sorted((w for w in words if abs(w['bottom'] - word['bottom']) < 0.25 * height),
                      key=lambda w: w['x0'])
        text = ' '.join(w['text'] for w in line)
        if not expression.ending_label(text):
            continue
        images = [(item['x0'], item['top'], item['x1'], item['bottom']) for item in page.images
                  if 0 <= item['top'] - word['bottom'] <= 4 * height
                  and abs(item['x0'] - word['x0']) < 4 * height
                  and 2 * height < item['height'] <= 8 * height and item['width'] > 3 * item['height']]
        if len(images) == 1:
            box = (line[0]['x0'], min(w['top'] for w in line), line[-1]['x1'], max(w['bottom'] for w in line))
            return _Ending(text, box, images[0])


def find(words: list[dict], rows: list[dict], page=None):
    """Check for a scanned verse before the music or an ending below it."""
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
    return _ending(words, rows[-1]['y'], page) if page is not None else None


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


def _append_ending(grey, cue, score, title, scale):
    """Verify the chant row before adding the image notes and the printed direction."""
    from .byz_repeats import attach
    from .byz_scan import read_byzantine_image

    left, top, right, bottom = cue.image
    height = bottom - top
    x0 = max(0, round((left - height / 2) * scale))
    y0 = max(0, round((top - height / 8) * scale))
    crop = grey[y0:round((bottom + height / 2) * scale), x0:round((right + height / 2) * scale)]
    if not crop.size:
        return score
    ending = read_byzantine_image(crop, title=title, state_before=score['byzantine_state'])
    if not ending or ending['staves'] != 1 or len(ending['parts']) > len(score['parts']):
        return score
    melody = [n for n in ending['notes'] if not n.get('ison')]
    if not melody or any(not left <= (n['x'] + x0) / scale <= right for n in melody):
        return score
    # The scanned row uses local pixel coordinates. The digital notes use page points.
    row, index = score['staves'], len(score['parts'][0])
    parts = []
    for i, part in enumerate(score['parts']):
        if i < len(ending['parts']):
            tail = ending['parts'][i]
            for bar in tail:
                for note in bar['notes']:
                    note['x'] = (note['x'] + x0) / scale
        else:
            tail = [dict(notes=[], key=bar['key'], clef=part[0]['clef']) for bar in ending['parts'][0]]
        parts.append(part + tail)
    notes = [dict(n, x=(n['x'] + x0) / scale, staff=row, bar=index + n['bar']) for n in ending['notes']]
    marks = []
    for sign in ending['markings']:
        # The scan reader reports direction coordinates in points relative to the crop.
        position = dict(sign, staff=row, bar=sign['bar'] + index,
                        x=sign['x'] + x0 / scale, y=sign['y'] + y0 / scale)
        if 'box' in sign:
            position['box'] = [value + offset / scale for value, offset in zip(sign['box'], (x0, y0, x0, y0))]
        marks.append(position)
    a, b, c, d = cue.box
    cue_mark = dict(mark='repeat', text=cue.text, placement='above', box=list(cue.box), staff=0,
                    x=(a + c) / 2, y=(b + d) / 2, _event=0)
    mark, = attach(ending['parts'], melody, [cue_mark])
    return dict(score, parts=parts, notes=score['notes'] + notes, staves=row + 1, systems=score['systems'] + 1,
                clefs=score['clefs'] + ending['clefs'], keys=score['keys'] + ending['keys'],
                markings=score['markings'] + [dict(mark, staff=row, bar=mark['bar'] + index), *marks],
                byzantine_state={**score['byzantine_state'], **ending['byzantine_state']},
                musicxml=musicxml(parts, title, score['names']))


def read(grey, cue, score, title, state_before):
    """Keep the digital score if the image does not confirm both the music and the repeat."""
    from .byz_scan import read_byzantine_image

    scale = 300 / 72
    if isinstance(cue, _Ending):
        return _append_ending(grey, cue, score, title, scale)
    word = _title(grey, cue, scale)
    if not word:
        return score
    prefix = read_byzantine_image(grey[:round(cue[4] * scale)], title=title, state_before=state_before,
                                  pdf_words=[word])
    if (not prefix or len(prefix['parts']) > len(score['parts'])
            or not any(m['text'] == word['text'] for m in prefix['markings'])):
        return score
    return _join(prefix, score, title, scale)
