"""Find printed pitches for local, editorial, and ison accidentals without the score reader.

Provide an independent JSON Lines reference from bench.markings_reference.
Use --timing to add event fields at clear attacks. Keep the other labels for pitch checks.
Use the visible accidental and the target head as separate PDF anchors.
Do not infer pitch from a reader result or an export.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bench import reserved_pages
from bench.markings_reference import _ARROWS, _FONTS, _ISON_SIGNS, _bar_lines, _glyph, _subset_fonts, _visible_spans

_ALTERS = {'flat': -1, 'sharp': 1, 'natural': 0}
# The arrow gives a tuning direction. The base sign sets the semitone in both formats.
_ALTERS.update({name: _ALTERS[base] for name, base in _ARROWS.items()})
_NAMES = 'CDEFGAB'
_BOTTOM_LINE_CLEFS = {'NWC2STDA', 'Vivo', 'Sonata'}


def _courtesy(font, code, width):
    """Identify a sign with both parentheses in one glyph."""
    symbol = chr(code - 0xf000 if 0xf000 <= code <= 0xf0ff else code)
    if font == 'Maestro':
        return symbol in 'ANa[{' or code in (0x201C, 0x39C, 0xF8E5)
    if font == 'MaestroSubset':
        return code == 0xFFFD and round(width * 1000) == 435
    if font == 'FinaleMaestro':
        return 0xF5D5 <= code <= 0xF5D7
    return font in ('Petrucci', 'EngraverFontExtras', 'EngraverFontSet') and symbol in 'ANa'


def _anchors(spans: list[dict], *, tenor_patterns=None, enclosed=None):
    """Collect visible signs, heads and the reference line of each clef."""
    aliases = _subset_fonts(spans)
    glyphs, clefs = {}, []
    sides, prefixes, frames = defaultdict(list), [], []
    tenors, octave_marks = [], []
    for run in spans:
        name, size = run['font'], run['size']
        font = aliases.get((name, round(size, 1)), aliases.get(name, name))
        if size <= 0 or run.get('type') == 3 or run.get('opacity') == 0:
            continue
        if font not in _FONTS:
            text = ''.join(chr(item[0]) for item in run['chars']).strip().lower()
            if text in ('t.', 'ten.', 'tenor', 'tenors') or (text == 't' and run['chars'][0][0] == ord('T')):
                tenors.append(run['chars'][0][2])
            continue
        for code, _, (x, y), box in run['chars']:
            if font == 'NWC2STDA' and code == ord('M'):
                octave_marks.append((x, y))
            width = (box[2] - box[0]) / size
            if enclosed is not None:
                if font == 'Anastasia' and code in (40, 41) and abs(width - 0.165) < 0.002:
                    sides[font, code == 40].append((box[2] if code == 40 else x, y - size / 4))
                elif font == 'Petrucci' and code == ord('}') and abs(width - 0.597) < 0.002:
                    frames.append((x, box[2], y))
                elif code in (0xE26A, 0xE26B):
                    sides[font, code == 0xE26A].append((box[2] if code == 0xE26A else x, y))
            kind = _glyph(font, code, width)
            if not kind:
                continue
            left = x
            x = (x + box[2]) / 2
            if kind in ('treble', 'bass'):
                # A G clef encircles G4. A bass clef puts two dots around F3.
                if kind == 'bass':
                    pitch = 'F3'
                else:
                    pitch = 'G3' if code in (0xe052, 0xf056, ord('V')) else 'G4'
                # Anastasia places its clef and five-line glyph on the bottom staff line.
                if font == 'Anastasia':
                    y -= size * (0.75 if pitch == 'F3' else 0.25)
                clefs.append((x, y, size, pitch, font))
            elif kind == 'head' or kind in _ALTERS:
                key = kind, round(x, 2), round(y, 2)
                glyphs[key] = (x, y, size, font)
                if enclosed is not None and kind in _ALTERS:
                    if _courtesy(font, code, width):
                        enclosed.add(key)
                    else:
                        prefixes.append((key, font, left, box[2], y, size))
    # A PDF can draw the two parentheses in any order.
    for key, font, left, right, y, size in prefixes:
        if sides and all(any(abs(b - y) < 0.04 * size and abs(a - edge) < 0.075 * size
                             for a, b in sides.get((font, start), ()))
                         for start, edge in ((True, left), (False, right))):
            enclosed.add(key)
        if key[0] in _ARROWS and any(a < left and right < b and abs(c - y) < .035 * size
                                     and abs(a + b - left - right) < .16 * size for a, b, c in frames):
            enclosed.add(key)
        # An arrow can cover a second print of the same sign in parentheses.
        if key[0] in _ARROWS and any(kind == _ARROWS[key[0]] and abs(x - key[1]) < 0.06 * size
                                     and abs(z - key[2]) < 0.06 * size for kind, x, z in enclosed):
            enclosed.add(key)
    # A tenor sings the written treble pitch one octave lower. Require a printed cue.
    labeled = set()
    for i, (x, y, size, pitch, font) in enumerate(clefs):
        tenor = any(0 < x - a < 5 * size and abs(y - b) < 0.80 * size for a, b in tenors)
        octave = any(abs(x - a) < 0.2 * size and 0.4 < (b - y) / size < 0.6 for a, b in octave_marks)
        if pitch == 'G4' and (tenor or octave):
            clefs[i] = (x, y, size, 'G3', font)
            if tenor:
                labeled.add(i)
    if labeled or tenor_patterns:
        _repeat_tenor(clefs, labeled, tenor_patterns if tenor_patterns is not None else [])
    return glyphs, clefs


def _repeat_tenor(clefs, labeled, patterns):
    """Apply a printed tenor name to later systems with the same three staff positions."""
    order = sorted(range(len(clefs)), key=lambda i: clefs[i][1])
    for upper, middle, lower in zip(order, order[1:], order[2:]):
        x, y, em, pitch, font = clefs[middle]
        top, bottom = clefs[upper], clefs[lower]
        if top[3] != 'G4' or pitch not in ('G4', 'G3') or bottom[3] != 'F3':
            continue
        if any(abs(c[0] - x) > em or abs(c[2] - em) > 0.05 * em or c[4] != font for c in (top, bottom)):
            continue
        above, below = (y - top[1]) / em, (bottom[1] - y) / em
        if middle in labeled:
            patterns.append((above, below))
        elif any(abs(a - above) < 0.1 and abs(b - below) < 0.1 for a, b in patterns):
            clefs[middle] = (x, y, em, 'G3', font)


def _staff_lines(drawings):
    """Find five equally spaced PDF lines with the same two horizontal limits."""
    lines = defaultdict(set)
    for path in drawings:
        for item in path['items']:
            if item[0] == 'l':
                (left, top), (right, bottom) = item[1:3]
            elif item[0] == 're':
                left, top, right, bottom = item[1]
            else:
                continue
            if abs(right - left) > 50 and abs(top - bottom) < 1.25:
                limits = tuple(sorted((round(left, 1), round(right, 1))))
                lines[limits].add(round((top + bottom) / 2, 2))
    for (left, right), rows in lines.items():
        # Some PDF writers draw the two edges of each thick staff line.
        bands = []
        for y in sorted(rows):
            if bands and y - bands[-1][0] <= 1:
                bands[-1].append(y)
            else:
                bands.append([y])
        ys = [(band[0] + band[-1]) / 2 for band in bands]
        for start in range(len(ys) - 4):
            staff = ys[start:start + 5]
            gap = (staff[4] - staff[0]) / 4
            if gap > 2 and all(abs(y - staff[0] - i * gap) < 0.08 * gap for i, y in enumerate(staff)):
                yield left, right, staff


def _pitch(head, clefs, staves=(), *, small=False):
    """Use one eighth of the staff height for each diatonic step."""
    x, y, size, font = head
    # A PDF can paint the same clef once for each voice.
    choices = set()
    for cx, cy, em, pitch, face in clefs:
        # A grace note can have a smaller head than the other notes on this staff.
        same_size = 0.45 <= size / em <= 0.90 if small else 0.90 < size / em < 1.20
        if x <= cx or not same_size:
            continue
        # A score can use a Maestro clef and Petrucci heads on one staff.
        # Require the printed lines when the fonts differ or have a different scale.
        if font != face and {face, font} != {'Maestro', 'Petrucci'}:
            continue
        line = 1 if pitch == 'F3' else 3
        anchor = 4 if face in _BOTTOM_LINE_CLEFS else line
        rows = [s for left, right, s in staves if left <= cx < x <= right
                and abs(s[anchor] - cy) < 0.06 * em]
        if len(rows) == 1:
            # PDF coordinates can have coarse rounding. Use the outer lines to measure the internal lines.
            height = rows[0][4] - rows[0][0]
            cy = rows[0][0] + line * height / 4
        elif rows or size / em >= 1.10 or font != face or face == 'Petrucci' or face in _BOTTOM_LINE_CLEFS:
            continue
        else:
            height = em
        staff_center = cy + (0.25 if pitch == 'F3' else -0.25) * height
        # Include three ledger lines. Allow rounding at the last line.
        if abs(y - staff_center) > 1.27 * height:
            continue
        offset = (cy - y) * 8 / height
        if abs(offset - round(offset)) > 0.15:
            # A rounded internal line can be a better anchor than the outer lines.
            # Require both measurements to give the same pitch.
            if not rows or abs(offset - round(offset)) > 0.25:
                continue
            cy = rows[0][line]
            if abs((cy - y) * 8 / height - round(offset)) > 0.15:
                continue
        index = _NAMES.index(pitch[0]) + round(offset)
        octave, step = divmod(index, 7)
        choices.add((_NAMES[step], int(pitch[1]) + octave, pitch, round(cy, 2)))
    return choices.pop() if len(choices) == 1 else None


def _ison_label(mark, spans, clefs):
    """Read a pitch letter and its sign above the chant staff."""
    x, y, size = mark['x'], mark['y'], mark['size']
    letters, signs = [], []
    for span in spans:
        if span['size'] <= 0 or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        font = span['font']
        for code, _, (left, base), box in span['chars']:
            if abs(left - x) > size or abs(base - y) > size:
                continue
            if font in _FONTS:
                sign = _glyph(font, code, (box[2] - box[0]) / span['size'])
            else:
                sign = _ISON_SIGNS.get(chr(code))
                if (chr(code) in _NAMES and abs(span['size'] - size) < 0.02 * size
                        and abs(base - y - 0.33 * size) < 0.02 * size):
                    letters.append((left, base, box[2], chr(code)))
            if sign == mark['mark']:
                signs.append((left, base, box[2]))
    steps = {letter for left, base, right, letter in letters for a, b, end in signs
             if abs(right - a) <= 0.15 * size and -0.05 * size <= base - b <= 0.45 * size
             and abs(x - (left + end) / 2) < 0.02 * size}
    # Require one staff below the cue. The clef gives the octave for an unshifted pitch name.
    staff = {(pitch, round(cy, 2)) for cx, cy, em, pitch, _ in clefs
             if cx < x and 0.7 * em <= cy - y <= 2 * em}
    if len(steps) != 1 or len(staff) != 1:
        return None
    clef, line = staff.pop()
    return dict(mark=mark['mark'], x=x, y=y, target_x=x, target_y=y, size=size, ison=True,
                step=steps.pop(), octave=int(clef[1]), alter=_ALTERS[mark['mark']], clef_pitch=clef, clef_y=line)


def _base_alter(head, pitch, glyphs, clefs, staves, bars, keys, marks):
    """Check the sounding pitch under an editorial sign. Only the key and local signs set the alteration."""
    x, y, size, _ = head
    step, _, clef, line = pitch
    start = max((cx for cx, cy, em, code, _ in clefs
                 if cx < x and code == clef and abs(cy - line) < 0.1 * em), default=None)
    if start is None or keys is None:
        return None
    alter = 0
    for item in sorted(keys, key=lambda k: k['x']):
        if not start < item['x'] < x or abs(item['y'] - line) > size:
            continue
        sign = glyphs.get((item['mark'], item['x'], item['y']))
        key_pitch = _pitch(sign, clefs, staves) if sign else None
        if not key_pitch or key_pitch[2:] != pitch[2:]:
            return None
        if key_pitch[0] == step:
            alter = _ALTERS[item['mark']]
    # A local sign affects its own octave through the end of the bar.
    center = line + size * (0.25 if clef == 'F3' else -0.25)
    for bx, top, bottom in bars:
        if start < bx < x and top < center - 0.42 * size and bottom > center + 0.42 * size:
            start = bx
    local = [m for m in marks if m['mark'] in _ALTERS and not m.get('editorial') and not m.get('ison')
             and start < m['target_x'] <= round(x, 2) and abs(m['target_y'] - y) < 0.05 * size]
    if local:
        last = max(local, key=lambda m: m['target_x'])
        sign = glyphs.get((last['mark'], last['x'], last['y']))
        if (('head', last['target_x'], last['target_y']) not in glyphs or not sign
                or abs(sign[1] - y) >= 0.1 * size or not 0 < last['target_x'] - sign[0] < 1.5 * size):
            return None
        if any(m['target_x'] == last['target_x'] and m['mark'] != last['mark'] for m in local):
            return None
        alter = _ALTERS[last['mark']]
    return alter


def pitch_labels(marks: list[dict], spans: list[dict], page=None, *, key_accidentals=None) -> tuple[list, Counter]:
    """Confirm each sign and its target on the original PDF page."""
    enclosed = set()
    glyphs, clefs = _anchors(spans, enclosed=enclosed)
    bars = list(_bar_lines(page, spans)) if any(m.get('editorial') for m in marks) else ()
    order = [c[3] for c in sorted(clefs, key=lambda c: c[1])]
    if page is not None and page.number and any(order[i:i + 3] == ['G4', 'G4', 'F3'] for i in range(len(order))):
        # Some scores print the tenor name only at the start of the first page.
        patterns = []
        _anchors(_visible_spans(page.parent[0]), tenor_patterns=patterns)
        if patterns:
            _repeat_tenor(clefs, set(), patterns)
    staves = ()
    if page is not None:
        staves = list(_staff_lines(page.get_cdrawings()))
    labels = []
    skipped = Counter()
    for m in marks:
        name = m['mark']
        if name not in _ALTERS or 'x' not in m or 'y' not in m:
            continue
        if m.get('ison'):
            if 'size' not in m:
                continue
            label = _ison_label(m, spans, clefs)
            if label:
                labels.append(label)
            else:
                skipped['uncertain_ison'] += 1
            continue
        head = glyphs.get(('head', m.get('target_x'), m.get('target_y')))
        key = name, m['x'], m['y']
        sign = glyphs.get(key)
        if not head or not sign:
            skipped['missing_anchor'] += 1
            continue
        distance = abs(head[1] - sign[1])
        if m.get('editorial'):
            pitch = _pitch(head, clefs, staves)
            if (not pitch or abs(head[0] - sign[0]) >= 0.3 * sign[2]
                    or not 0.4 * sign[2] < distance < 2 * sign[2]):
                skipped['uncertain_editorial'] += 1
                continue
            alter = _base_alter(head, pitch, glyphs, clefs, staves, bars, key_accidentals, marks)
            if alter is None:
                skipped['uncertain_base_pitch'] += 1
                continue
            labels.append(dict(mark=name, x=m['x'], y=m['y'], target_x=m['target_x'], target_y=m['target_y'],
                               step=pitch[0], octave=pitch[1], alter=alter, clef_pitch=pitch[2], clef_y=pitch[3],
                               size=round(head[2], 2), editorial=True, parentheses=key in enclosed,
                               placement='above' if sign[1] < head[1] else 'below'))
            continue
        # A displaced natural can sit between two pitch levels. Reject competing noteheads.
        conflict = distance >= 0.055 * head[2] and any(
            kind == 'head' and other != head and sign[0] < other[0] < head[0] + 0.3 * head[2]
            and abs(other[1] - sign[1]) <= distance for (kind, _, _), other in glyphs.items())
        # The arrow shifts the baseline of some EngraverFontExtras signs.
        limit = 0.10 if name in _ARROWS else 0.075
        if not (0 < head[0] - sign[0] < 1.5 * head[2] and distance < limit * head[2]) or conflict:
            skipped['uncertain_alignment'] += 1
            continue
        pitch = _pitch(head, clefs, staves)
        small = False
        if not pitch:
            pitch = _pitch(head, clefs, staves, small=True)
            small = bool(pitch)
        if not pitch:
            skipped['uncertain_clef'] += 1
            continue
        step, octave, clef, line = pitch
        labels.append(dict(mark=name, x=m['x'], y=m['y'], target_x=m['target_x'], target_y=m['target_y'],
                           step=step, octave=octave, alter=_ALTERS[name], clef_pitch=clef,
                           clef_y=line, size=round(head[2], 2)))
        if key in enclosed:
            labels[-1]['parentheses'] = True
        if small:
            labels[-1]['small_head'] = True
    return labels, skipped


def _voice(mark, heads, geometry, signs):
    """Check a sign against the two pitches or the two printed copies of a unison."""
    x, y = mark['target_x'], mark['target_y']
    top, left, _, space, strokes, _ = geometry
    chord = sorted((b, value) for a, b, value in heads if abs(x - a) < 0.26 * space)
    if not chord or all(abs(b - y) > 0.04 * space for b, _ in chord):
        return None
    if len(chord) > 2:
        from bench.direction_reference import _lower_octave

        if _lower_octave(x, chord, strokes, space):
            return 1 if abs(chord[0][0] - y) < 0.04 * space else 2
        return None
    if len(chord) == 1:
        return 1
    if abs(chord[0][0] - chord[1][0]) < 0.04 * space:
        # Finale prints the upper note and its accidental before the lower pair.
        position = mark['mark'], mark['x'], mark['y']
        pair = [p for p in signs if 0 < x - p[1] < 3 * space and abs(p[2] - y) < 0.1 * space]
        if position in pair and len(pair) <= 2:
            # A single sign applies to the shared pitch. Check it once at the upper attack.
            return pair.index(position) + 1
        return None
    if abs(chord[0][0] - y) < 0.04 * space:
        return 1
    if (chord[1][1] == 4 and chord[0][1] != 4 and mark['clef_pitch'] == 'G4'
            and not any(abs(a - left) < space and b < top + space and c > top + 3 * space
                        and c - b > 6 * space for a, b, c in strokes)):
        # A stemless pitch below a single chant melody starts a separate ison part.
        moving = sorted(a for a, _, value in heads if value != 4)
        if all(b - a > 0.3 * space for a, b in zip(moving, moving[1:])):
            return 1
    return 2


def add_timing(labels, spans, paths, page=None):
    """Add staff, bar, onset and voice where the printed rhythm identifies a single event."""
    from bench import direction_reference as rhythm

    visible = [s for s in spans if s['size'] > 0 and s.get('type') != 3 and s.get('opacity') != 0]
    music, geometry = rhythm._music_geometry(visible, paths, page)
    images = rhythm._image_staves(page, geometry)
    # Keep the staff number for a scan with vector staff lines. The scan has no digital clef.
    boxes = [item['bbox'] for item in page.get_image_info()] if page is not None else []
    covered = {j for j, (y, x, end, gap, *_) in enumerate(geometry)
               if any(left <= x and right >= end and top <= y and bottom >= y + 4 * gap
                      for left, top, right, bottom in boxes)}
    short = rhythm._short_barlines(geometry, music)
    events, heads, signs, graces, lower, isons, chords = {}, {}, [], {}, {}, {}, {}
    notes = []
    for span in music:
        font = span['font']
        for code, _, (x, y), box in span['chars']:
            center = (x + box[2]) / 2
            name = _glyph(font, code, (box[2] - x) / span['size'])
            if name in _ALTERS:
                signs.append((name, round(center, 2), round(y, 2)))
            if font in rhythm._READABLE and chr(code) in rhythm._NOTES:
                notes.append((center, y, rhythm._NOTES[chr(code)]))
            elif font == 'Petrucci' and name == 'head':
                # The advance identifies the attack even when the font hides its duration.
                notes.append((center, y, 0))
    counts = Counter()
    for mark in labels:
        x = mark['target_x']
        line = 1 if mark['clef_pitch'] == 'F3' else 3
        rows = [k for k, (top, left, right, space, *_) in enumerate(geometry)
                if left < x < right and abs(top + line * space - mark['clef_y']) < 0.31 * space]
        if len(rows) != 1:
            counts['staff'] += 1
            continue
        k = rows[0]
        top, left, right, space, *_ = geometry[k]
        if k not in events:
            graces[k] = {}
            lower[k] = {}
            isons[k] = {}
            chords[k] = {}
            band = rhythm._pitch_band(geometry, k)
            events[k] = list(rhythm._events(music, geometry[k], k, short[k], graces[k], lower[k], isons[k], chords[k],
                                            band=band, earlier=[g for j, g in enumerate(geometry[:k])
                                                                if j not in covered],
                                            below=(geometry[k + 1], short[k + 1], rhythm._pitch_band(geometry, k + 1))
                                            if k + 1 < len(geometry) and k + 1 not in covered else None))
            heads[k] = [n for n in notes if band[0] < n[1] < band[1]]
        key = x, mark['target_y']
        target = graces[k].get(key, lower[k].get(key, isons[k].get(key, x)))
        # The pitch letter and its sign form a single cue above a melody attack.
        reach = 0.9 if mark.get('ison') else 0.26
        choices = [event for event in events[k] if abs(event[0] - target) < reach * space]
        candidates = heads[k]
        if len(choices) == 2 and target == x and all(e[5] == 2 for e in choices):
            # Two beamed unisons can overlap. Require an exact pitch and two copies at its attack.
            pair = [h for h in candidates if abs(h[0] - x) < .08 * space and abs(h[1] - key[1]) < .04 * space]
            if (len(pair) == 2 and pair[0][2] == pair[1][2] == 1
                    and abs(choices[0][1] - choices[1][1]) > .4 * space):
                choices = [e for e in choices if abs(e[0] - x) < .08 * space and abs(e[1] - key[1]) < .04 * space]
                candidates = pair
        if len(choices) != 1:
            counts['rhythm'] += 1
            continue
        _, _, bar, onset, _, _ = choices[0]
        if key in chords[k]:
            voice = chords[k][key]
        elif mark.get('ison') or key in isons[k]:
            # The ison has a separate part with one voice.
            voice = 1
        else:
            voice = 2 if key in lower[k] else _voice(mark, candidates, geometry[k], signs)
        if voice is None:
            counts['voice'] += 1
            continue
        if key in graces[k]:
            mark['grace'] = True
        mark.update(staff=k + sum(a < top for a in images), bar=bar, onset=onset, voice=voice)
        counts['timed'] += 1
    return counts


def main():
    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timing', action='store_true', help='Add timing when the PDF gives a clear rhythm.')
    args = parser.parse_args()
    counts = Counter()
    current = doc = None
    with args.reference.open() as src, args.out.open('x') as dst:
        for row in reserved_pages.eligible(map(json.loads, src)):
            path = row['pdf']
            marks = [m for m in row['marks'] if m['mark'] in _ALTERS]
            if not marks:
                continue
            if path != current:
                if doc is not None:
                    doc.close()
                doc = pymupdf.open(path)
                current = path
            page = doc[row['page'] - 1]
            spans = _visible_spans(page)
            labels, skipped = pitch_labels(marks, spans, page, key_accidentals=row.get('key_accidentals'))
            if args.timing and labels:
                timing = add_timing(labels, spans, page.get_cdrawings(), page)
                counts.update({'timing_' + key: value for key, value in timing.items()})
            counts.update(skipped)
            counts.update(pages=1, candidates=len(marks), confirmed=len(labels))
            print(json.dumps(dict(pdf=path, page=row['page'], labels=labels, skipped=skipped)), file=dst)
            if counts['pages'] % 1000 == 0:
                print(json.dumps(counts), flush=True)
    if doc is not None:
        doc.close()
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
