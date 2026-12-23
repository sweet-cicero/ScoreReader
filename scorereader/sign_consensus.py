"""Check repeated accidentals with the local symbol classifiers."""

from collections import Counter, defaultdict
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np

from . import classify
from .scan_chords import _openings
from .sign_pairs import _opposite_stem


def _votes(layers, sites):
    """Evaluate all three classifiers on the same patch at each candidate position."""
    acc, hand, print_net = classify.load_acc_weights(), classify.load_hand_weights(), classify.load_weights()
    if acc is None or hand is None or print_net is None:
        return
    grey, bare = layers['grey'], layers['bare']
    levels = classify._cached_levels(layers)
    for start in range(0, len(sites), 512):
        patches = np.stack([classify.extract_patch(grey, bare, s['rows'], s['space'], x, y, levels=levels)
                            for s, x, y in sites[start:start + 512]])
        yield np.stack((classify._predict_small(patches, acc)[:, 1:4],
                        classify.predict_patches(patches, hand)[:, classify.ACC_IDS],
                        classify.predict_patches(patches, print_net)[:, classify.ACC_IDS]), axis=1)


def _eligible(bare, staff, row, counts, local):
    """Select notes with ink to the left and a matching sharp on the staff or page."""
    space = staff['space']
    for note in row:
        place = round(note['place'])
        if note.get('sign') is not None or not (local[place] or counts[place] >= 2):
            continue
        x = note['cx']
        if x - staff.get('x0', 0) < 7.5 * space or not any(n['cx'] < x - 1.3 * space for n in row):
            continue
        column = [h for h in row if abs(h['cx'] - x) < 1.2 * space and abs(round(h['place']) - place) < 5]
        if not local[place] and len(column) == 1 and not any(abs(h['cx'] - x) < space for h in row if h is not note):
            continue
        signed = [h for h in column if h.get('sign') is not None]
        other = None
        if signed:
            # A single sharp can attach to the upper head of a third by mistake.
            other = signed[0]
            high = round(other['place'])
            if (len(signed) != 1 or other['sign'] != 1 or high != place + 2 or counts[high] != 1
                    or abs(other['cx'] - x) > 0.6 * space):
                continue
        y = staff['rows'][2] - place * space / 2
        ink = bare[max(0, round(y - 1.66 * space)):round(y + 1.45 * space),
                   max(0, round(x - 3.6 * space)):round(x - 0.68 * space)]
        if np.count_nonzero(ink) > 0.48 * space**2:
            yield note, other


def _sharp_stem(bare, note, staff, row):
    """Separate two voices when a sharp touches one of two stems."""
    if note['hollow'] or len(note['stems']) != 1:
        return
    x, y = note['cx'], note['cy']
    space = staff['space']
    stem, = note['stems']
    up = stem['direction'] == 'up'
    delta = 2 if up else -2
    if not any(not h['hollow'] and abs(h['cx'] - x) < 0.5 * space
               and round(h['place']) - round(note['place']) == delta
               and len(h['stems']) == 1 and h['stems'][0]['x'] == stem['x'] for h in row):
        return
    if up:
        shaft = _opposite_stem(bare, x, y, space, 1)
        if not shaft or shaft['length'] < 2.3 * space:
            return
    else:
        # A gap between a handwritten stem and its head can exceed half a space.
        left, top = round(x + 0.25 * space), max(0, round(y - 4 * space))
        ink = bare[top:round(y - 0.55 * space), left:round(x + 1.35 * space)]
        if not ink.size:
            return
        vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(space) | 1, 1), np.uint8))
        stems = [(left + int(a + w / 2), top + int(b)) for a, b, w, h, _ in
                 cv2.connectedComponentsWithStats(vertical)[2][1:]
                 if 0.4 * space < left + a + w / 2 - x < space and w < 0.45 * space
                 and 2 * space < y - top - b < 3.9 * space and h > 1.4 * space]
        if len(stems) != 1:
            return
        stem_x, end = stems[0]
        shaft = dict(direction='up', x=stem_x, end=end, length=y - end, marks=[], beam_only=False)
    note.update(stems=[shaft], tails={shaft['direction']: note['tails'].get(stem['direction'], 0)})


def _overlap(row, note, x, space):
    """Find a false note at the center of the sharp."""
    for h in row:
        if (h.get('sign') is not None or abs(h['cx'] - x) > 0.53 * space
                or abs(round(h['place']) - round(note['place'])) > 1 or len(h['stems']) != 1):
            continue
        stem, = h['stems']
        if (stem.get('length', np.inf) < 2.2 * space
                or any(abs(s['x'] - stem['x']) < 0.1 * space for s in note['stems'])):
            yield h


def _upper_thirds(note, row, space):
    return [h for h in row if round(h['place']) == round(note['place']) + 2
            and abs(h['cx'] - note['cx']) < 0.5 * space]


def _sharp_scores(layers, notes):
    """Find the best sharp position and check for a natural at the same pitch."""
    sites = []
    for note in notes:
        staff = layers['staves'][note['staff']]
        space = staff['space']
        y = staff['rows'][2] - round(note['place']) * space / 2
        for dx in np.arange(0.95, 3.06, 0.30):
            for dy in (-0.18, 0.20):
                sites.append((staff, note['cx'] - dx * space, y + dy * space))
    batches = list(_votes(layers, sites))
    if not batches:
        return {}
    votes = np.concatenate(batches).reshape(len(notes), -1, 3, 3)
    scores = votes.mean(axis=2)
    result = {}
    for j, note in enumerate(notes):
        index = int(scores[j, :, 0].argmax())
        _, x, _ = sites[j * scores.shape[1] + index]
        result[id(note)] = float(scores[j, index, 0]), x, float(scores[j, :, 2].max())
    return result


def recover(layers, heads):
    """Require both a repeated pitch and local evidence of a printed sharp."""
    if 'grey' not in layers:
        return
    counts = Counter(round(n['place']) for n in heads if n.get('sign') == 1)
    if not counts:
        return
    rows = defaultdict(list)
    for note in heads:
        rows[note['staff']].append(note)
    candidates = []
    for k, row in rows.items():
        staff = layers['staves'][k]
        if not np.isfinite(staff['space']) or staff['space'] < 10:
            continue
        local = Counter(round(n['place']) for n in row if n.get('sign') == 1)
        candidates.extend(_eligible(layers['bare'], staff, row, counts, local))
    if not candidates:
        return
    notes = {id(n): n for pair in candidates for n in pair if n is not None}
    # A natural just above the sharp can share a vertical stroke with it.
    for note, _ in candidates:
        k = note['staff']
        for h in _upper_thirds(note, rows[k], layers['staves'][k]['space']):
            notes[id(h)] = h
    scores = _sharp_scores(layers, list(notes.values()))
    if not scores:
        return
    remove = set()
    for note, other in sorted(candidates, key=lambda pair: -scores[id(pair[0])][0]):
        score, x, _ = scores[id(note)]
        staff = layers['staves'][note['staff']]
        space = staff['space']
        if id(note) in remove or score < 0.56 or x < staff.get('x0', 0) + 6 * space:
            continue
        # Reject duplicate heads and signs that belong to a preceding note.
        if any(n is not other and n.get('sign') is not None and abs(n['cx'] - note['cx']) < 2.2 * space
               and abs(n['place'] - note['place']) < 4.5 for n in rows[note['staff']]):
            continue
        if other is not None:
            previous, old_x, _ = scores[id(other)]
            if score < 0.8 or score - previous < 0.25 or abs(old_x - x) > 0.6 * space:
                continue
            other['sign'] = None
        note['sign'] = 1
        row = rows[note['staff']]
        remove.update(id(h) for h in _overlap(row, note, x, space))
        _sharp_stem(layers['bare'], note, staff, row)
        for h in _upper_thirds(note, row, space):
            if h.get('sign') is None and scores[id(h)][2] > 0.9:
                h['sign'] = 0
    heads[:] = [h for h in heads if id(h) not in remove]


def _parallel_notes(staves, heads):
    """Find an unsigned note opposite a sharp in a repeated pair of pitches."""
    by_staff = defaultdict(list)
    signed = defaultdict(list)
    for h in heads:
        by_staff[h['staff']].append(h)
        if h.get('sign') == 1:
            signed[h['staff']].append(h)
    for k, signs in signed.items():
        staff = staves[k]
        space = staff['space']
        if staff.get('system') is None or not np.isfinite(space) or space < 10:
            continue
        for other in (k - 1, k + 1):
            if other not in signed or staves[other].get('system') != staff['system']:
                continue
            # Establish the pitch relation from two printed signs in the same system.
            pairs = {(round(a['place']), round(b['place'])) for a in signs for b in signed[other]
                     if abs(a['cx'] - b['cx']) <= space}
            for h in by_staff[k]:
                if (h.get('sign') is not None or h.get('crisp_page') or not h.get('stems')
                        or h['cx'] < staff.get('x0', 0) + 6 * space):
                    continue
                place = round(h['place'])
                if any(abs(a['cx'] - h['cx']) < 2 * space and abs(round(a['place']) - place) < 4 for a in signs):
                    continue
                if any(abs(h['cx'] - b['cx']) < 0.85 * space and (place, round(b['place'])) in pairs
                       for b in signed[other]):
                    yield h, staff, by_staff[k]


def _sharp_in_third(bare, note, row, space):
    """Check the openings on both sides of the staff line in a chord with two stems."""
    if not any(s['direction'] == 'down' for s in note['stems']):
        return False
    if not any(abs(h['cx'] - note['cx']) < 0.8 * space and round(h['place']) == round(note['place']) + 2
               and any(s['direction'] == 'up' for s in h['stems']) for h in row):
        return False
    x, y = note['cx'], note['cy']
    holes = [((x - u) / space, (v - y) / space) for u, v, w, h, _ in _openings(bare, note, space)
             if 0.12 < w < 0.55 and 0.08 < h < 0.55 and 0.56 < (x - u) / space < 2.2]
    return any(abs(a - b) < 0.35 and -0.4 < dy < 0 < ey < 0.4 for a, dy in holes for b, ey in holes)


def _short_sharp(bare, note, space):
    """A thick pen can fill the spaces in a sharp before a unison."""
    if len(note['stems']) != 2:
        return False
    x, y = note['cx'], note['cy']
    left, top = max(0, round(x - 3.7 * space)), max(0, round(y - 1.9 * space))
    strip = bare[top:round(y + 1.9 * space), left:round(x - 0.85 * space)]
    if not strip.size:
        return False
    return any(0 < a and a + w < strip.shape[1] and abs(b + top + h / 2 - y) < 0.4 * space
               and space < w < 2 * space and 1.2 * space < h < 2.4 * space and 0.3 < area / (w * h) < 0.65
               for a, b, w, h, area in cv2.connectedComponentsWithStats(strip)[2][1:].tolist())


def parallel(layers, heads):
    """Require local ink as well as a matching sharp in the adjacent part."""
    if 'grey' not in layers:
        return
    sites = {id(h): (h, staff, row) for h, staff, row in _parallel_notes(layers['staves'], heads)}
    if not sites:
        return
    scores = _sharp_scores(layers, [site[0] for site in sites.values()])
    remove = set()
    for key, (note, staff, row) in sites.items():
        if key not in scores or key in remove:
            continue
        sharp, _, natural = scores[key]
        bare, space = layers['bare'], staff['space']
        if natural > 0.15:
            continue
        if _sharp_in_third(bare, note, row, space):
            # A sharp joined to a half note can supply a false hollow head.
            if note['hollow']:
                remove.update(id(h) for h in row if h is not note and h['hollow'] and h.get('sign') is None
                              and round(h['place']) == round(note['place']) and 0 < note['cx'] - h['cx'] < space
                              and any(s['direction'] == 'up' for s in h['stems']))
            elif note.get('x1', 0) - note.get('x0', 0) > 2 * space:
                stem = next(s for s in note['stems'] if s['direction'] == 'down')
                note['cx'] = stem['x'] + 0.6 * space
        elif sharp < 0.45 and not (sharp >= 0.12 and _short_sharp(bare, note, space)):
            continue
        note['sign'] = 1
    heads[:] = [h for h in heads if id(h) not in remove]


class _Shape(NamedTuple):
    dx: float
    dy: float
    height: float
    width: float
    flat: bool
    natural: bool


def _components(bare, note, staff, row, edges):
    """Measure ink to the left of a note. Exclude nearby barlines and other notes."""
    space = staff['space']
    x = note['cx']
    place = round(note['place'])
    y = staff['rows'][2] - place * space / 2
    left, top = max(0, round(x - 4.2 * space)), max(0, round(y - 3.25 * space))
    # A barline can touch the left side of a handwritten flat.
    beside_bar = False
    for edge in edges:
        if 2.8 * space < x - edge < 4.5 * space:
            beside_bar = True
            left = max(left, round(edge + 0.47 * space))
    ink = bare[top:round(y + 2.75 * space), left:round(x - 0.53 * space)]
    if not ink.size or np.count_nonzero(ink) < 0.21 * space**2:
        return
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink)
    for (a, b, w, h, area), (cx, cy) in zip(stats.tolist()[1:], centers.tolist()[1:]):
        u = left + a + w / 2
        dx, dy = (x - u) / space, (top + b + h / 2 - y) / space
        height, width = h / space, w / space
        if not (0.68 < dx < 3.4 and 0.3 < width < 1.85 and 0.88 < height < 3.4
                and 0.2 < area / w / h < 0.85 and u > staff.get('x0', 0) + 5.5 * space):
            continue
        if any(abs(u - edge) < 0.55 * space for edge in edges):
            continue
        if any(u - (0.9 if n.get('sign') is not None else 0.4) * space < n['cx'] < x - 0.86 * space
               and abs(round(n['place']) - place) < 2 for n in row):
            continue
        natural = (dx < 2.5 and abs(dy) < (0.5 if abs(place) >= 6 else 0.25)
                   and 0.36 < (cy - b) / h < 0.62)
        # Center the lower bowl of a flat on the note. Its shaft extends above the pitch.
        flat = (height > 0.96 and 0.3 < dy + height / 2 < (1.1 if dx < 0.93 else 0.93) and (cx - a) / w < 0.48
                and (cy - b) / h > 0.46 and (dx < 2.7 or all(abs(u - e) > 2 * space for e in edges)))
        if (beside_bar and height > 1.6 and 1.4 < dx < 2.6 and width > 1.4
                and abs(dy) < 0.53 and 0.49 < (cy - b) / h < 0.64):
            flat = True
        if flat or natural:
            yield _Shape(dx, dy, height, width, flat, natural)


def _shifted_head(bare, note, staff, row, natural):
    """Check for a note on the line below a false opening next to the sign."""
    space = staff['space']
    x, y = note['cx'], note['cy']
    place = round(note['place']) - 1
    if place % 2 or abs(place) > 4 or not note['hollow']:
        return False
    center = staff['rows'][2] - place * space / 2
    if not 0.37 * space < center - y < 0.74 * space:
        return False
    stem = next((s for s in note['stems'] if s['direction'] == 'up'), None)
    if stem is None or not 0.55 * space < stem['x'] - x < 1.1 * space:
        return False
    new_x = stem['x'] - 0.57 * space
    if natural:
        octave = next((n for n in row if n.get('sign') == 0 and round(n['place']) == place + 7
                       and abs(n['cx'] - x) < space and not n['hollow']
                       and len(n['stems']) == 1 and n['stems'][0]['direction'] == 'down'), None)
        if octave is not None:
            new_x = octave['cx']
            stem = dict(octave['stems'][0])
    core = bare[round(center - 0.27 * space):round(center + 0.27 * space),
                round(new_x - 0.34 * space):round(new_x + 0.34 * space)]
    if not core.size or np.count_nonzero(core) < 0.48 * core.size:
        return False
    if natural:
        note.update(hollow=False, hole=0.)
    stem['length'] = abs(center - stem['end'])
    note.update(cx=new_x, cy=center, place=place, stems=[stem], tails={stem['direction']: 0},
                x0=round(new_x - 0.61 * space), x1=round(new_x + 0.61 * space),
                y0=round(center - 0.5 * space), y1=round(center + 0.5 * space))
    return True


def _natural_stem(bare, note, space):
    """Use the upstem when the reader took the left side of a natural for a downstem."""
    if (note.get('sign') != 0 or note['hollow'] or len(note['stems']) != 1
            or note['tails'].get('down')):
        return
    stem, = note['stems']
    if (stem['direction'] != 'down' or stem.get('length', np.inf) > 1.75 * space
            or note['cx'] - stem['x'] < 0.85 * space):
        return
    shaft = _opposite_stem(bare, note['cx'], note['cy'], space, -1)
    if shaft and shaft['length'] > 2.4 * space and shaft['x'] - note['cx'] > 0.3 * space:
        note.update(stems=[shaft], tails={'up': 0})


def _single_signs(layers, heads, bars, graces):
    rows = defaultdict(list)
    for h in heads:
        rows[h['staff']].append(h)
    for k, row in rows.items():
        staff = layers['staves'][k]
        space = staff['space']
        if not np.isfinite(space) or space < 10 or len(row) < 2:
            continue
        left = min(n['cx'] for n in row)
        for note in row:
            _natural_stem(layers['bare'], note, space)
            x = note['cx']
            if (note.get('sign') is not None or x - staff.get('x0', 0) < 6.4 * space or x - left < 1.4 * space
                    or any(n.get('sign') is not None and abs(n['cx'] - x) < 1.1 * space
                           and abs(round(n['place']) - round(note['place'])) < 3 for n in row)):
                continue
            if any(g.get('staff') == k and 0 < x - g.get('cx', g.get('x', 0)) < 3.9 * space for g in graces):
                continue
            shapes = list(_components(layers['bare'], note, staff, row, bars.get(k, ())))
            if shapes:
                yield note, row, staff, shapes


def isolated(layers, heads, bars, graces):
    """Confirm a flat or natural at the location of a separate ink component."""
    if 'grey' not in layers:
        return
    sites, checks = [], []
    for note, row, staff, shapes in _single_signs(layers, heads, bars, graces):
        space = staff['space']
        y = staff['rows'][2] - round(note['place']) * space / 2
        for dx in np.arange(0.95, 3.06, 0.3):
            close = [s for s in shapes if abs(s.dx - dx) < 0.55]
            for dy in (-0.58, -0.18, 0.2):
                for shape in close:
                    if (shape.flat and dy < 0) or (shape.natural and dy > -0.5):
                        checks.append((note, row, staff, shape, dy))
                        sites.append((staff, note['cx'] - dx * space, y + dy * space))
    if not sites:
        return
    batches = list(_votes(layers, sites))
    if not batches:
        return
    votes = np.concatenate(batches)
    matches = []
    for (note, row, staff, shape, offset), scores in zip(checks, votes):
        sharp, flat, natural = scores.mean(axis=0)
        if shape.natural and offset > -0.5 and natural > 0.56:
            matches.append((natural, 0, note, row, staff, shape))
        if (shape.flat and offset < 0 and flat > 0.32 and sharp < 0.25
                and np.count_nonzero(scores[:, 1] > 0.35) >= 2):
            matches.append((flat, -1, note, row, staff, shape))
    for confidence, sign, note, row, staff, shape in sorted(matches, key=lambda m: -m[0]):
        if note.get('sign') is not None:
            continue
        dx, dy, height, width, _, _ = shape
        if sign == -1 and confidence < 0.67 and not any(n.get('sign') == -1 for n in row):
            continue
        if sign == -1 and confidence < 0.48 and not (
                0.83 < dx < 1.5 and 1.1 < height < 1.65 and width < 0.75
                and any(n.get('sign') == -1 and round(n['place']) == round(note['place']) for n in row)):
            continue
        if dx < 0.93 and note['hollow'] and dy > -0.12:
            if not _shifted_head(layers['bare'], note, staff, row, sign == 0):
                continue
        note['sign'] = sign


def _confirmed(layers, staff, note, place, distance, sign):
    """Check a small handwritten sign at two scales and nine nearby positions."""
    space = staff['space']
    sites = [(dict(staff, space=size * space), note['cx'] - dx * space,
              staff['rows'][2] + (dy - place / 2) * space)
             for size in (0.78, 0.95) for dx in (distance - 0.18, distance, distance + 0.18)
             for dy in (-0.16, 0, 0.16)]
    index = {1: 0, -1: 1, 0: 2}[sign]
    for batch in _votes(layers, sites):
        votes = batch[:, :, index]
        if np.any((votes.mean(axis=1) > 0.70) & (votes.min(axis=1) > 0.42)):
            return True
    return False


def _leading_eighth(bare, staff, note, row):
    """Look for an eighth note above a hollow ison cue before a pair of sixteenths."""
    space, x = staff['space'], note['cx']
    if note.get('tails', {}).get('up') != 2 or not any(
            space < h['cx'] - x < 3.6 * space and h.get('tails', {}).get('up') == 2 for h in row):
        return
    place = round(note['place']) - 1
    y = staff['rows'][2] - place * space / 2
    for u, v, w, h, fill in _openings(bare, dict(cx=x - 2 * space, cy=y), space):
        if not (2.5 * space < x - u < 4 * space and 1.6 * space < v - y < 2.5 * space
                and 0.95 < w < 1.6 and 0.36 < h < 0.85):
            continue
        left = round(u - space)
        head = bare[round(y - 0.33 * space):round(y + 0.4 * space), left:round(u + 0.55 * space)]
        stem = bare[max(0, round(y - 2.45 * space)):round(y - 0.65 * space), round(u):round(u + 0.7 * space)]
        if not head.size or head.mean() < 0.32 or not stem.size:
            continue
        counts = np.count_nonzero(stem, axis=0)
        if counts.max() < space:
            continue
        cx = left + np.nonzero(head)[1].mean()
        stem_x = round(u) + int(np.argmax(counts))
        if not 0.22 * space < stem_x - cx < 0.76 * space:
            continue
        end = round(y - 2.45 * space) + int(np.flatnonzero(stem[:, np.argmax(counts)])[0])
        return _filled_note(staff, note['staff'], cx, y, place, stem_x, end, 'up', 1)


def _filled_note(staff, index, cx, y, place, stem_x, end, direction, flags):
    space = staff['space']
    stem = dict(direction=direction, x=stem_x, end=end, length=abs(end - y), marks=[], beam_only=False)
    return dict(staff=index, staff_ref=staff, cx=cx, cy=y, place=place,
                x0=round(cx - 0.6 * space), x1=round(cx + 0.6 * space),
                y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                hollow=False, hole=0, stems=[stem], tails={direction: flags},
                dot=False, ledgers=[], flag_ink=[], sign=None)


def _opening_sign(layers, staff, note, counts, row, heads):
    """Check the opening note or a beamed sixteenth after it against later signs on the same pitch."""
    space = staff['space']
    place, x = round(note['place']), note['cx']
    signs = [s for s in (-1, 0) if counts[s, place] >= 2]
    if (note.get('sign') is not None or not note.get('stems') or len(signs) != 1
            or x < staff.get('x0', 0) + 4 * space):
        return
    y = staff['rows'][2] - place * space / 2
    left, top = round(x - 2.72 * space), max(0, round(y - 2.1 * space))
    tile = layers['bare'][top:round(y + 1.36 * space), left:round(x - 0.38 * space)]
    if not tile.size:
        return
    sign = signs[0]
    for a, b, w, h, area in cv2.connectedComponentsWithStats(tile)[2][1:].tolist():
        dx = (x - left - a - w / 2) / space
        dy = (top + b + h / 2 - y) / space
        if (a and b and a + w < tile.shape[1] and b + h < tile.shape[0]
                and 0.88 <= dx <= 2.24 and abs(dy) < 0.42 and 0.45 < w / space < 1.15
                and 0.53 < h / space < 1.65 and 0.33 < area / w / h < 0.82
                and _confirmed(layers, staff, note, place, dx, sign)):
            note['sign'] = sign
            if sign == -1 and not any(h['cx'] < x for h in row):
                if extra := _leading_eighth(layers['bare'], staff, note, row):
                    heads.append(extra)
            return


def _detached_third(layers, staff, row, counts, heads):
    """Check for a lower sharp and a broken down stem on a repeated third."""
    space = staff['space']
    for note in row:
        x, place = note['cx'], round(note['place']) - 2
        if (counts[1, place] < 2 or note.get('sign') is not None or note.get('hollow')
                or len(note.get('stems', ())) != 1 or note['stems'][0]['direction'] != 'up'
                or note.get('tails', {}).get('up') or x < staff.get('x0', 0) + 6 * space
                or any(h is not note and abs(h['cx'] - x) < 1.3 * space for h in row)):
            continue
        if not any(h.get('sign') == 1 and round(h['place']) == place and any(
                abs(u['cx'] - h['cx']) < 0.65 * space and round(u['place']) == place + 2 for u in row)
                   for h in row):
            continue
        y = staff['rows'][2] - place * space / 2
        left, top = round(x - 1.12 * space), round(y + 0.7 * space)
        shaft = layers['bare'][top:round(y + 3.6 * space), left:round(x - 0.28 * space)]
        ink = layers['bare'][round(y - 0.34 * space):round(y + 0.4 * space),
                             round(x - 0.67 * space):round(x + 0.52 * space)]
        if not shaft.size or not ink.size or ink.mean() < 0.35:
            continue
        counts_x = np.count_nonzero(shaft, axis=0)
        if counts_x.max() < 1.75 * space or not _confirmed(layers, staff, note, place, 1.5, 1):
            continue
        col = int(np.argmax(counts_x))
        end = top + int(np.flatnonzero(shaft[:, col])[-1])
        added = _filled_note(staff, note['staff'], x, y, place, left + col, end, 'down', 0)
        added.update(sign=1, paired_attack=x)
        note['paired_attack'] = x
        heads.append(added)


@lru_cache(maxsize=1)
def _natural_shapes():
    """Draw naturals with narrow and wide crossbars and two pen angles."""
    shapes = []
    for width in (16, 22):
        for lean in (0, 6):
            for gap in (14, 19):
                tile = np.zeros((88, 56), np.uint8)
                x, y = 28 - width // 2, 44 - gap // 2
                cv2.line(tile, (x + lean, y - 23), (x - lean // 2, y + gap + 6), 1, 5)
                cv2.line(tile, (x + width + lean // 2, y - 6), (x + width - lean, y + gap + 21), 1, 5)
                for row in (y, y + gap):
                    cv2.line(tile, (x, row + 4), (x + width, row - 4), 1, 5)
                shapes.append(tile)
    return shapes


def _pencil_natural(grey, note, space):
    """Check the light strokes before a low ledger note in the grayscale scan."""
    if (space < 14 or note.get('sign') is not None or round(note['place']) != -6
            or note['hollow'] or not note.get('ledgers') or note.get('tails') != {'down': 0}):
        return False
    # Normalize the image to 32 pixels per space. A natural can touch the left end of the ledger line.
    step = space / 32
    transform = np.float32([[step, 0, note['cx'] - 166 * step], [0, step, note['cy'] - 58 * step]])
    image = cv2.warpAffine(grey, transform, (122, 148), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderValue=255)
    ink = (image < 228).astype(np.uint8)
    for shape in _natural_shapes():
        _, score, _, (left, top) = cv2.minMaxLoc(cv2.matchTemplate(ink, shape, cv2.TM_CCOEFF_NORMED))
        if score < .56 or abs(top + 44 - 58) > 23:
            continue
        region = ink[top:top + shape.shape[0], left:left + shape.shape[1]]
        # Require both crossbars. A sharp also extends at the upper right and lower left.
        if (region[10:25, 33:].any(axis=1).sum() > 8 or region[63:78, :24].any(axis=1).sum() > 8
                or region[32:39, 24:33].sum() < 16 or region[49:57, 24:33].sum() < 16):
            continue
        strokes = image[top:top + shape.shape[0], left:left + shape.shape[1]][shape != 0]
        if np.mean((strokes > 90) & (strokes < 228)) >= .22:
            return True
    return False


def _ledger_glyph(bare, note, space):
    """Find a detached handwritten sign to the left of the ledger line."""
    x, y = note['cx'], note['cy']
    left, top = round(x - 5.4 * space), round(y - 1.7 * space)
    if min(left, top) < 0:
        return
    area = bare[top:round(y + 1.7 * space), left:round(x - 1.25 * space)]
    if not area.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(area)
    for j, (a, b, w, h, mass) in enumerate(stats[1:].tolist(), 1):
        if (not a or not b or a + w == area.shape[1] or b + h == area.shape[0]
                or not 1.1 * space < w < 2.4 * space or not 1.2 * space < h < 2.2 * space
                or abs(top + b + .5 * h - y) > .45 * space or not .28 < mass / (w * h) < .62):
            continue
        tile = (labels[b:b + h, a:a + w] == j).astype(np.uint8)
        holes = cv2.connectedComponentsWithStats(1 - tile, connectivity=4)[2][1:]
        if any(.32 * w < u + dx / 2 < .68 * w and .3 * h < v + dy / 2 < .7 * h
               and .1 * space < min(dx, dy) <= max(dx, dy) < .46 * space and size > .01 * space ** 2
               for u, v, dx, dy, size in holes.tolist()):
            return cv2.resize(tile, (36, 36), interpolation=cv2.INTER_NEAREST)


def _ledger_pairs(bare, staff, row):
    """Compare a possible sharp with another sharp at the same pitch on this staff."""
    space = staff['space']
    if not np.isfinite(space) or space < 12:
        return
    candidates = defaultdict(list)
    for n in row:
        if (abs(round(n['place'])) < 6 or not n.get('ledgers') or n['hollow']
                or n.get('tails') != {'down': 0} or n.get('sign') not in (1, None)):
            continue
        candidates[round(n['place'])].append(n)
    for group in candidates.values():
        if not any(n.get('sign') == 1 for n in group) or all(n.get('sign') == 1 for n in group):
            continue
        signs = [(n, _ledger_glyph(bare, n, space)) for n in group]
        known = [np.pad(g, 4) for n, g in signs if n.get('sign') == 1 and g is not None]
        for n, glyph in signs:
            if n.get('sign') is not None or glyph is None:
                continue
            if any(cv2.matchTemplate(s, glyph, cv2.TM_CCOEFF_NORMED).max() >= .58 for s in known):
                n['sign'] = 1


def _small_sharp(layers, staff, note):
    """Center the three classifiers on a small handwritten sharp."""
    space, x = staff['space'], round(note['cx'])
    y = round(staff['rows'][2] - round(note['place']) * space / 2)
    top, left = round(y - 0.9 * space), round(x - 2.2 * space)
    if min(top, left) < 0:
        return False
    ink = layers['bare'][top:round(y + 0.65 * space), left:round(x - 0.68 * space)]
    if not 0.18 * space**2 < np.count_nonzero(ink) < 0.56 * space**2:
        return False
    a, b, w, h = cv2.boundingRect(ink)
    if not (0.48 * space < w < space and 0.75 * space < h < 1.45 * space):
        return False
    cx, cy = left + a + (w - 1) / 2, top + b + (h - 1) / 2
    sites = [(dict(staff, space=scale * space), cx + dx * space, cy + dy * space)
             for scale in (0.8, 0.9) for dx in (-0.08, 0, 0.08) for dy in (-0.08, 0, 0.08)]
    for batch in _votes(layers, sites):
        sharp = batch[:, :, 0]
        if (batch[:, :, 1:].mean(axis=1).max() < 0.35
                and np.any((sharp.mean(axis=1) > 0.60) & (sharp.min(axis=1) > 0.42))):
            return True
    return False


def _faint_sharps(layers, rows):
    """Check two faint sharps at a pitch with clear sharps on other staves."""
    if not layers.get('_handwritten_page') or any(s.get('number') for s in layers['staves']):
        return
    counts = Counter(round(n['place']) for row in rows.values() for n in row if n.get('sign') == 1)
    for index, row in rows.items():
        staff = layers['staves'][index]
        space = staff['space']
        if not np.isfinite(space) or space < 12:
            continue
        local = Counter(round(n['place']) for n in row if n.get('sign') == 1)
        matches = defaultdict(list)
        for note in row:
            place = round(note['place'])
            if (counts[place] - local[place] < 2 or note.get('sign') is not None or note.get('hollow')
                    or len(note['stems']) != 1 or note['stems'][0]['direction'] != 'up'
                    or note['cx'] < staff.get('x0', 0) + 4 * space
                    or any(n is not note and abs(n['cx'] - note['cx']) < 2.4 * space for n in row)):
                continue
            matches[place].append(note)
        for group in matches.values():
            if len(group) < 2:
                continue
            confirmed = [n for n in group if _small_sharp(layers, staff, n)]
            if len(confirmed) >= 2:
                for note in confirmed:
                    note['sign'] = 1


def repeated(layers, heads):
    """Check small signs with two other occurrences on the staff."""
    if 'grey' not in layers:
        return
    rows = defaultdict(list)
    for h in heads:
        rows[h['staff']].append(h)
    _faint_sharps(layers, rows)
    for index, row in rows.items():
        staff = layers['staves'][index]
        if staff['space'] < 10 or not np.isfinite(staff['space']):
            continue
        if layers.get('_handwritten_page'):
            _ledger_pairs(layers['bare'], staff, row)
            for note in row:
                if _pencil_natural(layers['grey'], note, staff['space']):
                    note['sign'] = 0
        counts = Counter((h['sign'], round(h['place'])) for h in row if h.get('sign') is not None)
        if counts and max(counts.values()) >= 2:
            first = min(row, key=lambda h: h['cx'])
            for note in row:
                if note is first or (note.get('tails', {}).get('up') == 2
                                     and note['cx'] < first['cx'] + 4 * staff['space']):
                    _opening_sign(layers, staff, note, counts, row, heads)
            _detached_third(layers, staff, row, counts, heads)
