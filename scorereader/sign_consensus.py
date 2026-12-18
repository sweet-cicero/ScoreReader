"""Check repeated accidentals with the local symbol classifiers."""

from collections import Counter, defaultdict

import cv2
import numpy as np

from . import classify
from .sign_pairs import _opposite_stem


def _votes(layers, sites):
    """Evaluate all three classifiers on the same patch at each candidate position."""
    acc, hand, print_net = classify.load_acc_weights(), classify.load_hand_weights(), classify.load_weights()
    if acc is None or hand is None or print_net is None:
        return
    grey, bare = layers['grey'], layers['bare']
    levels = classify.page_levels(grey)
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
